"""TG-20 samples per candidate source, scored with the combined reward, then the variance filter (plan §5.3).

    python -m src.rl.sample --stage generate   # GPU: G samples per source -> data/samples_raw.jsonl (resumable)
    python -m src.rl.sample --stage score      # MetricX (GPU) + chrF (+ judges if sample.judges) -> samples_scored.jsonl
    python -m src.rl.sample --stage filter     # CPU: keep "teachable" sources -> data/grpo_train.jsonl
    python -m src.rl.sample --stage all
    python -m src.rl.sample --stage greedy     # optional: drop grpo_train rows TG-20 already gets at chrF >= 95

Deadline path: ``--stage generate --n-sources 3000`` + ``--stage score`` feed only the ARPO pairs (``src.rl.pairs``);
GRPO trains on ``grpo_train.jsonl`` straight from ``src.rl.data``.

The same scored samples feed the ARPO pairs (``src.rl.pairs``).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.rl import config as C
from src.rl.data import read_jsonl, write_jsonl


def keep_group(sig: Sequence[dict[str, Any]], min_chrf_spread: float, min_metricx_spread: float) -> bool:
    """Teachable: the G samples differ: some pass and some fail the gates, or the passing ones differ in chrF by
    >= ``min_chrf_spread`` or in MetricX by >= ``min_metricx_spread``."""
    passed = [s for s in sig if s["passed"]]
    if 0 < len(passed) < len(sig):
        return True
    if len(passed) < 2:
        return False
    chrf = [s["chrf"] for s in passed if s.get("chrf") is not None]
    mx = [s["metricx"] for s in passed if s.get("metricx") is not None]
    return bool((chrf and max(chrf) - min(chrf) >= min_chrf_spread) or (mx and max(mx) - min(mx) >= min_metricx_spread))


def cap_by_domain(rows: list[dict[str, Any]], cap: int, shares: dict[str, float], seed: int) -> list[dict[str, Any]]:
    """At most ``cap`` rows, keeping each domain's share of the candidate pool where possible."""
    if len(rows) <= cap:
        return rows
    rng = np.random.default_rng(seed)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["domain"], []).append(r)
    out = []
    for dom, rs in by.items():
        k = min(len(rs), int(round(cap * shares.get(dom, 0.0))))
        out += [rs[i] for i in sorted(rng.permutation(len(rs))[:k])]
    return out


def _vllm_engine(cfg):
    from vllm import LLM

    return LLM(model=C.resolve_model(cfg["policy"]["model"]), tokenizer=C.resolve_model(cfg["policy"]["processor"]),
               tokenizer_revision=cfg["policy"].get("processor_revision"), dtype="bfloat16",
               max_model_len=int(cfg["grpo"]["vllm_max_model_length"]), gpu_memory_utilization=0.85,
               seed=int(cfg["seed"]))


def _generate_vllm(llm, cfg, prompts: list[str], scfg: dict[str, Any], stop: set[int]):
    from vllm import SamplingParams

    sp = SamplingParams(n=int(scfg["num_samples"]), temperature=float(scfg["temperature"]), top_p=float(scfg["top_p"]),
                        max_tokens=int(scfg["max_new_tokens"]), stop_token_ids=sorted(stop), seed=int(cfg["seed"]))
    outs = llm.generate(prompts, sp)
    return [([o.text.strip() for o in r.outputs], [o.finish_reason == "length" for o in r.outputs]) for r in outs]


_MODEL: dict[str, Any] = {}


def _generate_hf(cfg, prompts: list[str], scfg: dict[str, Any], processor, stop: set[int]):
    import torch

    from src.rl.common import load_policy, tokenizer_of

    tok = tokenizer_of(processor)
    tok.padding_side = "left"
    if "hf" not in _MODEL:  # loaded once for all chunks
        _MODEL["hf"] = load_policy(cfg).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    model = _MODEL["hf"]
    G, out = int(scfg["num_samples"]), []
    bs = max(1, int(scfg["batch_size"]) // G)
    for b in range(0, len(prompts), bs):
        # add_special_tokens=True: render_prompts strips the template's <bos> because the tokenizer adds it back
        enc = tok(prompts[b:b + bs], return_tensors="pt", padding=True, add_special_tokens=True).to(model.device)
        with torch.no_grad():
            sampling = float(scfg["temperature"]) > 0
            kw = {"do_sample": True, "temperature": float(scfg["temperature"]), "top_p": float(scfg["top_p"]),
                  "top_k": 0} if sampling else {"do_sample": False, "top_p": None, "top_k": None}
            gen = model.generate(**enc, **kw, max_new_tokens=int(scfg["max_new_tokens"]),
                                 num_return_sequences=G, eos_token_id=sorted(stop), pad_token_id=tok.pad_token_id)
        gen = gen[:, enc["input_ids"].shape[1]:].tolist()
        for i in range(0, len(gen), G):
            hyps, trunc = [], []
            for g in gen[i:i + G]:
                cut = next((k for k, t in enumerate(g) if t in stop), None)
                trunc.append(cut is None)
                hyps.append(tok.decode(g[:cut] if cut is not None else g, skip_special_tokens=True).strip())
            out.append((hyps, trunc))
    return out


def subset(rows: list[dict[str, Any]], n: int | None, seed: int) -> list[dict[str, Any]]:
    """A seeded subset of ``n`` rows (order kept), or all rows."""
    if not n or n >= len(rows):
        return rows
    keep = set(np.random.default_rng(seed).choice(len(rows), size=n, replace=False).tolist())
    return [r for i, r in enumerate(rows) if i in keep]


def stage_generate(cfg: dict[str, Any], chunk: int = 512, n_sources: int | None = None) -> Path:
    from src.rl.common import load_processor, render_prompts, stop_ids

    d = C.out_dir(cfg) / "data"
    cands = subset(read_jsonl(d / "candidates.jsonl"), n_sources, int(cfg["seed"]))
    raw = d / "samples_raw.jsonl"
    done = {r["id"] for r in read_jsonl(raw)} if raw.exists() else set()
    todo = [r for r in cands if r["id"] not in done]
    print(f"generate: {len(done):,} done, {len(todo):,} to go")
    if not todo:
        return raw
    processor = load_processor(cfg)
    stop = stop_ids(processor)
    scfg = cfg["sample"]
    use_vllm = bool(scfg.get("use_vllm", True))
    if use_vllm:
        try:
            import vllm  # noqa: F401
        except ImportError:
            print("WARNING vLLM not installed: transformers.generate (slower)")
            use_vllm = False
    llm = _vllm_engine(cfg) if use_vllm else None
    t0 = time.monotonic()
    with raw.open("a", encoding="utf-8") as f:
        for b in range(0, len(todo), chunk):  # appended chunk by chunk: a crash resumes where it stopped
            rows = todo[b:b + chunk]
            prompts = render_prompts(processor, rows)
            gens = (_generate_vllm(llm, cfg, prompts, scfg, stop) if use_vllm
                    else _generate_hf(cfg, prompts, scfg, processor, stop))
            for r, (hyps, trunc) in zip(rows, gens, strict=True):
                f.write(json.dumps({**r, "hyps": hyps, "truncated": trunc}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"generate: {b + len(rows):,}/{len(todo):,} ({time.monotonic() - t0:.0f} s)")
    return raw


def build_scorer(cfg: dict[str, Any], judges: bool, metricx: bool = True):
    """The combined reward with MetricX (GPU) and, if ``judges``, the remote judge panel."""
    from src.rl.reward import CombinedReward

    mx = None
    rcfg = cfg["reward"]
    if metricx and rcfg["metricx"]["enabled"]:
        from src.rl.metricx import MetricXScorer

        m = rcfg["metricx"]
        mx = MetricXScorer(m["model"], m["tokenizer"], int(m["batch_size"]), int(m["max_input_tokens"])).score
    panel = None
    jcfg = dict(cfg["judges"])
    if judges and jcfg.get("enabled"):
        from src.rl.judges import build_panel

        panel = build_panel(jcfg, C.resolve_path(jcfg["cache"]))
    else:
        jcfg["enabled"] = False
    from src.rl.common import load_lid_if_needed

    return CombinedReward(rcfg, jcfg, num_generations=int(cfg["sample"]["num_samples"]), metricx=mx, panel=panel,
                          lid=load_lid_if_needed(rcfg), seed=int(cfg["seed"]))


def score_rows(scorer, rows: list[dict[str, Any]], chunk: int = 64) -> list[dict[str, Any]]:
    from src.rl.reward import Group

    out = []
    for b in range(0, len(rows), chunk):
        part = rows[b:b + chunk]
        groups = [Group(r["src"], r["ref"], r["direction"], r["domain"], r["hyps"], r.get("truncated") or [])
                  for r in part]
        rewards, _ = scorer.score(groups, step=b // chunk)
        sig = scorer.last_signals
        k = 0
        for r, rw in zip(part, rewards, strict=True):
            n = len(r["hyps"])
            out.append({**r, "rewards": rw, "signals": [
                {"passed": s.passed, "reasons": s.reasons, "number_mismatch": s.number_mismatch, "chrf": s.chrf,
                 "metricx": s.metricx, "judge": s.judge} for s in sig[k:k + n]]})
            k += n
    return out


def stage_score(cfg: dict[str, Any]) -> Path:
    d = C.out_dir(cfg) / "data"
    rows = read_jsonl(d / "samples_raw.jsonl")
    scorer = build_scorer(cfg, bool(cfg["sample"].get("judges", False)))
    t0 = time.monotonic()
    scored = score_rows(scorer, rows)
    n = write_jsonl(d / "samples_scored.jsonl", scored)
    print(f"score: {n:,} sources in {time.monotonic() - t0:.0f} s -> {d / 'samples_scored.jsonl'}")
    return d / "samples_scored.jsonl"


def stage_filter(cfg: dict[str, Any]) -> Path:
    d = C.out_dir(cfg) / "data"
    scfg, dcfg = cfg["sample"], cfg["data"]
    rows = read_jsonl(d / "samples_scored.jsonl")
    kept = [r for r in rows if keep_group(r["signals"], float(scfg["min_chrf_spread"]),
                                          float(scfg["min_metricx_spread"]))]
    total = int(dcfg["legal_rows"]) + int(dcfg["general_rows"])
    shares = {"legal": int(dcfg["legal_rows"]) / total, "general": int(dcfg["general_rows"]) / total}
    final = cap_by_domain(kept, int(dcfg["train_rows"]), shares, int(cfg["seed"]))
    train = [{k: r[k] for k in ("id", "domain", "direction", "src", "ref", "doc_id")} for r in final]
    write_jsonl(d / "grpo_train.jsonl", train)
    stats = {"scored": len(rows), "teachable": len(kept), "train": len(train),
             "by_domain": {dom: sum(r["domain"] == dom for r in train) for dom in ("legal", "general")}}
    (d / "filter_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"filter: {json.dumps(stats)} -> {d / 'grpo_train.jsonl'}")
    return d / "grpo_train.jsonl"


def drop_easy(rows: list[dict[str, Any]], hyps: list[str], max_chrf: float) -> tuple[list[dict], int]:
    """Rows whose greedy TG-20 translation scores below ``max_chrf`` against the reference (the rest: too easy)."""
    from src.rl.reward import sentence_chrf

    keep = [r for r, h in zip(rows, hyps, strict=True) if sentence_chrf(h, r["ref"]) < max_chrf]
    return keep, len(rows) - len(keep)


def stage_greedy(cfg: dict[str, Any]) -> Path:
    """Optional cheap filter: one greedy TG-20 pass over grpo_train.jsonl; drop rows already at chrF >= max_chrf."""
    from src.rl.common import load_processor, render_prompts, stop_ids

    d = C.out_dir(cfg) / "data"
    rows = read_jsonl(d / "grpo_train.jsonl")
    processor = load_processor(cfg)
    stop = stop_ids(processor)
    g = {**cfg["sample"], "num_samples": 1, "temperature": 0.0, "top_p": 1.0}
    prompts = render_prompts(processor, rows)
    try:
        import vllm  # noqa: F401

        hyps = [h[0] for h, _ in _generate_vllm(_vllm_engine(cfg), cfg, prompts, g, stop)]
    except ImportError:
        hyps = [h[0] for h, _ in _generate_hf(cfg, prompts, g, processor, stop)]
    keep, dropped = drop_easy(rows, hyps, float(cfg["data"]["greedy_filter"]["max_chrf"]))
    (d / "grpo_train.before_greedy.jsonl").write_text((d / "grpo_train.jsonl").read_text())
    write_jsonl(d / "grpo_train.jsonl", keep)
    print(f"greedy filter: dropped {dropped:,} of {len(rows):,} rows (chrF >= {cfg['data']['greedy_filter']['max_chrf']})")
    return d / "grpo_train.jsonl"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--stage", choices=("generate", "score", "filter", "greedy", "all"), default="all")
    ap.add_argument("--n-sources", type=int, default=None,
                    help="generate for a seeded subset only (ARPO pairs on the deadline path, e.g. 3000)")
    args = ap.parse_args(argv)
    from src.rl.judges import load_dotenv

    load_dotenv(C.REPO_ROOT / ".env")
    cfg = C.load(args.config)
    if args.stage == "greedy":
        stage_greedy(cfg)
        return 0
    if args.stage in ("generate", "all"):
        stage_generate(cfg, n_sources=args.n_sources)
    if args.stage in ("score", "all"):
        stage_score(cfg)
    if args.stage in ("filter", "all"):
        stage_filter(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

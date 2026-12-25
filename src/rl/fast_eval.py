"""Fast eval of the RL checkpoint and blends against TG-20 on the same rows (deadline path; eval-all is ~4-5 h/model).

    python -m src.rl.fast_eval TG-20 RL-GRPO RL-GRPO-b0.5 RL-GRPO-b0.7 RL-GRPO-b0.9 [--hf] [--comet]
    python -m src.rl.fast_eval TG-00 TG-10 TG-10-CD10 --sets GAZ_DEV GAZ_TEST_SUB --comet   # SFT models on Gazette

Sets: FLORES_DEVTEST (full), GAZ_TEST_SUB (a fixed seeded subset of whole GAZ_TEST documents, ~2,000 sentences per
direction) and FLORES_DEV (full). Greedy decoding with the eval settings (max_new_tokens = min(1024, 2*src+32),
stop at <eos>/<end_of_turn>), vLLM if installed, else transformers.generate. Outputs go to
``<out_dir>/fast_eval/<model>/hyps.<SET>.<dir>.jsonl`` (decode.py's format; already-decoded sets are reused, so
TG-20 is decoded once). The report has chrF++ / BLEU per set and direction, and the paired-bootstrap chrF++
difference vs TG-20 (GAZ_TEST_SUB resampled by document). ``--comet`` adds COMET-22 via the isolated env eval uses.
Each model is decoded in its own subprocess (a fresh vLLM engine per process), so several models in one call cannot
run out of GB10 memory.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from src.rl import config as C

DIRECTIONS = ("mk-sq", "sq-mk")
BASE = "TG-20"


def gaz_subset(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Whole documents (``id`` = Gazette issue), in a seeded order, until at least ``n`` rows; original row order."""
    docs = sorted({r["id"] for r in rows})
    order = [docs[i] for i in np.random.default_rng(seed).permutation(len(docs))]
    pick, total = set(), 0
    count = {d: 0 for d in docs}
    for r in rows:
        count[r["id"]] += 1
    for d in order:
        if total >= n:
            break
        pick.add(d)
        total += count[d]
    return [r for r in rows if r["id"] in pick]


def load_sets(fcfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    from src.eval.decode import load_rows

    out = {}
    for name in fcfg["sets"]:
        if name == "GAZ_TEST_SUB":
            out[name] = gaz_subset(load_rows("GAZ_TEST"), int(fcfg["gaz_test_rows"]), int(fcfg["seed"]))
        else:
            out[name] = load_rows(name)
    return out


def model_path(cfg: dict[str, Any], name: str) -> tuple[str, str | None]:
    """(model location, revision): TG-20 = policy.model; RL-<id> = merged RL model; TG-00 = the original
    TranslateGemma at the pinned processor revision (as eval-all scores it); another TG-<id> = runs/<id>/model, or its
    pushed weights on the Hub (training_pipeline.pushed_model_dir); else a local dir or hub id."""
    from src.rl.registry import is_rl_id, model_dir

    if name == BASE:
        return C.resolve_model(cfg["policy"]["model"]), None
    if is_rl_id(name):
        return str(model_dir(name, C.out_dir(cfg))), None
    if name == "TG-00":
        return cfg["policy"]["processor"], cfg["policy"].get("processor_revision")
    if name.startswith("TG-"):
        local = C.REPO_ROOT / "runs" / name / "model"
        if (local / "config.json").exists():
            return str(local), None
        from training_pipeline import pushed_model_dir

        pushed = pushed_model_dir(name)
        if pushed is None:
            raise SystemExit(f"{name}: no runs/{name}/model and no pushed weights")
        return str(pushed), None
    return C.resolve_model(name), None


def decode_vllm(path: str, cfg: dict[str, Any], jobs: list[tuple[str, str, list[dict]]],
                revision: str | None = None) -> dict[tuple[str, str], list]:
    from vllm import LLM, SamplingParams

    from src.eval.decode import max_new_tokens
    from src.rl.common import load_processor, render_prompts, stop_ids, tokenizer_of

    proc = load_processor(cfg)
    tok = tokenizer_of(proc)
    stop = sorted(stop_ids(proc))
    llm = LLM(model=path, revision=revision, tokenizer=C.resolve_model(cfg["policy"]["processor"]),
              tokenizer_revision=cfg["policy"].get("processor_revision"), dtype="bfloat16",
              max_model_len=2048, gpu_memory_utilization=0.85, seed=int(cfg["seed"]))
    out = {}
    for name, d, rows in jobs:
        s, t = d.split("-")
        items = [{"src": r[s], "ref": r[t], "direction": d} for r in rows]
        ntok = [len(tok(x["src"], add_special_tokens=False)["input_ids"]) for x in items]
        params = [SamplingParams(temperature=0.0, max_tokens=max_new_tokens(n), stop_token_ids=stop) for n in ntok]
        res = llm.generate(render_prompts(proc, items), params)
        out[(name, d)] = [{"i": i, "id": r["id"], "src": x["src"], "ref": x["ref"], "hyp": o.outputs[0].text.strip(),
                           "src_tokens": n, "hyp_tokens": len(o.outputs[0].token_ids),
                           "hit_limit": o.outputs[0].finish_reason == "length"}
                          for i, (r, x, n, o) in enumerate(zip(rows, items, ntok, res, strict=True))]
    del llm
    return out


def decode_hf(path: str, cfg: dict[str, Any], jobs, batch_size: int, revision: str | None = None):
    import torch
    from transformers import AutoModelForImageTextToText

    from src.eval.decode import decode_direction
    from src.rl.common import load_processor

    proc = load_processor(cfg)
    cuda = torch.cuda.is_available()
    model = AutoModelForImageTextToText.from_pretrained(path, revision=revision,
                                                        dtype=torch.bfloat16 if cuda else torch.float32,
                                                        attn_implementation="sdpa",
                                                        device_map="cuda" if cuda else None).eval()
    out = {(name, d): decode_direction(model, proc, rows, d, batch_size) for name, d, rows in jobs}
    del model
    return out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_comet(files: list[Path]) -> None:
    from src.eval.decode import __file__ as decode_file

    script = Path(decode_file).with_name("comet_score.py")
    if not shutil.which("uv") or not files:
        print("WARNING COMET skipped (uv missing or nothing new)")
        return
    cmd = ["uv", "run", "--isolated", "--no-project", "--python", "3.12", "--with", "unbabel-comet==2.2.7",
           "--with", "setuptools<81", "python", str(script), *map(str, files)]
    subprocess.run(cmd, check=False)


def score(out_root: Path, models: list[str], sets: list[str], n_boot: int = 1000) -> dict[str, Any]:
    from src.eval.metrics import Corpus, _ci, boot_weights, compare, read_jsonl

    rep: dict[str, Any] = {}
    for name in sets:
        for d in DIRECTIONS:
            key = f"{name}.{d}"
            corp = {}
            for m in models:
                f = out_root / m / f"hyps.{key}.jsonl"
                if not f.exists():
                    continue
                rows = read_jsonl(f)
                cf = f.with_suffix(".comet.json")
                comet = json.loads(cf.read_text()).get("segments") if cf.exists() else None
                corp[m] = (Corpus(rows, d.split("-")[1], comet=comet), [str(r["id"]) for r in rows])
            for m, (c, groups) in corp.items():
                entry = {k: round(c.score(k), 4) for k in ("chrf++", "bleu", "comet22", "len_drift") if k in c.keys}
                byd = groups if name.startswith("GAZ") else None
                for k in ("chrf++", "comet22"):  # 95% bootstrap interval (Gazette by document, as eval-all)
                    if k in c.keys:
                        lo, hi = _ci([c.score(k, w=w) for w in boot_weights(c.n, n_boot, 1, byd)])
                        entry[f"{k}_ci95"] = [round(lo, 4), round(hi, 4)]
                if m != BASE and BASE in corp:
                    ks = [k for k in ("chrf++", "comet22") if k in c.keys and k in corp[BASE][0].keys]
                    entry["vs_TG-20"] = compare(c, corp[BASE][0], ks, n_boot,
                                                groups=groups if name.startswith("GAZ") else None)
                rep.setdefault(m, {})[key] = entry
    return rep


def print_table(rep: dict[str, Any]) -> None:
    keys = sorted({k for m in rep.values() for k in m})
    print(f"{'model':<16} {'set':<24} {'chrF++':>8} {'BLEU':>7} {'COMET':>7} {'Δ chrF++ vs TG-20 [95% CI]':>32}")
    for m, sets in rep.items():
        for k in keys:
            e = sets.get(k)
            if not e:
                continue
            d = (e.get("vs_TG-20") or {}).get("chrf++")
            delta = f"{d['delta']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]" if d else "-"
            comet = f"{e['comet22']:.4f}" if "comet22" in e else "-"
            print(f"{m:<16} {k:<24} {e['chrf++']:>8.2f} {e['bleu']:>7.2f} {comet:>7} {delta:>32}")


def missing_jobs(out_root: Path, m: str, sets: dict[str, list[dict]]) -> list[tuple[str, str, list[dict]]]:
    return [(n, d, rows) for n, rows in sets.items() for d in DIRECTIONS
            if not (out_root / m / f"hyps.{n}.{d}.jsonl").exists()]


def decode_one(cfg: dict[str, Any], m: str, sets: dict[str, list[dict]], out_root: Path, use_vllm: bool,
               set_names: list[str] | None = None) -> list[Path]:
    """Decode the missing sets of one model in THIS process (``--decode-only``)."""
    jobs = missing_jobs(out_root, m, sets)
    if not jobs:
        print(f"{m}: all sets already decoded")
        return []
    path, rev = model_path(cfg, m)
    print(f"== {m} ({path}{'@' + rev[:10] if rev else ''}): {len(jobs)} set/directions")
    res = (decode_vllm(path, cfg, jobs, rev) if use_vllm
           else decode_hf(path, cfg, jobs, int(cfg["fast_eval"]["batch_size"]), rev))
    files = []
    for (n, d), rows in res.items():
        f = out_root / m / f"hyps.{n}.{d}.jsonl"
        write_jsonl(f, rows)
        files.append(f)
    from datetime import UTC, datetime

    meta = {"model": m, "path": path, "revision": rev, "engine": "vllm" if use_vllm else "transformers.generate",
            "decoding": "greedy, max_new_tokens = min(1024, 2*src+32), stop <eos>/<end_of_turn>",
            "sets": sorted({n for n, _, _ in jobs}), "created": datetime.now(UTC).isoformat(timespec="seconds")}
    (out_root / m / f"decode-{'-'.join(set_names or list(sets))}.json").write_text(json.dumps(meta, indent=2) + "\n")
    return files


def publish_fast(models: list[str], sets: list[str], out_root: Path, report: Path, api=None) -> dict[str, str]:
    """Upload each model's fast-eval files for this set list to ``<folder>/eval/fast/<set-list>/`` in the repo its
    results belong to (``training_pipeline.eval_target``: TG-00 -> our public repo, trained runs -> their repo, RL-* ->
    the private RL repo). Only hyps / COMET / decode / report JSON: never weights; adds files, deletes nothing."""
    from huggingface_hub import CommitOperationAdd

    from training_pipeline import eval_target

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    key = "-".join(sets)
    done: dict[str, str] = {}
    for m in models:
        target = eval_target(m)
        if target is None:
            print(f"WARNING publish {m}: no known HF repo; fast-eval results stay local")
            continue
        repo, folder = target
        base = f"{folder}/eval/fast/{key}"
        files = [f for s in sets for d in DIRECTIONS for f in (out_root / m / f"hyps.{s}.{d}.jsonl",
                                                               out_root / m / f"hyps.{s}.{d}.comet.json") if f.exists()]
        ops = [CommitOperationAdd(path_in_repo=f"{base}/{f.name}", path_or_fileobj=str(f)) for f in files]
        meta = out_root / m / f"decode-{key}.json"
        if meta.exists():
            ops.append(CommitOperationAdd(path_in_repo=f"{base}/decode.json", path_or_fileobj=str(meta)))
        ops.append(CommitOperationAdd(path_in_repo=f"{base}/report.json", path_or_fileobj=str(report)))
        try:
            if m.startswith("RL-"):
                api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
            api.create_commit(repo, operations=ops, repo_type="model", commit_message=f"Fast eval: {m} {key}")
            done[m] = f"{repo}:{base}/"
            print(f"published {m} -> {repo}:{base}/ ({len(ops)} files)")
        except Exception as e:  # noqa: BLE001 (no token / offline: the local results stay)
            print(f"WARNING publish {m} failed ({type(e).__name__}: {e})")
    return done


def child_cmd(m: str, args: argparse.Namespace) -> list[str]:
    cmd = [sys.executable, "-m", "src.rl.fast_eval", m, "--decode-only"]
    if args.config:
        cmd += ["--config", args.config]
    if getattr(args, "sets", None):
        cmd += ["--sets", *args.sets]
    if args.hf:
        cmd.append("--hf")
    if getattr(args, "vllm", False):
        cmd.append("--vllm")
    return cmd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="+", help="TG-20, RL-<id> (merged, src/rl/blend.py), or a model dir")
    ap.add_argument("--config", default=None)
    ap.add_argument("--hf", action="store_true", help="force transformers.generate (no vLLM)")
    ap.add_argument("--vllm", action="store_true", help="use vLLM (inside the NGC container), whatever the config says")
    ap.add_argument("--comet", action="store_true", help="also COMET-22 (isolated uv env, as eval-all)")
    ap.add_argument("--sets", nargs="+", default=None, metavar="SET",
                    help="only these sets (default fast_eval.sets), e.g. GAZ_DEV GAZ_TEST_SUB for the Gazette numbers")
    ap.add_argument("--no-publish", action="store_true",
                    help="do not upload the results to the models' HF repos (<folder>/eval/fast/<sets>/)")
    ap.add_argument("--decode-only", action="store_true",
                    help="internal: decode the one given model in this process and exit (no scoring)")
    args = ap.parse_args(argv)
    cfg = C.load(args.config)
    fcfg = dict(cfg["fast_eval"])
    if args.sets:
        fcfg["sets"] = args.sets
    sets = load_sets(fcfg)
    out_root = C.out_dir(cfg) / "fast_eval"
    use_vllm = (fcfg.get("use_vllm", True) or args.vllm) and not args.hf
    if use_vllm:
        try:
            import vllm  # noqa: F401
        except ImportError:
            print("vLLM not installed: transformers.generate")
            use_vllm = False
    if args.decode_only:
        if len(args.models) != 1:
            raise SystemExit("--decode-only takes exactly one model")
        decode_one(cfg, args.models[0], sets, out_root, use_vllm, list(sets))
        return 0
    # One process per model: a second vLLM engine in the same process may not get the GB10's memory back after
    # `del llm`. Models whose sets are all decoded (TG-20 after the first run) spawn nothing.
    models = [BASE, *[m for m in args.models if m != BASE]]
    new_files, failed = [], []
    for m in models:
        if not missing_jobs(out_root, m, sets):
            print(f"{m}: all sets already decoded")
            continue
        before = {f for f in (out_root / m).glob("hyps.*.jsonl")} if (out_root / m).exists() else set()
        rc = subprocess.run(child_cmd(m, args), check=False).returncode
        if rc != 0:
            print(f"ERROR {m}: decode process exited with {rc}; left out of the report")
            failed.append(m)
        new_files += sorted(set((out_root / m).glob("hyps.*.jsonl")) - before) if (out_root / m).exists() else []
    if args.comet:
        run_comet(new_files)
    rep = score(out_root, [m for m in models if m not in failed], list(sets))
    rep["_sets"] = {n: len(r) for n, r in sets.items()}
    rep["_failed"] = failed
    (out_root / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
    named = out_root / f"report-{'-'.join(sets)}.json"  # one file per set list: later calls don't overwrite it
    named.write_text(json.dumps(rep, indent=2) + "\n")
    if not args.no_publish:
        publish_fast([m for m in models if m not in failed], list(sets), out_root, named)
    print_table({k: v for k, v in rep.items() if not k.startswith("_")})
    print(f"\nrows per direction: {rep['_sets']}; report -> {named}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

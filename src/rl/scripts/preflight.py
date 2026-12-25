"""Preflight on the Spark: every check prints PASS / FAIL / WARN; exit code 1 if any FAIL.

    python -m src.rl.scripts.preflight                 # software, GPU, HF login, env vars, files (seconds)
    python -m src.rl.scripts.preflight --metricx       # + load MetricX-24 and check it ranks a good vs garbled translation
    python -m src.rl.scripts.preflight --vllm          # + load TG-20 in vLLM and translate one sentence
    python -m src.rl.scripts.preflight --arpo-build    # + build the ARPO trainer on 2 pairs with the real processor
    python -m src.rl.scripts.preflight --vllm-server   # + server mode: connect, init the weight-sync group, time a sync

Never prints secret values (only whether an env var is set).
"""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import Any

from src.rl import config as C

TRL_PIN = "1.19.0"
VLLM_RANGE = ("0.28.0", "0.35.0")  # TRL 1.19 accepts [0.23, 0.35); top_k/top_p sampling masks need >= 0.28
PEFT_MIN = "0.17.0"


class Report:
    def __init__(self) -> None:
        self.fails = 0

    def line(self, status: str, name: str, detail: str = "") -> None:
        if status == "FAIL":
            self.fails += 1
        print(f"[{status:4}] {name}" + (f": {detail}" if detail else ""))

    def check(self, ok: bool, name: str, detail: str = "", warn: bool = False) -> bool:
        self.line("PASS" if ok else ("WARN" if warn else "FAIL"), name, detail)
        return ok


def version_of(mod: str) -> str | None:
    try:
        return importlib.import_module(mod).__version__
    except Exception:  # noqa: BLE001
        return None


def in_range(v: str, lo: str, hi: str) -> bool:
    from packaging.version import Version

    b = Version(Version(v).base_version)
    return Version(lo) <= b < Version(hi)


def check_software(r: Report, cfg: dict[str, Any] | None = None) -> None:
    r.check(sys.version_info[:2] == (3, 12), "python 3.12", sys.version.split()[0])
    tv = version_of("torch")
    if r.check(tv is not None, "torch installed", str(tv)):
        import torch

        cuda = torch.cuda.is_available()
        r.check(cuda, "CUDA available", f"torch.version.cuda={torch.version.cuda}")
        if cuda:
            free, total = torch.cuda.mem_get_info()
            r.check(True, "GPU", f"{torch.cuda.get_device_name(0)}; free {free / 1e9:.1f} / {total / 1e9:.1f} GB")
            r.check(free / 1e9 >= 90, "GPU memory free >= 90 GB (nothing else running)", f"{free / 1e9:.1f} GB",
                    warn=True)
    trl = version_of("trl")
    r.check(trl == TRL_PIN, f"trl == {TRL_PIN}", str(trl))
    tf = version_of("transformers")
    r.check(tf is not None, "transformers", f"{tf} (tested with 5.24.1 and 5.20.2)")
    vv = version_of("vllm")
    need = bool(cfg["grpo"].get("use_vllm")) if cfg else False
    if vv is None:
        r.line("FAIL" if need else "WARN", "vllm installed",
               "missing: grpo.use_vllm is true, install vLLM >= 0.28 or set it false" if need
               else "missing; fine: use_vllm is false, generation uses transformers.generate")
    else:
        r.check(in_range(vv, *VLLM_RANGE), f"vllm in TRL's range [{VLLM_RANGE[0]}, {VLLM_RANGE[1]})", vv, warn=not need)
    pv = version_of("peft")
    if pv is None:
        r.line("FAIL", "peft installed", "missing: uv pip install 'peft>=0.17'")
    else:
        from packaging.version import Version

        r.check(Version(pv) >= Version(PEFT_MIN), f"peft >= {PEFT_MIN}", pv)
    for mod in ("sacrebleu", "httpx", "datasets", "safetensors"):
        r.check(version_of(mod) is not None or importlib.util.find_spec(mod) is not None, f"{mod} importable")


#: The NGC container's versions (nvcr.io/nvidia/vllm:26.11-py3) and our pinned extras; prefix match.
CONTAINER_PINS = {"vllm": "0.33.0", "torch": "2.15.0a0", "transformers": "5.20.2", "trl": "1.19.0"}


def in_container(env: dict[str, str] | None = None, dockerenv: str = "/.dockerenv") -> bool:
    """Running inside a container (Docker marker file, or the NVIDIA image's build env vars)."""
    import os
    from pathlib import Path

    env = os.environ if env is None else env
    return Path(dockerenv).exists() or bool(env.get("NVIDIA_BUILD_ID") or env.get("NVIDIA_PYTORCH_VERSION"))


def check_container(r: Report, versions: dict[str, str | None] | None = None) -> None:
    """Inside the NGC container: the container's python (not the uv venv) and the pinned versions."""
    import sys as _sys

    versions = versions or {m: version_of(m) for m in CONTAINER_PINS}
    r.check(".venv" not in _sys.prefix, "container python (not the repo's uv .venv)", _sys.prefix)
    for mod, want in CONTAINER_PINS.items():
        have = versions.get(mod)
        r.check(bool(have) and str(have).startswith(want), f"container pin {mod} == {want}*", str(have))


def check_hf(r: Report, cfg: dict[str, Any]) -> None:
    try:
        from huggingface_hub import HfApi

        from src.rl.publish import repo_id

        who = HfApi().whoami()
        name = who.get("name")
        role = ((who.get("auth") or {}).get("accessToken") or {}).get("role")
        ns = repo_id(cfg).split("/")[0]
        r.check(True, "HF login", f"user {name}, token role {role}")
        r.check(role in (None, "write", "fineGrained"), "HF token can write", str(role), warn=True)
        r.check(name == ns or ns in [o.get("name") for o in who.get("orgs", [])], f"HF namespace {ns} is yours",
                str(name), warn=True)
    except Exception as e:  # noqa: BLE001
        r.line("FAIL", "HF login", f"{type(e).__name__}: run `huggingface-cli login`")


def check_env(r: Report, cfg: dict[str, Any]) -> None:
    from src.rl.judges import env_status, load_dotenv

    n = load_dotenv(C.REPO_ROOT / ".env")
    r.check(True, ".env", f"{n} vars loaded from {C.REPO_ROOT / '.env'}" if n else "none (exported vars only)")
    if not cfg["judges"].get("enabled"):
        r.line("PASS", "judges", "disabled (judges.enabled: false): no env vars needed")
        return
    for var, ok in env_status(cfg["judges"]).items():
        r.check(ok, f"env {var} set")


JUDGE_PROBE = ("mk-sq", "legal", "Овој закон влегува во сила осмиот ден од денот на објавувањето.",
               "Ky ligj hyn në fuqi ditën e pestë nga dita e botimit.")  # planted number error (осмиот = eighth)


def check_judges_live(r: Report, cfg: dict[str, Any], transport=None, env: dict[str, str] | None = None) -> None:
    """One real judge call per configured model (``judges.use``), no retries: an HTTP error (e.g. LiteLLM's 500 for a
    misconfigured route) or an unparseable reply FAILS here instead of silently costing the run its judge term."""
    import time

    from src.rl import judge_prompt
    from src.rl.judges import build_panel, parse_reply, redact, run_sync

    jcfg = cfg["judges"]
    if not jcfg.get("enabled"):
        return
    try:
        panel = build_panel(jcfg, None, env=env, transport=transport)
    except SystemExit as e:  # env vars missing: already reported by check_env
        r.line("FAIL", "judge call", str(e))
        return
    msgs = judge_prompt.build_messages(*JUDGE_PROBE)

    async def call(c):
        t0 = time.monotonic()
        text = await c.transport.chat(msgs, model=c.model, max_tokens=c.max_tokens, temperature=c.temperature,
                                      schema=judge_prompt.SCHEMA if c.guided_json else None, extra_body=c.extra_body)
        return parse_reply(text), time.monotonic() - t0

    for name, c in panel.clients.items():
        try:
            errors, dt = run_sync(call(c))
        except Exception as e:  # noqa: BLE001 (HTTP / parse / transport: all FAIL, with the server's message)
            r.line("FAIL", f"judge call {name} ({c.model})", redact(f"{type(e).__name__}: {e}"))
            continue
        flagged = any(e.get("severity") == "major" for e in errors)
        r.line("PASS", f"judge call {name} ({c.model})",
               f"{dt:.1f} s, valid JSON, {len(errors)} error(s); planted number error "
               f"{'caught' if flagged else 'NOT flagged as major (check the judge)'}")
    run_sync(panel.aclose())


def check_files(r: Report, cfg: dict[str, Any]) -> None:
    pol = C.resolve_path(cfg["policy"]["model"])
    if (pol / "config.json").exists():
        r.check(True, "policy model (TG-20)", str(pol))
    else:
        r.line("FAIL", "policy model (TG-20)", f"{pol} has no config.json (set RL_POLICY_MODEL to TG-20's model dir)")
    d = C.out_dir(cfg) / "data"
    for f, need in (("candidates.jsonl", "python -m src.rl.data"), ("samples_scored.jsonl", "python -m src.rl.sample"),
                    ("grpo_train.jsonl", "python -m src.rl.sample --stage filter"),
                    ("arpo_pairs.jsonl", "python -m src.rl.pairs")):
        r.check((d / f).exists(), f"data {f}", "present" if (d / f).exists() else f"not yet: {need}", warn=True)
    try:
        from src.rl.common import load_processor, stop_ids

        proc = load_processor(cfg)
        ids = stop_ids(proc)
        r.check(len(ids) >= 2, "processor + stop tokens (<eos>, <end_of_turn>)", str(sorted(ids)))
    except Exception as e:  # noqa: BLE001
        r.line("FAIL", "processor", f"{type(e).__name__}: {e}")


def check_grpo_args(r: Report, cfg: dict[str, Any]) -> None:
    """The real GRPOConfig builds from the yaml (catches bad keys / values before a long run starts)."""
    import tempfile

    from src.rl.grpo import grpo_args

    a = grpo_args(cfg, tempfile.mkdtemp(prefix="rl-preflight-"))
    r.check(a.top_k == int(cfg["grpo"]["top_k"]) and a.mask_truncated_completions is False, "GRPOConfig builds",
            f"top_k {a.top_k}, scale_rewards {a.scale_rewards}, loss {a.loss_type}, vllm {a.use_vllm}/{a.vllm_mode}, "
            f"{a.per_device_train_batch_size}x{a.gradient_accumulation_steps} completions/step")


def tiny_policy(tokenizer, path: str) -> None:
    """A tiny random Gemma3ForConditionalGeneration with the real tokenizer's vocabulary (CPU, seconds)."""
    import torch
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration

    cfg = Gemma3Config(
        text_config={"vocab_size": len(tokenizer), "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                     "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
                     "max_position_embeddings": 1024, "sliding_window": 64, "pad_token_id": tokenizer.pad_token_id,
                     "eos_token_id": tokenizer.eos_token_id, "bos_token_id": tokenizer.bos_token_id},
        vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
                       "image_size": 28, "patch_size": 14},
        mm_tokens_per_image=4)
    torch.manual_seed(0)
    Gemma3ForConditionalGeneration(cfg).save_pretrained(path)


def check_arpo_build(r: Report, cfg: dict[str, Any]) -> None:
    """ARPOTrainer on 2 pairs with the REAL TranslateGemma processor (its class path) and a tiny random policy with the
    same vocabulary: tokenization, the chat-template prompts and one training step, on CPU."""
    import copy
    import tempfile

    from src.rl import arpo
    from src.rl.common import load_policy, load_processor, tokenizer_of

    proc = load_processor(cfg)
    tmp = tempfile.mkdtemp(prefix="rl-arpo-build-")
    tiny_policy(tokenizer_of(proc), f"{tmp}/policy")
    c = copy.deepcopy(cfg)
    c["policy"]["model"] = f"{tmp}/policy"
    c["arpo"].update(per_device_batch=2, grad_accum=1)
    pairs = [{"src": "Овој закон влегува во сила.", "direction": "mk-sq", "chosen": "Ky ligj hyn në fuqi.",
              "rejected": "Ky ligj hyn."},
             {"src": "Ky vendim hyn në fuqi.", "direction": "sq-mk", "chosen": "Оваа одлука влегува во сила.",
              "rejected": "Одлука."}]
    tr = arpo.train(c, model=load_policy(c, dtype="float32"), processor=proc, rows=pairs, max_steps=1,
                    output_dir=f"{tmp}/arpo", bf16=False, gradient_checkpointing=False, report_to=[], use_cpu=True)
    r.check(tr.state.global_step == 1, "ARPO trainer builds + 1 step with the real processor",
            f"processor {type(proc).__name__}, processing_class {type(tr.processing_class).__name__}")


def check_vllm_server(r: Report, cfg: dict[str, Any]) -> None:
    """Server mode: the vLLM server answers, the NCCL weight-sync group initialises, and one full sync is timed."""
    import time

    import torch
    from trl.generation.vllm_client import VLLMClient

    from src.rl.common import load_policy
    from src.rl.grpo import vllm_server_kwargs

    kw = vllm_server_kwargs({**cfg["grpo"], "use_vllm": True, "vllm_mode": "server"})
    client = (VLLMClient(base_url=kw["vllm_server_base_url"]) if "vllm_server_base_url" in kw
              else VLLMClient(host=kw["vllm_server_host"], server_port=kw["vllm_server_port"]))
    t0 = time.monotonic()
    client.check_server(total_timeout=60)
    r.check(True, "vLLM server reachable", f"{time.monotonic() - t0:.1f}s")
    client.init_communicator(device=0)
    model = load_policy(cfg).to("cuda")
    torch.cuda.synchronize()
    t0 = time.monotonic()
    client.update_model_params(model)
    client.reset_prefix_cache()
    torch.cuda.synchronize()
    dt = time.monotonic() - t0
    r.check(dt < 120, "weight sync to the vLLM server (full model)", f"{dt:.1f}s per sync (once per step)", warn=True)
    client.close_communicator()


def check_metricx(r: Report, cfg: dict[str, Any]) -> None:
    from src.rl.metricx import MetricXScorer

    m = cfg["reward"]["metricx"]
    sc = MetricXScorer(m["model"], m["tokenizer"], 4, int(m["max_input_tokens"]))
    src = "Овој закон влегува во сила осмиот ден од денот на објавувањето."
    good = "Ky ligj hyn në fuqi ditën e tetë nga dita e botimit."
    bad = "Ligj ky fuqi në hyn botimit dita tetë nga e ditën."
    g, b = sc.score([src, src], [good, bad])
    r.check(g < b, "MetricX ranks good < garbled (lower is better)", f"good {g:.2f}, garbled {b:.2f}")


def check_vllm(r: Report, cfg: dict[str, Any]) -> None:
    from vllm import LLM, SamplingParams

    from src.rl.common import load_processor, render_prompts, stop_ids

    proc = load_processor(cfg)
    llm = LLM(model=C.resolve_model(cfg["policy"]["model"]), tokenizer=C.resolve_model(cfg["policy"]["processor"]),
              dtype="bfloat16", max_model_len=int(cfg["grpo"]["vllm_max_model_length"]),
              gpu_memory_utilization=float(cfg["grpo"]["vllm_gpu_memory_utilization"]))
    p = render_prompts(proc, [{"src": "Утре ќе врне дожд.", "direction": "mk-sq"}])
    out = llm.generate(p, SamplingParams(max_tokens=40, temperature=0, stop_token_ids=sorted(stop_ids(proc))))
    text = out[0].outputs[0].text.strip()
    r.check(bool(text), "vLLM loads TG-20 and translates", repr(text))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RL preflight (PASS/FAIL)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--metricx", action="store_true")
    ap.add_argument("--vllm", action="store_true")
    ap.add_argument("--arpo-build", action="store_true")
    ap.add_argument("--vllm-server", action="store_true")
    ap.add_argument("--profile", default=None, help="check this config profile (e.g. fast_hf_judged)")
    ap.add_argument("--no-judge-call", action="store_true", help="skip the live judge call (judges enabled)")
    args = ap.parse_args(argv)
    cfg = C.load(args.config, profile=args.profile)
    r = Report()
    if in_container():
        print("(running inside a container: checking the NGC vLLM pins)")
        check_container(r)
    check_software(r, cfg)
    check_hf(r, cfg)
    check_env(r, cfg)
    if not args.no_judge_call:
        check_judges_live(r, cfg)
    check_files(r, cfg)
    try:
        check_grpo_args(r, cfg)
    except BaseException as e:  # noqa: BLE001 (SystemExit from a missing server env var included)
        r.line("FAIL", "GRPOConfig builds", f"{type(e).__name__}: {e}")
    for flag, fn, name in ((args.arpo_build, check_arpo_build, "ARPO build"),
                           (args.vllm_server, check_vllm_server, "vLLM server")):
        if flag:
            try:
                fn(r, cfg)
            except Exception as e:  # noqa: BLE001
                r.line("FAIL", name, f"{type(e).__name__}: {e}")
    if args.metricx:
        try:
            check_metricx(r, cfg)
        except Exception as e:  # noqa: BLE001
            r.line("FAIL", "MetricX", f"{type(e).__name__}: {e}")
    if args.vllm:
        try:
            check_vllm(r, cfg)
        except Exception as e:  # noqa: BLE001
            r.line("FAIL", "vLLM", f"{type(e).__name__}: {e}")
    print(f"\nPREFLIGHT {'PASS' if not r.fails else 'FAIL'} ({r.fails} failed)")
    return 1 if r.fails else 0


if __name__ == "__main__":
    raise SystemExit(main())

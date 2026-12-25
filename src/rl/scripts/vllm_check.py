"""vLLM smoke check (run inside the NGC container): load TG-20 in vLLM, translate 2 mk->sq and 2 sq->mk sentences
with our own TranslateGemma prompt code, greedily, and print the outputs and tokens/s. Exit code 0 = OK.

    python -m src.rl.scripts.vllm_check [--model runs/TG-20/model] [--gpu-mem 0.4] [--max-len 1024]
"""

from __future__ import annotations

import argparse
import sys
import time

from src.rl import config as C
from src.rl import gates as G

SAMPLES = [
    {"src": "Овој закон влегува во сила осмиот ден од денот на објавувањето.", "direction": "mk-sq"},
    {"src": "Владата донесе одлука за измена на буџетот.", "direction": "mk-sq"},
    {"src": "Ky ligj hyn në fuqi ditën e tetë nga dita e botimit.", "direction": "sq-mk"},
    {"src": "Qeveria miratoi vendimin për ndryshimin e buxhetit.", "direction": "sq-mk"},
]


def check(outputs: list[tuple[str, int]], rows: list[dict]) -> list[str]:
    """Problems with the outputs (empty, or the wrong script for the target language)."""
    probs = []
    for (text, _), r in zip(outputs, rows, strict=True):
        tgt = r["direction"].split("-")[1]
        if not text.strip():
            probs.append(f"empty output for: {r['src']}")
        elif not G.script_ok(text, tgt):
            probs.append(f"wrong script for {tgt}: {text!r}")
    return probs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None, help="default: policy.model (TG-20)")
    ap.add_argument("--gpu-mem", type=float, default=0.4)
    ap.add_argument("--max-len", type=int, default=1024)
    args = ap.parse_args(argv)
    cfg = C.load(args.config)
    try:
        import vllm
        from vllm import LLM, SamplingParams

        from src.rl.common import load_processor, render_prompts, stop_ids

        proc = load_processor(cfg)
        prompts = render_prompts(proc, SAMPLES)
        print(f"vLLM {vllm.__version__}; model {args.model or cfg['policy']['model']}")
        llm = LLM(model=C.resolve_model(args.model or cfg["policy"]["model"]),
                  tokenizer=C.resolve_model(cfg["policy"]["processor"]),
                  tokenizer_revision=cfg["policy"].get("processor_revision"), dtype="bfloat16",
                  gpu_memory_utilization=args.gpu_mem, max_model_len=args.max_len)
        sp = SamplingParams(temperature=0.0, max_tokens=128, stop_token_ids=sorted(stop_ids(proc)))
        t0 = time.monotonic()
        res = llm.generate(prompts, sp)
        dt = time.monotonic() - t0
        outs = [(r.outputs[0].text.strip(), len(r.outputs[0].token_ids)) for r in res]
    except Exception as e:  # noqa: BLE001
        print(f"VLLM_CHECK FAIL: {type(e).__name__}: {e}")
        return 1
    for r, (text, n) in zip(SAMPLES, outs, strict=True):
        print(f"[{r['direction']}] {r['src']}\n    -> {text}  ({n} tokens)")
    ntok = sum(n for _, n in outs)
    print(f"{ntok} tokens in {dt:.2f}s = {ntok / max(dt, 1e-9):.1f} tokens/s (batch of {len(outs)}, greedy)")
    probs = check(outs, SAMPLES)
    for p in probs:
        print(f"PROBLEM: {p}")
    print("VLLM_CHECK " + ("PASS" if not probs else "FAIL"))
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())

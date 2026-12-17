"""Check the two LLM judges against the real server (run once LITELLM_* and JUDGE_*_MODEL are set).

    python -m src.rl.scripts.judge_check                         # 1 call per judge + sequential latency (n=5)
    python -m src.rl.scripts.judge_check --concurrency 32 64 128 # + burst tests (breaks "one in flight per model"!)

Reports per judge: the parsed reply, latency (thinking off for Qwen), failure rate, parse-failure rate, and the
implied minutes per GRPO step for 256 judge calls at the configured per-model concurrency. The cache is not used.
PASS if every judge answers with valid JSON and the failure rate is <= 10%.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from typing import Any

from src.rl import config as C
from src.rl.judges import JudgeCache, JudgeItem, build_panel, load_dotenv

SAMPLES = [
    JudgeItem("mk-sq", "legal", "Овој закон влегува во сила осмиот ден од денот на објавувањето.",
              "Ky ligj hyn në fuqi ditën e tetë nga dita e botimit."),
    JudgeItem("mk-sq", "legal", "Овој закон влегува во сила осмиот ден од денот на објавувањето.",
              "Ky ligj hyn në fuqi ditën e pestë nga dita e botimit."),
    JudgeItem("sq-mk", "general", "Fëmijët luanin në park gjithë pasditen.", "Децата играа во паркот цело попладне."),
    JudgeItem("sq-mk", "legal", "Ministria e Drejtësisë dhe Ministria e Financave e zbatojnë këtë vendim.",
              "Министерството за правда ја спроведува оваа одлука."),
]


def _variants(n: int) -> list[JudgeItem]:
    """``n`` distinct items (a numbered suffix defeats any server-side cache)."""
    return [JudgeItem(s.direction, s.domain, s.source, f"{s.translation} ({i})")
            for i, s in ((i, SAMPLES[i % len(SAMPLES)]) for i in range(n))]


async def _burst(client, n: int, conc: int) -> dict[str, Any]:
    client.concurrency = conc
    client._sem = None
    t0 = time.monotonic()
    res = await client.judge_many(_variants(n))
    wall = time.monotonic() - t0
    return {"n": n, "concurrency": conc, "wall_s": round(wall, 1),
            "fail_rate": sum(not r.ok for r in res) / n,
            "parse_fail_rate": sum(r.failure == "parse" for r in res) / n,
            "p50_latency_s": round(statistics.median(r.latency_s for r in res), 2)}


async def _check_all(panel, args) -> bool:
    ok_all = True
    try:
        for name, client in panel.clients.items():
            client.cache = JudgeCache(None)
            print(f"== judge {name} (model {client.model}, concurrency {client.concurrency})")
            first = await client.judge(SAMPLES[1])
            print(f"  sample (wrong number, expect a 'number' error): ok={first.ok} failure={first.failure} "
                  f"errors={first.errors} latency={first.latency_s:.2f}s")
            seq = [await client.judge(it) for it in _variants(args.n)]
            lat = [r.latency_s for r in seq if r.ok]
            fail = sum(not r.ok for r in seq) / len(seq)
            parse = sum(r.failure == "parse" for r in seq) / len(seq)
            med = statistics.median(lat) if lat else float("nan")
            per_step_min = args.calls_per_step * med / max(1, client.concurrency) / 60
            print(f"  sequential n={args.n}: median {med:.2f}s, fail {fail:.0%}, parse-fail {parse:.0%}")
            print(f"  implied judge time per GRPO step ({args.calls_per_step} calls, concurrency "
                  f"{client.concurrency}): {per_step_min:.1f} min  (coverage 0.25 -> {per_step_min * 0.25:.1f} min)")
            conc0 = client.concurrency
            for c in args.concurrency:
                b = await _burst(client, c, c)
                print(f"  burst {b}")
                ok_all &= b["fail_rate"] <= 0.10
            client.concurrency, client._sem = conc0, None
            ok_all &= bool(first.ok) and fail <= 0.10
    finally:
        await panel.aclose()
    return ok_all


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=5, help="sequential calls per judge for the latency estimate")
    ap.add_argument("--concurrency", type=int, nargs="*", default=[],
                    help="burst tests at these concurrencies (only if the server allows it)")
    ap.add_argument("--calls-per-step", type=int, default=256)
    args = ap.parse_args(argv)
    load_dotenv(C.REPO_ROOT / ".env")
    cfg = C.load(args.config)
    panel = build_panel(cfg["judges"], None)  # no cache
    ok_all = asyncio.run(_check_all(panel, args))
    print(f"\nJUDGE_CHECK {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Calibrate the language-ID and number gates on the human references (CPU), before trusting them as gates.

    python -m src.rl.scripts.calibrate [--rows 2000]

On GAZ_DEV and FLORES_DEV references (both directions): the share of references that would FAIL each gate. A
gate that fails many human references is a false-alarm machine: keep ``langid_mode: off`` / ``number_mode:
penalty`` unless the reference failure rate is low (rule of thumb: <= 2%).
"""

from __future__ import annotations

import argparse
import json

from src.rl import gates as G


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=int, default=2000)
    args = ap.parse_args(argv)
    from src.eval.decode import load_rows

    try:
        from src.eval.metrics import load_lid

        lid = load_lid()
    except Exception as e:  # noqa: BLE001
        print(f"WARNING OpenLID unavailable ({type(e).__name__}); language-ID not calibrated")
        lid = None
    out = {}
    for name in ("GAZ_DEV", "FLORES_DEV"):
        rows = load_rows(name, args.rows)
        for d in ("mk-sq", "sq-mk"):
            s, t = d.split("-")
            res = [G.check(r[s], r[t], t, lid=lid, langid_mode="gate" if lid else "off", number_mode="gate")
                   for r in rows]
            n = len(res)
            out[f"{name}.{d}"] = {
                "n": n,
                **{f"ref_fail_{k}": round(sum(k in x.reasons for x in res) / n, 4)
                   for k in ("script", "langid", "numbers", "length", "repetition", "copy")}}
    print(json.dumps(out, indent=2))
    worst = {k: max(v[f"ref_fail_{k}"] for v in out.values()) for k in ("langid", "numbers")}
    for k, v in worst.items():
        print(f"{k}: worst reference failure rate {v:.1%} -> " + ("OK to use as a gate" if v <= 0.02 else
                                                                   "keep it off / penalty only"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

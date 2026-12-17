"""ARPO preference pairs from the scored TG-20 samples (the same 8 per source as the variance filter).

    python -m src.rl.pairs     # data/samples_scored.jsonl -> data/arpo_pairs.jsonl

Per source: chosen = the highest combined reward among samples that passed the gates; rejected = the lowest
combined reward. Skipped if no sample passed, if best and worst are the same text, or if they barely differ
(combined reward gap < ``min_reward_gap`` and, for two passing samples, chrF gap < ``min_chrf_gap``).
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from src.rl import config as C
from src.rl.data import read_jsonl, write_jsonl


def pick_pair(row: dict[str, Any], min_reward_gap: float, min_chrf_gap: float) -> tuple[int, int] | None:
    """(chosen index, rejected index) or None (skip)."""
    rw, sig, hyps = row["rewards"], row["signals"], row["hyps"]
    passing = [i for i, s in enumerate(sig) if s["passed"]]
    if not passing:
        return None
    best = max(passing, key=lambda i: rw[i])
    worst = min(range(len(rw)), key=lambda i: rw[i])
    if best == worst or hyps[best].strip() == hyps[worst].strip():
        return None
    gap = rw[best] - rw[worst]
    if gap < min_reward_gap:
        return None
    if sig[worst]["passed"] and sig[best].get("chrf") is not None and sig[worst].get("chrf") is not None:
        if sig[best]["chrf"] - sig[worst]["chrf"] < min_chrf_gap and gap < 2 * min_reward_gap:
            return None
    return best, worst


def build_pairs(rows: list[dict[str, Any]], acfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    out, skipped = [], 0
    for r in rows:
        p = pick_pair(r, float(acfg["min_reward_gap"]), float(acfg["min_chrf_gap"]))
        if p is None:
            skipped += 1
            continue
        b, w = p
        out.append({"id": r["id"], "domain": r["domain"], "direction": r["direction"], "src": r["src"],
                    "ref": r["ref"], "chosen": r["hyps"][b].strip(), "rejected": r["hyps"][w].strip(),
                    "chosen_reward": r["rewards"][b], "rejected_reward": r["rewards"][w]})
    return out, {"sources": len(rows), "pairs": len(out), "skipped": skipped}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ARPO pairs from the scored TG-20 samples")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = C.load(args.config)
    d = C.out_dir(cfg) / "data"
    pairs, stats = build_pairs(read_jsonl(d / "samples_scored.jsonl"), cfg["arpo"])
    write_jsonl(d / "arpo_pairs.jsonl", pairs)
    (d / "pairs_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"pairs: {json.dumps(stats)} -> {d / 'arpo_pairs.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

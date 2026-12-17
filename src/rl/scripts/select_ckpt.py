"""Pick the GRPO checkpoint on the held-out L_FRESH issues + FLORES_DEV (greedy chrF++), before merging.

    python -m src.rl.scripts.select_ckpt [--run-id RL-GRPO] [--rows 200]

Loads TG-20 once and swaps each ``checkpoint-*`` adapter in. Writes ``<out_dir>/<run_id>/ckpt_selection.json``
and prints the best checkpoint and the merge command. COMET is not computed here (it runs in its own env in
eval-all); run eval-all --extra on the merged pick and blends for the full numbers.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from src.rl import config as C


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--rows", type=int, default=200, help="rows per set per direction")
    args = ap.parse_args(argv)
    import torch
    from peft import PeftModel
    from sacrebleu.metrics import CHRF

    from src.eval.decode import decode_direction, load_rows
    from src.rl.common import load_policy, load_processor
    from src.rl.data import read_jsonl

    cfg = C.load(args.config)
    run = C.out_dir(cfg) / (args.run_id or cfg["run_id"])
    ckpts = sorted((p for p in run.glob("checkpoint-*") if (p / "adapter_config.json").exists()),
                   key=lambda p: int(re.sub(r"\D", "", p.name) or 0))
    if not ckpts:
        raise SystemExit(f"no checkpoint-*/adapter_config.json under {run}")
    hold = read_jsonl(C.out_dir(cfg) / "data" / "holdout.jsonl")[: args.rows]
    sets = {"HOLDOUT": [{"id": r["doc_id"], "mk": r["mk"], "sq": r["sq"]} for r in hold],
            "FLORES_DEV": load_rows("FLORES_DEV", args.rows)}
    proc = load_processor(cfg)
    base = load_policy(cfg).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    model = PeftModel.from_pretrained(base, str(ckpts[0]), adapter_name="c0")
    results = {}
    for i, ck in enumerate(ckpts):
        name = f"c{i}"
        if i:
            model.load_adapter(str(ck), adapter_name=name)
        model.set_adapter(name)
        if i:
            model.delete_adapter(f"c{i - 1}")  # one adapter in memory at a time
        scores = {}
        for sname, rows in sets.items():
            for d in ("mk-sq", "sq-mk"):
                res = decode_direction(model, proc, rows, d, batch_size=32)
                scores[f"{sname}.{d}"] = CHRF(word_order=2).corpus_score([r["hyp"] for r in res],
                                                                          [[r["ref"] for r in res]]).score
        scores["mean"] = sum(scores.values()) / len(scores)
        results[ck.name] = scores
        print(f"{ck.name}: " + "  ".join(f"{k} {v:.2f}" for k, v in scores.items()))
    best = max(results, key=lambda k: results[k]["mean"])
    out = {"run": str(run), "rows": args.rows, "results": results, "best": best}
    (run / "ckpt_selection.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nbest: {best}\nnext: python -m src.rl.blend merge --adapter {Path(run) / best} --out-id {run.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

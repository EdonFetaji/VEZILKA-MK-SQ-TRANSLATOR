"""Row and token counts of every dataset, per source, all splits together -> ``dataset_token_counts.csv``.

    uv run python -m src.eval.dataset_stats                    # every registered loader
    uv run python -m src.eval.dataset_stats --loaders gazette flores

Tokens are counted with the base TranslateGemma tokenizer (``_base.yaml``), no special tokens.
Parallel data: ``mk`` and ``sq``. Lexical data: term + definition per side (``mk_term mk_def``).
One row per (dataset, source_id), plus an ``ALL`` row for datasets with several sources and a final ``TOTAL`` row.
Only counts are written (no text), so the private sets (VERBIS, media literacy, phrasebook) are safe.
A loader that can't be read (gated/private repo without access) is skipped with a warning.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "dataset_token_counts.csv"
FIELDS = ["dataset", "source", "rows", "tokens_mk", "tokens_sq", "tokens_total", "avg_tokens_per_row",
          "avg_tokens_mk", "avg_tokens_sq"]
BATCH = 8192


def side_texts(batch: list[dict], kind: str, lang: str) -> list[str]:
    if kind == "parallel":
        return [r[lang] or "" for r in batch]
    return [f"{r[f'{lang}_term']} {r[f'{lang}_def']}".strip() for r in batch]


def count_loader(name: str, tok) -> dict[str, list[int]]:
    """``{source_id: [rows, tokens_mk, tokens_sq]}`` over every split of loader ``name``."""
    from src.pipeline.registry import get_loader

    loader = get_loader(name)()
    kind = loader.kind.value.lower()
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for split in loader.splits:
        n = 0
        for batch in loader.stream_batch_from_disk(split, batch_size=BATCH):
            lens = {lang: [len(x) for x in tok(side_texts(batch, kind, lang), add_special_tokens=False)["input_ids"]]
                    for lang in ("mk", "sq")}
            for r, a, b in zip(batch, lens["mk"], lens["sq"], strict=True):
                c = acc[r.get("source_id") or name]
                c[0] += 1
                c[1] += a
                c[2] += b
            n += len(batch)
        print(f"  {name}/{split}: {n:,} rows", flush=True)
    return acc


def rows_for(name: str, acc: dict[str, list[int]]) -> list[dict]:
    def row(source: str, c: list[int]) -> dict:
        n, mk, sq = c
        return {"dataset": name, "source": source, "rows": n, "tokens_mk": mk, "tokens_sq": sq,
                "tokens_total": mk + sq, "avg_tokens_per_row": round((mk + sq) / n, 2) if n else 0,
                "avg_tokens_mk": round(mk / n, 2) if n else 0, "avg_tokens_sq": round(sq / n, 2) if n else 0}

    out = [row(s, c) for s, c in sorted(acc.items(), key=lambda kv: -(kv[1][1] + kv[1][2]))]
    if len(acc) > 1:
        out.append(row("ALL", [sum(c[i] for c in acc.values()) for i in range(3)]))
    return out


def total_row(rows: list[dict]) -> dict:
    """Grand total over every dataset (each dataset's ``ALL`` row, or its single source)."""
    multi = {r["dataset"] for r in rows if r["source"] == "ALL"}
    per_ds = [r for r in rows if r["source"] == "ALL" or r["dataset"] not in multi]
    n, mk, sq = (sum(int(r[k]) for r in per_ds) for k in ("rows", "tokens_mk", "tokens_sq"))
    return {"dataset": "TOTAL", "source": "ALL", "rows": n, "tokens_mk": mk, "tokens_sq": sq,
            "tokens_total": mk + sq, "avg_tokens_per_row": round((mk + sq) / n, 2),
            "avg_tokens_mk": round(mk / n, 2), "avg_tokens_sq": round(sq / n, 2)}


def main(argv: list[str] | None = None) -> int:
    from transformers import AutoTokenizer

    from src.pipeline.registry import loader_names
    from training_pipeline import base_model

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--loaders", nargs="+", default=None, help="default: every registered loader")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    path, rev = base_model()
    tok = AutoTokenizer.from_pretrained(path, revision=rev)
    rows, skipped = [], []
    for name in a.loaders or loader_names():
        print(f"{name}:", flush=True)
        try:
            rows += rows_for(name, count_loader(name, tok))
        except Exception as e:  # noqa: BLE001 (no access / not available: skip, report)
            print(f"  WARNING skipped {name}: {type(e).__name__}: {str(e)[:200]}")
            skipped.append(name)
    rows += [total_row(rows)]
    with a.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows)" + (f"; skipped: {', '.join(skipped)}" if skipped else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

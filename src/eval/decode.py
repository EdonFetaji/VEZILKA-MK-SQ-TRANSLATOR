"""Decode a model on dev sets with TranslateGemma's native prompt (greedy, bf16) and write the outputs.

    python -m src.eval.decode --model runs/TG-10/model --out runs/TG-10/eval/final --sets FLORES_DEV

Writes ``hyps.<SET>.<dir>.jsonl`` (``i, id, src, ref, hyp, src_tokens, hyp_tokens, hit_limit``) and
``decode.json`` (model, decoding settings, timings). Runs in its own process so the GPU is free afterwards.
A set whose ``hyps`` files already exist for both directions is kept, not decoded again (``--redo`` to
decode it anyway); ``decode.json`` then adds the new sets to the ones listed before.

The prompt is exactly the training prompt (:meth:`TranslationTask.format`, rendered by the base
TranslateGemma processor). Decoding follows the CSV ``eval_decoding``: greedy, bf16, the same prompt as
training, ``max_new_tokens = min(1024, 2 * source_tokens + 32)``; stops at ``<eos>`` or ``<end_of_turn>``.
The CSV names vLLM; vLLM pins its own torch (the Spark runs torch 2.15 + CUDA 13.2), so this uses
``transformers`` ``generate`` with the same greedy settings.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger("src.eval.decode")

#: Decoded sets: name → (loader, split, select rules). FLORES_DEV + GAZ_DEV select the RL base; the
#: rest are only reported.
SETS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "FLORES_DEV": ("flores", "dev", {}),
    "GAZ_DEV": ("gazette", "validation", {"subset": 1000}),  # the fixed 1,000-segment subset (CSV)
    "FLORES_DEVTEST": ("flores", "devtest", {}),
    "NTREX": ("ntrex", "test", {}),
    "GAZ_TEST": ("gazette", "test", {}),
    "GAZ_TEST_NOVEL": ("gazette", "test", {"novel_only": True}),
}
#: Sets cut from another set's outputs instead of being decoded again: name → parent set.
DERIVED = {"GAZ_TEST_NOVEL": "GAZ_TEST"}
DIRECTIONS = ("mk-sq", "sq-mk")
STOP_TOKENS = ("<eos>", "<end_of_turn>")
DECODING = {
    "engine": "transformers.generate (the CSV names vLLM; vLLM pins its own torch)",
    "do_sample": False,
    "dtype": "bfloat16",
    "attn_implementation": "sdpa",
    "max_new_tokens": "min(1024, 2 * source_tokens + 32)",
    "stop": list(STOP_TOKENS),
    "prompt": "TranslateGemma native chat template (TranslationTask.format), same as training",
}


def max_new_tokens(src_tokens: int) -> int:
    return min(1024, 2 * src_tokens + 32)


def load_rows(name: str, limit: int | None = None) -> list[dict[str, Any]]:
    from src.pipeline.registry import get_loader

    loader_name, split, select = SETS[name]
    loader = get_loader(loader_name)()
    ds = loader.load(split)
    if select:
        ds = loader.select(ds, **select)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return [{"id": r["doc_id"], "mk": r["mk"], "sq": r["sq"]} for r in ds]


def derived_keep(name: str) -> set[int]:
    """Row indices (``i`` in the parent's outputs) that a derived set keeps."""
    from src.pipeline.registry import get_loader

    loader_name, split, select = SETS[name]
    loader = get_loader(loader_name)()
    ds = loader.load(split)
    if select.get("novel_only"):
        return set(loader.novel_indices(ds))
    raise ValueError(f"no rule to derive {name}")


def write_derived(out_dir: Path, name: str) -> dict[str, Any]:
    """``hyps.<name>.<dir>.jsonl`` from the parent's outputs (no new decode)."""
    parent, keep, files = DERIVED[name], derived_keep(name), {}
    for d in DIRECTIONS:
        src = out_dir / f"hyps.{parent}.{d}.jsonl"
        if not src.exists():
            raise FileNotFoundError(f"{src} missing: decode {parent} before {name}")
        rows = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
        rows = [r for r in rows if r["i"] in keep]
        path = out_dir / f"hyps.{name}.{d}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        files[f"{name}.{d}"] = {"file": path.name, "n": len(rows), "derived_from": parent,
                                "hit_limit": sum(r["hit_limit"] for r in rows)}
    return files


def decode_direction(model: Any, processor: Any, rows: list[dict[str, Any]], direction: str,
                     batch_size: int = 32) -> list[dict[str, Any]]:
    import torch

    from src.train_tasks.translation import TranslationTask

    tok = getattr(processor, "tokenizer", processor)
    tok.padding_side = "left"
    stop = {tok.convert_tokens_to_ids(t) for t in STOP_TOKENS}
    stop.discard(tok.unk_token_id)
    task = TranslationTask(processor)
    src_lang, tgt_lang = direction.split("-")
    prompts = [task.format({"mk": r["mk"], "sq": r["sq"]}, direction)["prompt"] for r in rows]
    src_tokens = [len(tok(r[src_lang], add_special_tokens=False)["input_ids"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: -src_tokens[i])
    out: list[dict[str, Any] | None] = [None] * len(rows)
    device = next(model.parameters()).device
    # batches, longest first; one that runs out of GPU memory is split in half and retried
    queue = [order[b : b + batch_size] for b in range(0, len(order), batch_size)]
    done = 0
    while queue:
        ids = queue.pop(0)
        enc = tok([prompts[i] for i in ids], return_tensors="pt", padding=True).to(device)
        limits = [max_new_tokens(src_tokens[i]) for i in ids]
        try:
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max(limits), do_sample=False, top_p=None,
                                     top_k=None, eos_token_id=sorted(stop), pad_token_id=tok.pad_token_id)
        except torch.OutOfMemoryError:
            if len(ids) == 1:
                raise
            del enc
            torch.cuda.empty_cache()
            half = len(ids) // 2
            log.warning("%s: out of GPU memory at batch %d; retrying as %d + %d", direction, len(ids), half,
                        len(ids) - half)
            queue[:0] = [ids[:half], ids[half:]]
            continue
        gen = gen[:, enc["input_ids"].shape[1] :].tolist()
        for i, g, lim in zip(ids, gen, limits, strict=True):
            cut = next((k for k, t in enumerate(g) if t in stop), len(g))
            hit = cut >= lim
            g = g[: min(cut, lim)]
            out[i] = {"i": i, "id": rows[i]["id"], "src": rows[i][src_lang], "ref": rows[i][tgt_lang],
                      "hyp": tok.decode(g, skip_special_tokens=True).strip(), "src_tokens": src_tokens[i],
                      "hyp_tokens": len(g), "hit_limit": hit}
        done += len(ids)
        log.info("%s: %d/%d", direction, done, len(order))
    return out  # type: ignore[return-value]


def decoded(out_dir: Path, name: str) -> bool:
    """Both directions of ``name`` are already in ``out_dir`` (non-empty ``hyps`` files)."""
    return all((f := out_dir / f"hyps.{name}.{d}.jsonl").exists() and f.stat().st_size > 0 for d in DIRECTIONS)


def run(model_path: str, out_dir: Path, sets: list[str], revision: str | None = None,
        processor_from: str | None = None, processor_revision: str | None = None, batch_size: int = 32,
        limit: int | None = None, redo: bool = False) -> dict[str, Any]:
    out_dir = Path(out_dir)
    prev_f = out_dir / "decode.json"
    prev = json.loads(prev_f.read_text()) if prev_f.exists() else {}
    todo = [n for n in sets if n not in DERIVED and (redo or not decoded(out_dir, n))]
    kept = [n for n in sets if n not in DERIVED and n not in todo]
    if kept:
        log.info("already decoded, kept (--redo to decode again): %s", kept)
    if not todo:
        log.info("nothing to decode in %s", out_dir)
        files = dict(prev.get("files", {}))
        for name in sets:
            if name in DERIVED:
                files.update(write_derived(out_dir, name))
        meta = {**prev, "files": files} if prev else {"model": model_path, "revision": revision,
                                                       "decoding": DECODING, "files": files}
        prev_f.write_text(json.dumps(meta, indent=2) + "\n")
        return meta
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    cuda = torch.cuda.is_available()
    t0 = time.monotonic()
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, revision=revision or None, dtype=torch.bfloat16 if cuda else torch.float32,
        attn_implementation="sdpa", device_map="cuda" if cuda else None)
    model.eval()
    p_path, p_rev = (processor_from, processor_revision) if processor_from else (model_path, revision)
    try:
        processor = AutoProcessor.from_pretrained(p_path, revision=p_rev or None)
    except (OSError, ValueError, TypeError):
        processor = AutoTokenizer.from_pretrained(p_path, revision=p_rev or None)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = dict(prev.get("files", {})) if prev.get("model") == model_path else {}
    for name in todo:
        rows = load_rows(name, limit)
        for d in DIRECTIONS:
            res = decode_direction(model, processor, rows, d, batch_size)
            path = out_dir / f"hyps.{name}.{d}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for r in res:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            files[f"{name}.{d}"] = {"file": path.name, "n": len(res),
                                    "hit_limit": sum(r["hit_limit"] for r in res)}
    for name in sets:
        if name in DERIVED:
            files.update(write_derived(out_dir, name))
    meta = {"model": model_path, "revision": revision, "processor": p_path, "processor_revision": p_rev,
            "decoding": DECODING, "batch_size": batch_size, "device": "cuda" if cuda else "cpu",
            "files": files, "seconds": round(time.monotonic() - t0, 1), "decoded_now": todo,
            "created": datetime.now(UTC).isoformat(timespec="seconds")}
    if prev.get("seconds") is not None and prev.get("model") == model_path:
        meta["seconds_before"] = prev.get("seconds", 0) + prev.get("seconds_before", 0)
    (out_dir / "decode.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="model directory or hub id")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--processor-from", default=None, help="processor source (default: the model)")
    ap.add_argument("--processor-revision", default=None)
    ap.add_argument("--sets", nargs="+", default=["FLORES_DEV"], choices=sorted(SETS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="first N rows per set (smoke tests)")
    ap.add_argument("--redo", action="store_true", help="decode every set again, even if its outputs exist")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    meta = run(args.model, Path(args.out), args.sets, args.revision, args.processor_from,
               args.processor_revision, args.batch_size, args.limit, args.redo)
    print(json.dumps(meta["files"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

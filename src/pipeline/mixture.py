"""Build the training stream and evaluation sets from a run config.

For each ``data.shared`` and ``data.mixture`` entry:

1. ``loader = get_loader(e.loader)(**e.options)``; ``ds = loader.select(loader.load(e.split), **e.select)``
2. ``task = get_task(e.task)(processor, **e.task_options)``; every record becomes prompt–completion
   examples via ``task.examples(record, e.directions, index)``
3. Examples longer than ``data.max_length`` tokens (prompt + completion) are **dropped, never
   truncated**, and counted per source in the manifest (CSV ``over_length_policy``)

4. ``tokens_m`` (e.g. G_REPLAY 119.0 in TG-20): examples are drawn in a seeded random order (the run's
   data seed) until the token budget is reached, so the sample keeps the source proportions in expectation
   and is fixed per seed

One frozen TG-D0 entry alone (TG-10's G, ``directions: frozen``) is already in its one shuffled order and
is used as is. Several entries are concatenated and shuffled once with the data seed: the CSV's "seeded
uniform interleave" (TG-20: GAZ_TRAIN + G_REPLAY). ``repeats`` (lexical arms) is not implemented yet.

Everything stays a memory-mapped ``datasets.Dataset`` (Arrow files in the HF datasets cache next to
the source), so the 1.75M examples are never all in RAM.
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from typing import Any

import numpy as np

from src.pipeline.config import RunConfig, SourceEntry
from src.pipeline.registry import get_loader, get_task

MAP_BATCH = 2_048


def _tokenizer(processor: Any) -> Any:
    return getattr(processor, "tokenizer", processor)


def sample_to_budget(n_tokens: list[int], budget: float, seed: int) -> list[int]:
    """Indices of a seeded random sample whose token sum stays within ``budget`` (sorted, file order)."""
    perm = np.random.default_rng(seed).permutation(len(n_tokens))
    cum = np.cumsum(np.asarray(n_tokens, dtype=np.int64)[perm])
    k = int(np.searchsorted(cum, budget, side="right"))
    return sorted(perm[:k].tolist())


def _frozen_sidecar(loader: Any, select: dict[str, Any]) -> dict[str, Any] | None:
    f = loader.frozen_file(**select) if hasattr(loader, "frozen_file") else None
    if f is None:
        return None
    for side in (f.with_suffix(".json"), f.parent / "L.json"):
        if side.exists():
            return json.loads(side.read_text())
    return None


def entry_examples(e: SourceEntry, processor: Any, max_length: int, seed: int = 1) -> tuple[Any, dict[str, Any]]:
    """One config entry → ``Dataset`` with ``prompt`` / ``completion`` (+ ``source_id``), and its stats."""
    if e.repeats is not None:
        raise NotImplementedError(f"{e.name or e.loader}: repeats is not implemented yet")
    loader = get_loader(e.loader)(**e.options)
    ds = loader.select(loader.load(e.split), **e.select)
    task = get_task(e.task)(processor, **e.task_options)
    tok = _tokenizer(processor)
    directions = e.directions

    def render(batch: dict[str, list], idx: list[int]) -> dict[str, list]:
        keys = list(batch)
        out: dict[str, list] = {"prompt": [], "completion": [], "source_id": [], "n_tokens": []}
        for j, i in enumerate(idx):
            record = {k: batch[k][j] for k in keys}
            for ex in task.examples(record, directions, i):
                out["prompt"].append(ex["prompt"])
                out["completion"].append(ex["completion"])
                out["source_id"].append(record.get("source_id", e.loader))
        ids = tok([p + c for p, c in zip(out["prompt"], out["completion"], strict=True)])["input_ids"]
        out["n_tokens"] = [len(x) for x in ids]
        return out

    rendered = ds.map(render, batched=True, batch_size=MAP_BATCH, with_indices=True,
                      remove_columns=ds.column_names, desc=f"render {e.name or e.loader}")
    lengths = rendered["n_tokens"]
    too_long = Counter(s for s, n in zip(rendered["source_id"], lengths, strict=True) if n > max_length)
    if too_long:
        rendered = rendered.filter(lambda b: [n <= max_length for n in b["n_tokens"]], batched=True,
                                   batch_size=65_536, desc="drop over-length")
    tokens = int(sum(lengths)) - sum(n for n in lengths if n > max_length)
    budget = None
    if e.tokens_m is not None:
        budget = {"tokens_m": e.tokens_m, "seed": seed, "available_examples": len(rendered),
                  "available_tokens": tokens}
        if tokens < e.tokens_m * 1e6:
            raise ValueError(f"{e.name}: budget {e.tokens_m}M tokens exceeds the {tokens / 1e6:.1f}M available")
        rendered = rendered.select(sample_to_budget(rendered["n_tokens"], e.tokens_m * 1e6, seed))
        tokens = int(sum(rendered["n_tokens"]))
    stats = {
        "name": e.name, "loader": e.loader, "split": e.split, "select": e.select, "task": e.task,
        "directions": e.directions, "records": len(ds), "examples": len(rendered), "tokens": tokens,
        "dropped_over_length": dict(too_long), "max_tokens": max(lengths) if lengths else 0,
        "per_source": dict(Counter(rendered["source_id"])),
        "loader_describe": loader.describe(),
    }
    if budget is not None:
        stats["budget"] = budget
    side = _frozen_sidecar(loader, e.select)
    if side is not None:
        stats["frozen"] = side
    return rendered.remove_columns(["source_id", "n_tokens"]), stats


def build_train_dataset(cfg: RunConfig, tokenizer: Any):
    """Return a ``datasets.Dataset`` of prompt–completion examples plus a manifest dict."""
    import datasets

    entries = [*cfg.data.shared, *cfg.data.mixture]
    if not entries:
        raise ValueError("no training entries")
    seed = cfg.data.shuffle_seed if cfg.data.shuffle_seed is not None else cfg.seed
    parts, stats = [], []
    for e in entries:
        ds, st = entry_examples(e, tokenizer, cfg.data.max_length, seed)
        parts.append(ds)
        stats.append(st)
    if len(parts) == 1 and entries[0].directions == "frozen":
        train = parts[0]  # the frozen TG-D0 order: no reshuffle
        order = "frozen TG-D0 order (shuffled once at freeze time)"
    else:  # seeded uniform interleave: one shuffle of the union, then contiguous on disk
        train = datasets.concatenate_datasets(parts).shuffle(seed=seed).flatten_indices()
        order = f"seeded uniform interleave of {[e.name for e in entries]} (one shuffle, seed {seed})"
    total = sum(s["tokens"] for s in stats)
    manifest = {
        "run_id": cfg.run_id, "seed": cfg.seed, "data_seed": seed, "order": order, "examples": len(train),
        "tokens": total, "max_length": cfg.data.max_length, "entries": stats,
        "token_shares": {s["name"]: round(s["tokens"] / total, 4) for s in stats} if total else {},
    }
    return train, manifest


def build_eval_sets(cfg: RunConfig, tokenizer: Any) -> dict[str, Any]:
    """``{"<NAME>.<direction>": Dataset}`` for every ``data.eval`` entry (unshuffled, one pass)."""
    out: dict[str, Any] = {}
    for e in cfg.data.eval:
        dirs = ["mk-sq", "sq-mk"] if e.directions in ("both", "alternating") else [e.directions]
        for d in dirs:
            single = dataclasses.replace(e, directions=d)
            ds, _ = entry_examples(single, tokenizer, cfg.data.max_length)
            out[f"{e.name}.{d}"] = ds
    return out

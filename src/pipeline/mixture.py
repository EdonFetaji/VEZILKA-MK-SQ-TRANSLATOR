"""Build the training stream and evaluation sets from a run config.

For each ``data.shared`` and ``data.mixture`` entry:

1. ``loader = get_loader(e.loader)(**e.options)``; ``ds = loader.select(loader.load(e.split), **e.select)``
2. ``task = get_task(e.task)(processor, **e.task_options)``; every record becomes prompt–completion
   examples via ``task.examples(record, e.directions, index)``
3. Examples longer than ``data.max_length`` tokens (prompt + completion) are **dropped, never
   truncated**, and counted per source in the manifest (CSV ``over_length_policy``)

4. ``repeats: N`` (lexical arms): every example (one per record and direction) is presented N times, as
   N separate examples; the shuffle spreads the copies out
5. ``tokens_m`` (e.g. G_REPLAY 119.0 in TG-20): examples are drawn in a seeded random order (the run's
   data seed) until the token budget is reached, so the sample keeps the source proportions in expectation
   and is fixed per seed. A budget above the pool (TG-34's V_DEF_PAR) takes whole passes plus one seeded
   partial pass; both are recorded under ``budget`` in the manifest

One frozen TG-D0 entry alone (TG-10's G, ``directions: frozen``) is already in its one shuffled order and
is used as is. Without ``data.shared``, several entries are concatenated and shuffled once with the data
seed: the CSV's "seeded uniform interleave" (TG-20: L_MAIN + G_REPLAY).

With ``data.shared`` (every TG-30 arm), the shared examples are shuffled on their own with the data seed
and the arm's treatment examples are shuffled and inserted at seeded random positions drawn from a
separate RNG stream. The relative order of the shared stream is then identical in every arm for one
seed; the manifest records its hash (``shared_order_sha256``) so arms can be checked against each other.

Everything stays a memory-mapped ``datasets.Dataset`` (Arrow files in the HF datasets cache next to
the source), so the 1.75M examples are never all in RAM.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter
from typing import Any

import numpy as np

from src.pipeline.config import RunConfig, SourceEntry
from src.pipeline.registry import get_loader, get_task

MAP_BATCH = 2_048
#: Second RNG stream of the data seed: where the treatment goes in the shared stream (TG-30 arms).
TREATMENT_STREAM = 1


def _tokenizer(processor: Any) -> Any:
    return getattr(processor, "tokenizer", processor)


def sample_to_budget(n_tokens: list[int], budget: float, seed: int) -> list[int]:
    """Indices of a seeded random sample whose token sum stays within ``budget`` (sorted, file order)."""
    perm = np.random.default_rng(seed).permutation(len(n_tokens))
    cum = np.cumsum(np.asarray(n_tokens, dtype=np.int64)[perm])
    k = int(np.searchsorted(cum, budget, side="right"))
    return sorted(perm[:k].tolist())


def repeat_to_budget(n_tokens: list[int], budget: float, seed: int) -> tuple[list[int], dict[str, Any]]:
    """Indices hitting ``budget`` tokens: whole passes over the pool, then a seeded partial pass."""
    total = int(sum(n_tokens))
    if total <= 0:
        raise ValueError("empty pool: nothing to fill a token budget with")
    passes = int(budget // total)
    partial = sample_to_budget(n_tokens, budget - passes * total, seed)
    idx = list(range(len(n_tokens))) * passes + partial
    return idx, {"whole_passes": passes, "partial_examples": len(partial),
                 "passes": round(budget / total, 4)}


def _frozen_sidecar(loader: Any, select: dict[str, Any]) -> dict[str, Any] | None:
    f = loader.frozen_file(**select) if hasattr(loader, "frozen_file") else None
    if f is None:
        return None
    for side in (f.with_suffix(".json"), f.parent / "L.json", f.parent / "V.json"):
        if side != f and side.exists():
            return json.loads(side.read_text())
    return None


def entry_examples(e: SourceEntry, processor: Any, max_length: int, seed: int = 1) -> tuple[Any, dict[str, Any]]:
    """One config entry → ``Dataset`` with ``prompt`` / ``completion`` (+ ``source_id``), and its stats."""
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
    unique = len(rendered)
    if e.repeats is not None:
        if e.repeats < 1:
            raise ValueError(f"{e.name}: repeats must be >= 1")
        if e.repeats > 1:  # copies are adjacent here; the stream's shuffle spreads them out
            rendered = rendered.select(np.repeat(np.arange(unique), e.repeats).tolist())
            tokens *= e.repeats
    budget = None
    if e.tokens_m is not None:
        budget = {"tokens_m": e.tokens_m, "seed": seed, "available_examples": len(rendered),
                  "available_tokens": tokens}
        if tokens < e.tokens_m * 1e6:  # more than the pool: whole passes + a seeded partial pass
            idx, passes = repeat_to_budget(rendered["n_tokens"], e.tokens_m * 1e6, seed)
            budget.update(passes)
        else:
            idx = sample_to_budget(rendered["n_tokens"], e.tokens_m * 1e6, seed)
        rendered = rendered.select(idx)
        tokens = int(sum(rendered["n_tokens"]))
    stats = {
        "name": e.name, "loader": e.loader, "split": e.split, "select": e.select, "task": e.task,
        "directions": e.directions, "records": len(ds), "unique_examples": unique, "repeats": e.repeats,
        "examples": len(rendered), "tokens": tokens,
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


def order_hash(ds: Any, batch: int = 65_536) -> str:
    """sha256 over the examples of ``ds`` in order (prompt and completion), to compare streams."""
    h = hashlib.sha256()
    for b in ds.iter(batch_size=batch):
        for p, c in zip(b["prompt"], b["completion"], strict=True):
            h.update(p.encode())
            h.update(b"\x00")
            h.update(c.encode())
            h.update(b"\x01")
    return h.hexdigest()


def shared_with_treatment(n_shared: int, n_treat: int, seed: int) -> np.ndarray:
    """Order of ``concat(shared, treatment)``: shared shuffled with ``seed`` alone (identical in every arm),
    the treatment shuffled and placed at random positions from a separate stream of the same seed."""
    shared = np.random.default_rng(seed).permutation(n_shared)
    if not n_treat:
        return shared
    rng = np.random.default_rng([seed, TREATMENT_STREAM])
    treat = n_shared + rng.permutation(n_treat)
    slots = np.zeros(n_shared + n_treat, dtype=bool)
    slots[rng.choice(n_shared + n_treat, size=n_treat, replace=False)] = True
    order = np.empty(n_shared + n_treat, dtype=np.int64)
    order[~slots], order[slots] = shared, treat
    return order


def build_train_dataset(cfg: RunConfig, tokenizer: Any):
    """Return a ``datasets.Dataset`` of prompt–completion examples plus a manifest dict."""
    import datasets

    shared, mix = list(cfg.data.shared), list(cfg.data.mixture)
    entries = [*shared, *mix]
    if not entries:
        raise ValueError("no training entries")
    seed = cfg.data.shuffle_seed if cfg.data.shuffle_seed is not None else cfg.seed
    parts, stats = [], []
    for e in entries:
        ds, st = entry_examples(e, tokenizer, cfg.data.max_length, seed)
        parts.append(ds)
        stats.append(st)
    extra: dict[str, Any] = {}
    if shared:  # TG-30 arms: one shared order for the seed, the treatment inserted into it
        k = len(shared)
        shared_ds = datasets.concatenate_datasets(parts[:k])
        n_shared = len(shared_ds)
        treat_parts = parts[k:]
        union = datasets.concatenate_datasets([shared_ds, *treat_parts]) if treat_parts else shared_ds
        n_treat = len(union) - n_shared
        train = union.select(shared_with_treatment(n_shared, n_treat, seed).tolist()).flatten_indices()
        shared_order = shared_ds.select(np.random.default_rng(seed).permutation(n_shared).tolist())
        extra = {"shared_examples": n_shared, "treatment_examples": n_treat,
                 "shared_order_sha256": order_hash(shared_order)}
        order = (f"shared {[e.name for e in shared]} shuffled alone (seed {seed}); treatment "
                 f"{[e.name for e in mix]} shuffled and inserted at seeded positions (seed {seed}, "
                 f"stream {TREATMENT_STREAM})")
    elif len(parts) == 1 and entries[0].directions == "frozen":
        train = parts[0]  # the frozen TG-D0 order: no reshuffle
        order = "frozen TG-D0 order (shuffled once at freeze time)"
    else:  # seeded uniform interleave: one shuffle of the union, then contiguous on disk
        train = datasets.concatenate_datasets(parts).shuffle(seed=seed).flatten_indices()
        order = f"seeded uniform interleave of {[e.name for e in entries]} (one shuffle, seed {seed})"
    total = sum(s["tokens"] for s in stats)
    manifest = {
        "run_id": cfg.run_id, "seed": cfg.seed, "data_seed": seed, "order": order, "examples": len(train),
        "tokens": total, "max_length": cfg.data.max_length, **extra, "entries": stats,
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

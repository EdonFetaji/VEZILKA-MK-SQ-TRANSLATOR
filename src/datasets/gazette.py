"""Official Gazette (Службен весник ↔ Gazeta Zyrtare) parallel corpus."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa

from src.datasets.base import (
    CACHE_ROOT,
    PARALLEL_COLUMNS,
    WRITE_CHUNK,
    DatasetLoader,
    RecordKind,
    hub_files,
    parquet_batches,
    sha256,
)
from src.pipeline.registry import register_loader

#: Repository columns carried into ``meta``.
META_COLUMNS = (
    "id",
    "year",
    "issue_no",
    "segment_type",
    "is_high_quality",
    "redacted",
    "cometkiwi22",
    "metricx24_qe",
    "sonar_cosine",
)


# ── tags L_MAIN / L_ARMS / L_FRESH: the Gazette *train* split cut further (dev/test are untouched) ─────
#: Shares of the train split (after GAZ_REMOVED), by whole issues, stratified by year.
L_SLICES = {"L_MAIN": 0.68, "L_ARMS": 0.16, "L_FRESH": 0.16}


def frozen_dir(revision: str | None, seed: int, root: Path | None = None) -> Path:
    return Path(root or CACHE_ROOT) / "frozen" / "L" / f"{(revision or 'main')[:12]}-s{seed}"


def split_issues(issue_rows: dict[str, int], issue_year: dict[str, str], seed: int = 1) -> dict[str, str]:
    """``{issue: slice}``: within each year, issues in a seeded random order go to the slice furthest
    below its share of that year's rows (whole issues only, so the slices are issue-disjoint)."""
    rng = np.random.default_rng(seed)
    by_year: dict[str, list[str]] = defaultdict(list)
    for issue in sorted(issue_rows):
        by_year[issue_year[issue]].append(issue)
    names = list(L_SLICES)
    out: dict[str, str] = {}
    for year in sorted(by_year):
        issues = by_year[year]
        order = [issues[i] for i in rng.permutation(len(issues))]
        total = sum(issue_rows[i] for i in issues)
        filled = dict.fromkeys(names, 0)
        for issue in order:
            name = max(names, key=lambda n: (L_SLICES[n] * total - filled[n], -names.index(n)))
            out[issue] = name
            filled[name] += issue_rows[issue]
    return out


def freeze_l(loader: GazetteLoader, seed: int = 1, held_out: set[str] | None = None,
             allow_missing_eval: bool = False, force: bool = False, log=print) -> Path:
    """Cut the Gazette train split into L_MAIN / L_ARMS / L_FRESH (whole issues, by year) and freeze it.

    Only the train split is read; validation and test stay as the repository has them. Train pairs
    repeating a dev or test sentence (GAZ_REMOVED; same held-out sets as tag G) are dropped first.
    Writes ``<cache>/frozen/L/<rev>-s<seed>/<SLICE>.arrow`` (rows in repository order) + ``L.json``.
    """
    from src.datasets.opus import held_out_sentences, norm

    src_path = loader.download("train")
    side = src_path.with_suffix(".json")
    rev = (json.loads(side.read_text()).get("revision") if side.exists() else None) or loader.opt("revision")
    out_dir = frozen_dir(rev, seed, Path(loader.options.get("cache_dir", CACHE_ROOT)))
    if (out_dir / "L.json").exists() and not force:
        log(f"L already frozen: {out_dir}")
        return out_dir
    if held_out is None:
        held_out, held_counts = held_out_sentences(allow_missing_eval, log)
    else:
        held_counts = {"given": len(held_out)}
    with pa.memory_map(str(src_path)) as f:
        table = pa.ipc.open_stream(f).read_all()
    mk, sq = table.column("mk").to_pylist(), table.column("sq").to_pylist()
    issues = table.column("doc_id").to_pylist()
    years = [str(json.loads(m).get("year")) for m in table.column("meta").to_pylist()]
    removed = np.array([norm(a) in held_out or norm(b) in held_out for a, b in zip(mk, sq, strict=True)])
    kept_idx = np.flatnonzero(~removed)
    issue_rows: dict[str, int] = defaultdict(int)
    issue_year: dict[str, str] = {}
    for i in kept_idx:
        issue_rows[issues[i]] += 1
        issue_year.setdefault(issues[i], years[i])
    assign = split_issues(dict(issue_rows), issue_year, seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}
    files = {}
    for name in L_SLICES:
        idx = [int(i) for i in kept_idx if assign[issues[i]] == name]
        path = out_dir / f"{name}.arrow"
        tmp = path.with_suffix(".arrow.tmp")
        sub = table.take(pa.array(idx, type=pa.int64())).select(list(PARALLEL_COLUMNS))
        with pa.OSFile(str(tmp), "wb") as sink, pa.ipc.new_stream(sink, sub.schema) as w:
            w.write_table(sub, max_chunksize=WRITE_CHUNK)
        os.replace(tmp, path)
        per_year: dict[str, int] = defaultdict(int)
        for i in idx:
            per_year[years[i]] += 1
        stats[name] = {"rows": len(idx), "issues": sum(1 for v in assign.values() if v == name),
                       "per_year": dict(sorted(per_year.items()))}
        files[name] = sha256(path)
    kept = len(kept_idx)
    for name in L_SLICES:
        stats[name]["share"] = round(stats[name]["rows"] / kept, 4) if kept else 0.0
    sidecar = {
        "tag": "L", "seed": seed, "pool_rows": len(mk), "removed_gaz_removed": int(removed.sum()),
        "kept_rows": kept, "target_shares": L_SLICES, "slices": stats, "sha256": files,
        "held_out_sets": held_counts, "gazette": {"repo": loader.opt("repo"), "revision": rev},
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out_dir / "L.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    log(f"froze L -> {out_dir}: " + ", ".join(f"{n} {stats[n]['rows']:,}" for n in L_SLICES)
        + f"; removed {int(removed.sum()):,} dev/test repeats")
    return out_dir


@register_loader("gazette")
class GazetteLoader(DatasetLoader):
    """``EdonFetaji/slvesnik-mk-sq-clean``, with issue-disjoint ``train``/``validation``/``test`` splits.

    ``doc_id`` is the Gazette issue (its ``source_pdf``, the unit the repository splits on).
    The repository's validation/test splits are used as they are. Selection rules:

    * ``slice``: one part of the *train* split, cut by ``freeze L`` (whole issues, stratified by year):
      ``L_MAIN`` (68%, TG-20 and TG-21), ``L_ARMS`` (16%, every TG-30 arm) and
      ``L_FRESH`` (16%, TG-31 only; ``max_rows`` caps it at the matched 28,161 rows)
    * ``subset: N`` a fixed seeded sample of N rows (GAZ_DEV's 1,000-segment dev-loss subset)
    * ``max_rows``
    * ``novel_only`` (GAZ_TEST_NOVEL): drop rows whose either side, normalised as in ``freeze L``'s
      dev/test-repeat check (``opus.norm``), equals a sentence of L_MAIN, L_ARMS or L_FRESH
      (templates and boilerplate the models trained on)

    Train pairs that repeat a dev or test sentence (GAZ_REMOVED) are not in any slice.
    """

    kind = RecordKind.PARALLEL
    splits = ("train", "validation", "test")
    select_rules: ClassVar[tuple[str, ...]] = ("slice", "max_rows", "novel_only", "subset", "seed")
    repo = "EdonFetaji/slvesnik-mk-sq-clean"
    revision = "e9ed9fb67e6b5cc015354d64987d57bc790cd683"

    def _read(self, split: str):
        paths, sha = hub_files(self.opt("repo"), self.opt("revision"), prefix=f"data/{split}-")
        self._source = {"repo": self.opt("repo"), "revision": sha}
        for c in parquet_batches(paths, columns=["mk", "sq", "source_pdf", *META_COLUMNS]):
            meta = zip(*(c[k] for k in META_COLUMNS))
            yield {
                "mk": c["mk"],
                "sq": c["sq"],
                "source_id": ["gazette"] * len(c["mk"]),
                "doc_id": c["source_pdf"],
                "meta": [json.dumps(dict(zip(META_COLUMNS, m)), ensure_ascii=False) for m in meta],
            }

    def frozen_path(self, tag: str = "L_MAIN", seed: int = 1) -> Path:
        side = self.path("train").with_suffix(".json")
        rev = json.loads(side.read_text()).get("revision") if side.exists() else None
        return frozen_dir(rev or self.opt("revision"), seed, Path(self.options.get("cache_dir", CACHE_ROOT)))

    def frozen_file(self, **rules: Any) -> Path | None:
        """The frozen file a selection reads (``slice``), for preflight; ``None`` if it reads no frozen file."""
        if not rules.get("slice"):
            return None
        return self.frozen_path(rules["slice"], int(rules.get("seed", 1))) / f"{rules['slice']}.arrow"

    def novel_indices(self, ds, seed: int = 1) -> list[int]:
        """Rows of ``ds`` whose sides both differ (after ``norm``) from every L_MAIN/L_ARMS/L_FRESH sentence."""
        from src.datasets.opus import norm

        seen: set[str] = set()
        for name in L_SLICES:
            path = self.frozen_file(slice=name, seed=seed)
            if not path.exists():
                raise FileNotFoundError(f"{path} missing: run `python training_pipeline.py freeze L`")
            with pa.memory_map(str(path)) as f:
                t = pa.ipc.open_stream(f).read_all()
            for col in ("mk", "sq"):
                seen.update(norm(x) for x in t.column(col).to_pylist())
        return [i for i, (a, b) in enumerate(zip(ds["mk"], ds["sq"], strict=True))
                if norm(a) not in seen and norm(b) not in seen]

    def select(self, ds, **rules: Any):
        """``slice`` → the frozen L file (``ds`` unused); ``subset`` / ``max_rows`` / ``novel_only`` narrow it."""
        if rules.get("novel_only"):
            ds = ds.select(self.novel_indices(ds, int(rules.get("seed", 1))))
        if rules.get("slice"):
            if rules["slice"] not in L_SLICES:
                raise ValueError(f"slice {rules['slice']!r} not in {list(L_SLICES)}")
            path = self.frozen_file(**rules)
            if not path.exists():
                raise FileNotFoundError(f"{path} missing: run `python training_pipeline.py freeze L`")
            import datasets

            ds = datasets.Dataset.from_file(str(path))
        if rules.get("subset"):
            n = int(rules["subset"])
            if n < len(ds):
                rng = np.random.default_rng(int(rules.get("seed", 1)))
                ds = ds.select(sorted(rng.choice(len(ds), size=n, replace=False).tolist()))
        if rules.get("max_rows"):
            ds = ds.select(range(min(int(rules["max_rows"]), len(ds))))
        return self.validate(ds)

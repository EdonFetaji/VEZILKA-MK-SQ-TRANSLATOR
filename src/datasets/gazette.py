"""Official Gazette (Службен весник ↔ Gazeta Zyrtare) parallel corpus."""

from __future__ import annotations

import json
from typing import Any, ClassVar

import numpy as np

from src.datasets.base import DatasetLoader, RecordKind, hub_files, parquet_batches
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

@register_loader("gazette")
class GazetteLoader(DatasetLoader):
    """``EdonFetaji/slvesnik-mk-sq-clean``, with issue-disjoint ``train``/``validation``/``test`` splits.

    ``doc_id`` is the Gazette issue (its ``source_pdf``, the unit the repository splits on).
    Training reads the repository's ``train`` split in full (TG-20, TG-21). Selection rules:

    * ``subset: N`` a fixed seeded sample of N rows (GAZ_DEV's 1,000-segment dev-loss subset)
    * ``max_rows``
    * ``slice`` (L_ARMS / L_FRESH in the TG-30 configs) and ``novel_only`` are not implemented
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

    def select(self, ds, **rules: Any):
        """``subset`` / ``max_rows`` narrow a split. Training uses the repository's train split as is."""
        if rules.get("novel_only"):
            raise NotImplementedError("novel_only (GAZ_TEST_NOVEL) is not implemented yet")
        if rules.get("slice"):
            raise NotImplementedError(f"slice {rules['slice']!r}: no L split (train uses the full train split)")
        if rules.get("subset"):
            n = int(rules["subset"])
            if n < len(ds):
                rng = np.random.default_rng(int(rules.get("seed", 1)))
                ds = ds.select(sorted(rng.choice(len(ds), size=n, replace=False).tolist()))
        if rules.get("max_rows"):
            ds = ds.select(range(min(int(rules["max_rows"]), len(ds))))
        return self.validate(ds)

"""VERBIS termbase: term + definition in both languages, four domains."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa

from src.datasets.base import CACHE_ROOT, DatasetLoader, RecordKind, concept_key, parquet_batches
from src.pipeline.registry import register_loader

#: VERBIS API ``category_id`` → ``domain`` (3 is "Shëndetësore", health).
DOMAINS = {1: "legal_administrative", 2: "finance_economic", 3: "health", 4: "general"}

# ── V_HOLDOUT and definition LaBSE (freeze V): VERBIS + media literacy together ───────────────────
#: Share of concepts held out (all senses of a concept together), seeded, over both lexicons.
V_HOLDOUT_SHARE = 0.10
V_SOURCES = ("verbis", "media_literacy")
SCORE_BATCH = 4_096


def v_frozen_dir(seed: int = 1, root: Path | None = None) -> Path:
    return Path(root or CACHE_ROOT) / "frozen" / "V" / f"s{seed}"


def concept_hash(concept_id: str) -> str:
    """What the frozen hold-out stores instead of the concept id (which is the headword itself)."""
    return hashlib.sha256(concept_id.encode()).hexdigest()[:20]


def holdout_concepts(concept_ids: list[str], share: float = V_HOLDOUT_SHARE, seed: int = 1) -> set[str]:
    """A seeded ``share`` of the distinct concepts (sorted first, so the input order does not matter)."""
    uniq = sorted(set(concept_ids))
    k = round(share * len(uniq))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    return {uniq[i] for i in perm[:k]}


def freeze_v(loaders: dict[str, DatasetLoader], seed: int = 1, scorer=None, batch_size: int = 512,
             force: bool = False, log=print) -> Path:
    """Freeze V_HOLDOUT and the definition-pair LaBSE scores for VERBIS + media literacy.

    Writes ``<cache>/frozen/V/s<seed>/``: ``holdout.json`` (hashed concept ids, no text),
    ``def_labse.<loader>.npy`` (one float32 per row of the loader's train file, NaN when a definition
    is empty) and ``V.json`` (counts, source revisions and hashes). Only counts are logged.
    """
    first = next(iter(loaders.values()))
    out_dir = v_frozen_dir(seed, Path(first.options.get("cache_dir", CACHE_ROOT)))
    if (out_dir / "V.json").exists() and not force:
        log(f"V already frozen: {out_dir}")
        return out_dir
    tables = {}
    for name, loader in loaders.items():
        with pa.memory_map(str(loader.download("train"))) as f:
            tables[name] = pa.ipc.open_stream(f).read_all()
    concepts = [c for t in tables.values() for c in t.column("concept_id").to_pylist()]
    held = holdout_concepts(concepts, V_HOLDOUT_SHARE, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if scorer is None:
        from src.datasets.opus import Labse

        scorer = Labse(batch_size)
    sources: dict[str, Any] = {}
    for name, t in tables.items():
        mk, sq = t.column("mk_def").to_pylist(), t.column("sq_def").to_pylist()
        scores = np.full(len(mk), np.nan, dtype=np.float32)
        both = [i for i, (a, b) in enumerate(zip(mk, sq, strict=True)) if a.strip() and b.strip()]
        for lo in range(0, len(both), SCORE_BATCH):
            idx = both[lo : lo + SCORE_BATCH]
            scores[idx] = scorer([mk[i] for i in idx], [sq[i] for i in idx])
        np.save(out_dir / f"def_labse.{name}.npy", scores)
        cids = t.column("concept_id").to_pylist()
        side = loaders[name].path("train").with_suffix(".json")
        meta = json.loads(side.read_text()) if side.exists() else {}
        sources[name] = {
            "rows": len(cids), "concepts": len(set(cids)), "held_out_concepts": len(set(cids) & held),
            "held_out_rows": sum(c in held for c in cids), "scored": len(both),
            "def_labse_ge_0.70": int((scores >= 0.70).sum()),
            "train_sha256": meta.get("sha256"), "revision": meta.get("revision") or meta.get("path"),
        }
    (out_dir / "holdout.json").write_text(json.dumps(
        {"tag": "V_HOLDOUT", "seed": seed, "share": V_HOLDOUT_SHARE, "hash": "sha256(concept_id)[:20]",
         "concepts": sorted(concept_hash(c) for c in held)}) + "\n")
    sidecar = {"tag": "V", "seed": seed, "share": V_HOLDOUT_SHARE, "concepts": len(set(concepts)),
               "held_out_concepts": len(held), "sources": sources,
               "labse_model": getattr(scorer, "name", "sentence-transformers/LaBSE"),
               "created": datetime.now(UTC).isoformat(timespec="seconds")}
    (out_dir / "V.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    log(f"froze V -> {out_dir}: {len(held):,} of {len(set(concepts)):,} concepts held out; "
        + ", ".join(f"{n} {s['rows']:,} rows, {s['scored']:,} scored" for n, s in sources.items()))
    return out_dir


class LexiconSelect:
    """``select`` shared by VERBIS and media literacy (needs ``freeze V`` for all rules but ``domains``).

    * ``exclude: V_HOLDOUT`` / ``only: V_HOLDOUT``: drop / keep the held-out concepts
    * ``domains``: list of domains to keep
    * ``def_labse_floor``: minimum LaBSE between the two definitions (NaN, i.e. an empty one, fails)

    ``ds`` must be the whole train split (``load("train")``): scores are aligned with its rows.
    """

    def v_dir(self, seed: int = 1) -> Path:
        return v_frozen_dir(seed, Path(self.options.get("cache_dir", CACHE_ROOT)))

    def frozen_file(self, **rules: Any) -> Path | None:
        if not any(rules.get(k) for k in ("exclude", "only", "def_labse_floor")):
            return None
        return self.v_dir(int(rules.get("seed", 1))) / "holdout.json"

    def _v_meta(self, seed: int) -> dict[str, Any]:
        d = self.v_dir(seed)
        if not (d / "V.json").exists():
            raise FileNotFoundError(f"{d / 'V.json'} missing: run `python training_pipeline.py freeze V`")
        meta = json.loads((d / "V.json").read_text())["sources"].get(self.name)
        side = self.path("train").with_suffix(".json")
        now = json.loads(side.read_text()).get("sha256") if side.exists() else None
        if meta is None or (now and meta.get("train_sha256") and now != meta["train_sha256"]):
            raise ValueError(f"{self.name}: train file changed since `freeze V`; re-run it with --force")
        return meta

    def select(self, ds, **rules: Any):
        unknown = set(rules) - {*self.select_rules, "seed"}
        if unknown:
            raise ValueError(f"{self.name}: unknown selection rules {sorted(unknown)}")
        seed = int(rules.get("seed", 1))
        keep = np.ones(len(ds), dtype=bool)
        for rule in ("exclude", "only"):
            if rules.get(rule):
                if rules[rule] != "V_HOLDOUT":
                    raise ValueError(f"{rule}: {rules[rule]!r} (only V_HOLDOUT is known)")
                self._v_meta(seed)
                held = set(json.loads((self.v_dir(seed) / "holdout.json").read_text())["concepts"])
                inside = np.array([concept_hash(c) in held for c in ds["concept_id"]], dtype=bool)
                keep &= ~inside if rule == "exclude" else inside
        if rules.get("with_definitions"):  # word arms TG-32/33/35/36: the same entries, each with both definitions
            keep &= np.array([bool(str(a).strip()) and bool(str(b).strip())
                              for a, b in zip(ds["mk_def"], ds["sq_def"], strict=True)], dtype=bool)
        if rules.get("domains"):
            wanted = set(rules["domains"])
            keep &= np.array([d in wanted for d in ds["domain"]], dtype=bool)
        if rules.get("def_labse_floor") is not None:
            meta = self._v_meta(seed)
            scores = np.load(self.v_dir(seed) / f"def_labse.{self.name}.npy")
            if len(scores) != len(ds) or meta["rows"] != len(ds):
                raise ValueError(f"{self.name}: def_labse_floor needs the whole train split "
                                 f"({len(scores)} scores, {len(ds)} rows)")
            with np.errstate(invalid="ignore"):
                keep &= scores >= float(rules["def_labse_floor"])
        if not keep.all():
            ds = ds.select(np.flatnonzero(keep).tolist())
        return self.validate(ds)


@register_loader("verbis")
class VerbisLoader(LexiconSelect, DatasetLoader):
    """VERBIS v2 aligned export (15,925 entries). Redistribution restricted.

    Private HF repo ``repo`` (the v2 aligned export, ``verbis_mk_sq_v2_aligned.parquet``: needs
    ``verbis_id, category_id, mk, sq, mk_description, sq_description``). Option ``path`` reads a
    local copy instead, for development.

    Domains: legal-administrative, finance-economic, health, general (VERBIS ``category_id`` 1–4).
    ``entry_id`` is ``verbis:<verbis_id>``; ``concept_id`` is the casefolded Macedonian headword,
    so every sense of a term (in any domain) is held out together.
    Records arrive with headwords separated from notation and definitions that contain the target
    term masked.

    Selection rules:

    * ``exclude: V_HOLDOUT`` drops the 10% hold-out concepts (every training task uses this)
    * ``only: V_HOLDOUT`` returns just the hold-out concepts (TERM_HOLDOUT scoring)
    * ``domains``: list of domains to keep (RQ4)
    * ``def_labse_floor``: minimum LaBSE between the two definitions (0.70 for V_DEF_PAR)
    * ``with_definitions``: only entries with both definitions (the word arms, so TG-32/33/35 share entries)

    Never write VERBIS rows into the repository or into logs.
    """

    kind = RecordKind.LEXICAL
    restricted = True  # research only: private HF repo
    splits = ("train",)
    select_rules: ClassVar[tuple[str, ...]] = ("exclude", "only", "domains", "def_labse_floor", "with_definitions")
    repo = "EdonFetaji/verbis-contextual-dictionary"  # private
    revision = "e1cdfe20aae297a3f178b0a7e7219a3e2139bfa2"

    def _read(self, split: str):
        cols = ["verbis_id", "category_id", "mk", "sq", "mk_description", "sq_description"]
        for c in parquet_batches(self.source_files(), columns=cols):
            yield {
                "entry_id": [f"verbis:{i}" for i in c["verbis_id"]],
                "concept_id": [f"verbis:{concept_key(t)}" for t in c["mk"]],
                "domain": [DOMAINS[k] for k in c["category_id"]],
                "mk_term": c["mk"],
                "sq_term": c["sq"],
                "mk_def": [d or "" for d in c["mk_description"]],
                "sq_def": [d or "" for d in c["sq_description"]],
                "source_id": ["verbis"] * len(c["mk"]),
            }

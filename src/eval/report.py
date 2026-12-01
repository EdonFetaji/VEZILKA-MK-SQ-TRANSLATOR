"""Turn decoded outputs into ``scores.json`` and apply the TG-10 size-check rule.

``scores.json`` (one per model and eval point, ``runs/<id>/eval/<point>/``)::

    {"run_id", "point", "model", "step", "decoding", "git", "created",
     "sets": {"FLORES_DEV.mk-sq": {"n", "bleu": {"score", "ci95"}, "chrf++": {...}, "comet22": {...},
                                   "copy_rate": {...}, "wrong_lang_rate": {...}, "len_ratio_hyp_src": {...},
                                   "len_ratio_ref_src": {...}, "len_drift": {...}, "signatures": {...}}},
     "errors": {...}}

Size-check rule (plan §06, CSV TG-10 ``checkpoint_selection`` / TG-00 notes), on FLORES_DEV chrF++ with
a 95% paired bootstrap per direction:

* the 1.0M branch (CD10) if it beats the full run beyond the interval in either direction;
* otherwise the full run (TG-10): best, or tied with CD10 within the interval;
* if the full run beats CD10 beyond the interval, TG-10-EXT is worth considering ("only if the curve
  still climbs steeply"): it is noted in size_check.json; the full run is still the endpoint.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.eval.metrics import Corpus, compare, read_jsonl, summarize

DIRECTIONS = ("mk-sq", "sq-mk")
HEADLINE = ("chrf++", "bleu", "comet22", "copy_rate", "wrong_lang_rate", "len_drift")


def _comet(hyps: Path) -> tuple[list[float] | None, str | None]:
    f = hyps.with_suffix(".comet.json")
    if not f.exists():
        return None, "no COMET output"
    d = json.loads(f.read_text())
    return (d["segments"], None) if "segments" in d else (None, d.get("error", "COMET failed"))


def corpus(out_dir: Path, key: str, lid=None, with_comet: bool = True) -> Corpus:
    """``key`` = ``"<SET>.<dir>"``; reads ``hyps.<key>.jsonl`` (+ COMET segments when present)."""
    hyps = out_dir / f"hyps.{key}.jsonl"
    comet = _comet(hyps)[0] if with_comet else None
    return Corpus(read_jsonl(hyps), key.rsplit(".", 1)[1].split("-")[1], comet=comet, lid=lid)


def score_dir(out_dir: Path, lid=None) -> dict[str, Any]:
    """Score every ``hyps.*.jsonl`` in ``out_dir``: ``{"sets": {...}, "errors": {...}}``."""
    sets, errors = {}, {}
    for hyps in sorted(out_dir.glob("hyps.*.jsonl")):
        key = hyps.name.removeprefix("hyps.").removesuffix(".jsonl")
        _, err = _comet(hyps)
        if err:
            errors[f"{key}/comet22"] = err
        sets[key] = summarize(corpus(out_dir, key, lid))
    if lid is None:
        errors["wrong_lang_rate"] = "OpenLID unavailable"
    return {"sets": sets, "errors": errors}


def flat(scores: dict[str, Any]) -> dict[str, dict[str, float]]:
    """``{SET.dir: {metric: score}}`` for W&B and printing."""
    return {k: {m: v["score"] for m, v in s.items() if isinstance(v, dict) and "score" in v}
            for k, s in scores.get("sets", {}).items()}


def size_check(dirs: dict[str, Path], full: str = "TG-10", cd10: str = "TG-10-CD10",
               base: str = "TG-00", eval_set: str = "FLORES_DEV") -> dict[str, Any]:
    """Apply the size-check rule to the decoded outputs in ``dirs`` (``{run_id: eval dir}``)."""
    comparisons: dict[str, Any] = {}
    cd10_beyond, full_beyond = [], []
    for d in DIRECTIONS:
        key = f"{eval_set}.{d}"
        corp = {r: corpus(p, key) for r, p in dirs.items()}
        comp = {}
        for r, c_r in corp.items():
            if r != full:
                comp[f"{r} vs {full}"] = compare(c_r, corp[full])
            if r != base and base in corp:
                comp[f"{r} vs {base}"] = compare(c_r, corp[base])
        comparisons[key] = comp
        c = comp[f"{cd10} vs {full}"]["chrf++"]
        cd10_beyond.append(c["beyond"] == 1)
        full_beyond.append(c["beyond"] == -1)
    if any(cd10_beyond):
        endpoint, rule = cd10, "CD10 beats the full run beyond the 95% interval (chrF++) in at least one direction"
    elif any(full_beyond):
        endpoint, rule = full, "the full run beats CD10 beyond the interval: full run"
    else:
        endpoint, rule = full, "the full run and CD10 are tied within the 95% interval: full run"
    return {"set": eval_set, "metric": "chrf++", "endpoint": endpoint, "rule": rule,
            "consider_ext": bool(any(full_beyond) and not any(cd10_beyond)),
            "candidates": sorted(dirs), "comparisons": comparisons}

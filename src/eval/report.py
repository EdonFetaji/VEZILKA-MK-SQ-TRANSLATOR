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

``scores.json`` also has ``terms`` (term success per term set, ``src.eval.terms``: counts only) and
``negation_markers``. The final report bootstraps ``N_BOOT_REPORT`` times, Gazette sets by document.

RL-base selection (:func:`select_best`, dev only): rank by mean chrF++ over FLORES_DEV + GAZ_DEV, both
directions. Every model tied with the leader (paired bootstrap of that mean, interval includes 0) is
decided by mean COMET-22 on the same sets. An arm must keep FLORES_DEV chrF++ ≥ TG-20 − 1.0 in each
direction (retention) to be eligible.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.eval.metrics import BOOT_SEED, N_BOOT, Corpus, boot_weights, compare, read_jsonl, summarize

DIRECTIONS = ("mk-sq", "sq-mk")
HEADLINE = ("chrf++", "bleu", "comet22", "copy_rate", "wrong_lang_rate", "len_drift", "number_fidelity",
            "negation_agree")
#: Selection sets (dev only) and the retention rule for the arms.
SELECT_SETS = ("FLORES_DEV", "GAZ_DEV")
RETENTION = {"set": "FLORES_DEV", "baseline": "TG-20", "points": 1.0}


def by_document(key: str) -> bool:
    """Gazette sets bootstrap by document (issue); FLORES and NTREX by sentence."""
    return key.startswith("GAZ_")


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


def score_dir(out_dir: Path, lid=None, n_boot: int = N_BOOT, lexicon: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score every ``hyps.*.jsonl`` in ``out_dir``: ``{"sets", "terms", "negation_markers", "errors"}``.

    ``lexicon`` (``terms.load_lexicon()``) adds term success; without it ``errors["terms"]`` says why.
    """
    from src.eval import terms

    sets, errors, rows = {}, {}, {}
    for hyps in sorted(out_dir.glob("hyps.*.jsonl")):
        key = hyps.name.removeprefix("hyps.").removesuffix(".jsonl")
        _, err = _comet(hyps)
        if err:
            errors[f"{key}/comet22"] = err
        rows[key] = read_jsonl(hyps)
        groups = [str(r.get("id")) for r in rows[key]] if by_document(key) else None
        sets[key] = summarize(corpus(out_dir, key, lid), n_boot, groups=groups)
    if lid is None:
        errors["wrong_lang_rate"] = "OpenLID unavailable"
    out = {"sets": sets, "terms": {}, "negation_markers": terms.NEG_MARKERS, "errors": errors}
    if lexicon is None:
        errors.setdefault("terms", "no lexicon (freeze V and the VERBIS / media-literacy data)")
    else:
        out["terms"] = terms.score_terms(rows, lexicon)
    return out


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


def _mean_chrf_delta(a: dict[str, Corpus], b: dict[str, Corpus], keys: list[str], n_boot: int,
                     seed: int = BOOT_SEED) -> dict[str, Any]:
    """Paired bootstrap of the mean chrF++ over ``keys`` (each set resampled on its own, Gazette by document)."""
    gens = [boot_weights(a[k].n, n_boot, seed + i, a[k].groups if by_document(k) else None)
            for i, k in enumerate(keys)]
    d = [np.mean([a[k].score("chrf++", w=w) - b[k].score("chrf++", w=w) for k, w in zip(keys, ws, strict=True)])
         for ws in zip(*gens, strict=True)]
    lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    delta = float(np.mean([a[k].score("chrf++") - b[k].score("chrf++") for k in keys]))
    return {"delta": round(delta, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "beyond": 1 if lo > 0 else -1 if hi < 0 else 0}


def select_best(dirs: dict[str, Path], arms: set[str], n_boot: int = N_BOOT) -> dict[str, Any]:
    """Pick the RL base among ``dirs`` (``{run_id: eval dir}``) on FLORES_DEV + GAZ_DEV only."""
    keys = [f"{s}.{d}" for s in SELECT_SETS for d in DIRECTIONS]
    corp, rows, missing = {}, {}, {}
    for rid, p in dirs.items():
        lack = [k for k in keys if not (p / f"hyps.{k}.jsonl").exists()]
        if lack:
            missing[rid] = lack
            continue
        corp[rid] = {}
        for k in keys:
            corp[rid][k] = c = corpus(p, k)
            c.groups = [str(r.get("id")) for r in read_jsonl(p / f"hyps.{k}.jsonl")]
        chrf = {k: c.score("chrf++") for k, c in corp[rid].items()}
        comet = {k: c.score("comet22") for k, c in corp[rid].items() if "comet22" in c.means}
        rows[rid] = {"chrf++": round(float(np.mean(list(chrf.values()))), 4),
                     "comet22": round(float(np.mean(list(comet.values()))), 4) if len(comet) == len(keys) else None,
                     "per_set": {k: {"chrf++": round(v, 4), "comet22": round(comet[k], 4) if k in comet else None}
                                 for k, v in chrf.items()}}
    base = RETENTION["baseline"]
    for rid, r in rows.items():
        if rid not in arms:
            r["retention"] = None
            continue
        if base not in rows:
            raise ValueError(f"retention needs {base}'s decoded {RETENTION['set']} outputs")
        per_dir = {}
        for d in DIRECTIONS:
            k = f"{RETENTION['set']}.{d}"
            floor = rows[base]["per_set"][k]["chrf++"] - RETENTION["points"]
            per_dir[d] = {"chrf++": r["per_set"][k]["chrf++"], "floor": round(floor, 4),
                          "ok": r["per_set"][k]["chrf++"] >= floor}
        r["retention"] = {"ok": all(v["ok"] for v in per_dir.values()), **per_dir}
    eligible = [rid for rid, r in rows.items() if r["retention"] is None or r["retention"]["ok"]]
    if not eligible:
        raise ValueError("no eligible model (all missing or failing retention)")
    leader = max(eligible, key=lambda r: rows[r]["chrf++"])
    tied = [leader]
    for rid in eligible:
        if rid != leader:
            rows[rid]["vs_leader"] = _mean_chrf_delta(corp[rid], corp[leader], keys, n_boot)
            if rows[rid]["vs_leader"]["beyond"] == 0:
                tied.append(rid)
    with_comet = all(rows[r]["comet22"] is not None for r in tied)
    if len(tied) > 1 and with_comet:
        best = max(tied, key=lambda r: (rows[r]["comet22"], rows[r]["chrf++"]))
        rule = "tied with the chrF++ leader (paired bootstrap): highest mean COMET-22"
    else:
        best = leader
        rule = ("highest mean chrF++ beyond the interval" if len(tied) == 1
                else "tied on chrF++ but COMET-22 missing for some: highest mean chrF++")
    ranking = sorted(rows, key=lambda r: (r in eligible, rows[r]["chrf++"]), reverse=True)
    return {"selected": best, "rule": rule, "leader_chrf++": leader, "tied": sorted(tied),
            "metric": "mean chrF++ over " + ", ".join(keys), "tiebreak": "mean COMET-22, same sets",
            "retention": RETENTION, "n_boot": n_boot, "eligible": eligible, "ranking": ranking,
            "models": rows, "missing": missing}

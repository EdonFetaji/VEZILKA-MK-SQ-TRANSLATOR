"""Scores for decoded outputs: BLEU, chrF++, COMET-22, copy rate, wrong-language rate, length ratios,
number fidelity and negation agreement (``src.eval.terms``).

Every metric gets a 95% bootstrap interval, and :func:`compare` gives paired-bootstrap differences
between two systems on the same segments (the size-check rule reads chrF++ from it). Resampling is over
segments, or over documents when ``groups`` (one ``doc_id`` per segment) is given: the final report
resamples Gazette sets by document and FLORES / NTREX by sentence, ``N_BOOT_REPORT`` times.
BLEU and chrF++ are re-aggregated from sacrebleu's per-sentence sufficient statistics, so each resample
is a true corpus score.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

N_BOOT = 1000  # size check
N_BOOT_REPORT = 10_000  # final report (every model's scores.json)
BOOT_SEED = 1
#: OpenLID (fastText) labels of the target language.
LID_MODEL = ("laurievb/OpenLID", "model.bin")
LID_LABEL = {"mk": {"mkd_Cyrl"}, "sq": {"als_Latn", "sqi_Latn"}}


def _norm(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Corpus:
    """Per-segment statistics of one system on one set/direction, ready for (paired) bootstrap.

    Rate metrics may be NaN on segments they do not apply to (number fidelity without numbers); they
    are averaged over the others.
    """

    def __init__(self, rows: list[dict[str, Any]], tgt: str, comet: list[float] | None = None, lid=None):
        from sacrebleu.metrics import BLEU, CHRF

        from src.eval.terms import negation_agree, number_fidelity

        self.n = len(rows)
        self.groups: list[str] | None = None  # doc_id per segment, for document-level resampling
        hyps = [r["hyp"] for r in rows]
        refs = [r["ref"] for r in rows]
        srcs = [r["src"] for r in rows]
        self.metrics = {"bleu": BLEU(), "chrf++": CHRF(word_order=2)}
        self.stats = {k: np.asarray(m._extract_corpus_statistics(hyps, [refs]), dtype=np.float64)
                      for k, m in self.metrics.items()}
        self.signatures = {k: str(m.get_signature()) for k, m in self.metrics.items()}
        self.means: dict[str, np.ndarray] = {
            "copy_rate": np.array([_norm(h) == _norm(s) for h, s in zip(hyps, srcs, strict=True)], float),
        }
        src_lang = "mk" if tgt == "sq" else "sq"
        nan = float("nan")
        for key, fn in (("number_fidelity", lambda s, h: number_fidelity(s, h)),
                        ("negation_agree", lambda s, h: negation_agree(s, h, src_lang, tgt))):
            vals = [fn(s, h) for s, h in zip(srcs, hyps, strict=True)]
            if any(v is not None for v in vals):
                self.means[key] = np.array([nan if v is None else v for v in vals], float)
        if comet is not None:
            if len(comet) != self.n:
                raise ValueError(f"comet segments {len(comet)} != {self.n} rows")
            self.means["comet22"] = np.asarray(comet, dtype=np.float64)
        if lid is not None:
            self.means["wrong_lang_rate"] = np.array([lid(h) not in LID_LABEL[tgt] for h in hyps], float)
        self.len_hyp = np.array([len(h) for h in hyps], float)
        self.len_ref = np.array([len(r) for r in refs], float)
        self.len_src = np.array([max(len(s), 1) for s in srcs], float)

    def score(self, key: str, idx: np.ndarray | None = None, w: np.ndarray | None = None) -> float:
        """Corpus score on all segments, on the resample ``idx``, or with segment counts ``w``."""
        if w is None:
            w = np.ones(self.n) if idx is None else np.bincount(idx, minlength=self.n).astype(float)
        if key in self.stats:
            return float(self.metrics[key]._compute_score_from_stats(w @ self.stats[key]).score)
        if key in self.means:
            m = self.means[key]
            ok = ~np.isnan(m)
            den = w[ok].sum()
            return float(w[ok] @ m[ok] / den) if den else float("nan")
        if key == "len_ratio_hyp_src":
            return float(w @ self.len_hyp / (w @ self.len_src))
        if key == "len_ratio_ref_src":
            return float(w @ self.len_ref / (w @ self.len_src))
        if key == "len_drift":  # hypothesis vs reference length, relative to the source (1.0 = no drift)
            return self.score("len_ratio_hyp_src", w=w) / self.score("len_ratio_ref_src", w=w)
        raise KeyError(key)

    @property
    def keys(self) -> list[str]:
        return [*self.stats, *self.means, "len_ratio_hyp_src", "len_ratio_ref_src", "len_drift"]


def boot_indices(n: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def boot_weights(n: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED, groups: list[str] | None = None):
    """Yield ``n_boot`` resamples as per-segment counts: segments drawn with replacement, or, with
    ``groups``, whole documents drawn with replacement (each draw counts every segment of it)."""
    if groups is None:
        for idx in boot_indices(n, n_boot, seed):
            yield np.bincount(idx, minlength=n).astype(float)
        return
    if len(groups) != n:
        raise ValueError(f"groups {len(groups)} != {n} segments")
    _, doc = np.unique(np.asarray(groups, dtype=object).astype(str), return_inverse=True)
    n_docs = int(doc.max()) + 1 if n else 0
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        picks = np.bincount(rng.integers(0, n_docs, size=n_docs), minlength=n_docs)
        yield picks[doc].astype(float)


def _ci(vals: list[float]) -> tuple[float, float]:
    """Percentile 95% interval, ignoring resamples where the metric is undefined (NaN)."""
    a = np.asarray(vals, float)
    a = a[~np.isnan(a)]
    if not len(a):
        return float("nan"), float("nan")
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def summarize(c: Corpus, n_boot: int = N_BOOT, seed: int = BOOT_SEED, groups: list[str] | None = None) -> dict[str, Any]:
    """``{metric: {"score", "ci95": [lo, hi]}}`` plus ``n``, the resampling unit and the sacrebleu signatures."""
    boots: dict[str, list[float]] = {k: [] for k in c.keys}
    for w in boot_weights(c.n, n_boot, seed, groups):
        for k in c.keys:
            boots[k].append(c.score(k, w=w))
    out: dict[str, Any] = {"n": c.n, "bootstrap": {"n_boot": n_boot, "unit": "document" if groups else "segment"}}
    for k in c.keys:
        lo, hi = _ci(boots[k])
        out[k] = {"score": round(c.score(k), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    out["signatures"] = c.signatures
    return out


def compare(a: Corpus, b: Corpus, keys: list[str] | None = None, n_boot: int = N_BOOT,
            seed: int = BOOT_SEED, groups: list[str] | None = None) -> dict[str, Any]:
    """Paired bootstrap of ``a - b`` on the same segments: ``{metric: {delta, ci95, beyond}}``.

    ``beyond`` is ``+1`` when the whole interval is above 0 (a better), ``-1`` below 0, ``0`` otherwise.
    """
    if a.n != b.n:
        raise ValueError(f"paired comparison needs the same segments ({a.n} vs {b.n})")
    keys = keys or [k for k in a.keys if k in b.keys]
    diffs: dict[str, list[float]] = {k: [] for k in keys}
    for w in boot_weights(a.n, n_boot, seed, groups):
        for k in keys:
            diffs[k].append(a.score(k, w=w) - b.score(k, w=w))
    out = {}
    for k in keys:
        lo, hi = _ci(diffs[k])
        out[k] = {"delta": round(a.score(k) - b.score(k), 4), "ci95": [round(lo, 4), round(hi, 4)],
                  "beyond": 1 if lo > 0 else -1 if hi < 0 else 0}
    return out


def load_lid():
    """OpenLID (fastText) → ``text -> label`` (``mkd_Cyrl`` …). Raises if the package or model is missing."""
    import fasttext
    from huggingface_hub import hf_hub_download

    model = fasttext.load_model(hf_hub_download(*LID_MODEL))

    def predict(text: str) -> str:
        labels, _ = model.predict(" ".join(str(text).split()) or " ", k=1)
        return labels[0].removeprefix("__label__")

    return predict

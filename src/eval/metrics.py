"""Scores for decoded outputs: BLEU, chrF++, COMET-22, copy rate, wrong-language rate, length ratios.

Every metric gets a 95% bootstrap interval over segments, and :func:`compare` gives paired-bootstrap
differences between two systems on the same segments (the size-check rule reads chrF++ from it).
BLEU and chrF++ are re-aggregated from sacrebleu's per-sentence sufficient statistics, so each resample
is a true corpus score.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

N_BOOT = 1000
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
    """Per-segment statistics of one system on one set/direction, ready for (paired) bootstrap."""

    def __init__(self, rows: list[dict[str, Any]], tgt: str, comet: list[float] | None = None, lid=None):
        from sacrebleu.metrics import BLEU, CHRF

        self.n = len(rows)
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
        if comet is not None:
            if len(comet) != self.n:
                raise ValueError(f"comet segments {len(comet)} != {self.n} rows")
            self.means["comet22"] = np.asarray(comet, dtype=np.float64)
        if lid is not None:
            self.means["wrong_lang_rate"] = np.array([lid(h) not in LID_LABEL[tgt] for h in hyps], float)
        self.len_hyp = np.array([len(h) for h in hyps], float)
        self.len_ref = np.array([len(r) for r in refs], float)
        self.len_src = np.array([max(len(s), 1) for s in srcs], float)

    def score(self, key: str, idx: np.ndarray | None = None) -> float:
        sel = slice(None) if idx is None else idx
        if key in self.stats:
            return float(self.metrics[key]._compute_score_from_stats(self.stats[key][sel].sum(0)).score)
        if key in self.means:
            return float(self.means[key][sel].mean())
        if key == "len_ratio_hyp_src":
            return float(self.len_hyp[sel].sum() / self.len_src[sel].sum())
        if key == "len_ratio_ref_src":
            return float(self.len_ref[sel].sum() / self.len_src[sel].sum())
        if key == "len_drift":  # hypothesis vs reference length, relative to the source (1.0 = no drift)
            return self.score("len_ratio_hyp_src", idx) / self.score("len_ratio_ref_src", idx)
        raise KeyError(key)

    @property
    def keys(self) -> list[str]:
        return [*self.stats, *self.means, "len_ratio_hyp_src", "len_ratio_ref_src", "len_drift"]


def boot_indices(n: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def summarize(c: Corpus, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, Any]:
    """``{metric: {"score", "ci95": [lo, hi]}}`` plus ``n`` and the sacrebleu signatures."""
    idx = boot_indices(c.n, n_boot, seed)
    out: dict[str, Any] = {"n": c.n}
    for k in c.keys:
        boots = np.array([c.score(k, i) for i in idx])
        out[k] = {"score": round(c.score(k), 4),
                  "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]}
    out["signatures"] = c.signatures
    return out


def compare(a: Corpus, b: Corpus, keys: list[str] | None = None, n_boot: int = N_BOOT,
            seed: int = BOOT_SEED) -> dict[str, Any]:
    """Paired bootstrap of ``a - b`` on the same segments: ``{metric: {delta, ci95, beyond}}``.

    ``beyond`` is ``+1`` when the whole interval is above 0 (a better), ``-1`` below 0, ``0`` otherwise.
    """
    if a.n != b.n:
        raise ValueError(f"paired comparison needs the same segments ({a.n} vs {b.n})")
    idx = boot_indices(a.n, n_boot, seed)
    out = {}
    for k in keys or [k for k in a.keys if k in b.keys]:
        d = np.array([a.score(k, i) - b.score(k, i) for i in idx])
        lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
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

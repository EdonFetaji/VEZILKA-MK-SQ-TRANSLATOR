"""Judge error spans: locate them in the translation, keep only errors both judges mark, turn them into
penalties (sentence total, or spread over tokens). Spec: research_plan/rl_notes/judge_prompt.md §3.

Penalty map: major 4, minor 1, minor punctuation 0.25. Omission (span "") is sentence-level, spread over
every token. A sentence's total is capped at 12.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

CATEGORIES = ("accuracy", "omission", "addition", "terminology", "grammar", "fluency", "punctuation", "number")
SEVERITIES = ("major", "minor")
MAX_ERRORS = 6
PENALTY_CAP = 12.0


def error_penalty(category: str, severity: str) -> float:
    if severity == "major":
        return 4.0
    return 0.25 if category == "punctuation" else 1.0


@dataclass(frozen=True)
class Located:
    """One error with its character offsets in the translation (``start == end == -1`` for omission)."""

    category: str
    severity: str
    start: int
    end: int

    @property
    def omission(self) -> bool:
        return self.start < 0

    @property
    def penalty(self) -> float:
        return error_penalty(self.category, self.severity)


def _normalised(text: str) -> tuple[str, list[int]]:
    """Casefolded text with whitespace runs collapsed to one space, and for each kept char its index in ``text``."""
    out, idx = [], []
    prev_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if prev_space or not out:
                continue
            out.append(" ")
            idx.append(i)
            prev_space = True
        else:
            out.append(ch.casefold() if len(ch.casefold()) == 1 else ch)
            idx.append(i)
            prev_space = False
    return "".join(out), idx


def locate(span: str, text: str) -> tuple[int, int] | None:
    """Char offsets of ``span`` in ``text``: exact (first occurrence), else whitespace/case-normalised; None if
    neither matches (a span-miss)."""
    if not span:
        return None
    i = text.find(span)
    if i >= 0:
        return i, i + len(span)
    ntext, idx = _normalised(text)
    nspan, _ = _normalised(span.strip())
    if not nspan:
        return None
    j = ntext.find(nspan)
    if j < 0:
        return None
    return idx[j], idx[j + len(nspan) - 1] + 1


def locate_all(errors: Sequence[dict[str, Any]], text: str) -> tuple[list[Located], int]:
    """Locate every error; returns (located errors, number of span-misses dropped)."""
    out, misses = [], 0
    for e in errors[:MAX_ERRORS]:
        cat, sev, span = e.get("category"), e.get("severity"), e.get("span", "")
        if cat not in CATEGORIES or sev not in SEVERITIES:
            continue
        if cat == "omission" or span == "":
            out.append(Located("omission" if cat == "omission" else cat, sev, -1, -1))
            continue
        loc = locate(span, text)
        if loc is None:
            misses += 1
            continue
        out.append(Located(cat, sev, *loc))
    return out, misses


def overlap_frac(a: Located, b: Located, denominator: str = "longer") -> float:
    """Shared characters over the longer span (default, conservative) or the shorter one (symmetric either way)."""
    inter = max(0, min(a.end, b.end) - max(a.start, b.start))
    la, lb = a.end - a.start, b.end - b.start
    den = max(la, lb) if denominator == "longer" else min(la, lb)
    return inter / den if den > 0 else 0.0


def _milder(a: Located, b: Located) -> tuple[str, str]:
    """(category, severity) with the smaller penalty of the two."""
    return min(((a.category, a.severity), (b.category, b.severity)), key=lambda cs: error_penalty(*cs))


def agree(a: Sequence[Located], b: Sequence[Located], min_overlap: float = 0.5,
          denominator: str = "longer") -> list[Located]:
    """Errors both judges mark: span overlap >= ``min_overlap`` (milder severity, the overlap as the span);
    omissions only if both report one (one kept, milder). Each error is matched at most once."""
    kept: list[Located] = []
    om_a = [e for e in a if e.omission]
    om_b = [e for e in b if e.omission]
    for x, y in zip(om_a, om_b, strict=False):
        cat, sev = _milder(x, y)
        kept.append(Located("omission", sev, -1, -1))
    used: set[int] = set()
    for x in (e for e in a if not e.omission):
        best, best_j = 0.0, -1
        for j, y in enumerate(b):
            if j in used or y.omission:
                continue
            f = overlap_frac(x, y, denominator)
            if f > best:
                best, best_j = f, j
        if best_j >= 0 and best >= min_overlap:
            y = b[best_j]
            used.add(best_j)
            cat, sev = _milder(x, y)
            kept.append(Located(cat, sev, max(x.start, y.start), min(x.end, y.end)))
    return kept


def agreement_rate(a: Sequence[Located], b: Sequence[Located], min_overlap: float = 0.5,
                   denominator: str = "longer") -> float:
    """How much two judges agree on one translation: matched errors / errors of the judge that marked more
    (both empty = 1.0)."""
    n = max(len(a), len(b))
    return 1.0 if n == 0 else len(agree(a, b, min_overlap, denominator)) / n


def sentence_penalty(errors: Sequence[Located], cap: float = PENALTY_CAP) -> float:
    return float(min(cap, sum(e.penalty for e in errors)))


def char_to_token_spans(offsets: Sequence[tuple[int, int]], start: int, end: int) -> list[int]:
    """Indices of tokens whose char offsets overlap [start, end) (tokens with empty offsets never match)."""
    return [i for i, (s, e) in enumerate(offsets) if e > s and s < end and e > start]


def token_penalties(errors: Sequence[Located], offsets: Sequence[tuple[int, int]],
                    cap: float = PENALTY_CAP) -> np.ndarray:
    """Per-token penalty: each error's penalty split evenly over the tokens overlapping its span; omissions over
    all tokens. Scaled down so the total is at most ``cap`` (the sentence-level cap)."""
    n = len(offsets)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    for e in errors:
        idx = list(range(n)) if e.omission else char_to_token_spans(offsets, e.start, e.end)
        if not idx:
            continue
        out[idx] += e.penalty / len(idx)
    total = out.sum()
    if total > cap:
        out *= cap / total
    return out

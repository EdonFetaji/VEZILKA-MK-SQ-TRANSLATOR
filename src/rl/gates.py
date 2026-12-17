"""Instant-fail checks run before any judge (plan §4.1).

A completion that fails a gate gets the group's floor reward and no judge call. The number check is a
penalty (not a fail) until calibrated on references; the language-ID gate is off until calibrated.
Truncated or looping completions are *penalised* here (gate fail), never masked.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.eval.metrics import LID_LABEL
from src.eval.terms import numbers

_WORD = re.compile(r"\w+", re.UNICODE)


def norm(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def letter_scripts(text: str) -> tuple[int, int]:
    """(Cyrillic letters, Latin letters) in ``text``."""
    cyr = lat = 0
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if name.startswith("CYRILLIC"):
            cyr += 1
        elif name.startswith("LATIN"):
            lat += 1
    return cyr, lat


def script_ok(text: str, tgt: str, min_share: float = 0.9) -> bool:
    """Macedonian must be Cyrillic, Albanian Latin: share of target-script letters >= ``min_share``."""
    cyr, lat = letter_scripts(text)
    total = cyr + lat
    if total == 0:
        return True  # numbers / punctuation only: judged by the other gates
    share = (cyr if tgt == "mk" else lat) / total
    return share >= min_share


def max_consecutive_repeat(words: Sequence[str], n: int) -> int:
    """Longest run of the same ``n``-gram repeated back to back (1 = no repetition)."""
    best = 1
    for start in range(n):
        run = 1
        prev = None
        for i in range(start, len(words) - n + 1, n):
            g = tuple(words[i:i + n])
            run = run + 1 if g == prev else 1
            prev = g
            best = max(best, run)
    return best


_FILL = re.compile(r"[.\-_·…=*~]{4,}")  # dot/dash leader lines ("........", "-----")
_NUMGROUP = re.compile(r"(?:\d+[.,/]?\s*){4,}")  # runs of numbers (tables, lists of article numbers)


def _loops(text: str) -> bool:
    words = _WORD.findall(text.casefold())
    if max_consecutive_repeat(words, 1) >= 4:
        return True
    if any(max_consecutive_repeat(words, n) >= 3 for n in range(2, 7)):
        return True
    if len(words) >= 20:
        grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
        if len(set(grams)) / len(grams) < 0.4:
            return True
    return bool(re.search(r"(.{10,}?)\1{3,}", text, flags=re.DOTALL))


def is_looping(text: str, src: str | None = None) -> bool:
    """Repetition loop: a word 4+ times back to back, a 2-6-gram 3+ times back to back, or (20+ words) fewer
    than 40% distinct 4-grams; also a character run of the same 10+ char chunk 4+ times.
    With ``src``: dot/dash fill lines and number groups are ignored when the source has them too, and a pattern the
    source itself repeats is not a loop of the translation."""
    if src is not None:
        if _FILL.search(src):
            text, src = _FILL.sub(" ", text), _FILL.sub(" ", src)
        if _NUMGROUP.search(src):
            text, src = _NUMGROUP.sub(" 0 ", text), _NUMGROUP.sub(" 0 ", src)
        if _loops(src):
            return False
    return _loops(text)


@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    number_mismatch: bool = False  # penalty (number_mode: penalty) when passed

    def as_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "reasons": self.reasons, "number_mismatch": self.number_mismatch}


def check(src: str, hyp: str, tgt: str, *, truncated: bool = False, lid: Callable[[str], str] | None = None,
          langid_mode: str = "off", langid_min_words: int = 5, number_mode: str = "penalty",
          length_ratio: Sequence[float] = (0.33, 3.0)) -> GateResult:
    """Run every gate on one completion. ``tgt`` is the target language (``mk``/``sq``)."""
    reasons: list[str] = []
    text = hyp.strip()
    if truncated:
        reasons.append("truncated")
    if not text:
        reasons.append("empty")
        return GateResult(False, reasons)
    if norm(text) == norm(src):
        reasons.append("copy")
    if not script_ok(text, tgt):
        reasons.append("script")
    lo, hi = length_ratio
    ratio = len(text) / max(len(src.strip()), 1)
    if len(src.strip()) >= 20 and not (lo <= ratio <= hi) or len(src.strip()) < 20 and len(text) > max(60, hi * len(src.strip())):
        reasons.append("length")
    if is_looping(text, src):
        reasons.append("repetition")
    if langid_mode == "gate" and lid is not None and len(_WORD.findall(text)) >= langid_min_words:
        if lid(text) not in LID_LABEL[tgt]:
            reasons.append("langid")
    mismatch = False
    if number_mode != "off":
        a, b = numbers(src), numbers(text)
        mismatch = bool(a or b) and a != b
        if mismatch and number_mode == "gate":
            reasons.append("numbers")
    return GateResult(not reasons, reasons, mismatch and number_mode == "penalty")


def is_truncated(completion_ids: Sequence[int] | None, stop_ids: set[int]) -> bool:
    """Truncated = the last token is not a stop token (TRL's own ``clipped_ratio`` rule: the model ran out of
    ``max_completion_length`` before ending its turn). An empty completion is not truncated (the empty gate
    catches it); ``None`` (ids unknown) is not truncated."""
    if not completion_ids:
        return False
    return int(list(completion_ids)[-1]) not in stop_ids

"""Term success, number fidelity and negation agreement for decoded outputs.

Term success (TSR) per term set and decoded set/direction:

* a source term occurs in a segment when its normalised tokens appear consecutively in the normalised
  source, each source token starting with the term token's stem (inflection-tolerant prefix match);
* the occurrence is correct when the hypothesis contains the target term the same way. A token's stem is
  its first ``max(4, len - 2)`` characters;
* ``tsr_all``: correct / occurrences; ``tsr_refconf``: the same over occurrences whose reference also
  contains the target (the reference confirms that rendering).

Term sets (``TERM_SETS``): TERM_LEG (V_TERM legal-administrative, on GAZ_TEST), TERM_NONLEG (V_TERM other
domains + media literacy, on GAZ_TEST, FLORES_DEVTEST, NTREX) and TERM_HOLDOUT (V_HOLDOUT concepts, same
sets). TERM_GEN (W_GEN / MUSE) waits for TG-36. Only counts and rates are returned: never term lists.

``number_fidelity``: the multiset of number tokens in the source equals the one in the hypothesis
(segments with a number on either side). ``negation_agree``: a negation marker (``NEG_MARKERS``) is
present in both the source and the hypothesis, or in neither (segments with a marker on either side).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from src.datasets.opus import norm

#: Negation markers per language (whole tokens; Albanian ``s'`` as a prefix, any apostrophe).
NEG_MARKERS = {"mk": ["не", "ни", "нема"], "sq": ["nuk", "s'", "mos", "jo"]}
TERM_SETS = {
    "TERM_LEG": ("GAZ_TEST",),
    "TERM_NONLEG": ("GAZ_TEST", "FLORES_DEVTEST", "NTREX"),
    "TERM_HOLDOUT": ("GAZ_TEST", "FLORES_DEVTEST", "NTREX"),
}
LEGAL_DOMAINS = ("legal_administrative",)
_WORD = re.compile(r"\w+")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_APOS = re.compile(r"[’ʼ`]")


def tokens(text: str) -> list[str]:
    return _WORD.findall(norm(text))


def stem(word: str) -> str:
    return word[: max(4, len(word) - 2)]


def numbers(text: str) -> Counter:
    return Counter(_NUM.findall(str(text)))


def has_negation(text: str, lang: str) -> bool:
    t = _APOS.sub("'", norm(text))
    words = set(_WORD.findall(t))
    for m in NEG_MARKERS[lang]:
        if m.endswith("'"):  # a prefix such as Albanian s'
            if re.search(r"(?<!\w)" + re.escape(m) + r"\w", t):
                return True
        elif m in words:
            return True
    return False


def number_fidelity(src: str, hyp: str) -> float | None:
    a, b = numbers(src), numbers(hyp)
    return None if not a and not b else float(a == b)


def negation_agree(src: str, hyp: str, src_lang: str, tgt_lang: str) -> float | None:
    a, b = has_negation(src, src_lang), has_negation(hyp, tgt_lang)
    return None if not a and not b else float(a == b)


def contains(sent: list[str], term: list[str]) -> bool:
    """``term`` tokens appear consecutively in ``sent``, each sentence token starting with the term's stem."""
    stems, k = [stem(w) for w in term], len(term)
    return any(all(sent[i + j].startswith(stems[j]) for j in range(k)) for i in range(len(sent) - k + 1))


class TermIndex:
    """Source-side index of (source term, target term) pairs, so a segment is checked against few terms."""

    def __init__(self, pairs: list[tuple[str, str]]) -> None:
        self.pairs: list[tuple[list[str], list[str]]] = []
        self.by_key: dict[str, list[int]] = {}
        for s, t in pairs:
            st, tt = tokens(s), tokens(t)
            if not st or not tt:
                continue
            self.by_key.setdefault(stem(st[0])[:4], []).append(len(self.pairs))
            self.pairs.append((st, tt))

    def __len__(self) -> int:
        return len(self.pairs)

    def found(self, src: str) -> list[int]:
        sent = tokens(src)
        cand = {j for w in sent for j in self.by_key.get(w[:4], ())}
        return sorted(j for j in cand if contains(sent, self.pairs[j][0]))


def term_success(rows: list[dict[str, Any]], index: TermIndex) -> dict[str, Any]:
    """Counts and TSR over ``rows`` (``src``, ``ref``, ``hyp``)."""
    occ = ok = rc_occ = rc_ok = 0
    for r in rows:
        found = index.found(r["src"])
        if not found:
            continue
        hyp, ref = tokens(r["hyp"]), tokens(r["ref"])
        for j in found:
            tgt = index.pairs[j][1]
            hit = contains(hyp, tgt)
            occ, ok = occ + 1, ok + hit
            if contains(ref, tgt):
                rc_occ, rc_ok = rc_occ + 1, rc_ok + hit
    return {"terms": len(index), "segments": len(rows), "occurrences": occ, "correct": ok,
            "tsr_all": round(ok / occ, 4) if occ else None, "refconf_occurrences": rc_occ,
            "refconf_correct": rc_ok, "tsr_refconf": round(rc_ok / rc_occ, 4) if rc_occ else None}


def load_lexicon(seed: int = 1) -> dict[str, list[dict[str, str]]]:
    """``{TERM_SET: [{mk, sq}]}`` from VERBIS + media literacy (needs ``freeze V``). Kept in memory only."""
    from src.pipeline.registry import get_loader

    out: dict[str, list[dict[str, str]]] = {k: [] for k in TERM_SETS}
    for name in ("verbis", "media_literacy"):
        loader = get_loader(name)()
        ds = loader.load("train")
        for key, rule in (("train", "exclude"), ("TERM_HOLDOUT", "only")):
            sel = loader.select(ds, **{rule: "V_HOLDOUT", "seed": seed})
            for mk, sq, dom in zip(sel["mk_term"], sel["sq_term"], sel["domain"], strict=True):
                if key == "TERM_HOLDOUT":
                    out[key].append({"mk": mk, "sq": sq})
                else:
                    out["TERM_LEG" if dom in LEGAL_DOMAINS else "TERM_NONLEG"].append({"mk": mk, "sq": sq})
    return out


def score_terms(sets: dict[str, list[dict[str, Any]]], lexicon: dict[str, list[dict[str, str]]]) -> dict[str, Any]:
    """``{"<TERM_SET>.<SET>.<dir>": counts}`` for every decoded ``"<SET>.<dir>"`` a term set applies to."""
    out: dict[str, Any] = {}
    for term_set, applies in TERM_SETS.items():
        entries = lexicon.get(term_set) or []
        indexes: dict[str, TermIndex] = {}
        for key, rows in sets.items():
            name, direction = key.rsplit(".", 1)
            if name not in applies:
                continue
            src, tgt = direction.split("-")
            if direction not in indexes:
                indexes[direction] = TermIndex([(e[src], e[tgt]) for e in entries])
            out[f"{term_set}.{key}"] = term_success(rows, indexes[direction])
    return out

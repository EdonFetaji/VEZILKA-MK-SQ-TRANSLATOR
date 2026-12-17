"""src/rl/spans.py: locating spans, two-judge agreement, penalties, char -> token mapping."""

from __future__ import annotations

import numpy as np
import pytest

from src.rl import spans as S

T = "Ky ligj hyn në fuqi ditën e pestë nga dita e botimit."


def test_locate_exact_then_normalised_then_miss():
    assert S.locate("ditën e pestë", T) == (T.index("ditën"), T.index("ditën") + len("ditën e pestë"))
    s, e = S.locate("DITËN   e  pestë", T)  # case + whitespace differ
    assert T[s:e] == "ditën e pestë"
    assert S.locate("ditën e gjashtë", T) is None
    assert S.locate("", T) is None


def test_locate_first_occurrence():
    assert S.locate("e", "e dita e") == (0, 1)


def test_locate_all_counts_misses_and_drops_invalid():
    errs = [{"span": "ditën e pestë", "category": "number", "severity": "major"},
            {"span": "nope", "category": "grammar", "severity": "minor"},
            {"span": "", "category": "omission", "severity": "major"},
            {"span": "x", "category": "style", "severity": "minor"}]
    loc, misses = S.locate_all(errs, T)
    assert misses == 1 and len(loc) == 2 and loc[1].omission


def test_penalty_map_and_cap():
    assert S.error_penalty("accuracy", "major") == 4
    assert S.error_penalty("grammar", "minor") == 1
    assert S.error_penalty("punctuation", "minor") == 0.25
    assert S.error_penalty("punctuation", "major") == 4
    many = [S.Located("accuracy", "major", 0, 2)] * 5
    assert S.sentence_penalty(many) == 12.0


def test_agree_overlap_milder_severity_and_omission():
    a = [S.Located("number", "major", 20, 33), S.Located("omission", "major", -1, -1),
         S.Located("grammar", "minor", 0, 2)]
    b = [S.Located("accuracy", "minor", 22, 33), S.Located("omission", "minor", -1, -1)]
    kept = S.agree(a, b)
    assert S.Located("omission", "minor", -1, -1) in kept  # both reported one: milder
    span = [k for k in kept if not k.omission]
    assert span == [S.Located("accuracy", "minor", 22, 33)]  # overlap 11/13 >= 0.5; milder; overlap region
    assert len(kept) == 2  # the grammar error only judge a marked is dropped


def test_agree_needs_half_overlap_and_omission_from_both():
    a = [S.Located("grammar", "minor", 0, 10)]
    b = [S.Located("grammar", "minor", 6, 16)]  # 4/10 overlap
    assert S.agree(a, b) == []
    assert S.agree([S.Located("omission", "major", -1, -1)], []) == []


def test_agreement_rate():
    a = [S.Located("grammar", "minor", 0, 10)]
    assert S.agreement_rate([], []) == 1.0
    assert S.agreement_rate(a, a) == 1.0
    assert S.agreement_rate(a, []) == 0.0


def test_char_to_token_spans():
    # tokens: "Ky"(0,2) " ligj"(2,7) " hyn"(7,11) special (0,0)
    offsets = [(0, 2), (2, 7), (7, 11), (0, 0)]
    assert S.char_to_token_spans(offsets, 3, 7) == [1]
    assert S.char_to_token_spans(offsets, 1, 9) == [0, 1, 2]
    assert S.char_to_token_spans(offsets, 11, 20) == []


def test_token_penalties_split_and_cap():
    offsets = [(0, 2), (2, 7), (7, 11), (11, 15)]
    e = S.Located("grammar", "minor", 2, 11)  # covers tokens 1 and 2
    p = S.token_penalties([e], offsets)
    assert p.tolist() == [0.0, 0.5, 0.5, 0.0]
    om = S.Located("omission", "major", -1, -1)
    assert np.allclose(S.token_penalties([om], offsets), [1.0] * 4)
    big = [S.Located("accuracy", "major", 0, 15)] * 5  # 20 > cap 12
    assert S.token_penalties(big, offsets).sum() == pytest.approx(12.0)


def test_token_penalties_with_a_real_fast_tokenizer_offsets():
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0, "ky": 1, "ligj": 2, "hyn": 3},
                                                           unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    enc = tok.encode("ky ligj hyn")
    loc = S.locate("ligj", "ky ligj hyn")
    assert S.char_to_token_spans(enc.offsets, *loc) == [1]


def test_overlap_denominator_longer_vs_shorter():
    a = [S.Located("grammar", "minor", 0, 4)]  # 4 chars, fully inside b
    b = [S.Located("grammar", "minor", 0, 10)]
    assert S.agree(a, b) == []  # 4/10 against the longer span
    assert S.agree(a, b, denominator="shorter") == [S.Located("grammar", "minor", 0, 4)]  # 4/4

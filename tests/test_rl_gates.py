"""src/rl/gates.py: script, LangID (>=5 words), numbers, empty, length, repetition, copy, truncation."""

from __future__ import annotations

from src.rl import gates as G

MK = "Овој закон влегува во сила осмиот ден од денот на објавувањето."
SQ = "Ky ligj hyn në fuqi ditën e tetë nga dita e botimit."


def test_clean_translation_passes():
    r = G.check(MK, SQ, "sq")
    assert r.passed and r.reasons == [] and not r.number_mismatch


def test_script_gate_both_directions():
    assert "script" in G.check(MK, "Овој закон влегува во сила.", "sq").reasons  # Cyrillic for Albanian
    assert "script" in G.check(SQ, "Ovoj zakon vleguva vo sila osmiot den.", "mk").reasons  # Latin for Macedonian
    assert G.check(SQ, MK, "mk").passed
    assert G.script_ok("2024/15", "mk")  # digits only: no letters, left to the other gates


def test_copy_of_source_fails():
    assert "copy" in G.check(SQ, "  ky ligj hyn në fuqi ditën e tetë nga dita e botimit. ", "sq").reasons


def test_empty_fails():
    r = G.check(MK, "   ", "sq")
    assert not r.passed and r.reasons == ["empty"]


def test_length_gate():
    assert "length" in G.check(MK, "Ky ligj.", "sq").reasons  # far too short
    assert "length" in G.check(MK, SQ * 5, "sq").reasons  # far too long
    assert G.check("Член 5", "Neni 5", "sq").passed  # short source: absolute rule


def test_repetition_loops():
    assert G.is_looping("ligji ligji ligji ligji hyn")  # one word 4x
    assert G.is_looping("hyn në fuqi hyn në fuqi hyn në fuqi")  # 3-gram 3x
    assert G.is_looping("abcdefghijk" * 5)  # character loop
    assert not G.is_looping(SQ)
    assert "repetition" in G.check(MK, SQ + " " + "dhe ligji " * 6, "sq").reasons


def test_numbers_penalty_vs_gate():
    src = "Член 15 од Законот од 2019 година."
    bad = "Neni 16 i Ligjit të vitit 2019."
    good = "Neni 15 i Ligjit të vitit 2019."
    r = G.check(src, bad, "sq", number_mode="penalty")
    assert r.passed and r.number_mismatch
    r = G.check(src, bad, "sq", number_mode="gate")
    assert not r.passed and "numbers" in r.reasons
    assert not G.check(src, good, "sq").number_mismatch
    assert not G.check(src, bad, "sq", number_mode="off").number_mismatch


def test_langid_gate_only_from_five_words_and_only_when_on():
    lid = lambda text: "srp_Cyrl"
    long_mk = "Овој закон влегува во сила денес."
    assert "langid" in G.check(SQ, long_mk, "mk", lid=lid, langid_mode="gate").reasons
    assert G.check("Член 5.", "Член пет.", "mk", lid=lid, langid_mode="gate").passed  # < 5 words
    assert G.check(SQ, long_mk, "mk", lid=lid, langid_mode="off").passed  # off by default
    ok_lid = lambda text: "mkd_Cyrl"
    assert G.check(SQ, long_mk, "mk", lid=ok_lid, langid_mode="gate").passed


def test_truncated_is_penalised_not_masked():
    stop = {1, 106}
    assert G.is_truncated([5, 6, 7], stop)
    assert not G.is_truncated([5, 6, 106], stop)
    assert not G.is_truncated([], stop) and not G.is_truncated(None, stop)
    r = G.check(MK, SQ, "sq", truncated=True)
    assert not r.passed and "truncated" in r.reasons

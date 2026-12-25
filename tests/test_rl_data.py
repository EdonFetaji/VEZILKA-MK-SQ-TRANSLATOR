"""src/rl/data.py (decontamination, hold-out, filters, directions), sample.py (variance filter), pairs.py."""

from __future__ import annotations

import json

from src.rl.data import Decontaminator, build, ngrams
from src.rl.pairs import build_pairs, pick_pair
from src.rl.sample import cap_by_domain, keep_group

EVAL = ["Владата на Република Северна Македонија на седницата одржана на 12 март донесе одлука за измена.",
        "Kjo është një fjali e shkurtër."]
DCFG = {"holdout_issues": 1, "legal_rows": 100, "general_rows": 100, "legal_mk_sq_share": 0.65,
        "general_mk_sq_share": 0.5, "general_sources": ["SETIMES", "TED2020"], "include_qed": False,
        "min_src_words": 5, "max_src_tokens": 140, "decontam_ngram": 8, "ref_filter": None}


def wc(t):
    return len(t.split())


def legal_row(i, issue, sl="L_ARMS", hq=True, seg="plain_text", mk=None, **meta):
    mk = mk or f"Ова е правна реченица број {i} за тестирање на филтерот денес."
    return {"mk": mk, "sq": f"Kjo është fjalia juridike numër {i} për testimin e filtrit sot.", "doc_id": issue,
            "slice": sl, "meta": json.dumps({"is_high_quality": hq, "segment_type": seg, **meta})}


def test_ngram_decontamination():
    d = Decontaminator(EVAL, 8)
    # shares an 8-word run with the first eval sentence, embedded in a longer sentence
    assert d.hit("Денес Владата на Република Северна Македонија на седницата одржана на 12 март нешто друго")
    assert d.hit("  kjo ËSHTË një fjali e shkurtër. ")  # exact (normalised) match of a short sentence
    assert not d.hit("Владата на Република Северна Македонија донесе нов закон за даноците годинава")  # 6-gram only
    assert len(ngrams("a b c d e f g h i", 8)) == 2


def test_build_filters_holdout_decontam_and_directions():
    legal = [legal_row(i, f"A{i % 5}") for i in range(40)]
    legal += [legal_row(100 + i, f"F{i % 4}", sl="L_FRESH") for i in range(40)]
    legal += [legal_row(200, "A1", hq=False), legal_row(201, "A1", seg="title"),
              legal_row(202, "A1", mk="Кратко."), legal_row(203, "A1", mk="Денес " + EVAL[0])]
    general = [{"mk": f"Општа реченица број {i} за весникот и вестите денеска.", "sq": f"Fjali e përgjithshme numër {i} për gazetën dhe lajmet sot.",
                "doc_id": f"g{i}", "source_id": "SETIMES" if i % 2 else "QED"} for i in range(40)]
    cands, hold, stats = build(DCFG, legal, general, EVAL, n_tokens=wc, seed=1, log=lambda *_: None)
    held_issue = {h["doc_id"] for h in hold}
    assert len(held_issue) == 1 and next(iter(held_issue)).startswith("F")
    assert len(hold) == 10  # the 10 rows of the one held-out L_FRESH issue
    assert not any(c["doc_id"] in held_issue for c in cands)  # never trained on
    d = stats["legal_drops"]
    assert d["not_hq"] == 1 and d["title"] == 1 and d["length"] == 1 and d["contaminated"] == 1
    assert stats["general_drops"]["source"] == 20  # QED excluded by default
    legal_c = [c for c in cands if c["domain"] == "legal"]
    assert len(legal_c) == 70 and sum(c["direction"] == "mk-sq" for c in legal_c) == round(70 * 0.65)
    gen_c = [c for c in cands if c["domain"] == "general"]
    assert len(gen_c) == 20 and sum(c["direction"] == "mk-sq" for c in gen_c) == 10
    for c in cands:  # src/ref follow the direction
        assert (c["src"].startswith(("Ова", "Општа")) if c["direction"] == "mk-sq" else c["src"].startswith(("Kjo", "Fjali")))
    again, _, _ = build(DCFG, legal, general, EVAL, n_tokens=wc, seed=1, log=lambda *_: None)
    assert again == cands  # seeded


def test_qed_flag_and_token_cap():
    general = [{"mk": "Една реченица од QED корпусот за тест денес.", "sq": "Një fjali nga korpusi QED për test sot.",
                "doc_id": "q", "source_id": "QED"}]
    c, _, _ = build({**DCFG, "include_qed": True}, [], general, [], n_tokens=wc, log=lambda *_: None)
    assert len(c) == 1
    c, _, s = build({**DCFG, "include_qed": True, "max_src_tokens": 5}, [], general, [], n_tokens=wc,
                    log=lambda *_: None)
    assert c == [] and s["general_drops"]["length"] == 1


def test_ref_filter_drops_worst():
    legal = [legal_row(i, f"A{i}", cometkiwi22=i / 10) for i in range(10)]
    cfg = {**DCFG, "ref_filter": {"column": "cometkiwi22", "higher_is_better": True, "drop_worst_frac": 0.2}}
    c, _, s = build(cfg, legal, [], [], n_tokens=wc, log=lambda *_: None)
    assert s["legal_drops"]["ref_filter"] == 2 and len(c) == 8


def S(passed=True, chrf=None, mx=None):
    return {"passed": passed, "chrf": chrf, "metricx": mx}


def test_variance_filter():
    assert keep_group([S(chrf=60), S(chrf=70)], 3.0, 1.0)
    assert not keep_group([S(chrf=60, mx=3), S(chrf=61, mx=3.2)], 3.0, 1.0)
    assert keep_group([S(chrf=60, mx=3), S(chrf=61, mx=5)], 3.0, 1.0)
    assert keep_group([S(chrf=60), S(passed=False)], 3.0, 1.0)  # mixed pass/fail
    assert not keep_group([S(passed=False), S(passed=False)], 3.0, 1.0)


def test_cap_by_domain():
    rows = [{"domain": "legal", "i": i} for i in range(30)] + [{"domain": "general", "i": i} for i in range(30)]
    out = cap_by_domain(rows, 30, {"legal": 2 / 3, "general": 1 / 3}, 1)
    assert sum(r["domain"] == "legal" for r in out) == 20 and len(out) == 30


def test_arpo_pairs():
    sig = [S(chrf=80), S(chrf=50), S(passed=False), S(chrf=79)]
    row = {"id": "x", "domain": "legal", "direction": "mk-sq", "src": "s", "ref": "r",
           "hyps": ["best", "mid", "broken", "almost"], "rewards": [1.5, -0.5, -2.0, 1.4], "signals": sig}
    assert pick_pair(row, 0.5, 2.0) == (0, 2)  # rejected = lowest reward (the gated one)
    flat = {**row, "rewards": [0.1, 0.0, 0.05, 0.08], "signals": [S(chrf=60)] * 4, "hyps": ["a", "b", "c", "d"]}
    assert pick_pair(flat, 0.5, 2.0) is None  # barely differ
    none_pass = {**row, "signals": [S(passed=False)] * 4}
    assert pick_pair(none_pass, 0.5, 2.0) is None
    same = {**row, "hyps": ["x", "y", "x ", "z"]}
    assert pick_pair(same, 0.5, 2.0) is None  # best and worst are the same text
    pairs, stats = build_pairs([row, flat], {"min_reward_gap": 0.5, "min_chrf_gap": 2.0})
    assert stats == {"sources": 2, "pairs": 1, "skipped": 1}
    assert pairs[0]["chosen"] == "best" and pairs[0]["rejected"] == "broken"


# ── garble filter (PDF-extraction debris) ──────────────────────────────────────────────────────────────────────────
GARBAGE = [
    "(2) Kë hilli i ë i dhë ë ë bëh 11 ë ë",
    "tarifa mesatare minimale 26,81 den/m³; if k i l 26 95",
    "\"B i i ë d j ë ë f j dhj",
    "pas pë q t të tua ga o s o ;",
    "o eve g e s o . (4) Të gjitha të dhënat ruhen në arkivin e komunës.",
    "Komisioni formohet nga revizori kryesor shtetëror sipas nevojës. (3) K i i i ë bëh j ë ë ë ë ilë",
    "Се ревидираат условите за техничка исправност на возилата. (2) И ј Р б М",
    "1. Revokohet leja për punë e agjentes së investimeve nga Makedonska Kamenicë. j l f hih",
]
CLEAN = [
    "Në nenin 9-а, në paragrafin 1 shtohet nënparagraf i ri 1, si më poshtë:",
    "Ky ligj hyn në fuqi në ditën e tetë nga dita e botimit në “Gazetën Zyrtare të Republikës së Maqedonisë”.",
    "Që të mos i jepet e drejta, ai duhet të paraqesë kërkesë me shkrim në afat prej 15 ditësh.",
    "Во член 5 став 1 точка а) по зборот „и“ се додаваат зборовите „на РМ и ЕУ“.",
    "Ако не се исполнети условите од ставот 2 на овој член, барањето ќе се одбие со решение.",
    "KSTAR KSG-250UH, 250 kW, трифазен, 5 инвертори со моќност од 250 kW во член II став IV",
    "Pas nenit 5 shtohen gjashtë nene të reja 5-а, 5-b, 5-v, 5- g, 5-d dhe 5-gj, si vijojnë:",
    "Me këtë rregullore përcaktohen kushtet që duhet t'i plotësojë personi i cili do të jetë i punësuar.",
]


def test_garbled_flags_pdf_debris():
    from src.rl.data import garbled

    for t in GARBAGE:
        assert garbled(t), t


def test_garbled_keeps_clean_legal_text_with_short_words():
    from src.rl.data import garbled

    for t in CLEAN:
        assert not garbled(t), t


def test_build_drops_garbled_rows_and_holdout_with_the_knob():
    good_sq = "Kjo është fjalia juridike numër {i} për testimin e filtrit sot."
    legal = [legal_row(i, f"A{i % 5}") for i in range(20)]
    legal += [legal_row(100 + i, "F0", sl="L_FRESH") for i in range(6)]  # holdout_issues 1 -> F0 held out
    bad = [legal_row(300 + i, f"A{i % 5}") for i in range(5)] + [legal_row(400, "F0", sl="L_FRESH")]
    for i, r in enumerate(bad):
        r["sq"] = good_sq.format(i=300 + i) + " K i i i ë bëh j ë ë ë ë ilë"
    general = [{"mk": f"Општа реченица број {i} за весникот и вестите денеска.",
                "sq": f"Fjali e përgjithshme numër {i} për gazetën dhe lajmet sot." + (" o s o ë j ë" if i < 3 else ""),
                "doc_id": f"g{i}", "source_id": "SETIMES"} for i in range(10)]
    on = {**DCFG, "garble_filter": {"enabled": True, "min_run": 4}}
    cands, hold, stats = build(on, legal + bad, general, [], n_tokens=wc, seed=1, log=lambda *_: None)
    assert stats["legal_drops"]["garbled"] == 5 and stats["general_drops"]["garbled"] == 3
    assert stats["holdout_drops"]["garbled"] == 1 and len(hold) == 6
    assert not any("bëh" in c["src"] + c["ref"] or "o s o" in c["src"] + c["ref"] for c in cands)
    _, hold_off, stats_off = build(DCFG, legal + bad, general, [], n_tokens=wc, seed=1, log=lambda *_: None)
    assert stats_off["legal_drops"]["garbled"] == 0 and len(hold_off) == 7  # knob off: nothing dropped

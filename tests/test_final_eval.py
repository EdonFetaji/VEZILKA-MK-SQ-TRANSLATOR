"""Final evaluation: term success, number fidelity, negation, document-level bootstrap, select-best,
eval-all and the new decoded sets. Every term here is made up."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pytest
from test_eval import REF, degrade, rows, write

from src.eval import metrics, report, terms
from src.pipeline import hub

# ── term success, numbers, negation ───────────────────────────────────────────

LEX = {"TERM_LEG": [{"mk": "фиктивна постапка", "sq": "procedurë fiktive"}, {"mk": "измислица", "sq": "trillim"}],
       "TERM_NONLEG": [{"mk": "лажнина", "sq": "gënjeshtër"}], "TERM_HOLDOUT": []}


def term_rows():
    return [
        # inflected source and target (stems: first max(4, len-2) characters); reference confirms
        {"src": "Фиктивните постапки се долги.", "ref": "Procedurat fiktive janë të gjata.",
         "hyp": "Procedurat fiktive zgjasin.", "id": "d1"},
        # term found; hypothesis misses it; reference uses another word (not reference-confirmed)
        {"src": "Тоа е измислица.", "ref": "Kjo është sajesë.", "hyp": "Kjo është sajesë.", "id": "d1"},
        # term found, hypothesis has it, reference does not
        {"src": "Голема измислица.", "ref": "Sajesë e madhe.", "hyp": "Trillimi i madh.", "id": "d2"},
        {"src": "Ништо.", "ref": "Asgjë.", "hyp": "Asgjë.", "id": "d3"},
    ]


def test_term_success_inflected_and_refconf():
    idx = terms.TermIndex([(e["mk"], e["sq"]) for e in LEX["TERM_LEG"]])
    res = terms.term_success(term_rows(), idx)
    assert res["occurrences"] == 3 and res["correct"] == 2 and res["tsr_all"] == pytest.approx(2 / 3, abs=1e-4)
    assert res["refconf_occurrences"] == 1 and res["tsr_refconf"] == 1.0
    out = terms.score_terms({"GAZ_TEST.mk-sq": term_rows(), "FLORES_DEV.mk-sq": term_rows()}, LEX)
    assert set(out) == {"TERM_LEG.GAZ_TEST.mk-sq", "TERM_NONLEG.GAZ_TEST.mk-sq", "TERM_HOLDOUT.GAZ_TEST.mk-sq"}
    assert out["TERM_NONLEG.GAZ_TEST.mk-sq"]["occurrences"] == 0 and out["TERM_HOLDOUT.GAZ_TEST.mk-sq"]["terms"] == 0
    assert "фиктив" not in json.dumps(out, ensure_ascii=False)  # counts only


def test_number_fidelity_and_negation():
    assert terms.number_fidelity("Член 5, став 2.", "Neni 5, paragrafi 2.") == 1.0
    assert terms.number_fidelity("Член 5, став 2.", "Neni 5, paragrafi 3.") == 0.0
    assert terms.number_fidelity("Без бројки.", "Pa numra.") is None
    assert terms.negation_agree("Тој не дојде.", "Ai nuk erdhi.", "mk", "sq") == 1.0
    assert terms.negation_agree("Тој не дојде.", "Ai erdhi.", "mk", "sq") == 0.0
    assert terms.negation_agree("Тој дојде.", "Ai s’erdhi.", "mk", "sq") == 0.0  # s' prefix, curly apostrophe
    assert terms.negation_agree("Тој дојде.", "Ai erdhi.", "mk", "sq") is None
    c = metrics.Corpus([{"src": "5 не", "ref": "5 nuk", "hyp": "5 nuk"}, {"src": "a", "ref": "b", "hyp": "b"},
                        {"src": "7", "ref": "7", "hyp": "8"}], "sq")
    assert c.score("number_fidelity") == pytest.approx(0.5) and c.score("negation_agree") == 1.0


# ── document-level bootstrap ──────────────────────────────────────────────────


def test_document_bootstrap():
    groups = ["a"] * 5 + ["b"] * 3 + ["c"] * 2
    ws = list(metrics.boot_weights(10, 50, seed=1, groups=groups))
    for w in ws:  # whole documents: one weight per document, sizes add up
        assert len(set(w[:5])) == 1 and len(set(w[5:8])) == 1 and len(set(w[8:])) == 1
        assert w[0] + w[5] + w[8] == 3  # three documents drawn
    again = list(metrics.boot_weights(10, 50, seed=1, groups=groups))
    assert all((a == b).all() for a, b in zip(ws, again, strict=True))
    c = metrics.Corpus(rows(degrade(2)), "sq")
    seg = metrics.summarize(c, n_boot=200)
    docs = metrics.summarize(c, n_boot=200, groups=[str(i // 8) for i in range(c.n)])
    assert docs["bootstrap"]["unit"] == "document" and seg["bootstrap"]["unit"] == "segment"
    assert docs["chrf++"]["score"] == seg["chrf++"]["score"]
    lo, hi = docs["chrf++"]["ci95"]
    assert lo <= docs["chrf++"]["score"] <= hi
    idx = metrics.boot_indices(c.n, 1)[0]  # the index path still matches the weight path
    assert c.score("bleu", idx) == pytest.approx(c.score("bleu", w=np.bincount(idx, minlength=c.n).astype(float)))


def test_score_dir_gazette_by_document_and_terms(tmp_path):
    write(tmp_path, "GAZ_TEST.mk-sq", degrade(2))
    write(tmp_path, "NTREX.mk-sq", degrade(2))
    s = report.score_dir(tmp_path, n_boot=50, lexicon=LEX)
    assert s["sets"]["GAZ_TEST.mk-sq"]["bootstrap"]["unit"] == "document"
    assert s["sets"]["NTREX.mk-sq"]["bootstrap"]["unit"] == "segment"
    assert "TERM_LEG.GAZ_TEST.mk-sq" in s["terms"] and s["negation_markers"]["sq"]
    assert "terms" in report.score_dir(tmp_path, n_boot=10)["errors"]


# ── select-best ───────────────────────────────────────────────────────────────


def models(tmp_path):
    good, bad, n = degrade(0), degrade(1), len(REF)  # bad: every segment degraded
    spec = {  # run: (FLORES_DEV hyps, GAZ_DEV hyps, COMET)
        "TG-10": (degrade(2), degrade(1), 0.70),
        "TG-20": (good, bad, 0.80),
        "TG-31-s1": (degrade(4), good, 0.95),  # best mean, but loses > 1 chrF++ on FLORES_DEV: ineligible
        "TG-32-s1": (good, degrade(2), 0.81),
        "TG-33-s1": (good, degrade(2), 0.85),  # tied with TG-32 on chrF++: COMET decides
    }
    dirs = {}
    for rid, (flores, gaz, comet) in spec.items():
        dirs[rid] = tmp_path / rid / "eval" / "final"
        for d in report.DIRECTIONS:
            write(dirs[rid], f"FLORES_DEV.{d}", flores, comet=[comet] * n)
            write(dirs[rid], f"GAZ_DEV.{d}", gaz, comet=[comet] * n)
    return dirs


def test_select_best_ranking_and_retention(tmp_path):
    dirs = models(tmp_path)
    res = report.select_best(dirs, arms={"TG-31-s1", "TG-32-s1", "TG-33-s1"}, n_boot=200)
    m = res["models"]
    assert m["TG-31-s1"]["retention"]["ok"] is False and "TG-31-s1" not in res["eligible"]
    assert m["TG-32-s1"]["retention"]["ok"] and m["TG-20"]["retention"] is None
    assert m["TG-31-s1"]["chrf++"] > m["TG-33-s1"]["chrf++"]  # would win without the retention rule
    assert {"TG-32-s1", "TG-33-s1"} <= set(res["tied"])
    assert res["selected"] == "TG-33-s1" and "COMET" in res["rule"]
    assert res["ranking"][-1] == "TG-31-s1"


def test_cmd_select_best_and_eval_all(tmp_path, monkeypatch, capsys):
    import training_pipeline as tp

    monkeypatch.setattr(hub, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(metrics, "N_BOOT_REPORT", 100)
    for rid, d in models(tmp_path).items():
        (d / "scores.json").write_text(json.dumps({**report.score_dir(d, n_boot=10), "run_id": rid}))
    called = []
    monkeypatch.setattr(tp, "cmd_eval", lambda ns: called.append((ns.run, ns.force)) or 0)
    assert tp.cmd_eval_all(argparse.Namespace(force=False)) == 0
    assert [r for r, _ in called] == list(tp.EVAL_ALL) and all(f for _, f in called)  # every set missing
    sel = json.loads((tmp_path / "final_selection.json").read_text())
    assert sel["selected"] == "TG-33-s1" and "TG-00" not in sel["models"]
    assert "selected RL base: TG-33-s1" in capsys.readouterr().out


# ── decode smoke with the new set names ───────────────────────────────────────


def test_decode_smoke_new_sets(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from test_trainer_smoke import make_tiny_model

    from src.eval import decode
    from src.pipeline.train import SMOKE_WORDS

    assert {"FLORES_DEVTEST", "NTREX", "GAZ_TEST", "GAZ_TEST_NOVEL"} <= set(decode.SETS)
    make_tiny_model(tmp_path / "tiny")
    w = SMOKE_WORDS
    data = [{"id": f"doc{i // 2}", "mk": " ".join(w[i : i + 3]), "sq": " ".join(w[i + 1 : i + 4])} for i in range(5)]
    monkeypatch.setattr(decode, "load_rows", lambda name, limit=None: data)
    monkeypatch.setattr(decode, "derived_keep", lambda name: {1, 3})
    monkeypatch.setattr(decode, "max_new_tokens", lambda n: 3)
    meta = decode.run(str(tmp_path / "tiny"), tmp_path / "out", ["NTREX", "GAZ_TEST", "GAZ_TEST_NOVEL"],
                      batch_size=2)
    assert meta["files"]["NTREX.mk-sq"]["n"] == 5 and meta["files"]["GAZ_TEST_NOVEL.sq-mk"]["n"] == 2
    novel = [json.loads(x) for x in (tmp_path / "out" / "hyps.GAZ_TEST_NOVEL.mk-sq.jsonl").read_text().splitlines()]
    full = [json.loads(x) for x in (tmp_path / "out" / "hyps.GAZ_TEST.mk-sq.jsonl").read_text().splitlines()]
    assert novel == [full[1], full[3]] and novel[0]["id"] == "doc0"

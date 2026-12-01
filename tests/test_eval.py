"""Decoded eval: metrics vs sacrebleu, bootstrap, size-check rule; trainer helpers it relies on
(processor_from, max_steps_from_data, local-first init); decode smoke on the tiny Gemma3."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.eval import metrics, report
from src.pipeline import hub
from src.pipeline.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "src" / "configs"
SRC = ["Ова е куќа.", "Денес е убав ден.", "Законот стапува во сила.", "Владата донесе одлука.",
       "Членот 5 се менува.", "Тој чита книга.", "Ние учиме јазици.", "Градот е голем."] * 6
REF = ["Kjo është shtëpi.", "Sot është ditë e bukur.", "Ligji hyn në fuqi.", "Qeveria mori vendim.",
       "Neni 5 ndryshohet.", "Ai lexon libër.", "Ne mësojmë gjuhë.", "Qyteti është i madh."] * 6


def rows(hyps: list[str]) -> list[dict]:
    return [{"src": s, "ref": r, "hyp": h} for s, r, h in zip(SRC, REF, hyps, strict=True)]


def write(d: Path, key: str, hyps: list[str], comet: list[float] | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"hyps.{key}.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows(hyps)))
    if comet is not None:
        p.with_suffix(".comet.json").write_text(json.dumps({"segments": comet, "system": sum(comet) / len(comet)}))


def degrade(k: int) -> list[str]:
    """References with the first word dropped in every k-th segment (k=1: all; 0: perfect)."""
    return [" ".join(r.split()[1:]) if k and i % k == 0 else r for i, r in enumerate(REF)]


def test_corpus_scores_match_sacrebleu():
    from sacrebleu.metrics import BLEU, CHRF

    hyps = degrade(2)
    c = metrics.Corpus(rows(hyps), "sq")
    assert c.score("bleu") == pytest.approx(BLEU().corpus_score(hyps, [REF]).score)
    assert c.score("chrf++") == pytest.approx(CHRF(word_order=2).corpus_score(hyps, [REF]).score)
    s = metrics.summarize(c, n_boot=200)
    for k in ("bleu", "chrf++", "copy_rate", "len_drift"):
        lo, hi = s[k]["ci95"]
        assert lo <= s[k]["score"] <= hi
    assert "chrF2++" in s["signatures"]["chrf++"] or "nw:2" in s["signatures"]["chrf++"]


def test_copy_and_wrong_language_rates():
    hyps = list(REF)
    hyps[0] = SRC[0]  # copied source
    lid = lambda t: "mkd_Cyrl" if any("Ѐ" <= ch <= "ӿ" for ch in t) else "als_Latn"
    c = metrics.Corpus(rows(hyps), "sq", lid=lid, comet=[0.8] * len(hyps))
    assert c.score("copy_rate") == pytest.approx(1 / len(hyps))
    assert c.score("wrong_lang_rate") == pytest.approx(1 / len(hyps))
    assert c.score("comet22") == pytest.approx(0.8)
    with pytest.raises(ValueError, match="comet"):
        metrics.Corpus(rows(hyps), "sq", comet=[0.1])


def test_compare_paired_bootstrap():
    good, bad = metrics.Corpus(rows(degrade(0)), "sq"), metrics.Corpus(rows(degrade(1)), "sq")
    d = metrics.compare(good, bad, keys=["chrf++"], n_boot=200)["chrf++"]
    assert d["delta"] > 0 and d["beyond"] == 1
    same = metrics.compare(good, good, keys=["chrf++"], n_boot=200)["chrf++"]
    assert same["delta"] == 0 and same["beyond"] == 0


@pytest.mark.parametrize(("tg10", "cd10", "endpoint", "ext"), [
    (degrade(4), degrade(4), "TG-10", False),   # tied -> full run
    (degrade(1), degrade(0), "TG-10-CD10", False),  # CD10 better beyond the interval
    (degrade(0), degrade(1), "TG-10", True),    # full run better beyond -> consider EXT
])
def test_size_check_rule(tmp_path, tg10, cd10, endpoint, ext):
    dirs = {}
    for rid, hyps in {"TG-00": degrade(1), "TG-10": tg10, "TG-10-CD10": cd10, "TG-10-CD06": degrade(2)}.items():
        dirs[rid] = tmp_path / rid
        for d in report.DIRECTIONS:
            write(dirs[rid], f"FLORES_DEV.{d}", hyps)
    res = report.size_check(dirs)
    assert res["endpoint"] == endpoint and res["consider_ext"] is ext
    comp = res["comparisons"]["FLORES_DEV.mk-sq"]
    assert {"TG-10-CD10 vs TG-10", "TG-10-CD06 vs TG-10", "TG-10 vs TG-00"} <= set(comp)


def test_score_dir_reports_missing_comet(tmp_path):
    write(tmp_path, "FLORES_DEV.mk-sq", degrade(2), comet=[0.5] * len(REF))
    write(tmp_path, "FLORES_DEV.sq-mk", degrade(2))
    s = report.score_dir(tmp_path)
    assert s["sets"]["FLORES_DEV.mk-sq"]["comet22"]["score"] == pytest.approx(0.5)
    assert "comet22" not in s["sets"]["FLORES_DEV.sq-mk"]
    assert "FLORES_DEV.sq-mk/comet22" in s["errors"] and "wrong_lang_rate" in s["errors"]
    assert set(report.flat(s)["FLORES_DEV.mk-sq"]) >= {"bleu", "chrf++", "comet22", "len_drift"}


# ── trainer / hub helpers used by TG-20 and the branches ─────────────────────


def test_steps_from_data_rescales_schedule():
    pytest.importorskip("torch")
    from src.pipeline import trainer as tr
    from src.pipeline.train import with_max_steps

    cfg = load_config(CONFIGS / "TG-20.yaml")
    assert cfg.training.max_steps_from_data and not load_config(CONFIGS / "TG-10.yaml").training.max_steps_from_data
    out = tr.steps_from_data(cfg, 3000)
    assert out.training.max_steps == 3000
    assert out.training.lr_schedule["warmup_steps"] == round(78 * 3000 / cfg.training.max_steps)
    assert out.training.lr_schedule["type"] == "cosine"
    wsd = tr.steps_from_data(load_config(CONFIGS / "TG-10.yaml"), 4000).training.lr_schedule
    assert wsd["constant_end_step"] + wsd["cooldown_steps"] == 4000
    assert not with_max_steps(cfg, 3).training.max_steps_from_data  # pilots keep their step count


def test_processor_from_base_model():
    cfg = load_config(CONFIGS / "TG-10-CD10.yaml")
    assert cfg.model.processor_from == "google/translategemma-12b-it" and cfg.model.processor_revision


def test_resolve_init_prefers_local_model(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "RUNS_DIR", tmp_path)
    cfg = load_config(CONFIGS / "TG-20.yaml")
    state = {"runs": {"TG-10": {"repo": hub.PUBLIC_REPO, "folder": "TG-10", "commit": "abc",
                                "weights_pushed": True}}, "endpoints": {"TG-10": "TG-10"}}
    assert hub.resolve_init(cfg, state) == (hub.PUBLIC_REPO, "TG-10/model", "abc")
    (tmp_path / "TG-10" / "model").mkdir(parents=True)
    (tmp_path / "TG-10" / "model" / "config.json").write_text("{}")
    assert hub.resolve_init(cfg, state) == (str(tmp_path / "TG-10" / "model"), None, None)


# ── decode smoke (tiny random Gemma3, CPU) ────────────────────────────────────


def test_decode_smoke(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from test_trainer_smoke import make_tiny_model

    from src.eval import decode
    from src.pipeline.train import SMOKE_WORDS

    model_dir = tmp_path / "tiny"
    make_tiny_model(model_dir)
    words = SMOKE_WORDS
    data = [{"id": f"d{i}", "mk": " ".join(words[i : i + 3]), "sq": " ".join(words[i + 1 : i + 4])} for i in range(5)]
    monkeypatch.setattr(decode, "load_rows", lambda name, limit=None: data)
    monkeypatch.setattr(decode, "max_new_tokens", lambda n: 4)
    meta = decode.run(str(model_dir), tmp_path / "out", ["FLORES_DEV"], batch_size=2)
    assert meta["files"]["FLORES_DEV.mk-sq"]["n"] == 5
    out = [json.loads(x) for x in (tmp_path / "out" / "hyps.FLORES_DEV.sq-mk.jsonl").read_text().splitlines()]
    assert [r["i"] for r in out] == list(range(5)) and all(r["hyp_tokens"] <= 4 for r in out)
    assert out[0]["src"] == data[0]["sq"] and out[0]["ref"] == data[0]["mk"]
    assert json.loads((tmp_path / "out" / "decode.json").read_text())["decoding"]["do_sample"] is False

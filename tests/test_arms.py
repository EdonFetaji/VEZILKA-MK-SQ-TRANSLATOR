"""TG-30 arms: shared order across arms, repeats, tokens_m pass-repeat, freeze V (V_HOLDOUT, definition
LaBSE), word-task formats, GAZ_TEST_NOVEL. Every lexical row here is made up."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from test_gazette_l import fake_gazette
from test_opus_g import FakeProcessor, FakeScorer
from test_opus_g import fake_cache as fake_opus_cache

from src.datasets.base import LEXICAL_COLUMNS
from src.datasets.gazette import GazetteLoader, freeze_l
from src.datasets.media_literacy import MediaLiteracyLoader
from src.datasets.opus import freeze_g
from src.datasets.verbis import VerbisLoader, concept_hash, freeze_v
from src.pipeline import mixture
from src.pipeline.config import SourceEntry, load_config
from src.train_tasks import term_definition, term_pair
from src.train_tasks.definition_translation import DefinitionTranslationTask
from src.train_tasks.term_definition import TermDefinitionTask
from src.train_tasks.term_pair import TermPairTask

CONFIGS = Path(__file__).resolve().parents[1] / "src" / "configs"


class LexProcessor(FakeProcessor):
    """FakeProcessor that also renders plain-string user turns (the word tasks)."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        c = messages[0]["content"]
        if isinstance(c, str):
            self.seen.append((messages, tokenize, add_generation_prompt))
            return f"<bos><start_of_turn>user\n{c}<end_of_turn>\n<start_of_turn>model\n"
        return super().apply_chat_template(messages, tokenize, add_generation_prompt)


def write_lexicon(loader, n: int, prefix: str) -> None:
    """Made-up entries: every 5th concept has two senses; every 7th entry lacks a definition."""
    rows = {c: [] for c in LEXICAL_COLUMNS}
    for k in range(n):
        c = k - (k % 5 == 1)  # entries 1, 6, 11 ... share the previous entry's concept
        rows["entry_id"].append(f"{prefix}:{k}")
        rows["concept_id"].append(f"{prefix}:фиктивен{c}")
        rows["domain"].append("legal_administrative" if k % 2 else "general")
        rows["mk_term"].append(f"фиктивен{k}")
        rows["sq_term"].append(f"fiktiv{k}")
        rows["mk_def"].append("" if k % 7 == 3 else f"измислена дефиниција {k}")
        rows["sq_def"].append(f"përkufizim i sajuar {k}")
        rows["source_id"].append(prefix)
    tbl = pa.table({c: pa.array(v, pa.string()) for c, v in rows.items()})
    path = loader.path("train")
    path.parent.mkdir(parents=True, exist_ok=True)
    with pa.OSFile(str(path), "wb") as f, pa.ipc.new_stream(f, tbl.schema) as w:
        w.write_table(tbl)
    path.with_suffix(".json").write_text(json.dumps({"rows": n, "sha256": f"fake-{prefix}", "revision": "r1"}))


def fake_v(tmp_path: Path) -> dict:
    loaders = {"verbis": VerbisLoader(cache_dir=str(tmp_path)),
               "media_literacy": MediaLiteracyLoader(cache_dir=str(tmp_path))}
    write_lexicon(loaders["verbis"], 60, "verbis")
    write_lexicon(loaders["media_literacy"], 20, "media_literacy")
    return loaders


@pytest.fixture
def instructions(monkeypatch):
    monkeypatch.setattr(term_pair, "INSTRUCTION", "<INSTR> {term}")
    monkeypatch.setattr(term_definition, "INSTRUCTION", "<INSTR> {term} {definition}")


# ── freeze V: V_HOLDOUT and definition LaBSE ──────────────────────────────────


def test_v_holdout_disjoint_by_concept_and_deterministic(tmp_path):
    loaders = fake_v(tmp_path)
    out = freeze_v(loaders, seed=1, scorer=FakeScorer(), log=lambda *_: None)
    side = json.loads((out / "V.json").read_text())
    assert side["concepts"] == 80 - 12 - 4 and side["held_out_concepts"] == round(0.1 * side["concepts"])
    for ld in loaders.values():
        full = ld.load("train")
        train, held = ld.select(full, exclude="V_HOLDOUT"), ld.select(full, only="V_HOLDOUT")
        assert len(train) + len(held) == len(full)
        assert not set(train["concept_id"]) & set(held["concept_id"])  # every sense of a concept together
    first = (out / "holdout.json").read_text()
    freeze_v(loaders, seed=1, scorer=FakeScorer(), force=True, log=lambda *_: None)
    assert (out / "holdout.json").read_text() == first  # deterministic
    for f in out.iterdir():  # no lexical text in the frozen files
        if f.suffix == ".json":
            assert "фиктивен" not in f.read_text() and "fiktiv" not in f.read_text()
    hashes = set(json.loads(first)["concepts"])
    held = loaders["verbis"].select(loaders["verbis"].load("train"), only="V_HOLDOUT")
    assert {concept_hash(c) for c in held["concept_id"]} <= hashes


def test_def_labse_floor(tmp_path):
    loaders = fake_v(tmp_path)
    out = freeze_v(loaders, seed=1, scorer=FakeScorer(), log=lambda *_: None)
    ld = loaders["verbis"]
    scores = np.load(out / "def_labse.verbis.npy")
    assert np.isnan(scores[3]) and not np.isnan(scores[0])  # empty definition: not scored
    kept = ld.select(ld.load("train"), def_labse_floor=0.7)
    assert len(kept) == int((scores >= 0.7).sum()) > 0
    assert all(m for m in kept["mk_def"])
    both = ld.select(ld.load("train"), exclude="V_HOLDOUT", def_labse_floor=0.7, domains=["general"])
    assert set(both["domain"]) == {"general"} and len(both) <= len(kept)
    with pytest.raises(ValueError, match="whole train split"):
        ld.select(ld.load("train").select(range(5)), def_labse_floor=0.7)


def test_select_needs_freeze_v(tmp_path):
    ld = fake_v(tmp_path)["verbis"]
    with pytest.raises(FileNotFoundError, match="freeze V"):
        ld.select(ld.load("train"), exclude="V_HOLDOUT")
    assert ld.frozen_file(exclude="V_HOLDOUT").name == "holdout.json" and ld.frozen_file() is None


# ── word-task formats ─────────────────────────────────────────────────────────

REC = {"mk_term": "фиктивен", "sq_term": "fiktiv", "mk_def": "измислена дефиниција",
       "sq_def": "përkufizim i sajuar"}


def test_word_task_instructions_and_empty_definition():
    pair = TermPairTask(LexProcessor()).format(REC, "mk-sq")["prompt"]
    ctx = TermDefinitionTask(LexProcessor()).format(REC, "mk-sq")["prompt"]
    assert "Macedonian term: фиктивен" in pair and "Albanian term" in pair
    assert ctx.startswith(pair.split("фиктивен")[0]) and "Macedonian definition: измислена дефиниција" in ctx
    with pytest.raises(ValueError, match="empty mk definition"):
        TermDefinitionTask(LexProcessor()).format({**REC, "mk_def": " "}, "mk-sq")


def test_word_task_formats(instructions):
    proc = LexProcessor()
    pair = TermPairTask(proc).format(REC, "mk-sq")
    assert "<INSTR> фиктивен" in pair["prompt"] and pair["completion"] == "fiktiv<end_of_turn>"
    ctx = TermDefinitionTask(proc).format(REC, "mk-sq")
    assert ctx["completion"] == pair["completion"]
    assert ctx["prompt"].replace(" измислена дефиниција", "") == pair["prompt"]  # only the definition differs
    back = TermDefinitionTask(proc).format(REC, "sq-mk")
    assert "përkufizim i sajuar" in back["prompt"] and back["completion"] == "фиктивен<end_of_turn>"
    d = DefinitionTranslationTask(proc).format(REC, "sq-mk")
    assert proc.seen[-1][0][0]["content"][0]["text"] == "përkufizim i sajuar"  # native translation prompt
    assert d["completion"] == "измислена дефиниција<end_of_turn>"


def test_word_tasks_round_trip_tiny_gemma3(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from test_trainer_smoke import CHAT_TEMPLATE, make_tiny_model
    from transformers import AutoTokenizer

    make_tiny_model(tmp_path / "tiny")
    tok = AutoTokenizer.from_pretrained(tmp_path / "tiny")
    tok.chat_template = CHAT_TEMPLATE.replace("model{% endif %}", "model\n{% endif %}")  # as Gemma: "model\n"
    monkeypatch.setattr(term_pair, "INSTRUCTION", "house {term}")
    monkeypatch.setattr(term_definition, "INSTRUCTION", "house {term} {definition}")
    rec = {"mk_term": "water", "sq_term": "river", "mk_def": "the sea", "sq_def": "a road"}
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    for task in (TermPairTask(tok), TermDefinitionTask(tok), DefinitionTranslationTask(tok)):
        ex = task.format(rec, "mk-sq")
        p_ids = tok(ex["prompt"])["input_ids"]
        ids = tok(ex["prompt"] + ex["completion"])["input_ids"]
        assert ids[: len(p_ids)] == p_ids and ids[-1] == eot  # loss part = completion tokens only
        assert ids.count(tok.bos_token_id) <= 1
        target = tok.decode(ids[len(p_ids):], skip_special_tokens=True).strip()
        assert target == ("a road" if isinstance(task, DefinitionTranslationTask) else "river")
    pair = TermPairTask(tok).format(rec, "mk-sq")["prompt"]
    assert TermDefinitionTask(tok).format(rec, "mk-sq")["prompt"].replace(" the sea", "") == pair


# ── mixture: repeats, tokens_m over the pool, shared order across arms ────────


def lex_loaders(tmp_path):
    return {"verbis": lambda **kw: VerbisLoader(cache_dir=str(tmp_path)),
            "media_literacy": lambda **kw: MediaLiteracyLoader(cache_dir=str(tmp_path))}


def test_repeats_three_per_direction(tmp_path, monkeypatch, instructions):
    fake_v(tmp_path)
    monkeypatch.setattr(mixture, "get_loader", lambda n: lex_loaders(tmp_path)[n])
    e = SourceEntry(loader="verbis", task="term_pair", directions="both", repeats=3, name="V_TERM/verbis")
    ds, st = mixture.entry_examples(e, LexProcessor(), 2048)
    assert st["records"] == 60 and st["unique_examples"] == 120 and st["examples"] == len(ds) == 360
    from collections import Counter

    counts = Counter(ds["completion"])
    assert set(counts.values()) == {3} and len(counts) == 120  # 3 copies per record and direction


def test_tokens_m_repeats_the_pool(tmp_path, monkeypatch):
    idx, info = mixture.repeat_to_budget([10] * 10, 255, seed=1)
    assert info["whole_passes"] == 2 and info["partial_examples"] == 5 and len(idx) == 25
    assert idx[:20] == list(range(10)) * 2 and idx == mixture.repeat_to_budget([10] * 10, 255, seed=1)[0]

    loaders = fake_v(tmp_path)
    freeze_v(loaders, seed=1, scorer=FakeScorer(), log=lambda *_: None)
    monkeypatch.setattr(mixture, "get_loader", lambda n: lex_loaders(tmp_path)[n])
    e = SourceEntry(loader="verbis", task="definition_translation", directions="both", name="V_DEF_PAR",
                    select={"exclude": "V_HOLDOUT", "def_labse_floor": 0.7})
    _, pool = mixture.entry_examples(e, FakeProcessor(), 2048)
    budget = 1.7 * pool["tokens"] / 1e6
    ds, st = mixture.entry_examples(dataclasses.replace(e, tokens_m=budget), FakeProcessor(), 2048, seed=1)
    assert st["budget"]["whole_passes"] == 1 and st["budget"]["passes"] == pytest.approx(1.7, abs=1e-3)
    assert pool["tokens"] <= st["tokens"] <= budget * 1e6 and len(ds) > pool["examples"]
    assert st["frozen"]["tag"] == "V"


def arm_cfg(name: str, g_tokens_m: float):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    shared = [dataclasses.replace(e, tokens_m=g_tokens_m) if e.tokens_m else e for e in cfg.data.shared]
    return dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, shared=shared))


def test_shared_order_identical_across_arms(tmp_path, monkeypatch, instructions):
    freeze_l(fake_gazette(tmp_path), seed=1, held_out=set(), log=lambda *_: None)
    opus_loader = fake_opus_cache(tmp_path, monkeypatch)
    freeze_g(opus_loader, seed=1, scorer=FakeScorer(), held_out=set(), log=lambda *_: None)
    freeze_v(fake_v(tmp_path), seed=1, scorer=FakeScorer(), log=lambda *_: None)
    loaders = {"gazette": lambda **kw: GazetteLoader(cache_dir=str(tmp_path)),
               "opus": lambda **kw: type(opus_loader)(cache_dir=str(tmp_path)), **lex_loaders(tmp_path)}
    monkeypatch.setattr(mixture, "get_loader", lambda n: loaders[n])
    proc = LexProcessor()

    t31, t32 = arm_cfg("TG-31-s1", 1e-4), arm_cfg("TG-32-s1", 1e-4)
    assert t31.data.shared == t32.data.shared and t31.data.shared[1].directions == "frozen"
    shared_only = dataclasses.replace(t31, data=dataclasses.replace(t31.data, mixture=[]))
    base, m0 = mixture.build_train_dataset(shared_only, proc)
    ds31, m31 = mixture.build_train_dataset(t31, proc)
    ds32, m32 = mixture.build_train_dataset(t32, proc)
    assert m31["shared_order_sha256"] == m32["shared_order_sha256"] == m0["shared_order_sha256"]
    s = set(base["completion"])
    for ds, m in ((ds31, m31), (ds32, m32)):
        assert [c for c in ds["completion"] if c in s] == base["completion"]  # same relative order
        assert len(ds) == m["shared_examples"] + m["treatment_examples"] and m["treatment_examples"] > 0
        pos = [i for i, c in enumerate(ds["completion"]) if c not in s]
        assert pos[0] < len(ds) - len(pos)  # inserted, not appended
    assert ds31["completion"] == mixture.build_train_dataset(t31, proc)[0]["completion"]  # fixed per seed
    other = dataclasses.replace(t32, data=dataclasses.replace(t32.data, shuffle_seed=2))
    assert mixture.build_train_dataset(other, proc)[1]["shared_order_sha256"] != m32["shared_order_sha256"]
    assert m32["entries"][2]["examples"] == 6 * m32["entries"][2]["records"]  # repeats 3 x both directions


# ── GAZ_TEST_NOVEL ───────────────────────────────────────────────────────────


def test_novel_only_drops_train_repeats(tmp_path):
    import datasets

    loader = fake_gazette(tmp_path)
    freeze_l(loader, seed=1, held_out=set(), log=lambda *_: None)
    train_mk = loader.select(None, slice="L_ARMS")["mk"][0]
    test = datasets.Dataset.from_dict({
        "mk": [f"  {train_mk.upper()} ", "сосема нова реченица", "друга нова"],
        "sq": ["x", "fjali krejt e re", "neni 2015 1 0"],  # row 2 repeats a train sentence on the sq side
        "source_id": ["gazette"] * 3, "doc_id": ["t1", "t1", "t2"], "meta": ["{}"] * 3})
    assert loader.novel_indices(test) == [1]
    assert loader.select(test, novel_only=True)["mk"] == ["сосема нова реченица"]

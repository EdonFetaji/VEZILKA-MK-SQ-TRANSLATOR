"""Tests for the code-review fixes and deadline changes (2026-12-16 round)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.rl import config as C
from src.rl import gates as G


# ── A1: top_k, scale_rewards, loss_type; vLLM server mode ────────────────────────────────────────────────────────
def test_grpo_args_from_the_real_yaml(tmp_path):
    pytest.importorskip("trl")
    from src.rl.grpo import grpo_args

    cfg = C.load()
    a = grpo_args(cfg, str(tmp_path), bf16=False, use_vllm=False)
    assert cfg["grpo"]["top_k"] == 512 and a.top_k == 512
    assert a.scale_rewards == "batch" and a.loss_type == "dapo"
    assert a.mask_truncated_completions is False and a.beta == pytest.approx(1e-3)
    assert a.per_device_train_batch_size * a.gradient_accumulation_steps == 32 * 8
    assert a.lr_scheduler_type == "constant_with_warmup" and a.warmup_steps == 20 and a.save_steps == 50


def test_vllm_server_kwargs():
    from src.rl.grpo import vllm_server_kwargs

    g = {"use_vllm": True, "vllm_mode": "server",
         "vllm_server": {"base_url_env": "RL_VLLM_URL", "host_env": "RL_VLLM_HOST", "port_env": "RL_VLLM_PORT"}}
    assert vllm_server_kwargs(g, {"RL_VLLM_URL": "http://10.0.0.2:8000"}) == {
        "vllm_server_base_url": "http://10.0.0.2:8000"}
    assert vllm_server_kwargs(g, {"RL_VLLM_HOST": "10.0.0.2", "RL_VLLM_PORT": "8001"}) == {
        "vllm_server_host": "10.0.0.2", "vllm_server_port": 8001}
    assert vllm_server_kwargs({**g, "vllm_mode": "colocate"}, {}) == {}
    with pytest.raises(SystemExit, match="RL_VLLM_URL"):
        vllm_server_kwargs(g, {})


def test_deadline_defaults_in_yaml():
    cfg = C.load()
    assert cfg["judges"]["enabled"] is False and cfg["judges"]["max_tokens"] == 400
    assert cfg["reward"]["weights"]["legal"]["chrf"] == 1.0 and cfg["reward"]["weights"]["legal"]["metricx"] == 0.5
    assert cfg["reward"]["weights"]["general"]["chrf"] == 0.75
    assert cfg["reward"]["weights"]["general"]["metricx"] == 1.0
    assert cfg["grpo"]["vllm_mode"] == "colocate" and cfg["data"]["greedy_filter"]["enabled"] is False


# ── B4: forgetting alarm state survives --resume; D11: wall-clock stop ───────────────────────────────────────────
def test_alarm_state_saved_and_reloaded(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from src.rl.grpo import _callbacks

    _, ForgettingAlarm, _ = _callbacks()
    acfg = {"every_steps": 2, "max_drop": 1.0, "consecutive": 2}
    path = tmp_path / "alarm.json"
    a = ForgettingAlarm({}, None, acfg, path)
    scores = iter([{"mk-sq": 60.0, "sq-mk": 70.0}, {"mk-sq": 58.0, "sq-mk": 70.0}])
    monkeypatch.setattr(a, "_chrf", lambda model: next(scores))
    a.on_train_begin(None, SimpleNamespace(global_step=0), None, model=None)
    a.on_step_end(None, SimpleNamespace(global_step=2), SimpleNamespace(should_training_stop=False), model=None)
    st = json.loads(path.read_text())
    assert st["base"] == {"mk-sq": 60.0, "sq-mk": 70.0} and st["bad"] == 1

    b = ForgettingAlarm({}, None, acfg, path, resume=True)  # a resumed run keeps TG-20's base and the bad count
    assert b.base == st["base"] and b.bad == 1
    monkeypatch.setattr(b, "_chrf", lambda model: pytest.fail("base must not be recomputed on resume"))
    b.on_train_begin(None, SimpleNamespace(global_step=2), None, model=None)
    monkeypatch.setattr(b, "_chrf", lambda model: {"mk-sq": 57.0, "sq-mk": 70.0})
    ctl = SimpleNamespace(should_training_stop=False, should_save=False)
    b.on_step_end(None, SimpleNamespace(global_step=4), ctl, model=None)
    assert ctl.should_training_stop and ctl.should_save  # second bad check in a row, across the restart


def test_stop_at_saves_and_stops(capsys):
    pytest.importorskip("transformers")
    from src.rl.grpo import _callbacks, parse_stop_at

    _, _, StopAt = _callbacks()
    future = StopAt(datetime.now(UTC) + timedelta(hours=1))
    ctl = SimpleNamespace(should_training_stop=False, should_save=False)
    future.on_step_end(None, SimpleNamespace(global_step=7), ctl)
    assert not ctl.should_training_stop
    past = StopAt(datetime.now(UTC) - timedelta(seconds=1))
    past.on_step_end(None, SimpleNamespace(global_step=7), ctl)
    assert ctl.should_training_stop and ctl.should_save and "STOP-AT" in capsys.readouterr().out
    t = parse_stop_at("2026-12-18T20:00")
    assert t.tzinfo is not None and t.hour == 20
    assert parse_stop_at("2026-12-18T20:00+01:00").utcoffset() == timedelta(hours=1)
    assert parse_stop_at(None) is None


# ── B7: judge circuit breaker ────────────────────────────────────────────────────────────────────────────────────
def test_circuit_breaker_fails_fast_after_k_failures():
    from src.rl.judges import JudgeClient, JudgeItem, TransientError, run_sync

    class Down:
        calls = 0

        async def chat(self, *a, **k):
            Down.calls += 1
            raise TransientError("http 503")

        async def aclose(self):
            pass

    c = JudgeClient(name="g", model="m", transport=Down(), retries=0, backoff_s=0.0, breaker_failures=3,
                    breaker_cooldown_s=60)
    items = [JudgeItem("mk-sq", "legal", "a", f"t{i}") for i in range(6)]
    res = [run_sync(c.judge(it)) for it in items]
    assert [r.failure for r in res] == ["http"] * 3 + ["circuit"] * 3
    assert Down.calls == 3  # no requests while the circuit is open


# ── C: loop detector does not flag fill lines / number groups present in the source ──────────────────────────────
def test_loop_detector_ignores_fill_and_numbers_from_the_source():
    src_fill = "Име и презиме: ........................................................ потпис"
    hyp_fill = "Emri dhe mbiemri: ........................................................ nënshkrimi"
    assert G.is_looping(hyp_fill)  # alone it looks like a loop
    assert not G.is_looping(hyp_fill, src_fill)
    assert G.check(src_fill, hyp_fill, "sq").passed
    src_num = "Членовите 1, 2, 3, 4, 5, 6, 7, 8 и 9 се бришат."
    hyp_num = "Nenet 1, 2, 3, 4, 5, 6, 7, 8 dhe 9 shfuqizohen."
    assert G.check(src_num, hyp_num, "sq").passed
    src_dash = "Табела ---------- ---------- ---------- ---------- крај"
    assert G.check(src_dash, "Tabela ---------- ---------- ---------- ---------- fund", "sq").passed
    # a real loop is still a loop even if the source has fill
    assert "repetition" in G.check(src_fill, "Emri emri emri emri emri ...... nënshkrimi", "sq").reasons


# ── B5 / D9: pre-filter, duplicates, hold-out leakage ────────────────────────────────────────────────────────────
DCFG = {"holdout_issues": 1, "legal_rows": 100, "general_rows": 100, "legal_mk_sq_share": 0.65,
        "general_mk_sq_share": 0.5, "general_sources": ["SETIMES"], "include_qed": False, "min_src_words": 5,
        "max_src_tokens": 140, "decontam_ngram": 8, "ref_filter": None, "min_letter_share": 0.5}


def lrow(mk, sq, issue, sl="L_ARMS", seg="plain_text"):
    return {"mk": mk, "sq": sq, "doc_id": issue, "slice": sl,
            "meta": json.dumps({"is_high_quality": True, "segment_type": seg})}


def test_prefilter_duplicates_and_holdout_leakage():
    from src.rl.data import build, letter_share

    held = ("Комисијата за заштита на конкуренцијата донесе решение за спојување на двете друштва денес",
            "Komisioni për mbrojtjen e konkurrencës miratoi vendimin për bashkimin e dy shoqërive sot")
    legal = [lrow(*held, "F1", sl="L_FRESH")]
    legal += [lrow(f"Друга правна реченица број {i} за тест денеска.", f"Fjali tjetër juridike numër {i} për test sot.",
                   f"A{i}") for i in range(6)]
    legal += [lrow("Друга правна реченица број 0 за тест денеска.", "Fjali tjetër juridike numër 0 për test sot.", "A9"),
              lrow("12.03.2019 , 15/2019 , 17/2020 , 3.4.5 (1) - (2)", "12.03.2019 , 15/2019 , 17/2020 , 3.4.5 (1) - (2)",
                   "A8"),
              lrow("Денес Комисијата за заштита на конкуренцијата донесе решение за спојување на двете друштва",
                   "Sot Komisioni për mbrojtjen e konkurrencës miratoi vendimin për bashkimin e dy shoqërive", "A7"),
              lrow(*held, "A6")]
    cands, hold, stats = build(DCFG, legal, [], [], n_tokens=lambda t: len(t.split()), log=lambda *_: None)
    d = stats["legal_drops"]
    assert len(hold) == 1 and d["holdout"] == 1
    assert d["duplicate"] == 1  # the repeated "число 0" row
    assert d["numbers_only"] == 1
    assert d["holdout_overlap"] == 2  # an 8-gram shared with, and an exact copy of, the held-out row
    assert len(cands) == 6 and not any("Комисијата" in c["src"] or "Komisioni" in c["src"] for c in cands)
    assert letter_share("12/2019 (1)") == 0.0 and letter_share("Член 5") > 0.5


def test_grpo_train_written_by_the_data_builder(tmp_path, monkeypatch):
    from src.rl import data

    legal = [lrow(f"Правна реченица број {i} за тест денеска.", f"Fjali juridike numër {i} për test sot.", f"A{i}")
             for i in range(10)]
    monkeypatch.setattr(data, "_load_real", lambda dcfg, log=print: (legal, [], []))
    monkeypatch.setattr(data, "token_counter", lambda cfg, log=print: lambda t: len(t.split()))
    monkeypatch.setenv("RL_OUT_DIR", str(tmp_path))
    assert data.main([]) == 0
    train = data.read_jsonl(tmp_path / "data" / "grpo_train.jsonl")
    assert len(train) == 10 and set(train[0]) == {"id", "domain", "direction", "src", "ref", "doc_id"}


def test_greedy_filter_and_subset():
    pytest.importorskip("numpy")
    from src.rl.sample import drop_easy, subset

    rows = [{"ref": "Ky ligj hyn në fuqi ditën e tetë."}, {"ref": "Ky ligj hyn në fuqi ditën e tetë."}]
    keep, dropped = drop_easy(rows, ["Ky ligj hyn në fuqi ditën e tetë.", "Ligji fillon."], 95.0)
    assert dropped == 1 and keep == [rows[1]]
    r = [{"i": i} for i in range(100)]
    s1, s2 = subset(r, 30, 1), subset(r, 30, 1)
    assert len(s1) == 30 and s1 == s2 and [x["i"] for x in s1] == sorted(x["i"] for x in s1)
    assert subset(r, None, 1) == r


# ── D14: fast eval ───────────────────────────────────────────────────────────────────────────────────────────────
def test_gaz_subset_whole_documents_seeded():
    from src.rl.fast_eval import gaz_subset

    rows = [{"id": f"doc{i // 10}", "mk": "a", "sq": "b"} for i in range(200)]  # 20 docs x 10 rows
    sub = gaz_subset(rows, 45, seed=1)
    docs = {r["id"] for r in sub}
    assert len(sub) == 50 and len(docs) == 5  # whole documents until >= 45
    assert sub == gaz_subset(rows, 45, seed=1)
    assert all(sum(r["id"] == d for r in sub) == 10 for d in docs)


def test_fast_eval_score_vs_tg20(tmp_path):
    pytest.importorskip("sacrebleu")
    from src.rl.fast_eval import score, write_jsonl

    refs = ["Ky ligj hyn në fuqi.", "Qeveria miratoi vendimin.", "Neni 5 shfuqizohet."] * 4
    good = list(refs)
    bad = ["Ligji fillon.", "Qeveria tha.", "Neni fshihet."] * 4
    for m, hyps in (("TG-20", bad), ("RL-GRPO", good)):
        for d in ("mk-sq", "sq-mk"):
            write_jsonl(tmp_path / m / f"hyps.GAZ_TEST_SUB.{d}.jsonl",
                        [{"i": i, "id": f"doc{i // 3}", "src": "x", "ref": r, "hyp": h}
                         for i, (r, h) in enumerate(zip(refs, hyps, strict=True))])
    rep = score(tmp_path, ["TG-20", "RL-GRPO"], ["GAZ_TEST_SUB"], n_boot=200)
    e = rep["RL-GRPO"]["GAZ_TEST_SUB.mk-sq"]
    assert e["chrf++"] > rep["TG-20"]["GAZ_TEST_SUB.mk-sq"]["chrf++"]
    assert e["vs_TG-20"]["chrf++"]["delta"] > 0 and e["vs_TG-20"]["chrf++"]["beyond"] == 1
    assert "vs_TG-20" not in rep["TG-20"]["GAZ_TEST_SUB.mk-sq"]


def test_runbook_mentions_the_crunch_commands():
    text = (Path(C.REPO_ROOT) / "src" / "rl" / "RUNBOOK.md").read_text()
    for needle in ("--stop-at", "src.rl.fast_eval", "vllm>=0.28", "--n-sources", "--arpo-build", "--vllm-server",
                   "12-17", "12-18"):
        assert needle in text, needle


def test_fast_eval_spawns_one_process_per_model_and_reuses_tg20(tmp_path, monkeypatch):
    from src.rl import fast_eval as F

    rows = [{"id": "d0", "mk": "a", "sq": "b"}]
    monkeypatch.setattr(F, "load_sets", lambda fcfg: {"FLORES_DEV": rows})
    monkeypatch.setenv("RL_OUT_DIR", str(tmp_path))
    for d in F.DIRECTIONS:  # TG-20 already decoded by an earlier run: reused, no process
        F.write_jsonl(tmp_path / "fast_eval" / "TG-20" / f"hyps.FLORES_DEV.{d}.jsonl",
                      [{"i": 0, "id": "d0", "src": "a", "ref": "b", "hyp": "b"}])
    spawned = []

    def fake_run(cmd, check=False):
        spawned.append(cmd)
        m = cmd[cmd.index("src.rl.fast_eval") + 1]
        for d in F.DIRECTIONS:
            F.write_jsonl(tmp_path / "fast_eval" / m / f"hyps.FLORES_DEV.{d}.jsonl",
                          [{"i": 0, "id": "d0", "src": "a", "ref": "b", "hyp": "b"}])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(F.subprocess, "run", fake_run)
    published = []
    monkeypatch.setattr(F, "publish_fast", lambda models, sets, out_root, report, api=None: published.append(
        (list(models), list(sets))) or {})
    monkeypatch.setattr(F, "decode_vllm", lambda *a, **k: pytest.fail("parent must not decode"))
    monkeypatch.setattr(F, "decode_hf", lambda *a, **k: pytest.fail("parent must not decode"))
    assert F.main(["TG-20", "RL-GRPO", "RL-GRPO-b0.7", "--hf"]) == 0
    assert [c[c.index("src.rl.fast_eval") + 1] for c in spawned] == ["RL-GRPO", "RL-GRPO-b0.7"]
    assert all("--decode-only" in c and "--hf" in c for c in spawned)
    rep = json.loads((tmp_path / "fast_eval" / "report.json").read_text())
    assert {"TG-20", "RL-GRPO", "RL-GRPO-b0.7"} <= set(rep) and rep["_failed"] == []
    spawned.clear()
    assert F.main(["RL-GRPO"]) == 0 and spawned == []  # everything cached: nothing spawned
    with pytest.raises(SystemExit):
        F.main(["RL-GRPO", "RL-X", "--decode-only"])


# ── no vLLM on the Spark: transformers.generate is the default path ─────────────────────────────────────────────────
def test_hf_generation_defaults_and_smoke_limit(tmp_path):
    pytest.importorskip("trl")
    from src.rl.grpo import grpo_args, projected_steps, smoke_limit

    cfg = C.load()
    assert cfg["grpo"]["use_vllm"] is False and cfg["sample"]["use_vllm"] is False
    assert cfg["fast_eval"]["use_vllm"] is False
    assert smoke_limit(cfg) == 330
    vcfg = json.loads(json.dumps(cfg))
    vcfg["grpo"]["use_vllm"] = True
    assert smoke_limit(vcfg) == 240
    a = grpo_args(cfg, str(tmp_path), bf16=False)
    assert a.use_vllm is False and a.generation_kwargs == {"use_cache": True}
    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    assert projected_steps(300.0, now + timedelta(hours=10), now=now) == 120
    assert projected_steps(300.0, None) is None and projected_steps(300.0, now - timedelta(hours=1), now=now) == 0


def test_preflight_missing_vllm_is_warn_only_when_unused(monkeypatch, capsys):
    from src.rl.scripts import preflight as P

    real = P.version_of
    monkeypatch.setattr(P, "version_of", lambda m: None if m == "vllm" else real(m))
    cfg = C.load()
    r_off = P.Report()
    P.check_software(r_off, cfg)
    out = capsys.readouterr().out
    assert "[WARN] vllm installed" in out
    cfg_on = json.loads(json.dumps(cfg))
    cfg_on["grpo"]["use_vllm"] = True
    r_on = P.Report()
    P.check_software(r_on, cfg_on)
    assert "[FAIL] vllm installed" in capsys.readouterr().out and r_on.fails == r_off.fails + 1


# ── fast_hf profile: GRPO with transformers.generate inside the deadline ───────────────────────────────────────────
def test_fast_hf_profile_values_and_one_generation_batch_per_step(tmp_path):
    pytest.importorskip("trl")
    from src.rl.grpo import grpo_args

    cfg = C.load(profile="fast_hf")
    g = cfg["grpo"]
    assert cfg["profile"] == "fast_hf" and g["use_vllm"] is False
    assert (g["num_generations"], g["prompts_per_step"], g["max_completion_length"]) == (4, 16, 256)
    assert cfg["data"]["max_src_tokens"] == 140 and g["learning_rate"] == 5e-6 and g["beta"] == 1e-3
    a = grpo_args(cfg, str(tmp_path), bf16=False)
    assert a.num_generations == 4 and a.max_completion_length == 256
    assert a.per_device_train_batch_size * a.gradient_accumulation_steps == 16 * 4  # 64 completions per step
    assert a.generation_batch_size == 64  # one generate call = one optimizer step
    assert a.shuffle_dataset is False and a.generation_kwargs == {"use_cache": True}
    assert C.load()["grpo"]["num_generations"] == 8  # the default profile is unchanged
    with pytest.raises(SystemExit, match="unknown profile"):
        C.load(profile="nope")


def test_length_buckets_group_similar_lengths_and_keep_every_row():
    from src.rl.grpo import length_buckets

    import random

    rnd = random.Random(0)
    rows = [{"id": i, "src": "w" * rnd.randint(5, 600)} for i in range(512)]
    out = length_buckets(rows, batch=16, seed=1)
    assert sorted(r["id"] for r in out) == list(range(512))  # every row exactly once
    assert out == length_buckets(rows, batch=16, seed=1)  # seeded

    def spread(seq):
        blocks = [seq[b:b + 16] for b in range(0, len(seq), 16)]
        return sum(max(len(r["src"]) for r in x) - min(len(r["src"]) for r in x) for x in blocks) / len(blocks)

    assert spread(out) < 0.3 * spread(rows)  # generation batches are much more uniform in length


def test_trl_sampler_without_shuffle_keeps_the_bucketed_order():
    pytest.importorskip("trl")
    from trl.trainer.grpo_trainer import RepeatSampler

    idx = list(RepeatSampler(list(range(64)), mini_repeat_count=4, batch_size=16, repeat_count=8, shuffle=False, seed=1))
    first_batch = idx[:64]
    assert sorted(set(first_batch)) == list(range(16)) and first_batch[:8] == [0, 0, 0, 0, 1, 1, 1, 1]


# ── vLLM via the NGC container ──────────────────────────────────────────────────────────────────────────────────────
def test_container_requirements_never_pin_the_container_stack():
    req = (Path(C.REPO_ROOT) / "src" / "rl" / "requirements-container.txt").read_text().splitlines()
    pkgs = [ln.split("#")[0].strip() for ln in req if ln.split("#")[0].strip()]
    names = {p.split("=")[0].split(">")[0].split("<")[0].lower() for p in pkgs}
    assert "trl==1.19.0" in pkgs and "peft" in names and "sacrebleu" in names and "sentencepiece" in names
    assert not names & {"torch", "vllm", "transformers", "torchvision", "triton"}  # those come from the image
    assert "unbabel-comet" not in names


def test_vllm_profile():
    cfg = C.load(profile="vllm")
    assert cfg["grpo"]["use_vllm"] and cfg["sample"]["use_vllm"] and cfg["fast_eval"]["use_vllm"]
    assert cfg["grpo"]["num_generations"] == 8  # the full recipe
    from src.rl.grpo import smoke_limit

    assert smoke_limit(cfg) == 240


def test_preflight_container_detection_and_pins(tmp_path, capsys):
    from src.rl.scripts import preflight as P

    assert P.in_container(env={}, dockerenv=str(tmp_path / "nope")) is False
    (tmp_path / ".dockerenv").write_text("")
    assert P.in_container(env={}, dockerenv=str(tmp_path / ".dockerenv"))
    assert P.in_container(env={"NVIDIA_BUILD_ID": "123"}, dockerenv=str(tmp_path / "nope"))
    good = {"vllm": "0.33.0", "torch": "2.15.0a0+abc", "transformers": "5.20.2", "trl": "1.19.0"}
    r = P.Report()
    P.check_container(r, good)
    pins_ok = r.fails
    r2 = P.Report()
    P.check_container(r2, {**good, "torch": "2.16.0", "transformers": "5.24.1"})
    assert r2.fails == pins_ok + 2 and "container pin torch" in capsys.readouterr().out


def test_vllm_check_script_with_a_fake_vllm(monkeypatch, capsys):
    import sys
    import types

    from src.rl.scripts import vllm_check as V

    texts = {"mk-sq": "Ky ligj hyn në fuqi.", "sq-mk": "Овој закон влегува во сила."}

    class FakeLLM:
        def __init__(self, **kw):
            FakeLLM.kw = kw

        def generate(self, prompts, sp):
            assert len(prompts) == 4 and all("<start_of_turn>" in p or p for p in prompts)
            dirs = [s["direction"] for s in V.SAMPLES]
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text=texts[d], token_ids=[1] * 6)]) for d in dirs]

    fake = types.SimpleNamespace(__version__="0.33.0", LLM=FakeLLM, SamplingParams=lambda **k: k)
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setattr("src.rl.common.load_processor", lambda cfg: "proc")
    monkeypatch.setattr("src.rl.common.render_prompts", lambda proc, rows: [f"<start_of_turn>{r['src']}" for r in rows])
    monkeypatch.setattr("src.rl.common.stop_ids", lambda proc: {1, 106})
    assert V.main([]) == 0
    out = capsys.readouterr().out
    assert "VLLM_CHECK PASS" in out and "tokens/s" in out
    assert FakeLLM.kw["gpu_memory_utilization"] == 0.4 and FakeLLM.kw["max_model_len"] == 1024
    texts["mk-sq"] = "Овој закон."  # wrong script for Albanian -> FAIL
    assert V.main([]) == 1 and "VLLM_CHECK FAIL" in capsys.readouterr().out

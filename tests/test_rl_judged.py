"""RL readiness: Qwen-only judge profile, log-only / reward modes, one judge down, half-open breaker, --hours."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from src.rl import config as C
from src.rl.grpo import resolve_stop
from src.rl.judges import JudgeClient, JudgeItem, TransientError, active_models, build_panel, env_status, run_sync
from src.rl.reward import CombinedReward, Group

MK = "Овој закон влегува во сила осмиот ден од денот на објавувањето."
REF = "Ky ligj hyn në fuqi ditën e tetë nga dita e botimit."
GOOD = [REF, "Ky ligj hyn në fuqi në ditën e tetë nga dita e botimit.",
        "Ky ligj hyn në fuqi ditën e tetë pas botimit.", "Ligji hyn në fuqi ditën e tetë nga botimi."]
W = {"chrf": 1.0, "metricx": 0.5, "judge": 0.25}
RCFG = {"weights": {"legal": W, "general": W}, "min_spread": {"chrf": 2.0, "metricx": 0.5, "judge": 1.0},
        "gate_floor_margin": 1.0, "gate_floor_none_pass": -3.0, "number_penalty": 1.0, "skip_step_fail_frac": 0.10,
        "max_judge_skips": 5, "langid_mode": "off", "number_mode": "penalty", "length_ratio": [0.33, 3.0]}
ENV = {"LITELLM_BASE_URL": "http://x", "LITELLM_API_KEY": "k", "JUDGE_GEMMA_MODEL": "gemma-m",
       "JUDGE_QWEN_MODEL": "qwen-m"}


class FakeTransport:
    """OpenAI-compatible transport stand-in: per-model replies; models in ``down`` raise HTTP 500."""

    def __init__(self, reply, down=()):
        self.reply, self.down, self.calls = reply, set(down), []

    async def chat(self, messages, *, model, max_tokens, temperature, schema, extra_body):
        self.calls.append(model)
        if model in self.down:
            raise TransientError("http 500: api_key client option must be set")
        return json.dumps({"errors": self.reply(messages[-1]["content"])})

    async def aclose(self):
        pass


def errs(text):
    out = []
    if "pas botimit" in text:
        out.append({"span": "pas botimit", "category": "accuracy", "severity": "major"})
    if "Ligji hyn" in text:
        out.append({"span": "Ligji", "category": "fluency", "severity": "minor"})
    return out


def jcfg(**kw):
    j = dict(C.load(profile="fast_hf_judged")["judges"])
    j.update(retries=0, cache=None, **kw)
    return j


def reward(j, transport, metricx=lambda s, h: [3.0] * len(h)):
    panel = build_panel(j, None, env=ENV, transport=transport)
    for c in panel.clients.values():
        c.backoff_s = 0.0
    return CombinedReward(RCFG, j, num_generations=4, metricx=metricx, panel=panel), panel


def plain_rewards(groups):
    return CombinedReward(RCFG, {"enabled": False}, num_generations=4,
                          metricx=lambda s, h: [3.0] * len(h)).score(groups)[0]


def group(hyps=GOOD):
    return Group(MK, REF, "mk-sq", "legal", hyps, [False] * len(hyps))


def test_judged_profiles_load():
    for prof in ("fast_hf_judged", "vllm_judged"):
        c = C.load(profile=prof)
        j = c["judges"]
        assert j["enabled"] and j["use"] == ["qwen"] and j["coverage"] == 0.25 and j["mode"] == "log_only"
        assert c["reward"]["weights"]["legal"]["judge"] == 0.25
    assert C.load()["judges"]["enabled"] is False  # default stays judges OFF
    assert C.load(profile="fast_hf_judged", overrides={"judges.mode": "reward"})["judges"]["mode"] == "reward"


def test_use_filters_models_and_env():
    j = jcfg()
    assert list(active_models(j)) == ["qwen"]
    st = env_status(j, {"LITELLM_BASE_URL": "x", "LITELLM_API_KEY": "y", "JUDGE_QWEN_MODEL": "q"})
    assert "JUDGE_GEMMA_MODEL" not in st and all(st.values())
    with pytest.raises(SystemExit):
        active_models({**j, "use": ["nope"]})


def test_single_judge_reward_mode_counts_only_major_core_errors():
    tr = FakeTransport(errs)
    rw, panel = reward(jcfg(mode="reward", coverage=1.0), tr)
    assert panel.names == ["qwen"]
    rewards, stats = rw.score([group()])
    r, base = rewards[0], plain_rewards([group()])[0]
    assert r[2] < base[2] and r[3] > base[3]  # the MAJOR accuracy error lowers item 2 (relative to the group)
    sig = rw.last_signals
    assert sig[2].judge == 4.0 and sig[3].judge == 0.0  # minor fluency error: not counted
    assert "judge/agreement_rate" not in stats  # one judge: no two-judge agreement, no division by zero
    assert stats["judge/major_rate"] == pytest.approx(0.25) and stats["judge/spans"] == pytest.approx(0.5)
    assert set(tr.calls) == {"qwen-m"}


def test_log_only_leaves_the_reward_untouched_but_logs():
    tr = FakeTransport(errs)
    rw, _ = reward(jcfg(coverage=1.0), tr)  # profile default: log_only
    rewards, stats = rw.score([group()])
    plain = CombinedReward(RCFG, {"enabled": False}, num_generations=4,
                           metricx=lambda s, h: [3.0] * len(h)).score([group()])[0]
    assert rewards[0] == pytest.approx(plain[0])
    assert stats["judge/log_only"] == 1.0 and stats["judge/major_rate"] == pytest.approx(0.25)
    assert stats["judge/calls"] == 4


def test_unjudged_groups_get_no_judge_term():
    tr = FakeTransport(errs)
    rw, _ = reward(jcfg(mode="reward", coverage=0.5), tr)
    groups = [group(), group()]
    rewards, stats = rw.score(groups, step=3)
    plain = CombinedReward(RCFG, {"enabled": False}, num_generations=4,
                           metricx=lambda s, h: [3.0] * len(h)).score(groups)[0]
    assert stats["judge/groups_judged"] == 1.0
    same = [rewards[g] == pytest.approx(plain[g]) for g in range(2)]
    assert sorted(same) == [False, True]  # exactly one group judged; the other is chrF + MetricX only


def test_gemma_500_falls_back_to_qwen_and_keeps_the_run_alive():
    tr = FakeTransport(errs, down={"gemma-m"})
    j = jcfg(mode="reward", coverage=1.0, use=None, circuit_breaker={"failures": 3, "cooldown_s": 300})
    rw, panel = reward(j, tr)
    assert panel.names == ["gemma", "qwen"]
    for step in range(3):
        rewards, stats = rw.score([group()], step=step)
        assert stats["judge/term_dropped"] == 0.0 and stats["judge/disabled"] == 0.0
        assert stats["judge/gemma_down"] == 1.0 and stats["judge/qwen_down"] == 0.0
        assert stats["judge/judges_used"] == 1.0
        assert rewards[0][2] < plain_rewards([group()])[0][2]  # Qwen's MAJOR error still shapes the reward
    gemma_calls = tr.calls.count("gemma-m")
    rw.score([group()], step=4)
    assert tr.calls.count("gemma-m") == gemma_calls  # breaker open: Gemma is no longer called


def test_all_judges_down_drops_only_the_judge_term():
    tr = FakeTransport(errs, down={"gemma-m", "qwen-m"})
    rw, _ = reward(jcfg(mode="reward", coverage=1.0, use=None), tr)
    rewards, stats = rw.score([group()])
    plain = CombinedReward(RCFG, {"enabled": False}, num_generations=4,
                           metricx=lambda s, h: [3.0] * len(h)).score([group()])[0]
    assert stats["judge/term_dropped"] == 1.0 and stats["judge/judges_used"] == 0.0
    assert rewards[0] == pytest.approx(plain[0])


def test_breaker_half_open_reopens_on_one_failure(monkeypatch):
    tr = FakeTransport(errs, down={"m"})
    c = JudgeClient(name="g", model="m", transport=tr, retries=0, backoff_s=0.0, breaker_failures=3,
                    breaker_cooldown_s=100.0)
    item = JudgeItem("mk-sq", "legal", MK, REF)
    for _ in range(3):
        run_sync(c.judge(item))
    assert len(tr.calls) == 3 and run_sync(c.judge(item)).failure == "circuit"
    c._open_until = 0.0  # cooldown over: one probe
    run_sync(c.judge(item))
    assert len(tr.calls) == 4 and run_sync(c.judge(item)).failure == "circuit"  # one failed probe re-opens


def test_resolve_stop_hours_and_past_dates():
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    assert resolve_stop(hours=5, now=now) == now + timedelta(hours=5)
    assert resolve_stop(now=now) is None
    assert resolve_stop("2026-12-24T18:00+00:00", now=now) == datetime(2026, 12, 24, 18, 0, tzinfo=UTC)
    for bad in ({"stop_at": "2026-12-18T19:00+00:00"}, {"hours": 0}, {"stop_at": "2026-12-25T00:00", "hours": 1}):
        with pytest.raises(SystemExit):
            resolve_stop(now=now, **bad)


def test_benchmark_qwen_loads_dotenv_before_parsing(monkeypatch, tmp_path):
    import src.eval.benchmark_qwen as B

    (tmp_path / ".env").write_text("QWEN_MODEL=from-dotenv\nLITELLM_BASE_URL=http://dotenv\n")
    monkeypatch.setattr(B, "ROOT", tmp_path)
    monkeypatch.setenv("QWEN_MODEL", "x")  # recorded, so the value .env sets is undone after the test
    monkeypatch.delenv("QWEN_MODEL")
    monkeypatch.setenv("LITELLM_BASE_URL", "http://exported")  # an exported var wins over .env
    seen = {}

    class Stop(Exception):
        pass

    def fake_parse(self, argv=None, namespace=None):
        seen.update({a.dest: a.default for a in self._actions})
        raise Stop

    monkeypatch.setattr(B.argparse.ArgumentParser, "parse_args", fake_parse)
    with pytest.raises(Stop):
        B.main([])
    assert seen["model"] == "from-dotenv" and seen["base_url"] == "http://exported"


def test_preflight_judge_call_fails_loudly_on_http_500():
    from src.rl.scripts.preflight import Report, check_judges_live

    cfg = C.load(profile="fast_hf_judged", overrides={"judges.use": None})
    r = Report()
    check_judges_live(r, cfg, transport=FakeTransport(
        lambda t: [{"span": "e pestë", "category": "number", "severity": "major"}], down={"gemma-m"}), env=ENV)
    assert r.fails == 1  # Gemma's 500 is a FAIL ...
    ok = Report()
    check_judges_live(ok, C.load(profile="fast_hf_judged"), transport=FakeTransport(
        lambda t: [{"span": "e pestë", "category": "number", "severity": "major"}], down={"gemma-m"}), env=ENV)
    assert ok.fails == 0  # ... and the Qwen-only profile passes
    off = Report()
    check_judges_live(off, C.load(), transport=FakeTransport(lambda t: []), env=ENV)
    assert off.fails == 0  # judges disabled: no call


# ── judge_validate ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_perturbations_change_the_text_where_they_say():
    import random

    from src.rl.scripts import judge_validate as V

    sq = "Komisioni nga paragrafi 3 i këtij neni mban mbledhje pas çdo sesioni, dhe kryen revision të zbatimit."
    t, sp = V.perturb_number(sq)
    assert "paragrafi 4 " in t and t[sp[0][0]:sp[0][1]] == "4"
    t, sp = V.perturb_negation(sq, "sq")
    assert "nuk kryen" in t and t[sp[0][0]:sp[0][1]] == "nuk"  # before the verb, not the noun "revision"
    t, _ = V.perturb_negation("Ministri nuk e miraton planin vjetor të punës.", "sq")
    assert "nuk" not in t  # an existing negation is removed
    mk = "Министерството ќе ги утврди условите во рок од 30 дена согласно со членот 5."
    t, sp = V.perturb_negation(mk, "mk")
    assert "нема да ги" in t and t[sp[0][0]:sp[0][1]] == "нема да"
    t, sp = V.perturb_slavic(mk, random.Random(0))
    assert t != mk and all(t[a:b] in V.SLAVIC.values() or t[a:b].lower() in V.SLAVIC.values() for a, b in sp)
    t, _ = V.perturb_drop_clause(sq)
    assert len(t) < len(sq) and t.startswith("Komisioni")
    assert len(V.perturb_truncate(sq)[0].split()) < len(sq.split())
    assert V.perturb_number("Pa numra këtu.") is None


def test_judge_validate_end_to_end_with_fake_judge(tmp_path, monkeypatch):
    from src.rl.scripts import judge_validate as V

    rows = [{"id": f"h{i}", "domain": "legal",
             "mk": f"Комисијата од ставот {i} на овој член, ги разгледува барањата и донесува одлука во рок од 15 дена.",
             "sq": f"Komisioni nga paragrafi {i} i këtij neni, i shqyrton kërkesat dhe merr vendim në afat prej 15 ditësh."}
            for i in range(1, 6)]
    out_dir = tmp_path / "rl"
    (out_dir / "data").mkdir(parents=True)
    (out_dir / "data" / "holdout.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    monkeypatch.setenv("RL_OUT_DIR", str(out_dir))
    clean = {r["sq"] for r in rows} | {r["mk"] for r in rows}

    def verdict(prompt):  # a perfect judge: flags anything that is not a clean reference
        if any(c in prompt for c in clean if prompt.rstrip().endswith(c)):
            return []
        return [{"span": "", "category": "accuracy", "severity": "major"}]

    tr = FakeTransport(verdict)
    rc = V.main(["--n", "3"], transport=tr, env=ENV)
    rep = json.loads((out_dir / "judge_validate.json").read_text())
    s = rep["summary"]
    assert s["by_kind"]["clean"]["n"] == 6 and len(tr.calls) == len(rep["cases"])
    assert "checks" in s and set(s["catch_rate"]) >= {"number", "drop_clause", "negation"}
    assert rc == (0 if s["PASS"] else 1)


# ── review fixes: bounded judge time, breaker inside the queue, --hours lifts max_steps, redaction ──────────────────
class HangingTransport(FakeTransport):
    async def chat(self, messages, *, model, **kw):
        import asyncio

        self.calls.append(model)
        await asyncio.sleep(3600)


def test_hung_judge_server_costs_at_most_the_step_deadline():
    import time

    tr = HangingTransport(lambda t: [])
    rw, panel = reward(jcfg(mode="reward", coverage=1.0, step_deadline_s=0.5), tr)
    groups = [group() for _ in range(4)]  # 16 items, as in fast_hf_judged
    t0 = time.monotonic()
    rewards, stats = rw.score(groups)
    assert time.monotonic() - t0 < 3.0
    assert stats["judge/term_dropped"] == 1.0 and stats["judge/fail_rate"] == 1.0
    plain = plain_rewards(groups)
    assert all(rewards[g] == pytest.approx(plain[g]) for g in range(4))  # only the judge term drops
    assert len(tr.calls) == 1  # concurrency 1: one call in flight, the rest were still queued


def test_breaker_is_rechecked_after_the_queue():
    tr = FakeTransport(lambda t: [], down={"qwen-m"})
    panel = build_panel(jcfg(circuit_breaker={"failures": 2, "cooldown_s": 300}), None, env=ENV, transport=tr)
    items = [JudgeItem("mk-sq", "legal", MK, f"{REF} ({i})") for i in range(16)]
    res = panel.run(items)["qwen"]
    assert len(tr.calls) == 2  # all 16 started together; after 2 failures the queued 14 fail fast
    assert sum(r.failure == "circuit" for r in res) == 14


def test_half_open_probe_is_serialised():
    tr = FakeTransport(lambda t: [], down={"m"})
    c = JudgeClient(name="g", model="m", transport=tr, retries=0, backoff_s=0.0, concurrency=4,
                    breaker_failures=2, breaker_cooldown_s=100.0)
    items = [JudgeItem("mk-sq", "legal", MK, f"{REF} ({i})") for i in range(8)]
    run_sync(c.judge_many(items[:2]))
    assert len(tr.calls) == 2 and c.is_open()
    c._open_until = 0.0  # cooldown over
    res = run_sync(c.judge_many(items))  # 8 calls at concurrency 4: ONE probe, the others see it re-open the breaker
    assert len(tr.calls) == 3 and sum(r.failure == "circuit" for r in res) == 7


def test_hours_lifts_max_steps_and_caps_the_projection(monkeypatch):
    import src.rl.grpo as G

    seen = {}

    def fake_train(cfg, max_steps=None, smoke=False, **kw):
        seen["max_steps"] = max_steps
        return None, {}

    monkeypatch.setattr(G, "train", fake_train)
    monkeypatch.setattr("src.rl.judges.load_dotenv", lambda p: 0)
    G.main(["--hours", "2"])
    assert seen["max_steps"] == G.LIFTED_MAX_STEPS
    G.main(["--hours", "2", "--max-steps", "40"])
    assert seen["max_steps"] == 40  # an explicit --max-steps still wins
    G.main([])
    assert seen["max_steps"] is None  # no wall-clock stop: grpo.max_steps from the config
    now = datetime(2026, 12, 24, tzinfo=UTC)
    assert G.projected_steps(1.0, now + timedelta(days=30), now=now, cap=G.LIFTED_MAX_STEPS) == G.LIFTED_MAX_STEPS


def test_judge_mode_needs_a_judged_profile_and_stop_at_needs_an_offset():
    import src.rl.grpo as G

    with pytest.raises(SystemExit, match="judged"):
        G.main(["--judge-mode", "reward"])
    with pytest.raises(SystemExit, match="offset"):
        resolve_stop("2027-01-02T10:00")


def test_redact_masks_key_like_text():
    from src.rl.judges import redact

    msg = redact("http 401: bad key sk-abcDEF123456 / Authorization: Bearer xyz.789 / tok " + "a1" * 20)
    assert "sk-abc" not in msg and "xyz.789" not in msg and "a1a1a1a1" not in msg and msg.count("[REDACTED]") == 3


class BrokenTransport(FakeTransport):
    async def chat(self, messages, *, model, **kw):
        self.calls.append(model)
        raise RuntimeError("unexpected: e.g. httpx.DecodingError / ssl / KeyError while parsing")


def test_unexpected_transport_error_drops_only_the_judge_term():
    tr = BrokenTransport(lambda t: [])
    rw, panel = reward(jcfg(mode="reward", coverage=1.0, circuit_breaker={"failures": 3, "cooldown_s": 300}), tr)
    rewards, stats = rw.score([group()])  # must not raise
    assert stats["judge/term_dropped"] == 1.0 and stats["judge/fail_rate"] == 1.0
    assert rewards[0] == pytest.approx(plain_rewards([group()])[0])
    assert panel.clients["qwen"].is_open()  # 4 unexpected errors counted toward the breaker (failures=3)
    res = panel.run([JudgeItem("mk-sq", "legal", MK, REF + " x")])["qwen"][0]
    assert not res.ok and res.failure == "circuit"

"""src/rl/reward.py: the single combined reward (gate floor, domain weights, min-spread, judge fallback, skip)."""

from __future__ import annotations

import numpy as np
import pytest

from src.rl.judges import JudgeResult
from src.rl.reward import CombinedReward, Group, ItemSignals, combine_group, zscore

W_LEGAL = {"chrf": 1.0, "metricx": 0.5, "judge": 0.5}
W_GENERAL = {"chrf": 0.5, "metricx": 1.0, "judge": 0.5}
SPREAD = {"chrf": 2.0, "metricx": 0.5, "judge": 1.0}
RCFG = {"weights": {"legal": W_LEGAL, "general": W_GENERAL}, "min_spread": SPREAD, "gate_floor_margin": 1.0,
        "gate_floor_none_pass": -3.0, "number_mode": "penalty", "number_penalty": 1.0, "langid_mode": "off",
        "length_ratio": [0.33, 3.0], "skip_step_fail_frac": 0.10, "metricx": {"enabled": True}}

MK = "Овој закон влегува во сила осмиот ден од денот на објавувањето."
REF = "Ky ligj hyn në fuqi ditën e tetë nga dita e botimit."


def sig(chrf, mx, judge=None, passed=True, num=False, failed=False):
    return ItemSignals(passed=passed, chrf=chrf, metricx=mx, judge=judge, number_mismatch=num, judge_failed=failed)


def test_gate_floor_below_every_passing_item():
    items = [sig(80, 2), sig(40, 9), sig(None, None, passed=False), sig(60, 5)]
    r = combine_group(items, W_LEGAL, SPREAD)
    assert r[2] == pytest.approx(min(r[0], r[1], r[3]) - 1.0)
    assert r[2] < min(r[i] for i in (0, 1, 3))


def test_gate_floor_when_none_pass():
    r = combine_group([sig(None, None, passed=False)] * 3, W_LEGAL, SPREAD)
    assert r == [-3.0, -3.0, -3.0]


def test_domain_weights_change_the_ranking():
    # item 0: better chrF, worse MetricX; item 1: the reverse
    items = [sig(80, 6), sig(70, 2)]
    legal = combine_group(items, W_LEGAL, SPREAD)
    general = combine_group(items, W_GENERAL, SPREAD)
    assert legal[0] > legal[1]  # legal weights chrF more
    assert general[1] > general[0]  # general weights MetricX more


def test_min_spread_floor():
    z = zscore(__import__("numpy").array([50.0, 50.5]), 2.0)  # std 0.25 -> floored at 2
    assert z.tolist() == pytest.approx([-0.125, 0.125])
    # tiny chrF differences must not outweigh a real MetricX difference
    items = [sig(50.0, 8.0), sig(50.5, 2.0)]
    r = combine_group(items, W_LEGAL, SPREAD)
    assert r[1] > r[0]


def test_number_penalty():
    r = combine_group([sig(70, 3, num=True), sig(70, 3)], W_LEGAL, SPREAD, number_penalty=1.0)
    assert r[1] - r[0] == pytest.approx(1.0)


def test_failed_judge_gets_group_mean_not_zero_errors():
    items = [sig(70, 3, judge=0.0), sig(70, 3, judge=8.0), sig(70, 3, judge=None, failed=True)]
    r = combine_group(items, {"chrf": 0, "metricx": 0, "judge": 1.0}, SPREAD)
    assert r[2] == pytest.approx((r[0] + r[1]) / 2)  # mean penalty 4 -> exactly in the middle
    assert r[0] > r[2] > r[1]


def test_judge_term_dropped_when_nothing_judged():
    items = [sig(80, 3), sig(60, 3)]
    a = combine_group(items, W_LEGAL, SPREAD)
    b = combine_group(items, {**W_LEGAL, "judge": 0.0}, SPREAD)
    assert a == pytest.approx(b)


class FakePanel:
    """Returns scripted results; ``fail`` = indices (in call order) whose qwen call fails."""

    names = ["gemma", "qwen"]

    def __init__(self, errors_for, fail=()):
        self.errors_for, self.fail, self.calls = errors_for, set(fail), 0

    def run(self, items):
        self.calls += len(items)
        out = {"gemma": [], "qwen": []}
        for i, it in enumerate(items):
            e = self.errors_for(it.translation)
            out["gemma"].append(JudgeResult(True, e))
            out["qwen"].append(JudgeResult(False, failure="http") if i in self.fail else JudgeResult(True, e))
        return out


def group(hyps, domain="legal"):
    return Group(MK, REF, "mk-sq", domain, hyps, [False] * len(hyps))


GOOD = [REF, "Ky ligj hyn në fuqi në ditën e tetë nga dita e botimit.",
        "Ky ligj hyn në fuqi ditën e tetë pas botimit.", "Ligji hyn në fuqi ditën e tetë nga botimi."]


def test_combined_reward_end_to_end_with_judges():
    def errs(t):
        return [{"span": "pas botimit", "category": "accuracy", "severity": "major"}] if "pas botimit" in t else []

    panel = FakePanel(errs)
    rw = CombinedReward(RCFG, {"enabled": True, "coverage": 1.0}, num_generations=4, metricx=lambda s, h: [3.0] * len(h),
                        panel=panel)
    rewards, stats = rw.score([group(GOOD)])
    r = rewards[0]
    assert r[2] == min(r)  # the judged error lowers it
    assert stats["judge/agreement_rate"] == 1.0 and stats["judge/fail_rate"] == 0
    assert stats["judge/gemma_penalty_mean"] == pytest.approx(1.0)  # 4 / 4 items
    assert panel.calls == 4


def test_too_many_failed_calls_drop_only_the_judge_term():
    panel = FakePanel(lambda t: [], fail={0, 1})  # 2 of 8 calls fail = 25% > 10%
    mx = lambda s, h: [1.0 + i for i in range(len(h))]  # noqa: E731
    rw = CombinedReward(RCFG, {"enabled": True, "coverage": 1.0}, num_generations=4, metricx=mx, panel=panel)
    rewards, stats = rw.score([group(GOOD)])
    no_judge = CombinedReward(RCFG, {"enabled": False}, num_generations=4, metricx=mx).score([group(GOOD)])[0]
    assert rewards[0] == pytest.approx(no_judge[0])  # chrF + MetricX still count; rewards are NOT zeroed
    assert any(abs(x) > 0.1 for x in rewards[0])
    assert stats["judge/term_dropped"] == 1.0 and stats["judge/disabled"] == 0.0


class DeadPanel(FakePanel):
    """Every call of BOTH judges fails (with one judge down the other carries the step: test_rl_judged.py)."""

    def run(self, items):
        self.calls += len(items)
        return {n: [JudgeResult(False, failure="http") for _ in items] for n in self.names}


def test_judges_switch_off_after_n_dropped_steps_in_a_row():
    panel = DeadPanel(lambda t: [])  # every call of both judges fails
    rw = CombinedReward({**RCFG, "max_judge_skips": 3}, {"enabled": True, "coverage": 1.0}, num_generations=4,
                        metricx=None, panel=panel)
    for step in range(3):
        _, stats = rw.score([group(GOOD)], step=step)
    assert stats["judge/disabled"] == 1.0 and rw.panel is None
    calls = panel.calls
    rw.score([group(GOOD)], step=4)
    assert panel.calls == calls  # no more judge calls


def test_metricx_nonfinite_scores_are_guarded():
    rw = CombinedReward(RCFG, None, num_generations=4, metricx=lambda s, h: [float("nan"), 2.0, float("inf"), 3.0])
    rewards, stats = rw.score([group(GOOD)])
    assert all(np.isfinite(rewards[0])) and stats["reward/metricx_nonfinite"] == 2.0
    assert rw.last_signals[0].metricx == 25.0


def test_one_failed_call_under_threshold_uses_group_mean():
    panel = FakePanel(lambda t: [{"span": "tetë", "category": "number", "severity": "major"}] if t == REF else [],
                      fail={3})  # 1 of 8 calls fails = 12.5% > 10% -> skip; use 11 items to stay under
    hyps = GOOD + GOOD + GOOD[:3]  # 11 items -> 22 calls, 1 failure = 4.5%
    rw = CombinedReward({**RCFG, "weights": {"legal": {"chrf": 0, "metricx": 0, "judge": 1.0}}},
                        {"enabled": True, "coverage": 1.0}, num_generations=11, metricx=None, panel=panel)
    rewards, stats = rw.score([group(hyps)])
    assert stats["judge/term_dropped"] == 0.0
    assert rw.last_signals[3].judge_failed


def test_gated_items_are_not_sent_to_judges_and_get_floor():
    panel = FakePanel(lambda t: [])
    hyps = GOOD[:3] + ["Ky ligj hyn hyn hyn hyn hyn hyn në fuqi"]
    rw = CombinedReward(RCFG, {"enabled": True, "coverage": 1.0}, num_generations=4,
                        metricx=lambda s, h: [2.0] * len(h), panel=panel)
    rewards, _ = rw.score([group(hyps)])
    assert panel.calls == 3
    assert rewards[0][3] < min(rewards[0][:3])


def test_coverage_fraction_and_disabled_judges():
    panel = FakePanel(lambda t: [])
    rw = CombinedReward(RCFG, {"enabled": True, "coverage": 0.5}, num_generations=4, metricx=None, panel=panel)
    rw.score([group(GOOD), group(GOOD), group(GOOD), group(GOOD)], step=3)
    assert panel.calls == 2 * 4  # 2 of 4 groups judged
    off = FakePanel(lambda t: [])
    rw = CombinedReward(RCFG, {"enabled": False}, num_generations=4, metricx=None, panel=off)
    rw.score([group(GOOD)])
    assert off.calls == 0


def test_trl_call_signature_truncation_and_logging():
    logged, extra = {}, {}
    rw = CombinedReward(RCFG, None, num_generations=4, stop_ids={1}, metricx=lambda s, h: [2.0] * len(h))
    ids = [[5, 1], [5, 1], [5, 6, 7], [5, 1]]  # the third ran out of tokens: truncated
    out = rw(prompts=["p"] * 4, completions=GOOD, completion_ids=ids, src=[MK] * 4, ref=[REF] * 4,
             direction=["mk-sq"] * 4, domain=["legal"] * 4,
             log_metric=lambda k, v: logged.__setitem__(k, v), log_extra=lambda k, v: extra.__setitem__(k, v))
    assert len(out) == 4 and out[2] == min(out) and out[2] < min(out[0], out[1], out[3])
    assert "truncated" in rw.last_signals[2].reasons
    assert logged["reward/gate_truncated_rate"] == 0.25 and "time/reward_metricx_s" in logged
    assert extra["gate"][2] == "truncated"
    with pytest.raises(ValueError):
        rw(prompts=["p"] * 3, completions=GOOD[:3], src=[MK] * 3, ref=[REF] * 3, direction=["mk-sq"] * 3,
           domain=["legal"] * 3)


def test_langid_gate_without_a_model_fails_loudly():
    with pytest.raises(ValueError, match="langid_mode"):
        CombinedReward({**RCFG, "langid_mode": "gate"}, None, num_generations=4)
    from src.rl.common import load_lid_if_needed

    assert load_lid_if_needed(RCFG) is None


def test_length_ratio_and_per_category_counts_are_logged():
    def errs(t):
        return [{"span": "pas botimit", "category": "fluency", "severity": "minor"}] if "pas botimit" in t else []

    rw = CombinedReward(RCFG, {"enabled": True, "coverage": 1.0}, num_generations=4, metricx=None,
                        panel=FakePanel(errs))
    _, stats = rw.score([group(GOOD)])
    assert stats["reward/len_ratio_hyp_src"] == pytest.approx(
        sum(len(h) for h in GOOD) / len(GOOD) / len(MK), rel=1e-6)
    assert stats["judge/gemma_legal_fluency_count"] == 1.0 and stats["judge/qwen_legal_fluency_count"] == 1.0
    assert stats["judge/gemma_legal_terminology_count"] == 0.0  # zero-filled watch categories

"""The single combined GRPO reward (plan §4.2). TRL stays at its default ``sum_then_normalize`` with this one
function, so gates and per-domain weights are not cancelled out:

1. gates (``src.rl.gates``): a failing completion gets the group floor, no judge call;
2. for passing completions, chrF, -MetricX and -judge penalty are z-scored *within the group* with a
   minimum-spread floor (``z = (x - mean) / max(std, min_spread)``), multiplied by the sentence's domain weights
   and summed; a number mismatch subtracts ``number_penalty``;
3. gated completions get ``lowest passing reward - margin`` (or ``gate_floor_none_pass`` if none pass).

Judges: a completion's judge penalty is the sentence penalty of the errors *both* judges mark
(``src.rl.spans.agree``). A failed call (either judge) gets the group mean of the successful passing ones; if
more than ``skip_step_fail_frac`` of the step's judge calls fail, the judge term is dropped for that step (chrF and
MetricX still count); after ``max_judge_skips`` such steps in a row the judges are switched off for the rest of the
run (logged as ``judge/disabled``).
Every raw signal is logged per judge (``log_metric``), plus the two judges' agreement rate.
"""

from __future__ import annotations

import random
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.rl import gates as G
from src.rl.judges import JudgeItem, JudgePanel
from src.rl.spans import agree, agreement_rate, locate_all, sentence_penalty

METRICS = ("chrf", "metricx", "judge")


@dataclass
class Group:
    """One source and its G completions."""

    src: str
    ref: str
    direction: str  # mk-sq | sq-mk
    domain: str  # legal | general
    hyps: list[str]
    truncated: list[bool] = field(default_factory=list)

    @property
    def tgt(self) -> str:
        return self.direction.split("-")[1]


@dataclass
class ItemSignals:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    number_mismatch: bool = False
    chrf: float | None = None
    metricx: float | None = None
    judge: float | None = None  # agreed sentence penalty; None = not judged
    judge_failed: bool = False
    per_judge: dict[str, float | None] = field(default_factory=dict)


def zscore(values: np.ndarray, min_spread: float) -> np.ndarray:
    if len(values) == 0:
        return values
    return (values - values.mean()) / max(float(values.std()), float(min_spread))


def combine_group(items: Sequence[ItemSignals], weights: dict[str, float], min_spread: dict[str, float],
                  number_penalty: float = 1.0, floor_margin: float = 1.0,
                  floor_none_pass: float = -3.0) -> list[float]:
    """Rewards for one group from its signals (pure; see the module docstring)."""
    n = len(items)
    ok = [i for i, s in enumerate(items) if s.passed]
    rewards = np.zeros(n, dtype=np.float64)
    if ok:
        total = np.zeros(len(ok))
        for m in METRICS:
            w = float(weights.get(m, 0.0))
            if w == 0.0:
                continue
            raw: list[float | None] = [getattr(items[i], m) for i in ok]
            if m == "judge":
                good = [v for i, v in zip(ok, raw, strict=True) if v is not None and not items[i].judge_failed]
                if not good:
                    continue  # nothing judged in this group (coverage, disabled, all failed): term dropped
                fill = float(np.mean(good))
                raw = [fill if (v is None or items[i].judge_failed) else v for i, v in zip(ok, raw, strict=True)]
            if any(v is None for v in raw):
                continue  # signal unavailable for this group
            x = np.asarray(raw, dtype=np.float64)
            if m in ("metricx", "judge"):
                x = -x  # lower is better
            total += w * zscore(x, min_spread.get(m, 1e-6))
        total -= number_penalty * np.array([items[i].number_mismatch for i in ok], dtype=np.float64)
        rewards[ok] = total
        floor = float(total.min()) - floor_margin
    else:
        floor = floor_none_pass
    for i, s in enumerate(items):
        if not s.passed:
            rewards[i] = floor
    return rewards.tolist()


def sentence_chrf(hyp: str, ref: str) -> float:
    from sacrebleu.metrics import CHRF

    return float(CHRF().sentence_score(hyp, [ref]).score)


class CombinedReward:
    """The GRPO reward function (TRL calling convention) and the offline scorer for samples / ARPO pairs.

    ``metricx``: ``fn(sources, hyps) -> scores`` (lower is better) or None; ``panel``: a ``JudgePanel`` or None;
    ``lid``: ``fn(text) -> label`` for the language-ID gate (only used when ``langid_mode: gate``).
    """

    __name__ = "combined_reward"  # TRL names reward functions by __name__

    def __init__(self, rcfg: dict[str, Any], jcfg: dict[str, Any] | None = None, *, num_generations: int = 8,
                 stop_ids: set[int] | None = None, metricx: Callable[[Sequence[str], Sequence[str]], list[float]]
                 | None = None, panel: JudgePanel | None = None, lid: Callable[[str], str] | None = None,
                 seed: int = 1) -> None:
        self.rcfg = rcfg
        self.jcfg = jcfg or {"enabled": False}
        self.G = num_generations
        self.stop_ids = stop_ids or set()
        self.metricx = metricx if rcfg.get("metricx", {}).get("enabled", True) else None
        self.panel = panel if self.jcfg.get("enabled") else None
        if rcfg.get("langid_mode", "off") == "gate" and lid is None:
            raise ValueError("reward.langid_mode is 'gate' but no language-ID model was given (load_lid_if_needed)")
        self.lid = lid
        self.seed = seed
        self.last_stats: dict[str, float] = {}
        self.last_signals: list[ItemSignals] = []
        self.judge_skips_in_row = 0
        self.judges_disabled = False

    # ── signals ──────────────────────────────────────────────────────────────────────────────────────
    def _gates(self, groups: Sequence[Group]) -> list[list[ItemSignals]]:
        r = self.rcfg
        out = []
        for g in groups:
            trunc = g.truncated or [False] * len(g.hyps)
            row = []
            for h, t in zip(g.hyps, trunc, strict=True):
                res = G.check(g.src, h, g.tgt, truncated=t, lid=self.lid, langid_mode=r.get("langid_mode", "off"),
                              langid_min_words=int(r.get("langid_min_words", 5)),
                              number_mode=r.get("number_mode", "penalty"),
                              length_ratio=tuple(r.get("length_ratio", (0.33, 3.0))))
                row.append(ItemSignals(res.passed, res.reasons, res.number_mismatch))
            out.append(row)
        return out

    def _judged_groups(self, n_groups: int, step: int) -> set[int]:
        cov = float(self.jcfg.get("coverage", 1.0))
        if cov >= 1.0:
            return set(range(n_groups))
        k = int(round(cov * n_groups))
        return set(random.Random(self.seed * 1_000_003 + step).sample(range(n_groups), k))

    def score(self, groups: Sequence[Group], step: int = 0) -> tuple[list[list[float]], dict[str, float]]:
        """Rewards per group, and the step's stats (also kept in ``last_stats``)."""
        t = {"gates": time.monotonic()}
        sig = self._gates(groups)
        t["chrf"] = time.monotonic()
        for g, row in zip(groups, sig, strict=True):
            for h, s in zip(g.hyps, row, strict=True):
                if s.passed:
                    s.chrf = sentence_chrf(h, g.ref)
        t["metricx"] = time.monotonic()
        nonfinite = 0
        if self.metricx is not None:
            idx = [(gi, i) for gi, row in enumerate(sig) for i, s in enumerate(row) if s.passed]
            if idx:
                scores = self.metricx([groups[gi].src for gi, _ in idx], [groups[gi].hyps[i] for gi, i in idx])
                for (gi, i), v in zip(idx, scores, strict=True):
                    v = float(v)
                    if not np.isfinite(v):  # a NaN/inf score must not poison the group: worst score instead
                        nonfinite += 1
                        v = 25.0
                    sig[gi][i].metricx = v
        t["judges"] = time.monotonic()
        jstats = self._judge(groups, sig, step)
        t["combine"] = time.monotonic()
        stats: dict[str, float] = {}
        if jstats.get("skip"):  # too many failed judge calls: drop the judge term for this step only
            for row in sig:
                for s in row:
                    s.judge, s.judge_failed = None, False
            self.judge_skips_in_row += 1
            if self.judge_skips_in_row >= int(self.rcfg.get("max_judge_skips", 5)) and self.panel is not None:
                print(f"WARNING judges failed on {self.judge_skips_in_row} steps in a row: switching them off")
                self.panel, self.judges_disabled = None, True
        elif jstats.get("judge/calls"):
            self.judge_skips_in_row = 0
        log_only = self.jcfg.get("mode", "reward") == "log_only"
        if log_only:  # judged and logged above; the reward ignores the judge term
            for row in sig:
                for s in row:
                    s.judge, s.judge_failed = None, False
        rewards = []
        for g, row in zip(groups, sig, strict=True):
            w = self.rcfg["weights"][g.domain]
            rewards.append(combine_group(row, w, self.rcfg["min_spread"],
                                             float(self.rcfg.get("number_penalty", 1.0)),
                                             float(self.rcfg.get("gate_floor_margin", 1.0)),
                                             float(self.rcfg.get("gate_floor_none_pass", -3.0))))
        t["end"] = time.monotonic()
        keys = list(t)
        for a, b in zip(keys, keys[1:], strict=False):
            stats[f"time/reward_{a}_s"] = t[b] - t[a]
        flat = [s for row in sig for s in row]
        n = max(len(flat), 1)
        stats["reward/gate_pass_rate"] = sum(s.passed for s in flat) / n
        for reason in ("truncated", "empty", "copy", "script", "length", "repetition", "langid", "numbers"):
            stats[f"reward/gate_{reason}_rate"] = sum(reason in s.reasons for s in flat) / n
        stats["reward/number_mismatch_rate"] = sum(s.number_mismatch for s in flat) / n
        for m in ("chrf", "metricx"):
            vals = [getattr(s, m) for s in flat if getattr(s, m) is not None]
            if vals:
                stats[f"reward/{m}_mean"] = float(np.mean(vals))
        ratios = [len(h.strip()) / max(len(g.ref.strip()), 1) for g in groups for h in g.hyps]
        if ratios:  # hypothesis/reference length (the smoke test's 0.9-1.1 check)
            stats["reward/len_ratio_hyp_ref"] = float(np.mean(ratios))
        src_ratios = [len(h.strip()) / max(len(g.src.strip()), 1) for g in groups for h in g.hyps]
        if src_ratios:  # hypothesis/source length, next to the judge penalty: an early sign of length drift
            stats["reward/len_ratio_hyp_src"] = float(np.mean(src_ratios))
        stats.update({k: v for k, v in jstats.items() if k != "skip"})
        stats["reward/metricx_nonfinite"] = float(nonfinite)
        stats["judge/term_dropped"] = float(bool(jstats.get("skip")))
        stats["judge/disabled"] = float(self.judges_disabled)
        stats["judge/log_only"] = float(log_only)
        allr = [x for row in rewards for x in row]
        stats["reward/combined_mean"] = float(np.mean(allr)) if allr else 0.0
        self.last_stats, self.last_signals = stats, flat
        return rewards, stats

    def _judge(self, groups: Sequence[Group], sig: list[list[ItemSignals]], step: int) -> dict[str, Any]:
        if self.panel is None:
            return {}
        chosen = self._judged_groups(len(groups), step)
        refs: list[tuple[int, int]] = []
        items: list[JudgeItem] = []
        for gi in sorted(chosen):
            g = groups[gi]
            for i, (h, s) in enumerate(zip(g.hyps, sig[gi], strict=True)):
                if s.passed:
                    refs.append((gi, i))
                    items.append(JudgeItem(g.direction, g.domain, g.src, h.strip()))
        if not items:
            return {"judge/calls": 0.0}
        res = self.panel.run(items)
        all_names = list(res)
        # a judge that failed EVERY call this step (HTTP 5xx, circuit open) is left out, so the others still count:
        # with two judges and one down, the step falls back to the single healthy judge instead of being dropped
        names = [n for n in all_names if any(r.ok for r in res[n])] or all_names
        calls_all = len(items) * len(all_names)
        failed_all = sum(not r.ok for n in all_names for r in res[n])
        calls = len(items) * len(names)
        failed = sum(not r.ok for n in names for r in res[n])
        stats: dict[str, Any] = {"judge/calls": float(calls_all), "judge/fail_rate": failed_all / calls_all,
                                 "judge/groups_judged": float(len(chosen)),
                                 "judge/judges_used": float(len(names) if failed < calls else 0)}
        for n in all_names:
            stats[f"judge/{n}_down"] = float(n not in names or failed == calls)
        sev = self.jcfg.get("penalty_severity")
        cats_ok = self.jcfg.get("penalty_categories")

        def counted(errs: list) -> list:  # the errors the reward term counts (all, or e.g. MAJOR accuracy/omission/...)
            return [e for e in errs if (not sev or e.severity == sev) and (not cats_ok or e.category in cats_ok)]

        misses: dict[str, int] = defaultdict(int)
        nerr: dict[str, int] = defaultdict(int)
        cats: dict[str, int] = defaultdict(int)
        den = self.jcfg.get("overlap_denominator", "longer")
        pen: dict[str, list[float]] = defaultdict(list)
        agreement: list[float] = []
        judged_ok, any_major, counted_major, spans = 0, 0, 0, []
        for k, ((gi, i), it) in enumerate(zip(refs, items, strict=True)):
            s = sig[gi][i]
            located = {}
            for n in all_names:
                r = res[n][k]
                if r.ok:
                    loc, miss = locate_all(r.errors or [], it.translation)
                    misses[n] += miss
                    nerr[n] += len(r.errors or [])
                    for e in r.errors or []:  # per judge, domain and category (does the legal-register rule hold?)
                        cats[f"judge/{n}_{it.domain}_{e['category']}_count"] += 1
                    s.per_judge[n] = sentence_penalty(counted(loc))
                    pen[n].append(s.per_judge[n])
                    if n in names:
                        located[n] = loc
                        spans.append(len(loc))
                else:
                    s.per_judge[n] = None
            if names and len(located) == len(names):
                judged_ok += 1
                every = [e for loc in located.values() for e in loc]
                any_major += any(e.severity == "major" for e in every)
                counted_major += any(e.severity == "major" for e in counted(every))
                if len(names) == 2:
                    a, b = counted(located[names[0]]), counted(located[names[1]])
                    s.judge = sentence_penalty(agree(a, b, denominator=den))
                    agreement.append(agreement_rate(located[names[0]], located[names[1]], denominator=den))
                else:  # single judge (judges.use: [qwen], or the other judge down): its own errors
                    s.judge = sentence_penalty(counted(located[names[0]]))
            else:
                s.judge_failed = True
        if judged_ok:
            stats["judge/major_rate"] = any_major / judged_ok  # judged items with >= 1 MAJOR error (any category)
            stats["judge/counted_major_rate"] = counted_major / judged_ok  # ... in the counted categories
        if spans:
            stats["judge/spans"] = float(np.mean(spans))  # located errors per successful judge call
        for n in all_names:
            if pen[n]:
                stats[f"judge/{n}_penalty_mean"] = float(np.mean(pen[n]))
            stats[f"judge/{n}_span_miss_rate"] = misses[n] / nerr[n] if nerr[n] else 0.0
            stats[f"judge/{n}_fail_rate"] = sum(not r.ok for r in res[n]) / len(items)
        if agreement:
            stats["judge/agreement_rate"] = float(np.mean(agreement))
        for n in all_names:  # zero-filled for the categories r2 watches on legal text, so the curves are continuous
            for c in ("fluency", "terminology"):
                cats.setdefault(f"judge/{n}_legal_{c}_count", 0)
        stats.update({k: float(v) for k, v in cats.items()})
        agreed = [sig[gi][i].judge for gi, i in refs if sig[gi][i].judge is not None]
        if agreed:
            stats["judge/agreed_penalty_mean"] = float(np.mean(agreed))
        if failed / calls > float(self.rcfg.get("skip_step_fail_frac", 0.10)):  # over the judges actually used
            stats["skip"] = True
        return stats

    # ── TRL entry point ─────────────────────────────────────────────────────────────────────────────
    def __call__(self, prompts: list[str], completions: list[Any], completion_ids: list[list[int]] | None = None,
                 **kw: Any) -> list[float]:
        texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
        n = len(texts)
        if n % self.G:
            raise ValueError(f"{n} completions is not a multiple of num_generations={self.G}")
        trunc = [G.is_truncated(ids, self.stop_ids) for ids in (completion_ids or [None] * n)]
        groups = []
        for b in range(0, n, self.G):
            groups.append(Group(kw["src"][b], kw["ref"][b], kw["direction"][b], kw["domain"][b],
                                texts[b:b + self.G], trunc[b:b + self.G]))
        state = kw.get("trainer_state")
        rewards, stats = self.score(groups, step=int(getattr(state, "global_step", 0) or 0))
        log_metric = kw.get("log_metric")
        if log_metric is not None:
            for k, v in stats.items():
                log_metric(k, float(v))
        log_extra = kw.get("log_extra")
        if log_extra is not None:
            sig = self.last_signals
            log_extra("gate", [",".join(s.reasons) or "ok" for s in sig])
            for m in ("chrf", "metricx", "judge"):
                log_extra(m, [float("nan") if getattr(s, m) is None else getattr(s, m) for s in sig])
        return [x for row in rewards for x in row]

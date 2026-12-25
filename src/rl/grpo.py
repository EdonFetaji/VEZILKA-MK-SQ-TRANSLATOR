"""GRPO from TG-20 with LoRA (TRL 1.19, vLLM colocate) and the single combined reward.

    python -m src.rl.grpo [--config ...] [--max-steps N] [--resume]
    python -m src.rl.grpo --smoke [--max-steps 50]     # timing per phase + peak memory -> smoke_report.json, PASS/FAIL

Settings (``grpo:`` in the config): LoRA r32/a64, LR 5e-6 constant after 20 warm-up steps, KL beta 1e-3, G = 8,
32 prompts per step, temperature 0.9, top-p 0.95, max_completion_length 320, a checkpoint every 50 steps.
Truncated completions are NOT masked (``mask_truncated_completions=False``): the reward gates penalise them.
Forgetting alarm: greedy chrF++ on a fixed FLORES_DEV + GAZ_DEV subset every ``alarm.every_steps``; training stops
if either direction falls more than ``max_drop`` below step 0 (= TG-20) on ``consecutive`` checks in a row.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.rl import config as C

# TrainerCallback is imported lazily (transformers) so the module imports fast in tests without a model.


def length_buckets(rows: list[dict[str, Any]], batch: int, seed: int, chunk_batches: int = 8) -> list[dict[str, Any]]:
    """Order rows so each consecutive block of ``batch`` prompts (one generation batch, read in order by TRL's sampler
    with ``shuffle_dataset=False``) has similar source lengths: seeded shuffle, sort within chunks of
    ``batch * chunk_batches`` rows by source length, cut into batches, shuffle the batch order. Every row exactly once."""
    import numpy as np

    rng = np.random.default_rng(seed)
    order = [rows[i] for i in rng.permutation(len(rows))]
    size = batch * chunk_batches
    batches = []
    for c in range(0, len(order), size):
        chunk = sorted(order[c:c + size], key=lambda r: len(r["src"]))
        batches += [chunk[b:b + batch] for b in range(0, len(chunk), batch)]
    return [r for i in rng.permutation(len(batches)) for r in batches[i]]


def train_dataset(processor, rows: list[dict[str, Any]]):
    import datasets
    from src.rl.common import render_prompts

    return datasets.Dataset.from_dict({
        "prompt": render_prompts(processor, rows),
        "src": [r["src"] for r in rows], "ref": [r["ref"] for r in rows],
        "direction": [r["direction"] for r in rows], "domain": [r["domain"] for r in rows],
    })


def _callbacks():
    import torch
    from transformers import TrainerCallback

    class StepStats(TrainerCallback):
        """Wall time per optimizer step, peak GPU memory, and the last logged KL / length ratio / reward phases."""

        def __init__(self, path: Path) -> None:
            self.path = path
            self.t = None
            self.steps: list[float] = []
            self.logs: list[dict[str, float]] = []

        def on_step_begin(self, args, state, control, **kw):
            self.t = time.monotonic()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

        def on_step_end(self, args, state, control, **kw):
            if self.t is not None:
                self.steps.append(time.monotonic() - self.t)
            rec = {"step": state.global_step, "seconds": self.steps[-1] if self.steps else None}
            if torch.cuda.is_available():
                rec["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        def on_log(self, args, state, control, logs=None, **kw):
            if logs:
                self.logs.append({k: float(v) for k, v in logs.items() if isinstance(v, (int, float))})

    class ForgettingAlarm(TrainerCallback):
        """State (step-0 base, consecutive bad checks, history) lives in ``alarm.json`` and is reloaded on resume."""

        def __init__(self, rows: dict[str, list[dict]], processor, acfg: dict[str, Any], path: Path,
                     resume: bool = False) -> None:
            self.rows, self.processor, self.acfg, self.path = rows, processor, acfg, path
            self.base: dict[str, float] | None = None
            self.bad = 0
            self.history: list[dict[str, Any]] = []
            if resume and path.exists():
                st = json.loads(path.read_text())
                self.base, self.bad, self.history = st["base"], int(st.get("bad", 0)), st.get("history", [])

        def _save(self) -> None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"base": self.base, "bad": self.bad, "history": self.history},
                                            indent=2) + "\n")

        def _chrf(self, model) -> dict[str, float]:
            from sacrebleu.metrics import CHRF

            from src.eval.decode import decode_direction

            was_training = model.training
            model.eval()
            out = {}
            for d, rows in self.rows.items():
                res = decode_direction(model, self.processor, rows, d, batch_size=16)
                out[d] = CHRF(word_order=2).corpus_score([r["hyp"] for r in res], [[r["ref"] for r in res]]).score
            if was_training:
                model.train()
            return out

        def on_train_begin(self, args, state, control, model=None, **kw):
            if self.base is not None:  # resumed: keep TG-20's step-0 base and the bad-check count
                return
            self.base = self._chrf(model)
            self.history.append({"step": state.global_step, **self.base})
            self._save()

        def on_step_end(self, args, state, control, model=None, **kw):
            every = int(self.acfg.get("every_steps", 0))
            if not every or state.global_step % every:
                return
            now = self._chrf(model)
            drop = {d: self.base[d] - v for d, v in now.items()}
            worse = any(x > float(self.acfg["max_drop"]) for x in drop.values())
            self.bad = self.bad + 1 if worse else 0
            self.history.append({"step": state.global_step, **now, "drop": drop, "alarm": self.bad})
            self._save()
            if self.bad >= int(self.acfg["consecutive"]):
                print(f"FORGETTING ALARM at step {state.global_step}: chrF++ drop {drop}; stopping")
                control.should_training_stop = True
                control.should_save = True

    class StopAt(TrainerCallback):
        """Wall-clock stop: at ``stop_at`` (aware datetime) save a checkpoint and end training cleanly."""

        def __init__(self, stop_at) -> None:
            self.stop_at = stop_at
            self.fired = False

        def on_step_end(self, args, state, control, **kw):
            from datetime import UTC, datetime

            if not self.fired and datetime.now(UTC) >= self.stop_at:
                print(f"STOP-AT {self.stop_at.isoformat()} reached at step {state.global_step}: saving and exiting")
                self.fired = True
                control.should_save = True
                control.should_training_stop = True

    return StepStats, ForgettingAlarm, StopAt


def parse_stop_at(text: str | None):
    """ISO time -> aware datetime (a naive time is local time)."""
    if not text:
        return None
    from datetime import datetime

    t = datetime.fromisoformat(text)
    return t if t.tzinfo else t.astimezone()


def resolve_stop(stop_at: str | None = None, hours: float | None = None, now=None):
    """The wall-clock stop from ``--stop-at`` (ISO time) or ``--hours`` (now + H). A time that is already past is
    refused: a stale date would otherwise end the run cleanly after its first step."""
    from datetime import UTC, datetime, timedelta

    now = now or datetime.now(UTC)
    if stop_at and hours is not None:
        raise SystemExit("give --stop-at or --hours, not both")
    if hours is not None:
        if hours <= 0:
            raise SystemExit(f"--hours must be > 0 (got {hours})")
        return now + timedelta(hours=hours)
    if stop_at and datetime.fromisoformat(stop_at).tzinfo is None:
        # a naive time is read in the process's time zone, and the NGC container runs in UTC (1 h off here)
        raise SystemExit(f"--stop-at {stop_at} has no UTC offset: write e.g. {stop_at}+01:00, or use --hours H")
    stop = parse_stop_at(stop_at)
    if stop is not None and stop <= now:
        raise SystemExit(f"--stop-at {stop.isoformat()} is in the past (now {now.astimezone().isoformat(timespec='minutes')});"
                         " use --hours H for a duration")
    return stop


def alarm_rows(n: int) -> dict[str, list[dict]]:
    """First ``n`` rows of FLORES_DEV and GAZ_DEV (fixed), per direction, in decode.py's row format."""
    from src.eval.decode import load_rows

    rows = load_rows("FLORES_DEV", n) + load_rows("GAZ_DEV", n)
    return {"mk-sq": rows, "sq-mk": rows}


def build_reward(cfg: dict[str, Any], processor, metricx=True, panel=None):
    from src.rl.common import stop_ids
    from src.rl.reward import CombinedReward

    rcfg, jcfg = cfg["reward"], dict(cfg["judges"])
    mx = None
    if metricx is True and rcfg["metricx"]["enabled"]:
        from src.rl.metricx import MetricXScorer

        m = rcfg["metricx"]
        mx = MetricXScorer(m["model"], m["tokenizer"], int(m["batch_size"]), int(m["max_input_tokens"])).score
    elif callable(metricx):
        mx = metricx
    if panel is None and jcfg.get("enabled"):
        from src.rl.judges import build_panel

        panel = build_panel(jcfg, C.resolve_path(jcfg["cache"]))
    from src.rl.common import load_lid_if_needed

    return CombinedReward(rcfg, jcfg, num_generations=int(cfg["grpo"]["num_generations"]),
                          stop_ids=stop_ids(processor), metricx=mx, panel=panel, lid=load_lid_if_needed(rcfg),
                          seed=int(cfg["seed"]))


def vllm_server_kwargs(g: dict[str, Any], env: dict[str, str] | None = None) -> dict[str, Any]:
    """GRPOConfig kwargs for ``vllm_mode: server`` (base URL, or host + port, from the env vars named in config)."""
    import os

    env = os.environ if env is None else env
    if not g.get("use_vllm") or g.get("vllm_mode") != "server":
        return {}
    sv = g.get("vllm_server") or {}
    url = env.get(sv.get("base_url_env", "RL_VLLM_URL"))
    if url:
        return {"vllm_server_base_url": url}
    host, port = env.get(sv.get("host_env", "RL_VLLM_HOST")), env.get(sv.get("port_env", "RL_VLLM_PORT"))
    if not host:
        raise SystemExit(f"vllm_mode: server needs {sv.get('base_url_env', 'RL_VLLM_URL')} or "
                         f"{sv.get('host_env', 'RL_VLLM_HOST')} (+ {sv.get('port_env', 'RL_VLLM_PORT')})")
    return {"vllm_server_host": host, "vllm_server_port": int(port or 8000)}


def grpo_args(cfg: dict[str, Any], output_dir: str, max_steps: int | None = None, **over: Any):
    from trl import GRPOConfig

    g = cfg["grpo"]
    G = int(g["num_generations"])
    per = int(g["per_device_batch"])
    completions = int(g["prompts_per_step"]) * G
    if completions % per:
        raise ValueError(f"prompts_per_step*num_generations={completions} not divisible by per_device_batch={per}")
    kw = dict(
        output_dir=output_dir, learning_rate=float(g["learning_rate"]), lr_scheduler_type="constant_with_warmup",
        warmup_steps=int(g["warmup_steps"]), beta=float(g["beta"]), num_generations=G,
        per_device_train_batch_size=per, gradient_accumulation_steps=completions // per,
        max_completion_length=int(g["max_completion_length"]), temperature=float(g["temperature"]),
        top_p=float(g["top_p"]), top_k=int(g.get("top_k", 512)), scale_rewards=g.get("scale_rewards", "batch"),
        loss_type=g.get("loss_type", "dapo"), max_steps=int(max_steps or g["max_steps"]),
        save_steps=int(g["save_steps"]),
        logging_steps=int(g["logging_steps"]), use_vllm=bool(g["use_vllm"]), vllm_mode=g["vllm_mode"],
        vllm_gpu_memory_utilization=float(g["vllm_gpu_memory_utilization"]),
        vllm_max_model_length=int(g["vllm_max_model_length"]), mask_truncated_completions=False,
        gradient_checkpointing=bool(g["gradient_checkpointing"]), bf16=bool(g["bf16"]),
        report_to=g.get("report_to", []), seed=int(cfg["seed"]), remove_unused_columns=False,
        log_completions=True, num_completions_to_print=0, save_only_model=False,
        shuffle_dataset=not g.get("length_bucketing", False),  # bucketed rows must be read in their order
        **vllm_server_kwargs(g))
    if not kw["use_vllm"]:  # transformers.generate: KV cache explicitly on (TRL turns gradient checkpointing off
        kw["generation_kwargs"] = {"use_cache": True}  # around generate); vLLM would reject this key
    kw.update(over)
    return GRPOConfig(**kw)


def train(cfg: dict[str, Any], *, model=None, processor=None, rows: list[dict[str, Any]] | None = None,
          reward=None, max_steps: int | None = None, smoke: bool = False, output_dir: str | None = None,
          resume: bool = False, alarm: bool = True, stop_at=None, smoke_stop_at=None,
          **over: Any) -> tuple[Any, dict[str, Any]]:
    """Run GRPO; returns (trainer, report). The adapter is saved to ``<out>/<run_id>/adapter``."""
    from trl import GRPOTrainer

    from src.rl.arpo import lora_config
    from src.rl.common import load_policy, load_processor, stop_ids
    from src.rl.data import read_jsonl

    out = Path(output_dir or C.out_dir(cfg) / cfg["run_id"])
    processor = processor or load_processor(cfg)
    rows = rows if rows is not None else read_jsonl(C.out_dir(cfg) / "data" / "grpo_train.jsonl")
    model = model or load_policy(cfg)
    model.generation_config.eos_token_id = sorted(stop_ids(processor))  # <end_of_turn> ends a completion
    if cfg["grpo"].get("length_bucketing"):
        rows = length_buckets(rows, int(cfg["grpo"]["prompts_per_step"]), int(cfg["seed"]))
    reward = reward or build_reward(cfg, processor)
    StepStats, ForgettingAlarm, StopAt = _callbacks()
    stats_cb = StepStats(out / "step_stats.jsonl")
    callbacks = [stats_cb]
    acfg = cfg["grpo"]["alarm"]
    if alarm and int(acfg.get("every_steps", 0)) and not smoke:
        callbacks.append(ForgettingAlarm(alarm_rows(int(acfg["rows_per_set"])), processor, acfg, out / "alarm.json",
                                         resume=resume))
    if stop_at is not None:
        callbacks.append(StopAt(stop_at))
    args = grpo_args(cfg, str(out), max_steps=max_steps, **over)
    trainer = GRPOTrainer(model=model, reward_funcs=[reward], args=args, train_dataset=train_dataset(processor, rows),
                          processing_class=processor, peft_config=lora_config(cfg["grpo"]["lora"]),
                          callbacks=callbacks)
    t0 = time.monotonic()
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(str(out / "adapter"))
    report = smoke_report(cfg, stats_cb, time.monotonic() - t0, smoke_stop_at) if smoke else {
        "steps": trainer.state.global_step, "adapter": str(out / "adapter")}
    (out / ("smoke_report.json" if smoke else "train_report.json")).write_text(json.dumps(report, indent=2) + "\n")
    return trainer, report


def smoke_limit(cfg: dict[str, Any]) -> float:
    """Seconds per step a smoke test may take: 240 with vLLM, 330 on the transformers.generate path."""
    s = cfg["grpo"]["smoke"]
    return float(s["max_seconds_per_step"] if cfg["grpo"].get("use_vllm")
                 else s.get("max_seconds_per_step_hf", s["max_seconds_per_step"]))


LIFTED_MAX_STEPS = 100_000  # with --hours / --stop-at the wall clock governs, not grpo.max_steps


def projected_steps(mean_step_s: float, stop_at, now=None, cap: int | None = None) -> int | None:
    """Optimizer steps that fit between now and ``stop_at`` at ``mean_step_s`` per step."""
    from datetime import UTC, datetime

    if stop_at is None or not mean_step_s or mean_step_s != mean_step_s:
        return None
    left = (stop_at - (now or datetime.now(UTC))).total_seconds()
    n = max(0, int(left // mean_step_s))
    return min(n, cap) if cap else n


def smoke_report(cfg: dict[str, Any], stats_cb, wall_s: float, stop_at=None) -> dict[str, Any]:
    """PASS if the mean step time is within the limit (``smoke_limit``); KL and length ratio are reported with
    the plan's fallback rule (KL > kl_max or length ratio outside the range -> rerun with LR 2e-6), plus the number of
    steps a run started now would reach by ``stop_at``."""
    import torch

    s = cfg["grpo"]["smoke"]
    steps = stats_cb.steps[1:] or stats_cb.steps  # the first step includes vLLM warm-up
    mean = sum(steps) / len(steps) if steps else float("nan")
    last = {}
    for rec in stats_cb.logs:
        last.update(rec)
    phases = {k: v for k, v in last.items() if k.startswith(("time/", "profiling/"))}
    kl = last.get("kl")
    lr = last.get("reward/len_ratio_hyp_ref")
    lo, hi = s["length_ratio"]
    g = cfg["grpo"]
    rep = {"profile": cfg.get("profile", "default"),
           "per_step": f"{g['prompts_per_step']} prompts x G={g['num_generations']}, <= {g['max_completion_length']} tokens",
           "steps": len(stats_cb.steps), "wall_s": round(wall_s, 1), "mean_step_s": round(mean, 1),
           "max_step_s": round(max(steps), 1) if steps else None,
           "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if torch.cuda.is_available() else None,
           "kl_last": kl, "len_ratio_last": lr, "phases_last_s": phases,
           "limit_s": smoke_limit(cfg), "generation": "vllm" if cfg["grpo"].get("use_vllm") else "transformers",
           "pass_speed": bool(mean <= smoke_limit(cfg)),
           "stop_at": stop_at.isoformat() if stop_at else None, "projected_steps_to_stop_at": projected_steps(mean, stop_at, cap=LIFTED_MAX_STEPS),
           "fallback_lr_2e-6": bool((kl is not None and kl > float(s["kl_max"]))
                                    or (lr is not None and not lo <= lr <= hi))}
    rep["PASS"] = rep["pass_speed"]
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GRPO from TG-20 (LoRA, vLLM colocate, combined reward)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="50 steps (or --max-steps), timing + memory, PASS/FAIL")
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in the output dir")
    ap.add_argument("--profile", default=None, help="config profile, e.g. fast_hf (no vLLM: G=4, 16 prompts, 256 tokens)")
    when = ap.add_mutually_exclusive_group()
    when.add_argument("--stop-at", default=None, metavar="ISO-TIME",
                      help="wall-clock stop WITH an offset, e.g. 2026-12-28T20:00+01:00: save a checkpoint and exit cleanly; "
                           "with --smoke only used to print the projected number of steps. Past or offset-less "
                           "times are refused (prefer --hours)")
    when.add_argument("--hours", type=float, default=None, metavar="H",
                      help="stop after H hours from now (same as --stop-at now+H)")
    ap.add_argument("--judge-mode", choices=("log_only", "reward"), default=None,
                    help="override judges.mode (judged profiles default to log_only)")
    args = ap.parse_args(argv)
    from src.rl.judges import load_dotenv

    load_dotenv(C.REPO_ROOT / ".env")
    cfg = C.load(args.config, profile=args.profile,
                 overrides={"judges.mode": args.judge_mode} if args.judge_mode else None)
    if args.judge_mode and not cfg["judges"].get("enabled"):
        raise SystemExit(f"--judge-mode {args.judge_mode} needs the judge on: use a *_judged profile "
                         "(fast_hf_judged, vllm_judged)")
    stop = resolve_stop(args.stop_at, args.hours)
    max_steps = args.max_steps
    if stop is not None:
        print(f"stop at {stop.astimezone().isoformat(timespec='minutes')}")
        if max_steps is None and not args.smoke:
            max_steps = LIFTED_MAX_STEPS  # grpo.max_steps (600) would otherwise end the run first

    out = None
    if args.smoke:
        out = str(C.out_dir(cfg) / f"{cfg['run_id']}-smoke")
    # in a smoke test --stop-at only feeds the projection (the smoke run itself is 50 steps)
    _, rep = train(cfg, max_steps=max_steps or (50 if args.smoke else None), smoke=args.smoke,
                   output_dir=out, resume=args.resume, stop_at=None if args.smoke else stop,
                   smoke_stop_at=stop if args.smoke else None)
    print(json.dumps(rep, indent=2))
    if args.smoke:
        print(f"profile {rep['profile']}: {rep['per_step']}")
        print("SMOKE " + ("PASS" if rep["PASS"] else "FAIL") + f": {rep['mean_step_s']} s/step "
              f"(limit {rep['limit_s']:.0f}, {rep['generation']}), peak {rep['peak_gb']} GB, KL {rep['kl_last']}, "
              f"len ratio {rep['len_ratio_last']}" + ("; plan fallback: LR 2e-6" if rep["fallback_lr_2e-6"] else ""))
        if rep["projected_steps_to_stop_at"] is not None:
            print(f"PROJECTION: a run started now reaches ~{rep['projected_steps_to_stop_at']} steps by {rep['stop_at']} "
                  f"(at {rep['mean_step_s']} s/step)")
        return 0 if rep["PASS"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

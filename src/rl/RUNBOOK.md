# RL stage runbook: GRPO from TG-20 (deadline path), ARPO only if time remains

Plan: `research_plan/rl_notes/RL_STAGE_REPORT.md` (top box). Config: `src/rl/configs/grpo.yaml`.
**Hard deadline: RL training finished on 12-18, defence on 12-19.** LLM judges are OFF (`judges.enabled: false`; the
key was revoked). The reward is the quality gates + chrF + MetricX (legal 1.0 / 0.5, general 0.75 / 1.0).
Run everything from the repo root on the Spark, inside tmux, with `uv run --no-sync` (keeps the Spark's torch build).

```bash
tmux new -s rl
cd ~/VEZILKA-MK-SQ-TRANSLATOR
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRL_EXPERIMENTAL_SILENCE=1
```

## Crunch timeline

| When | Step | Command (sections below) | Time |
|---|---|---|---|
| 12-17 morning | setup + preflight (stop eval-all first: it holds the GPU) | §0, §1 | ≈30–60 min |
| 12-17 | data (CPU) | §2 | ≈15–30 min |
| 12-17 midday | smoke: 50 GRPO steps, PASS/FAIL | §3 | ≈1–3 h |
| 12-17 afternoon → 12-18 evening | GRPO with `--stop-at 2026-12-18T19:00` | §4 | ≈24–30 h |
| 12-18 evening → night | pick checkpoint, merge, blend, **fast eval** vs TG-20 | §5 | ≈3–5 h |
| only if time remains | ARPO (pairs from a 3,000-source sample) | §6 | ≈4–6 h |
| after the defence | full `eval-all --extra`, publish | §7, §8 | |

If the smoke test fails on speed, fix it the same day (§3) before starting the long run; a GRPO run that starts late
still ends at `--stop-at` with a usable checkpoint (one is saved every 50 steps and at the stop).

## 0. One-time setup

```bash
uv pip install "peft>=0.17"
uv pip install "vllm>=0.28,<0.35"   # TRL 1.19 accepts [0.23, 0.35); top_k/top_p sampling masks need >= 0.28.
                                    # On GB10 you may need the nightly wheel/container. Without vLLM set
                                    # grpo.use_vllm: false (≈2x slower) and fast_eval.use_vllm: false.
huggingface-cli login               # write token (only needed for publishing at the end)
```
Optional env overrides: `RL_POLICY_MODEL` (TG-20 dir, default `runs/TG-20/model`), `RL_OUT_DIR` (default `runs/rl`),
`RL_PROCESSOR`. Judges (off now) would need `LITELLM_BASE_URL`, `LITELLM_API_KEY`, `JUDGE_GEMMA_MODEL`,
`JUDGE_QWEN_MODEL` in a gitignored `.env`; never put keys in configs.

## 1. Preflight

```bash
uv run --no-sync python -m src.rl.scripts.preflight --metricx --vllm --arpo-build
```
Each line PASS / WARN / FAIL; last line `PREFLIGHT PASS|FAIL`. It also builds the real `GRPOConfig` from the yaml, and
`--arpo-build` builds the ARPO trainer on 2 pairs with the real TranslateGemma processor (CPU, tiny policy).

| FAIL | Fix |
|---|---|
| `trl == 1.19.0` | `uv pip install trl==1.19.0` |
| `vllm in TRL's range [0.28.0, 0.35.0)` | install vLLM >= 0.28 (< 0.35), or `use_vllm: false` |
| `peft` | `uv pip install "peft>=0.17"` |
| `GPU memory free >= 90 GB` (WARN) | stop other GPU jobs (eval-all) |
| `policy model (TG-20)` | `export RL_POLICY_MODEL=/path/to/TG-20/model` |
| `GRPOConfig builds` | the message names the bad key; fix `grpo:` in the yaml |
| `MetricX ranks good < garbled` | set `reward.metricx.enabled: false` (reward = gates + chrF) and report it |
| `vLLM loads TG-20` | nightly container, or `use_vllm: false` |
| `ARPO trainer builds` | ARPO is optional: skip §6 and report the error |

**vLLM on a second GPU (optional, server mode).** If a second GPU is available:
```bash
# on the second GPU / machine:
CUDA_VISIBLE_DEVICES=1 uv run --no-sync trl vllm-serve --model runs/TG-20/model --port 8000
# on the training side:
export RL_VLLM_URL=http://<host>:8000           # or RL_VLLM_HOST / RL_VLLM_PORT
uv run --no-sync python -m src.rl.scripts.preflight --vllm-server   # connectivity + one timed weight sync
```
then set `grpo.vllm_mode: server` (and a higher `vllm_gpu_memory_utilization` is no longer needed on the trainer).
Colocate stays the default.

Once, CPU (≈5 min): `uv run --no-sync python -m src.rl.scripts.calibrate` shows how often the language-ID and number
gates fail on human references; keep `langid_mode: off` / `number_mode: penalty` unless that rate is <= 2%.

## 2. Data (CPU, ≈15–30 min)

```bash
uv run --no-sync python -m src.rl.data
```
Writes `runs/rl/data/grpo_train.jsonl` directly (8,000 legal + 4,000 general; no offline 8-sample variance filter):
L_ARMS + L_FRESH high-quality rows and the human OPUS sources, minus titles, < 5 words, number-/formula-only rows,
exact duplicates, anything overlapping an eval set or the held-out L_FRESH issues (8-gram + exact). Check
`data_stats.json`. Needs the frozen L split (`python training_pipeline.py freeze L`) and the OPUS cache.
Optional (≈1 h GPU, off by default): `uv run --no-sync python -m src.rl.sample --stage greedy` drops rows TG-20 already
translates at chrF >= 95 (keeps a copy in `grpo_train.before_greedy.jsonl`).

## 3. Smoke test: 50 GRPO steps (≈1–3 h)

```bash
uv run --no-sync python -m src.rl.grpo --smoke 2>&1 | tee runs/rl/smoke.log
```
Last line: `SMOKE PASS|FAIL: <s>/step (limit 240), peak <GB>, KL <x>, len ratio <y>`; details in
`runs/rl/RL-GRPO-smoke/smoke_report.json` (`time/reward_*`, `profiling/*`).
- FAIL on speed: `grpo.prompts_per_step: 16`, check vLLM is really used, or `reward.metricx.batch_size: 32`.
- `plan fallback: LR 2e-6` printed (KL > 0.1 or length ratio outside 0.9–1.1): set `grpo.learning_rate: 2.0e-6`.
- Out of memory: `grpo.vllm_gpu_memory_utilization: 0.25` or `grpo.per_device_batch: 4`.

## 4. GRPO run (until 12-18 evening)

```bash
uv run --no-sync python -m src.rl.grpo --stop-at 2026-12-18T19:00 2>&1 | tee runs/rl/grpo.log
# after a crash: the same command + --resume (the forgetting alarm keeps its TG-20 base and bad count)
```
At the `--stop-at` time (local time unless an offset is given) it saves a checkpoint and exits cleanly; checkpoints
are also saved every 50 steps (`runs/rl/RL-GRPO/checkpoint-*`). The forgetting alarm (greedy chrF++ on 100 FLORES_DEV +
100 GAZ_DEV, both directions, every 100 steps) stops the run after 2 checks in a row > 1.0 below step 0 (`alarm.json`).
Watch in TensorBoard: `reward/combined_mean`, `reward/chrf_mean`, `reward/metricx_mean`, `reward/gate_*_rate`,
`reward/len_ratio_hyp_src`, `kl`, `completions/clipped_ratio`.

## 5. Pick, merge, blend, fast eval (12-18 night, ≈3–5 h)

```bash
uv run --no-sync python -m src.rl.scripts.select_ckpt            # chrF++ on held-out L_FRESH + FLORES_DEV per checkpoint
uv run --no-sync python -m src.rl.blend merge --adapter runs/rl/RL-GRPO/checkpoint-<best> --out-id RL-GRPO
uv run --no-sync python -m src.rl.blend blend --rl-id RL-GRPO --alphas 0.5 0.7 0.9
uv run --no-sync python -m src.rl.fast_eval TG-20 RL-GRPO RL-GRPO-b0.5 RL-GRPO-b0.7 RL-GRPO-b0.9 --comet
```
`fast_eval` decodes FLORES_DEVTEST (full), a fixed seeded GAZ_TEST subset (~2,000 sentences per direction, whole
documents) and FLORES_DEV with the eval settings (vLLM if installed, else transformers), and prints chrF++ / BLEU /
COMET per set and direction with the paired-bootstrap chrF++ difference vs TG-20 on the same rows (Gazette resampled
by document). Each model is decoded in its own subprocess (a fresh vLLM engine each, so several models in one call
don't run out of GB10 memory); TG-20 is decoded once and reused. Report: `runs/rl/fast_eval/report.json`; a model
whose decode process fails is listed under `_failed` and the command exits 1. `blend` prints how many
tensors differ from TG-20 (0 = the adapter was not merged).

## 6. ARPO, only if time remains (≈4–6 h)

```bash
uv run --no-sync python -m src.rl.sample --stage generate --n-sources 3000   # TG-20 x 8 on a seeded 3,000-row subset
uv run --no-sync python -m src.rl.sample --stage score                       # chrF + MetricX (+ gates)
uv run --no-sync python -m src.rl.pairs                                      # best vs worst, near-ties skipped
uv run --no-sync python -m src.rl.arpo 2>&1 | tee runs/rl/arpo.log           # LoRA r32, one epoch
uv run --no-sync python -m src.rl.blend merge --adapter runs/rl/RL-ARPO/adapter --out-id RL-ARPO
uv run --no-sync python -m src.rl.fast_eval TG-20 RL-ARPO
```
`arpo/tau_mean` should sit between 0 and 1. `arpo.loss: cpo` gives plain CPO (τ = 1).

## 7. Full benchmark (after the deadline, ≈4–5 h per model)

```bash
uv run --no-sync python training_pipeline.py eval-all --batch-size 64 --no-publish --extra RL-GRPO-b0.7 RL-ARPO
```
Same sets, COMET and retention rule as TG-00…TG-34. The ranking with RL models goes to `runs/rl_selection.json`;
`final_selection.json` and the public repo are never touched by an RL run.

## 8. Publish (only real results)

```bash
uv run --no-sync python -m src.rl.publish RL-GRPO --dry-run
uv run --no-sync python -m src.rl.publish RL-GRPO
uv run --no-sync python -m src.rl.publish RL-GRPO-b0.7 --with-weights      # merged weights of the pick only (~24 GB)
```
Creates `EdonFetaji/tg-mk-sq-rl` **private** on the first upload; never uploads `.env`, the judge cache, optimizer
state or checkpoints.

## Tests (CPU, no network)

```bash
uv run --no-sync --with pytest --with "peft>=0.17" python -m pytest -q tests/test_rl_*.py
```

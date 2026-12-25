# RL stage runbook: GRPO from TG-20 (deadline path), ARPO only if time remains

## START SEQUENCE (read this first)

Spark, repo root, inside tmux (`tmux new -s rl`). Stop the run by duration (`--hours H`, from now; a past `--stop-at`
is refused). The judge needs `LITELLM_BASE_URL`, `LITELLM_API_KEY` and `JUDGE_QWEN_MODEL` in the gitignored `.env`.
Without a judge profile, judges stay OFF. The `*_judged` profiles run Qwen only, on 1 group in 4, **log-only**: it is
logged as `judge/major_rate`, `judge/spans`, ... and the reward is unchanged. Add `--judge-mode reward` to put it in
the reward at weight 0.25 (MAJOR accuracy/omission/number/terminology errors only). Gemma is off: its LiteLLM route
returns HTTP 500.

**Route B: host, no vLLM** (`uv run --no-sync` keeps the Spark's torch)
```bash
cd ~/VEZILKA-MK-SQ-TRANSLATOR && git pull && mkdir -p runs/rl
uv run --no-sync python -m src.rl.data                                   # data build (CPU, ~1 min)
P=fast_hf            # or: P=fast_hf_judged   (Qwen judge, log-only)
uv run --no-sync python -m src.rl.scripts.preflight --metricx --profile $P    # judged: makes one real judge call
uv run --no-sync python -m src.rl.grpo --profile $P --smoke --max-steps 20 --hours 30 2>&1 | tee runs/rl/smoke.log
uv run --no-sync python -m src.rl.grpo --profile $P --hours 30 2>&1 | tee runs/rl/grpo.log
```

**Route A: NGC vLLM container** (setup once: §0b; then run inside it with `docker exec -it rl bash`)
```bash
python -m src.rl.data
P=vllm               # or: P=vllm_judged      (Qwen judge, log-only)
python -m src.rl.scripts.preflight --metricx --vllm --profile $P
python -m src.rl.grpo --profile $P --smoke --max-steps 20 --hours 30 2>&1 | tee runs/rl/smoke.log
python -m src.rl.grpo --profile $P --hours 30 2>&1 | tee runs/rl/grpo.log
```

- **Smoke test:** the `--hours` value only feeds the projection it prints ("a run started now reaches ~N steps by
  …"). Set the real run's `--hours` from that projection and the time you have.
- **Judge in the reward:** append `--judge-mode reward` to the real run (`*_judged` profiles only). First run
  `python -m src.rl.scripts.judge_validate`; trust the judge only on PASS. **Status 2026-12-24: FAIL** (Qwen flags
  45.5% of clean references; `runs/rl/judge_validate.json` on the Mac), so keep the judge out of the reward.
- **Resume after a crash:** the same command with the SAME `--profile` (and `--judge-mode`), plus `--resume`, with
  `--hours` set to the time left and `tee -a runs/rl/grpo.log` (plain `tee` would truncate the pre-crash log).
- **The wall clock governs:** with `--hours`, `grpo.max_steps` (600) is lifted, so the run is not cut at 600 steps.
- **`--stop-at`:** needs an explicit offset (`2026-12-28T20:00+01:00`); the NGC container runs in UTC. Prefer
  `--hours`.
- **Judge health (`*_judged`):** each step's judge calls get at most 2 min (`judges.step_deadline_s`; 30 s timeout,
  1 retry). If the judge fails on 5 steps in a row it switches off for the rest of the run (`judge/disabled` = 1),
  and training continues on chrF + MetricX.
- **After the run:** `fast_eval` and blend, below (§ after training).

---


Plan: `research_plan/rl_notes/RL_STAGE_REPORT.md` (top box). Config: `src/rl/configs/grpo.yaml`.
*(Updated 2026-12-24: the original 12-18 deadline has passed; bound runs with `--hours`, see START SEQUENCE.)*
LLM judges are OFF by default (`judges.enabled: false`); the `*_judged` profiles add Qwen log-only. Qwen failed
`judge_validate` on 2026-12-24 (45.5% false major flags on clean references vs ≤20%), so do not use
`--judge-mode reward`. vLLM is not installed in the Spark's uv venv: the host path (`fast_hf`) uses transformers.generate
(`use_vllm: false` by default); vLLM is available only inside the NGC container (Route A, `--profile vllm`, §0b).
The reward is the quality gates + chrF + MetricX (legal 1.0 / 0.5, general 0.75 / 1.0).
Run everything from the repo root on the Spark, inside tmux, with `uv run --no-sync` (keeps the Spark's torch build).

```bash
tmux new -s rl
cd ~/VEZILKA-MK-SQ-TRANSLATOR
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRL_EXPERIMENTAL_SILENCE=1
```

## Crunch timeline

| When | Step | Command (sections below) | Time |
|---|---|---|---|
| 12-17 morning | Gazette fast eval of TG-00 / TG-10 / CD10 (auto-pushed to HF) | see below | ≈3–3.5 h |
| 12-17 | setup + preflight; data (CPU) | §0–§2 | ≈30–60 min |
| 12-17 afternoon | smoke: 20 GRPO steps (`--max-steps 20`), PASS/FAIL + projected steps | §3 | ≈1–2 h |
| after the smoke | GRPO `--profile fast_hf --hours H` (H from the smoke projection) | §4 | at ≈1–2 min/step: ≈30–60 steps/h, e.g. 24 h ≈ 700–1,400 steps (64 completions each) |
| 12-18 evening → night | pick checkpoint, merge, blend, **fast eval** vs TG-20 | §5 | ≈4–6 h |

**Without vLLM, always pass `--profile fast_hf`** (smoke and GRPO): G = 4 completions per prompt, 16 prompts per
step (64 completions = one generation batch = one optimizer step), at most 256 new tokens, prompts grouped by source
length so one long sentence doesn't hold up the batch; LR 5e-6, KL 1e-3 and the 140-token source cap are unchanged.

**Expected speed with transformers.generate (estimates until the smoke test measures them):** one fast_hf step (16
prompts × 4 completions, ≤256 new tokens, KL reference pass, MetricX) ≈ 1–2 min (the default 32 × 8 × 320 profile: ≈ 3–5 min), so the smoke limit is 330 s/step
(240 with vLLM). fast_eval decodes ≈2 sentences/s: ≈1 h per model for the default three sets, ≈50 min per model for
`--sets GAZ_DEV GAZ_TEST_SUB`. Gazette fast eval of the SFT models (results go to HF automatically):
`uv run --no-sync python -m src.rl.fast_eval TG-00 TG-10 TG-10-CD10 --sets GAZ_DEV GAZ_TEST_SUB --comet`
| only if time remains | ARPO (pairs from a 3,000-source sample) | §6 | ≈4–6 h |
| after the defence | full `eval-all --extra`, publish | §7, §8 | |

If the smoke test fails on speed, fix it the same day (§3) before starting the long run; a GRPO run that starts late
still ends at its `--hours` stop with a usable checkpoint (one is saved every 50 steps and at the stop). With
`--hours` (or `--stop-at`) the wall clock governs: `grpo.max_steps` (600) is lifted unless `--max-steps` is given.

## 0. One-time setup

```bash
uv pip install "peft>=0.17"
# vLLM: NOT for this run. Only if a later run sets use_vllm: true: "vllm>=0.28,<0.35" in a SEPARATE env/container
# (it pins its own torch and would replace the Spark's torch 2.15 + CUDA 13.2 build).
huggingface-cli login               # write token (only needed for publishing at the end)
```
Optional env overrides: `RL_POLICY_MODEL` (TG-20 dir, default `runs/TG-20/model`), `RL_OUT_DIR` (default `runs/rl`),
`RL_PROCESSOR`. Judges (off now) would need `LITELLM_BASE_URL`, `LITELLM_API_KEY`, `JUDGE_GEMMA_MODEL`,
`JUDGE_QWEN_MODEL` in a gitignored `.env`; never put keys in configs.

## 0b. vLLM via the NGC container (optional; the faster path)

`nvcr.io/nvidia/vllm:26.11-py3` = vLLM 0.33.0 + torch 2.15.0a0 + transformers 5.20.2 + Python 3.12 (our code is tested
on transformers 5.20.2 too). Inside it use the **container's `python`**, never `uv run` / the repo's `.venv`. The repo
is mounted at `/workspace`, the HF cache (models + token) at `/root/.cache/huggingface`. Run from tmux on the host.

```bash
# host, in tmux
docker pull nvcr.io/nvidia/vllm:26.11-py3
docker run -d --name rl --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v ~/VEZILKA-MK-SQ-TRANSLATOR:/workspace -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_HOME=/root/.cache/huggingface -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e TRL_EXPERIMENTAL_SILENCE=1 -w /workspace nvcr.io/nvidia/vllm:26.11-py3 sleep infinity

# once: our extras, with the container's torch / vllm / transformers pinned (pip fails rather than replacing them)
docker exec rl bash -lc "pip list --format=freeze | grep -iE '^(torch|torchvision|torchaudio|vllm|transformers|triton|numpy|xformers|flashinfer-python|tokenizers)==' > /tmp/pin.txt && cat /tmp/pin.txt && pip install -c /tmp/pin.txt -r src/rl/requirements-container.txt"

# checks (each ends with PASS/FAIL)
docker exec rl python -m src.rl.scripts.vllm_check                       # TG-20 in vLLM, 4 real prompts, tokens/s
docker exec rl python -m src.rl.scripts.preflight --metricx --vllm       # also checks the container pins

# smoke + GRPO inside the container (vllm profile: use_vllm true, the full G=8 x 32 x 320 recipe, limit 240 s/step)
docker exec -it rl bash
python -m src.rl.grpo --profile vllm --smoke --max-steps 20 --hours 24 2>&1 | tee runs/rl/smoke.log
python -m src.rl.grpo --profile vllm --hours 24 2>&1 | tee runs/rl/grpo.log
# the container runs in UTC: use --hours (a --stop-at without an offset is refused)
# fast eval with vLLM: python -m src.rl.fast_eval <models> --vllm   (COMET needs uv in the container; else skip --comet)
```
Files written from the container belong to root: afterwards `sudo chown -R $USER runs/` on the host. If `vllm_check`
or the smoke test fails in the container, fall back to the host path with `--profile fast_hf` (§3, §4): nothing else
changes. Stop the container with `docker rm -f rl` (it holds GPU memory while it runs).

## 1. Preflight

```bash
uv run --no-sync python -m src.rl.scripts.preflight --metricx --arpo-build      # (no --vllm: not installed)
```
Each line PASS / WARN / FAIL; last line `PREFLIGHT PASS|FAIL`. It also builds the real `GRPOConfig` from the yaml, and
`--arpo-build` builds the ARPO trainer on 2 pairs with the real TranslateGemma processor (CPU, tiny policy).

| FAIL | Fix |
|---|---|
| `trl == 1.19.0` | `uv pip install trl==1.19.0` |
| `vllm installed` | WARN only while `use_vllm: false` (the default now); FAIL only if you set it true |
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

## 3. Smoke test: 20 GRPO steps (≈1–2 h with transformers.generate)

```bash
uv run --no-sync python -m src.rl.grpo --profile fast_hf --smoke --max-steps 20 --hours 24 2>&1 | tee runs/rl/smoke.log
```
Last lines: `SMOKE PASS|FAIL: <s>/step (limit 330, transformers), peak <GB>, KL <x>, len ratio <y>` and
`PROJECTION: a run started now reaches ~N steps by <now + 24 h>` (`--hours` only feeds the projection here); details in
`runs/rl/RL-GRPO-smoke/smoke_report.json` (`time/reward_*`, `profiling/*`).
- FAIL on speed (> 330 s/step): `grpo.prompts_per_step: 16` (halves generation and training per step), or
  `grpo.max_completion_length: 256`, or `reward.metricx.batch_size: 32`.
- Out of memory during generation (all 256 completions are sampled in one transformers.generate call): `grpo.prompts_per_step: 16`.
- `plan fallback: LR 2e-6` printed (KL > 0.1 or length ratio outside 0.9–1.1): set `grpo.learning_rate: 2.0e-6`.
- Out of memory: `grpo.vllm_gpu_memory_utilization: 0.25` or `grpo.per_device_batch: 4`.

## 4. GRPO run (`--hours H`)

```bash
uv run --no-sync python -m src.rl.grpo --profile fast_hf --hours 24 2>&1 | tee runs/rl/grpo.log
# after a crash: the SAME --profile (and --judge-mode) + --resume, --hours = the time left, and tee -a (keeps the log):
# uv run --no-sync python -m src.rl.grpo --profile fast_hf --resume --hours 10 2>&1 | tee -a runs/rl/grpo.log
```
At the stop (`--hours` from the start; a `--stop-at` must carry an offset, e.g. `+01:00`) it saves a checkpoint and exits cleanly; checkpoints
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
whose decode process fails is listed under `_failed` and the command exits 1. Results are uploaded automatically to
each model's HF repo under `<folder>/eval/fast/<set-list>/` (RL models: the private `tg-mk-sq-rl`; `--no-publish` to
skip); `python -m src.eval.results_report` on any machine pulls them (private repos need an HF token there). `blend` prints how many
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

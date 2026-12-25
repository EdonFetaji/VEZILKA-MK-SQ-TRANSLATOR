# GRPO with LoRA on TG-20 on one NVIDIA GB10 (DGX Spark): feasibility, throughput, wiring

*r1, 2026-12-15. Replaces the hardware part of `researcher_1_rl_recipes.md` §5/§8 (the 2× A100 plan). Data amount and mix are r2's. Reward weights and judge prompts are r2's.*

**Legend.** **[V]** verified in a source or in the installed TRL 1.19.0 code (`.venv/lib/python3.12/site-packages/trl`). **[R]** read in this repo. **[E]** my estimate, to be replaced by the 50-step smoke test in §7. **[ND]** no public data found.

---

## 0. Verdict: GO, conditional

GRPO with bf16 LoRA on TG-20 fits in the GB10's memory with room to spare. The plan is:
- TRL `GRPOTrainer` in vLLM colocate mode.
- MetricX-XL optional.
- The 27B judges remote.

My estimate is **~1.5–4 min per step** at G = 8 × 32 prompts **[E]**. That gives **~350–950 steps/day**, so **300–600 steps take 0.5–1.5 days**.

Two conditions:
1. **Software, the main risk.** We need one Python environment on the GB10 with torch + vLLM + TRL 1.19.
   - TRL 1.19 accepts only **vLLM 0.23–0.34** **[V]** (`trl/import_utils.py:92`).
   - vLLM on GB10 (sm_121, aarch64, CUDA 13) is validated only through the `vllm/vllm-openai:cu130-nightly` container. There are no stable pip wheels **[V]** (vLLM blog 2026-06-01; NVIDIA Spark playbook).
   - The repo has already hit this. `src/eval/decode.py`'s docstring says vLLM was *not* used for eval because it pins its own torch, which is incompatible with the Spark's torch 2.15 + CUDA 13.2 [R, via slavey]. No vLLM has been run on the GB10 for this project. `src/serve` is written for an A100.
   - Day 0: build or verify that environment, most likely as the vLLM container with TRL/peft installed into it, rather than adding vLLM to the repo's `.venv`.
   - Fallbacks, in order:
     - (a) Unsloth's official DGX Spark container, which also shares weights between vLLM and the trainer.
     - (b) TRL with `use_vllm=False` (HF generate).
       - Measured reference [R]: the repo's HF-generate eval does **~1.6–1.7 segments/s** (greedy, bf16, batch 32, sdpa; including model load). Source: `results/TG-20-scores.json`: 3,994 segments in 2,484 s.
       - At batch 256, probably 2–4× faster per segment [E]. That makes generation ~40–100 s per step, total ~2.5–5 min/step, **~300–550 steps/day [E]**. Still workable.
2. **Speed check.** A 50-step smoke test must come in at ≤ 4 min/step. If it doesn't, halve the prompts per step (§6).

No public report covers GRPO on GB10 with TRL, verl or vLLM for a 7–14B dense model **[ND]**. The nearest public data point is Unsloth GRPO of gpt-oss-120b (QLoRA, MoE) at ~68 GB unified memory on one Spark **[V]**.

---

## 1. Hardware facts that matter

| Fact | Value | Source |
|---|---|---|
| Memory | 128 GB LPDDR5x unified (CPU + GPU share one pool); **~119.7 GB usable** as measured by this repo | NVIDIA docs [V]; `src/configs/_base.yaml:5` [R] |
| Bandwidth | **273 GB/s**, about 7× below A100-80GB | NVIDIA docs [V] |
| BF16 compute | ~100 TFLOPS dense (third-party MAMF measurement; no official figure) | StorageReview [V, third-party] |
| TG-12B on GB10 already | Full-weight SFT with fp32 master weights, FA2 via kernel hub (cu132 aarch64 build), no FSDP, `expandable_segments` | `src/configs/_base.yaml` [R] |
| vLLM on GB10 | Container `vllm/vllm-openai:cu130-nightly` ("compatibility track, pin a digest"). The blog says Spark suits small-batch decode. It gives no dense-model batch numbers and says nothing on LoRA or sleep mode. | vLLM blog [V] |
| UMA quirks | `gpu_memory_utilization` is a fraction of the *whole* pool, OS included. NVML reports memory as N/A. You may OOM below capacity; fix with `drop_caches`. | vLLM blog, NVIDIA troubleshooting [V] |

Consequence: decoding is bandwidth-bound. One pass over the 24 GB of bf16 weights costs at least **~88 ms per decode step** [E, = 24 GB / 273 GB/s]. Large batches are therefore what make generation affordable.

---

## 2. Memory budget (Q1)

| Item | GB | Note |
|---|---|---|
| Trainer: frozen TG-20 base, bf16 | ~23.5 | Use the text-only `Gemma3ForCausalLM` export from `src/serve/export.py` (~23.5 GB, no vision tower) [R, via slavey] for both the trainer and vLLM |
| LoRA r = 32 on all 7 linear projections × 48 layers, fp32 + AdamW | ~2.1 | ≈ 131M params [E: 85,248·r per layer] |
| Activations with gradient checkpointing + completion logits (vocab 262k) | ~6–10 | micro-batch 8 completions × ~180 tokens [E] |
| KL reference | **0** | Adapter-disabled forward of the same base; LoRA makes it free in memory (not in time, see §3) |
| vLLM colocated: weight copy, bf16 | ~24.5 | TRL colocate keeps its own copy. LoRA is merged into it at each sync (`trl/generation/vllm_generation.py:111` `_merge_lora`) [V] |
| vLLM KV cache: 256 seqs × ~180–330 tokens | ~18–33 | Gemma 3 12B: 48 layers × 8 KV heads × 256 dim × 2 (K,V) × 2 B ≈ 0.39 MB/token [E]. Sliding window doesn't help at these lengths. |
| MetricX-24-XL (if local), bf16 | ~8–9 | ~3.7B; the released checkpoints are fp32, so cast them |
| CUDA contexts, CUDA graphs, allocator slack | ~4–6 | [E] |
| **Total** | **~87–109** | vs **~119.7 usable**: fits. Dropping MetricX gives ~80–100. |

Settings that follow:
- `vllm_gpu_memory_utilization ≈ 0.40` (≈ 48 GB for vLLM weights + KV). Raise to 0.45 if KV-starved.
- Don't rely on `vllm_enable_sleep_mode` on GB10. Sleep mode "offloads to CPU", and on unified memory that is the same pool. It only helps if it *discards* weights, which TRL re-syncs anyway. This is untested [E].
- If memory gets tight, use **Unsloth** (shares one weight copy between vLLM and the trainer, saving ~24 GB). Its DGX Spark Docker is official [V].
- **QLoRA: no.**
  - vLLM's copy stays bf16, so QLoRA saves only ~17 GB in the trainer.
  - Training gets slower from dequantisation.
  - The policy that samples (bf16) differs from the one being trained (4-bit). That distorts GRPO's importance ratios.
  - Merging LoRA into a 4-bit base for the weight sync is error-prone.

---

## 3. Throughput (Q2), all [E]

Assumptions:
- 32 prompts × G = 8 = 256 completions per step.
- Prompt ≈ 120 tokens (≈ 70-token instruction + source).
- Completion mean ≈ 60 tokens, batch tail up to ~150–300.
- Effective training compute 40–60 TFLOPS.
- Policy forward ≈ 2 × 12.2e9 × tokens FLOPs.

Cross-check from `src/serve/README.md` [R]: on an A100, the README gives ~3–5k tok/s at 256 in flight. Scaled to the GB10's bandwidth and compute, that is ~1–1.6k tok/s.

| Phase | Work | Time |
|---|---|---|
| vLLM generation | 256 × ~60 tokens. Prefill ~1–2 s with prefix caching (the instruction is shared). Decode ≈ 60 full-batch steps × 120–200 ms + tail ≈ 60–150 steps × ~90 ms | **15–35 s** |
| LoRA merge + weight sync to vLLM | 24 GB copy inside unified memory | 2–6 s |
| Rewards: chrF (CPU) | — | < 1 s |
| Rewards: MetricX-XL on GB10 | 256 × ~200 tokens through ~3.7B | 5–10 s (hidden if run in parallel with judges, see §4) |
| Rewards: 2 remote 27B judges in parallel | 256 requests each, ~50–150 output tokens of JSON; depends on their serving capacity | **10–40 s** (the largest unknown) |
| `old_per_token_logps` forward | TRL always computes it with vLLM (importance-sampling correction, `grpo_trainer.py:3234` comment) [V]. 256 × 180 = 46k tokens → 1.1e15 FLOPs | 18–28 s |
| Reference forward (β > 0 only) | Same cost as above | 0 s if β = 0, else 18–28 s |
| Train: forward + backward with checkpointing (≈ 4 forward-equivalents) | — | 50–110 s |
| **Total per step** | | **≈ 90–230 s; central ≈ 150 s** |

Steps per day: 86,400 / 150 ≈ **575** (range ≈ 375–960). **300–600 steps is realistic: 0.5–1.5 days per run.** That leaves room for 2–3 learning-rate settings per week.

Caveats:
- NVIDIA reports 8B LoRA at ~7k tok/s (secondhand; another snippet says 53k). Either figure implies more than 100 BF16 TFLOPS. If that holds for us, training is 3–8× faster and steps drop to ~60–90 s.
- No measured GB10 SFT speed or peak memory exists in this checkout. The TG-10/TG-20 run folders and W&B (`mem/cuda_peak_gb`, `src/pipeline/tracking.py:322-338`) are on the Spark [R, via slavey]. The configs' 500 tok/s is a planning assumption. Pulling the real step time from W&B for TG-20 (65,536 tokens/step; 2,933 steps) would calibrate the training row of the table above for free.

Cheap speedups, in order:
1. **β = 0**, guarding instead with weight interpolation and gates. Saves ~15%.
2. **Deduplicate identical samples before judging.** Short legal sentences often give duplicates within a group.
3. **Cap generation length** (§6).
4. **Bucket prompts by length**, so one long source doesn't stretch every decode step.

`AsyncGRPOTrainer` overlaps generation with training but needs vLLM on a *different* GPU [V, TRL 1.19 README], so it doesn't apply to a single GB10.

---

## 4. Wiring the remote judges into TRL (Q3)

**What TRL 1.19 already does** [V, `grpo_trainer.py:1695–1790`]:
- Reward functions may be `async def`. TRL starts a daemon event loop and runs all async reward functions together with `asyncio.gather`.
- **Sync** reward functions run first, one after another, before the async ones start.
  - So make MetricX `async` too (wrap with `asyncio.to_thread`) so it overlaps with the remote judges.
  - chrF is fast enough to stay sync.
- A function may return `None` per item, which becomes NaN. With the default `multi_objective_aggregation="sum_then_normalize"`, NaN rewards are summed with `nansum`, i.e. treated as **0**. A completion whose judge call failed would therefore look *penalty-free*, which is biased. An all-NaN row gets advantage 0.
- `reward_weights` combines the functions. `scale_rewards` can be `"group"` (default), `"batch"` (TranslateGemma-like) or `"none"`.

**Judge client design** [E, standard practice]:
- One shared `httpx.AsyncClient` (or aiohttp) to the OpenAI-compatible endpoints, with HTTP/2 and keep-alive.
- An `asyncio.Semaphore` caps in-flight requests per judge (start at 64; tune to their server).
- One request per *unique* `(src, tgt_lang, hyp)`. Deduplicate within the batch first.
- Timeout 60 s per request.
- Two retries with exponential backoff + jitter on 429/5xx/timeout.
- A per-step deadline (e.g. 120 s). After it, the remaining items fail.
- **On failure, impute neutrally**: give the failed completion its group's mean penalty from the successful calls, not 0.
  - Log the failure rate.
  - If more than 10% of a step's calls fail, skip the step (return `None` for all, i.e. zero advantage) rather than train on biased rewards.
- **Cache:**
  - In-memory dict for the step.
  - Persistent store (sqlite/diskcache) keyed by `sha1(judge_id, prompt_version, src, hyp)` for resumes and re-scoring.
  - Store the raw judge JSON too, for audit.
- **Determinism and parsing:**
  - Judge temperature 0.
  - Structured output: JSON schema or guided decoding, if their server is vLLM.
  - Spans returned as **quoted text** plus severity and category, not character offsets (LLMs are bad at offsets).
  - Locate each span in the hypothesis by exact (then normalised) string match. Drop spans that don't occur and log the drop rate.
- **Two judges:** each is its own reward function, so TRL logs each separately. How to combine them (average, union with max severity, agreement-only) is r2's call.
  - The sequence-level reward function returns `−Σ severity_weight` (e.g. major 5, minor 1, minor punctuation 0.1, non-translation 25, as in TranslateGemma).
  - It also writes the spans into the step cache for the token-level step below.

**Token-level advantages (TranslateGemma / Ramos style)** [V, mechanics]:
- `GRPOTrainer._compute_loss` already accepts advantages of shape **(B, T)**. `grpo_trainer.py:3230`: *"To support subclasses that provide advantages with shape (B, T), we conditionally unsqueeze"*.
- **So no custom loss is needed, only a small subclass**:
  1. Override `_generate_and_score_completions` (`grpo_trainer.py:2479`). Call `super()`, then take `out["advantages"]` (B,), `out["completion_ids"]` and `out["completion_mask"]`.
  2. For each completion, re-tokenise is unnecessary: decode with offsets, or map spans with the tokenizer's `offset_mapping` over the decoded completion text, to get a token mask per span. Put the penalty `p_t = −w_sev` on overlapped tokens; the worst severity wins on overlaps, as in Ramos.
  3. `A_t = A_seq + λ · p_t / s`.
     - `A_seq` is TRL's group-normalised sequence advantage. It already contains the *sequence-level* judge penalty if that is a reward function.
     - `s` is the batch std of the token penalties (or the same std TRL used).
     - Mask with `completion_mask`.
     - This mirrors TranslateGemma: the reward-to-go is broadcast to every token, the span penalties are added on error tokens only, then the result is normalised.
  4. Write back `out["advantages"] = A` (B, T).
- About 60–100 lines. `_generate_and_score_completions` is private, so **pin `trl==1.19.0`** and add a unit test that checks the shapes.
- TRL's experimental `gspo_token` also takes per-token advantages [V, docs]; I don't recommend it as the base.
- **Order:** first run sequence-level judge penalties only (no subclass), then add token-level as an A/B. Ramos found token-level better and more stable (Tower-7B WMT24 xCOMET 91.9 vs 90.2 [S]), but it is the riskier code.

**MetricX on the GB10?** (orchestrator's question; final reward weighting is r2's)
- MetricX-24-QE gives the human Gazette references a median of ~7.6 (lower is better) [R, via orchestrator]. That looks miscalibrated for legal mk/sq in *absolute* terms.
- GRPO only uses *within-group differences*, though, so what matters is whether MetricX ranks the 8 samples of one source sensibly.
- **Phase-0 check (cheap):** on ~500 sources × 8 samples, compute the within-group Spearman correlation of MetricX against the 27B-judge MQM score and against chrF.
  - If ρ is low (< 0.3), **drop MetricX from the reward** and keep it as an **offline eval metric**. That also gives us the required "metric not used as a reward", and saves ~9 GB and ~5–10 s/step.
  - If ρ is reasonable, run it locally with a small weight, `async` via a thread so it overlaps the judges.
- Running it remotely only makes sense if their infrastructure already hosts it.

---

## 5. Generation-length cap (orchestrator's question)

**Recommendation:** for RL training, a fixed `max_completion_length = 320` with `mask_truncated_completions=True`. For eval, keep the repo rule `min(1024, 2·src+32)`.

Why:
- TRL GRPO uses one `max_completion_length` for the whole batch. It has no per-request `2·src+32`.
- Gazette mk median 24 words / p99 ~125 words → p99 ≈ 250–300 target tokens [E: Gemma tokenizer ~2 tokens/word for mk/sq]. So 320 truncates < 1% if RL sources are capped at p99 length.
- Source-length filtering is r2's data decision. From the throughput side, dropping sources above ~150 words helps a lot.
- Truncated completions are masked out of the loss rather than penalised as if they were bad translations.
- The length-ratio gate (r2) penalises runaway outputs anyway.
- Matching eval's `2·src+32` would add little: GRPO reward shaping already pushes against over-length output, and a larger cap only lets a single runaway sample stretch every decode step (tail ~90 ms per token [E]).
- My earlier "1.5×src / 512" was a rough rule. **Use 320 for training and keep eval unchanged.**

---

## 6. Revised configuration for the GB10 (Q4)

| Knob | A100 plan (earlier) | **GB10 plan** | Why |
|---|---|---|---|
| Trainer | TRL server mode, 2 GPUs | **TRL 1.19 `GRPOTrainer`, `use_vllm=True`, `vllm_mode="colocate"`** (TRL 1.19 default) | Server mode and `AsyncGRPOTrainer` need a separate GPU |
| vLLM | separate GPU | `vllm_gpu_memory_utilization=0.40`, `vllm_max_model_length=768`, prefix caching on, **no sleep mode** initially | §2 |
| Precision | bf16 LoRA | **bf16 LoRA (not QLoRA)**, FA2 kernel already used in the repo | §2 |
| LoRA | r 64 | **r 32, α 64, dropout 0, all linear projections of the language model**; vision tower and embeddings frozen | r 32 is enough for preference-style updates. r 64 also fits (+2 GB) if r 32 underfits. |
| Gradient checkpointing | yes | **yes** | activations + 262k-vocab logits |
| G | 8 | **8** | standard; 4 halves cost but gives noisier baselines |
| Prompts per step | 32–64 | **32** (256 completions); fall back to **16** if > 4 min/step | §3 |
| Micro-batching | — | `per_device_train_batch_size=8`, `gradient_accumulation_steps=32`, `generation_batch_size=256`, `num_iterations=1` → one optimiser step per generation batch | on-policy, avoids stale samples |
| Loss | dr_grpo / dapo | **`loss_type="dapo"`** (TRL default), `scale_rewards="group"` | |
| KL β | 1e-3 | **0.0** to start; turn on 1e-3 if length ratio or KL drifts | saves the reference forward (~15% of the step); guards are interpolation + gates |
| LR | LoRA 2e-6, sweep 5e-6 / 1e-5 | same | |
| Clip ε | 0.2 | 0.2 | |
| Sampling | T 0.9, top-p 0.95 | same; `max_completion_length=320`, `mask_truncated_completions=True` | §5 |
| Rewards on device | MetricX + chrF | **chrF (sync, CPU)**; MetricX-XL only if the Phase-0 ρ check passes (async via thread); **27B judges remote (async)** | §4 |
| Token-level | — | Phase 2b: GRPOTrainer subclass with (B, T) advantages | §4 |
| Steps | 300–600 | 300–600, eval every 50 (200-sentence dev, greedy via the colocated vLLM; score offline) | ≈ 0.5–1.5 days |
| Post-hoc | interpolation | interpolate TG-20 and the merged LoRA at α ∈ {0.3, 0.5, 0.7} | |
| Logging | — | TRL per-phase timings, judge latency and failure rate, duplicate rate, zero-std-group fraction, LangID / copy / length-ratio (reuse `src/eval/metrics.py` gate metrics) | |

**Implementation shape (leanest):** a separate `src/rl/grpo_train.py` + `src/rl/rewards.py` (chrF, judge client, optional MetricX) + `src/rl/token_adv_trainer.py` (subclass). Reuse the prompt rendering from `src/serve/client.py` and the gates from `src/eval/metrics.py`. Keep it out of the SFT pipeline: it has a different trainer, adds LoRA, and needs vLLM in the same process, against `_base.yaml`'s "run no vLLM alongside" rule.

---

## 7. Day-0/1 plan to turn estimates into measurements

1. **Environment:**
   - torch (cu13x, aarch64), vLLM from the `cu130-nightly` container pinned by digest (must be 0.23–0.34 for TRL 1.19), `trl==1.19.0`, peft, the FA2 kernel-hub build already used.
   - If vLLM won't import alongside TRL, fall back to (a) the Unsloth DGX Spark container or (b) `use_vllm=False`.
2. **vLLM bench on GB10:** TG-20 bf16, 256 concurrent, prompts ~120 / output ~60 tokens, measuring tok/s. This replaces the 15–35 s estimate.
3. **Judge latency bench:** 256 real TG-20 outputs → each 27B judge at concurrency 32/64/128. Record p50/p95 latency, failure rate and parse-failure rate.
4. **50-step smoke test** with the §6 config on 1.6k prompts. Record the per-phase timing breakdown and peak memory (`src/pipeline/tracking.py` style; NVML says N/A, so use `torch.cuda.max_memory_allocated` + `free`).
5. **Go/no-go:** ≤ 4 min/step and no OOM means proceed to the 300–600-step run.

---

## Sources

- NVIDIA DGX Spark hardware overview (273 GB/s, 128 GB LPDDR5x): https://docs.nvidia.com/dgx/dgx-spark/hardware.html
- vLLM blog, "vLLM on the DGX Spark" (2026-06-01): https://vllm.ai/blog/2026-06-01-vllm-dgx-spark
- NVIDIA Spark vLLM playbook and troubleshooting: https://build.nvidia.com/spark/vllm
- Unsloth on DGX Spark (official Dockerfile; GRPO notebooks; gpt-oss-120b RL ≈ 68 GB): https://docs.unsloth.ai/new/fine-tuning-llms-with-nvidia-dgx-spark-and-unsloth , https://build.nvidia.com/spark/unsloth
- NVIDIA blog on Spark fine-tuning throughput (8B LoRA figure; secondhand, inconsistent across sources): https://developer.nvidia.com/blog/how-nvidia-dgx-sparks-performance-enables-intensive-ai-tasks
- StorageReview DGX Spark review (MAMF ~99.8 TFLOPS BF16): https://www.storagereview.com/review/nvidia-dgx-spark-review-the-ai-appliance-bringing-datacenter-capabilities-to-desktops
- TRL 1.19.0 source (installed): `trl/trainer/grpo_trainer.py` (async rewards 1695–1790; advantages 2930–2990; (B, T) advantages 3230); `trl/trainer/grpo_config.py` (colocate default, sleep mode, `vllm_gpu_memory_utilization`); `trl/import_utils.py:92` (vLLM 0.23–0.34); `trl/generation/vllm_generation.py:111` (LoRA merge for sync)
- TRL GSPO-token docs (per-token advantages): https://huggingface.co/docs/trl/gspo_token
- Ramos et al. 2025, arXiv:2411.05986; TranslateGemma, arXiv:2601.09012 (see `researcher_1_rl_recipes.md`)

## Addendum 2026-12-17: getting vLLM onto the GB10 (orchestrator request, 30-minute time-box)

- **Recommended: NGC `nvcr.io/nvidia/vllm:26.11-py3`.**
  - Contents: vLLM 0.33.0, torch 2.15.0a0, transformers 5.20.2, flash-attn 2.8.3, Python 3.12, CUDA 13.5 [S, NVIDIA release notes rel-26-11].
  - TRL 1.19 accepts vLLM 0.23 to <0.35 [V, trl/import_utils.py:92], so 0.33.0 is in range.
  - Fallback: `26.10-py3`, which ships vLLM 0.31.0.
- **Caveats on the NGC image:**
  - The release notes don't state that the image is built for arm64 or GB10. Only `docker pull` on the Spark proves it.
  - The release notes list a known issue: on DGX Spark, vLLM takes about 100% of memory by default, so always set `gpu_memory_utilization`.
- **Installing TRL in the container:**
  - Use the container's own Python, not the uv venv. The venv's torch is a cu132 build that won't load the container's vLLM, the same clash `src/eval/decode.py` documents.
  - Pin the container's stack while installing: `pip install trl==1.19.0 peft -c <pinned freeze of torch/vllm/transformers/flashinfer/triton/flash-attn>`.
- **Alternatives:**
  - `vllm/vllm-openai:cu130-nightly`: its version floats and may already be past 0.34, so pin it by digest.
  - pip wheels: the torch build has to match the wheel's CUDA build exactly. One report says plain PyPI on GB10 resolved to vLLM 0.27.1 [S].
- **Smoke check:** sent to the orchestrator. Start the container, pin the stack and install TRL, check `is_vllm_available()`, then run `LLM.generate` with TG-20. Not yet run on the Spark.
- **Sources:**
  - https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/rel-26-11.html
  - https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/rel-26-10.html
  - https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/vllm/README.md
  - https://dev.to/conatusai/dgx-spark-gb10-bare-metal-vllm-the-install-that-works-two-landmines-measured-timings-32mp

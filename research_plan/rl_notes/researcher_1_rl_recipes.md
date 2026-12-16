# RL fine-tuning recipes for LLM translation: algorithms, hyperparameters, compute

*researcher_1, 2026-12-15. Scope: policy-update algorithms, training configs, compute recipes, stability. Reward/judge design and hacking evidence are researcher_2's (`researcher_2_reward_judges.md`); they are cited here only where they set training choices.*

**Verification legend.** **[V]** read verbatim in the paper or code. **[S]** from a model-extracted summary of the unread second half of a paper (treat as likely but unverified). **[I]** my own inference or arithmetic. **[ND]** not disclosed by the paper.

Our setting: TG-20 (TranslateGemma-12B, full-weight SFT on Gazette L_MAIN + G_REPLAY), MK↔SQ, legal + general, **2× A100 80GB** (from `research_plan/TranslateGemma_MK-SQ_Experiment_Plan.md`). Held-out sets per git log: L_ARMS / L_FRESH.

---

## 1. Bottom line

1. **Nobody publishes a complete, recent, LLM-scale MT RL recipe at 12B.** TranslateGemma discloses the reward design only. The fullest public configs are MT-R1-Zero (7B, verl), MiLMMT ref-free GRPO (1B/4B/12B, verl) and WALAR (8B, OpenRLHF). Together they converge on: **GRPO, G = 8, LR 5e-7 to 1e-6 (full FT), KL β ∈ {0, 1e-3, 0.01}, clip 0.2, temperature 0.8 to 1.0, 1 to 3 epochs over 10k to 30k sources.**
2. **The size of RL gains over a good SFT model is +2 to +3 XCOMET/COMETKiwi, mostly measured with the same metric family used as reward.** Lexical metrics often *drop*. MiLMMT reports spBLEU −1.2 on FLORES+ and fixes it with weight interpolation. Expect modest gains. Insist on a non-reward metric (chrF++ on held-out Gazette plus human spot checks).
3. **On-policy vs offline: there is no clean MT head-to-head.** The indirect evidence follows. Tower+ found GRPO gave "no measurable improvement" in translation over WPO (offline). X-ALMA's ARPO gives only +1.3 BLEU / +0.5 COMET over SFT. On-policy GRPO papers report larger gains, but against weaker starting points. General-domain work (arXiv 2506.21495) finds online DPO ≈ GRPO ≫ offline DPO. My reading: on-policy matters when the policy's own errors differ from those in the preference data, which is the case after SFT. Offline preference with **TG-20's own samples** (Gisserot-Boukhlef's fix) is a cheap, credible baseline.
4. **The dominant failure is reward hacking, not optimiser instability.**
   - With QE-only reward, WALAR saw 92% wrong-language outputs and halved output length.
   - Hunyuan-MT saw repetition leading to collapse late in training.
   - Round-trip RL saw BLEURT exploitation leading to chrF++ collapse.
   - The guards are a language-ID gate, a reference/lexical term (chrF, BLEU, or word alignment), a repetition penalty, a small KL, and post-hoc weight interpolation with the SFT model.
5. **For 2× A100 80GB, the workable setup is LoRA + GRPO in TRL server mode (or verl).** One GPU runs vLLM rollouts plus the reward model(s). The other trains LoRA with gradient checkpointing. With LoRA the KL reference is the base model with adapters disabled, so it costs no extra memory.

---

## 2. Papers (primary sources)

| # | Paper | ID / link | Why it matters to us |
|---|---|---|---|
| 1 | TranslateGemma Technical Report (Google, 2026) | arXiv:2601.09012 | Our base model's own RL stage. **[V]** RL on top of SFT; 5 reward models; token-level advantages added to sequence-level reward-to-go; batch-normalised. **[ND]** algorithm name, LR, KL, G, steps, data size. |
| 2 | MT-R1-Zero (Feng et al., Findings EMNLP 2025) | arXiv:2504.10160, github.com/fzp0424/MT-R1-Zero | Fullest public GRPO-for-MT config (verl script). Lex/Sem/Mix reward comparison. |
| 3 | Reference-Free Post-Training of Open LLMs for Multilingual MT (Xiaomi MiLMMT-46, 2026) | arXiv:2608.10812 | **12B** GRPO with ½(XCOMET+COMETKiwi), language-ID gate, data filtering by reward variance, **SFT/RL weight interpolation α = 0.5**. Includes bg and hr. |
| 4 | WALAR: Mending the Holes (Liu et al., Findings ACL 2026) | arXiv:2603.13045 | GRPO on monolingual data. Quantifies QE hacking (wrong-language 92%, length halving) and the fix (LangID + word alignment). **mk is a source language**. Also tested on TranslateGemma-4B. |
| 5 | Fine-Grained Reward Optimization for MT using Error Severity Mappings (Ramos et al., 2025) | arXiv:2411.05986 | The token-level-reward method TranslateGemma cites. Token-PPO beats sentence-PPO and REINFORCE; more stable reward curves. |
| 6 | X-ALMA / ARPO (Xu et al., ICLR 2025) | arXiv:2410.03115 | Best documented offline preference method for MT. **Includes Macedonian.** Plain DPO/SimPO collapse without a BC/NLL term. |
| 7 | CPO / ALMA-R (Xu et al., ICML 2024) | arXiv:2401.08417 | Reference-free offline PO with LoRA on 22K triplets. Beats DPO. |
| 8 | Is Preference Alignment Always the Best Option…? (Gisserot-Boukhlef et al., WMT 2024) | arXiv:2409.20059 | CPO is unstable across metrics. Using gold refs as "chosen" hurts. Fix: candidates only from the model itself. |
| 9 | Consensus-GRPO (2026) | arXiv:2602.03102 | Reference-free GRPO with an MBR self-consensus reward and **LoRA r = 128**. Dr.GRPO variant beats GRPO and MBR. |
| 10 | Hunyuan-MT (2025) and HY-MT1.5 (2025) | arXiv:2509.05209, arXiv:2512.24092 | Production 7B GRPO. Repetition penalty to stop collapse. Rubric LLM-judge reward. **[ND]** all numeric hyperparameters. |
| 11 | Tower+ (Rei et al., ACL 2026) | arXiv:2506.17080 | WPO then GRPO. GRPO added ~nothing for translation. Data-mixing for generality. |
| 12 | Seed-X (ByteDance, 2025) | arXiv:2507.13618 | PPO with a learned RM (critic initialised from RM). Dual/round-trip reward for low-resource pairs. +1.8 COMET over Instruct. |
| 13 | Round-trip RL for low-resource MT (Attia & Fikri, 2026) | arXiv:2601.12535 | Small-model GRPO config. BLEURT reward hacked into collapse; chrF++ reward was safe. |

Also seen, not read in depth: R1-T1 (arXiv:2502.19735, REINFORCE++ with COMET reward), DeepTrans (arXiv:2504.10187), ExTrans (arXiv:2505.12996), SSR-Zero (arXiv:2505.16637, self-rewarding), MO-GRPO (arXiv:2509.22047, GRPO drift to wrong language on MT), GRRM (arXiv:2602.14028, group-relative reward model for MT), CLewR (arXiv:2601.05858, curriculum for DPO/CPO/ARPO in MT), CRPO (arXiv:2501.13927), Harmony without Uniformity (arXiv:2612.11922, BLEURT exploited by repeating translation twice), "Bridging offline and online RL for LLMs" (arXiv:2506.21495).

---

## 3. Hyperparameter table

G = samples per source. "—" = not disclosed.

| Paper | Model / size | Algorithm | G | LR | KL β | Clip | Batch | Steps / data | Temp | Full / LoRA | Framework / HW |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TranslateGemma [V] | Gemma 3 4/12/27B (SFT ckpt) | Policy gradient with token-level + seq-level advantages, batch-normalised | — | — | — | — | — | — (same data as SFT minus SMOL/GATITOS) | — | — (SFT was full, embeddings frozen) | Kauldron (SFT) |
| MT-R1-Zero [V] | Qwen2.5-3B/7B base | GRPO | 8 | 5e-7 const | **0** (ablated 0.01) | 0.2 | 8 prompts (64 rollouts) | 1 epoch, 13,130 pairs EN↔ZH | 1.0 | Full [I] (FSDP + offload) | verl, 4×H800 ~13 h (7B) |
| MiLMMT ref-free [V] | MiLMMT-46 1B/4B/**12B** SFT | GRPO, low-var KL | 8 | 1e-6 | 1e-3 | — | 128 prompts (1,024 rollouts) | 3 epochs × 30,572 src (~717 steps [I]) | 0.8, top-p 0.95 | — (likely full) | verl + vLLM |
| WALAR [V] | LLaMAX3-8B (+Qwen3-8B, TranslateGemma-4B) | GRPO, k3 KL | 8 | 5e-7 peak, warm-up | 0.01 | 0.2 | "1024" (unit unclear), micro 16 | — ; 254k mono src, 1,016 directions | 1.0 | — | OpenRLHF + vLLM, 5×A6000 |
| Consensus-GRPO [S] | Mistral-7B / Llama-3-8B Instruct | GRPO / Dr.GRPO | 32 | 2e-6 | 0 | std | 32 | 2 epochs (~8k steps) WMT21–23 | 0.7 | **LoRA r = 128, α = 128** | A100 80GB |
| Round-trip RL [V] | NLLB 600M/1.3B | GRPO | 4 | 2e-6 AdamW | 0.04 (ref refresh /16 steps) | 0.2 | 2 | ~8k steps, 6k src | 1.8, top-k 100, top-p .95 | — | HF Transformers |
| Ramos tRL [S] | NLLB-1.3B, Tower-7B, Gemma-2-9B | token-level PPO (GAE critic) | — | 1.41e-6 | "KL control", value — | — | 16, 4 PPO epochs | until reward plateaus | — | — | TRL |
| Hunyuan-MT [V] | 7B | GRPO | — | — | — (none mentioned) | — | — | — | — | — | — |
| Seed-X [V] | 7B (Mistral arch.) | PPO, critic init from RM | "multiple" | — | — | — | "large" | — | — | — | — |
| Tower+ [V] | 2B/9B/72B | WPO then GRPO (RLVR) | WPO: 24 cand. @T = 1.0 | — | — | — | — | — | — | — | EuroHPC |
| CPO / ALMA-R [V/S] | ALMA-13B | CPO (no ref model + NLL) | 3 cands | — [S] | β = 0.1 [S] | n/a | 128 [S] | 1 epoch, 22K triplets | n/a | **LoRA, 12M params (r = 16 [S])** | DeepSpeed |
| X-ALMA ARPO [V] | ALMA-13B + LS LoRA modules | ARPO (CPO + adaptive τ) | n/a | — | β = 0.1, η = 1.5 | n/a | — | ref vs own output (+ GPT-4o post-edit) | n/a | LoRA modules | — |

Patterns:
- Full-FT GRPO LRs cluster at **5e-7 to 1e-6**. LoRA runs use **~2e-6** (C-GRPO, r = 128). That is low for LoRA; an r = 16 to 64 adapter likely needs 5e-6 to 1e-5 **[I, untested]**.
- **G = 8** is the norm.
- KL is either off (MT-R1-Zero, C-GRPO; TRL default `beta=0`) or small (1e-3 to 0.04).

---

## 4. Algorithms: what has been used and how it did

- **REINFORCE with batch-mean baseline and token-level advantages (TranslateGemma, Ramos 2025).** Sentence-level rewards are broadcast as reward-to-go, span penalties are added on error tokens, then batch-normalised.
  - Ramos: token-level beats sentence-level on WMT24 EN→DE xCOMET for Tower-7B (91.9 vs 90.2; SFT 88.9) and Gemma-2-9B (88.1 vs 87.1; SFT 86.1) **[S]**.
  - Token-PPO slightly beats token-REINFORCE (92.17 vs 91.77 xCOMET, IWSLT EN→FR) **[S]**.
  - Token-level rewards gave visibly smoother reward curves **[V]**.
- **GRPO** is the de-facto standard in 2025–26 (MT-R1-Zero, Hunyuan-MT, HY-MT1.5, Tower+, MiLMMT, WALAR, C-GRPO, Round-trip). It is critic-free and fits limited GPUs.
  - Variants: Dr.GRPO (no std / length normalisation) beat vanilla GRPO in C-GRPO (0.748 vs 0.719 COMET avg) **[S]**.
  - DAPO token-level aggregation is now TRL's default `loss_type="dapo"`.
  - TranslateGemma's batch-normalisation (rather than group-normalisation) is a REINFORCE/RLOO-style choice. With token-level span penalties it is easier to normalise over the batch.
- **PPO with critic** is used by Seed-X (critic initialised from the RM for stability) and Ramos (token-level GAE). A critic doubles memory, so avoid it on 2 GPUs.
- **RLOO / REINFORCE++.** R1-T1 uses REINFORCE++ **[unverified details]**. No MT paper compares RLOO directly against GRPO. A deep-research-agent study found RLOO > GRPO; not MT.
- **Offline PO (DPO / CPO / ARPO / WPO / KTO / SimPO).**
  - X-ALMA: on 50 languages, plain DPO (0.7 BLEU / 53.6 COMET) and SimPO collapse unless a BC/NLL term is added. ARPO is best (27.8 / 90.6 vs SFT 26.5 / 90.1) **[S]**.
  - CPO beats DPO on ALMA-13B (XCOMET 94.05 vs 92.25 xx→en) **[V]**.
  - Gisserot-Boukhlef: CPO unstable across metrics. Gold refs as "chosen" hurt.
  - Tower+: WPO > DPO ("little to no improvement" from DPO).
  - **Always keep an NLL/BC term on the chosen output.**
- **When does on-policy beat offline?** No MT paper runs both from the same SFT checkpoint. Evidence:
  - (a) Tower+ GRPO after WPO: no translation gain.
  - (b) General-domain: online DPO ≈ GRPO ≫ offline DPO (arXiv 2506.21495).
  - (c) X-ALMA's offline gains are small.
  - (d) MiLMMT on-policy GRPO gives +2.8 XCOMET at 12B over SFT, but this is in-metric.
  - Hypothesis **[I]**: on-policy wins when (i) the reward is cheap enough to score fresh samples and (ii) the SFT model's errors aren't represented in static preference data. Offline PO with the policy's own samples (semi-on-policy, iterated 2–3 rounds) closes most of the gap at a fraction of the cost.

---

## 5. Recipes for 7–14B on limited GPUs

- **MT-R1-Zero:** 7B full-FT GRPO on 4×H800 in ~13 h (verl, FSDP with param/grad/optimizer offload, vLLM `gpu_memory_utilization=0.7`, TP 1). 3B runs on 4×A40 **[V]**.
- **WALAR:** 8B GRPO on 5×A6000 (48 GB) with OpenRLHF **[V]**. MetricX-24-XXL reward must have shared those GPUs.
- **C-GRPO:** 7–8B GRPO with LoRA r = 128 on A100 80GB. An XSum run took ~5 h on one A100 **[S]**.
- **TRL** (current docs):
  - `GRPOTrainer(peft_config=LoraConfig(...))` supported.
  - `beta` default 0.0 (no KL).
  - `loss_type` default `"dapo"`; `"dr_grpo"` available.
  - `vllm_mode="server"` (vLLM on separate GPUs) or `"colocate"`. Server mode needs vLLM and trainer on different CUDA devices.
  - Axolotl recommends LoRA sync to vLLM (`vllm_lora_sync`).
- **Unsloth** claims GRPO LoRA/QLoRA for ≤24B on 24 GB (vendor claim, not checked at 12B).
- **Memory budget for us** **[I]**:
  - TG-12B bf16 weights ≈ 24 GB.
  - GPU-0 runs vLLM (24 GB) + KV cache (~20 GB at G = 8, 512-token outputs) + reward model (MetricX-24-Hybrid-XXL ≈ 13B ≈ 26 GB bf16; XL ≈ 7 GB). That fits in 80 GB only with XL, or with XXL and a tight KV budget.
  - GPU-1 trains LoRA: frozen 24 GB + adapters/optimiser <2 GB + activations with gradient checkpointing.
  - The reference model for KL is free (adapters disabled).
  - Full-FT GRPO of 12B on 2 GPUs (policy + Adam states ≈ 90 GB sharded, plus rollout engine plus reward models) is not realistic without offload.
- **Throughput:** no paper gives tokens/s for this size. Plan from MT-R1-Zero: 13k prompts × 8 rollouts at 7B ≈ 13 h on 4×H800. For us, expect several times slower per prompt **[I]**, so budget ~5–10k sources per run.

---

## 6. Stability and failure modes (sent to researcher_2 for reward side)

| Failure | Where seen | Fix that worked |
|---|---|---|
| Wrong-language output (92.4% of outputs) and length halving (83 to 40 tokens) under QE-only reward | WALAR Table 2 [V] | LangID gate (r = −25 if wrong lang) gives 3.96%. Adding word-alignment reward (α = 20) restores spBLEU. |
| Self-generated "reference" / non-translation | WALAR (Qwen2.5-0.5B, 100%) [V] | Same as above; did not occur at 8B. |
| QE-only reward lowers BLEU; BLEU-only lowers semantic metrics | MT-R1-Zero [V] | Sum BLEU + COMETKiwi ("Mix"). |
| Learned-metric exploitation then chrF++ collapse | Round-trip RL (BLEURT) [V]; Harmony w/o Uniformity (BLEURT rewarded repeating translation twice) | chrF/chrF++ as reward or guard. |
| Repetition then late-training collapse | Hunyuan-MT [V] | Explicit repetition penalty. |
| Lexical-metric drop after RL (spBLEU −1.2) | MiLMMT [V] | Weight interpolation θ = 0.5·θ_SFT + 0.5·θ_RL: recovers +2.8 to +4.2 spBLEU at a cost of ~0.5 XCOMET. |
| DPO/SimPO collapse (BLEU 0.7 / 0.0) | X-ALMA [S] | Add BC/NLL term (CPO/ARPO). |
| Small DPO β leads to long, repetitive outputs; KL spike flags it | arXiv:2409.17431 | Larger β / monitor KL. |
| Length growth with KL = 0 | MT-R1-Zero ablation [search snippet] | Authors argue gains come before length grows. KL 0.01 acts as a length regulariser. |
| Generic chain-of-thought when only the final answer is rewarded | Hunyuan-MT [V] | Not relevant: we won't use CoT. |
| Loss of general ability | Tower+ (CPT hurts M-ArenaHard), TranslateGemma (30% instruction data in SFT) | Data mixing; merge back to base; interpolation. |

Data trick worth copying (MiLMMT [V]): pre-sample G = 8 from the SFT model and keep only sources whose reward mean is 0.30 < μ < 0.95 and std σ ≥ 0.05. This removes zero-advantage groups (264k → 31.5k sources).

---

## 7. Low-resource, South-Slavic/Albanian, legal

- **No RL-for-MT paper evaluates MK↔SQ, or Albanian at all.**
  - Macedonian: in X-ALMA's 50 languages (en→mk 37.6 BLEU / 90.6 COMET-22 after ARPO [S]) and a WALAR *source* language (no mk results shown).
  - Bulgarian/Croatian: in MiLMMT (en→bg 12B: XCOMET 87.2 → 91.8 after GRPO [V]).
  - Serbian: only in TranslateGemma human eval (EN→SR MQM 15.8 at 12B vs 10.4 Gemma3-27B, the worst pair for 12B [V]).
- **WALAR ran on TranslateGemma-4B-it:** xCOMET* 63.2 → 66.1, spBLEU 16.0 → 17.0 [V]. This is the only direct evidence that GRPO still helps after TranslateGemma's own RL.
- **Low-resource-specific methods:** round-trip/dual rewards (Seed-X DuPO, Attia & Fikri) and monolingual QE-based GRPO (WALAR, MiLMMT). These matter if we want to use monolingual MK/SQ Gazette text without references.
- **Legal:** no RL-for-legal-MT paper found. Closest are terminology preference optimisation on post-edits (Berger et al., EMNLP Industry 2025) and CPO for domain adaptation with self-output as rejected and post-edit as chosen (arXiv:2510.27556). Both are offline PO.

---

## 8. Recommended starting configuration for TG-20

**Phase 0: reward calibration and data filter (≈ 1 GPU-day).**
- Sample G = 8 from TG-20 (T = 0.9) on ~20k Gazette L_MAIN + G_REPLAY sources (both directions).
- Score with the chosen reward ensemble.
- Keep sources with 0.30 < μ < 0.95 and σ ≥ 0.05 (MiLMMT) for a target of 5–10k sources.
- Log baseline length ratio, LangID rate and copy rate.

**Phase 1: cheap baseline, offline ARPO/CPO on TG-20's own samples (LoRA).**
- Chosen = best and rejected = worst of the 8 by the reward ensemble. Optionally use the reference as chosen only when it out-scores all samples; Gisserot-Boukhlef warns against refs as default.
- CPO/ARPO with an NLL term, β = 0.1, η = 1.5, 1 epoch, batch 128, LoRA r = 16–64, LR ~1e-5 to 5e-5 **[I]**.
- Cost: hours. Gives the offline-vs-online comparison the literature lacks.

**Phase 2: online GRPO, TranslateGemma-style.**

| Knob | Start value | Source |
|---|---|---|
| Algorithm | GRPO (group-normalised advantage), `loss_type="dr_grpo"` or `"dapo"`; optional token-level span penalties added (TranslateGemma/Ramos) once a span judge exists | MiLMMT, C-GRPO, TranslateGemma |
| G | 8 | all |
| Prompts / step | 32–64 (256–512 rollouts) | between MT-R1-Zero 8 and MiLMMT 128 |
| LR | LoRA r = 64, α = 64–128: 2e-6, then sweep 5e-6 and 1e-5. Full FT would be 1e-6 | C-GRPO, MiLMMT |
| KL β | 1e-3 (low-var/k3) to TG-20; raise to 0.01 if length/KL drifts | MiLMMT, WALAR |
| Clip ε | 0.2 | MT-R1-Zero, WALAR |
| Temperature | 0.9 (0.8–1.0), top-p 0.95 | MiLMMT, MT-R1-Zero |
| Max new tokens | ~1.5× source length cap (Gazette segments); hard cap 512 | [I] |
| Epochs / steps | 1–2 epochs over 5–10k filtered sources, ≈ 300–600 steps; eval every 50 | [I] |
| Rewards (detail from researcher_2) | Sentence: MetricX-QE (5 − score) + 2×chrF (ref) ± COMETKiwi. Gate: LangID wrong ⇒ min reward. Penalties: repetition, length-ratio outside [0.7, 1.4]. | TranslateGemma, WALAR, Hunyuan |
| Post-hoc | Interpolate TG-20 and RL weights, α ∈ {0.3, 0.5, 0.7}, pick on held-out | MiLMMT |
| Infra | TRL `GRPOTrainer` server mode: GPU-0 = vLLM (TG-20 + LoRA sync) + reward model(s); GPU-1 = LoRA trainer with grad ckpt. verl is the alternative if TRL throughput is poor. | TRL docs, MT-R1-Zero |
| Eval | L_ARMS / L_FRESH + FLORES mk↔sq. Report a metric *not* in the reward (COMET-22 or xCOMET if not rewarded, plus chrF++ if chrF not rewarded) + LangID rate + length ratio + G_REPLAY general-domain check. | — |

**Order of operations:** Phase 0, then Phase 1 (ARPO), then Phase 2 (GRPO) from TG-20. If GRPO doesn't beat ARPO on the non-reward metric, stop there. This matches Tower+'s finding.

---

## 9. Open items and unverified points

- TranslateGemma: whether the RL algorithm is REINFORCE, PPO or other is not named. The orchestrator's "REINFORCE-style" summary is consistent with but not stated by the report. Pages 1–8 read; appendices not read.
- MT-R1-Zero KL ablation result (β = 0.01 vs 0) is known only from a search snippet.
- Ramos severity map values (Table 4) and result tables are [S].
- X-ALMA Table 5 scope ("Group 6 averages"?) and the mk numbers are [S].
- No source gives LoRA LR for 12B GRPO; my 5e-6 to 1e-5 range is a guess to be swept.
- Memory/throughput numbers in §5 are my estimates; a 50-step smoke test on the A100s should replace them.
- Hunyuan-MT and HY-MT code repos were not checked for configs.

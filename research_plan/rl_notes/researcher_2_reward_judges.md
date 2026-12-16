# Reward judges for RL on TG-20 (MK<->SQ): researcher_2 notes

Date: 2026-12-15. Scope: which judges can score MK<->SQ, how to combine them, how reward hacking shows up, and what to hold out for evaluation.
RL algorithms and hyperparameters are researcher_1's part.

Markers: **[V]** = verified on the primary source (paper or model card read). **[S]** = search-snippet level only. **[U]** = unverified or my own estimate.

---

## 0. Summary

- **No judge has been validated on Macedonian or Albanian.** MetricX was trained on WMT DA/MQM data, and to my knowledge WMT never had a mk or sq pair with human scores [U]. CometKiwi and xCOMET only *cover* mk/sq through their XLM-R encoder. WMT24++ does not include mk or sq [V], and its authors say that metrics are "largely untested in the majority of these languages" [V]. Every learned judge is therefore zero-shot on our pair.
  → We must build a small human-scored mk/sq check set (about 200 segments per direction) to measure judge agreement before trusting any judge as a reward.
- **Main learned reward: MetricX-24-Hybrid in QE mode.** It is Apache-2.0 [V], can score without a reference [V], and is the judge TranslateGemma itself used [V]. Use the XL size (about 3.7B) or the Large size for loop speed. The XXL size is 13B [V] and competes with the policy for GPU memory.
- **chrF against the reference is the anchor**, as in TranslateGemma. On our pair, copying and wrong-language output can mostly be caught for free with a **script check**: mk is Cyrillic and sq is Latin, so a copied source has the wrong script.
- **CometKiwi and xCOMET are cc-by-nc-sa-4.0** [V], so not for commercial use. I recommend them as **held-out evaluation** judges, not as rewards.
- **AutoMQM / Naturalness:** TranslateGemma's Gemma-AutoMQM-QE is fine-tuned from Gemma 3 27B-IT and appears unreleased [S/U]. A prompted GEMBA-MQM-style judge with local Gemma 3 27B-IT is possible on our hardware, but its mk/sq quality is unknown and it is slow. Defer it to phase 2 and gate it on a pilot agreement check.
- **Generalist RM:** replace it with a KL penalty to TG-20 plus a little SFT replay. There is no open multilingual RM with evidence on mk/sq.
- **Held-out evaluation:** COMET-22 (reference-based) + xCOMET-XL + chrF++/BLEU + a human MQM spot check. Note that COMET and MetricX share WMT training data, so COMET-22 is *not* fully independent of a MetricX reward (He et al. 2024).

---

## 1. MetricX (Google)

### MetricX-24 (arXiv 2410.03983, WMT24 metrics task) [V]
- **Model:** mT5-XXL, 13B, regression head. Released sizes are Hybrid-XXL, XL and Large, plus a bfloat16 XXL copy (HF `google/metricx-24-hybrid-xxl-v2p6`, `-xl-`, `-large-`). Licence apache-2.0. Inference code is at https://github.com/google-research/metricx. Scores are clipped to [0, 25]; lower is better.
- **"Hybrid":** one model trained on src+hyp, hyp+ref and src+hyp+ref inputs, so QE mode means passing an empty reference [V].
- **Training data:** WMT DA 2015–2022 ("nearly 50 language pairs", with WMT21 and WMT22 into-English DA excluded), MQM 2021–22 for en-de, en-ru, en-zh and zh-en, plus synthetic data [V]. **The paper never mentions mk, sq, hr, sr or bg.** The only Slavic languages named are cs and ru.
  - To my knowledge, WMT news/general tasks from 2015–2022 never included mk or sq [U]. The WMT21 large-scale multilingual "small task 1" did include Macedonian, Serbian and Croatian (FLORES-based), but I could not confirm that it produced DA scores used for metric training [U]. Assume mk and sq are **zero-shot**, carried by mT5 pretraining. mT5 covers both languages through mC4, but this is from memory [U].
- **Robustness synthetics [V]:** empty output, gibberish, fluent-but-unrelated, undertranslation, duplication, missing punctuation, and reference-matching. **Wrong language and copied source are NOT among the synthetic categories.** That matters for a QE reward on mk<->sq: a fluent sentence in the wrong language could score well, so we need an explicit guard.
- **Evidence on Balkan/South-Slavic languages:** WMT24++ (2502.12404) adds hr, sr, sl, bg, ro and el, but **not mk or sq** [V]. It reports MetricX-24 scores per language but no correlation with human judgments for them [V]. The authors explicitly warn that MT metrics are untested in most of these languages [V].
- **Speed / VRAM [U, my estimates]:**
  - XXL: 13B parameters, about 26 GB in bf16. Encoder-only scoring at input length 512 runs at roughly 50–150 segments/s on an A100/H100 class GPU.
  - XL: about 3.7B, about 8 GB in bf16.
  - Large: about 1.2B, about 2.5 GB.
  - Scoring is cheap compared with the policy's generation, so it is **not the bottleneck in an RL loop**. GPU memory is the constraint. On 2 GPUs, put XL or Large on the GPU that is not holding the training state, or run XXL in bf16 if that GPU has ≥40 GB free.
  - Do not use int8 quantisation without checking; Zouhar et al. found that CPU INT8 changes COMET scores [V].

### MetricX-25 (arXiv 2510.24707, WMT25) [V/S]
- Built on Gemma 3 12B with a regression head. It is also hybrid, with QE submissions ("25-QE", "25-Hybrid-QE") [V]. Gemma 3 covers 140+ languages vs mT5's 101 [V].
- **Release and licence: not stated in the paper** [V]. I could not confirm public weights [U].
- **GemSpanEval** (Gemma 3 27B, generative error-span judge, MQM-trained on WMT20–24) is effectively an open-base AutoMQM. Release status is unknown [U].
- If either becomes downloadable, it is a natural upgrade, because a Gemma-family backbone matches the policy's tokenizer and language coverage. A shared backbone also means shared biases, though, so keep an independent held-out metric.

## 2. Reference-free alternatives: CometKiwi and xCOMET (Unbabel)

| Model | Base | Params | VRAM (card) | Licence | mk/sq in encoder list | Mode |
|---|---|---|---|---|---|---|
| wmt22-cometkiwi-da | InfoXLM-large | ~0.56B [U] | — | cc-by-nc-sa-4.0, gated | yes [V] | QE only |
| wmt23-cometkiwi-da-xl | XLM-R XL | 3.5B | ≥15 GB [V] | cc-by-nc-sa-4.0, gated | yes [V] | QE only |
| wmt23-cometkiwi-da-xxl | XLM-R XXL | 10.7B | ≥44 GB [S] | cc-by-nc-sa-4.0, gated | yes [S] | QE only |
| XCOMET-XL | XLM-R XL | 3.5B | not stated | cc-by-nc-sa-4.0, gated | yes [V] | ref-based; QE variant exists (used in WMT24++), but the card documents only ref usage [V] |
| XCOMET-XXL | XLM-R XXL | 10.7B | — | cc-by-nc-sa-4.0 | yes [S] | as above |

- "Covered" only means the XLM-R pretraining data contains mk and sq. The cards warn that uncovered languages give unreliable results [V], but none of these models was fine-tuned or tested on mk/sq human scores [U]. The training data is WMT DA/MQM, the same family as MetricX.
- **Licence:** the request said "non-commercial"; the exact licence is **cc-by-nc-sa-4.0** (non-commercial *and* share-alike) for all of them [V]. If TG-20 or a derivative could be commercial (e.g. Vezilka product use), using these as *training rewards* creates licence ambiguity. Using them for research evaluation is clearly fine.
- **Which is most trustworthy for mk/sq?** There is no direct evidence for any of them. My judgement [U]: MetricX-24 ≈ CometKiwi-23-XL > xCOMET > CometKiwi-22, based on general WMT23/24 meta-evaluation rankings, not on mk/sq data. Decide with our own human check set (§7).

## 3. LLM judges (AutoMQM / Naturalness)

- **TranslateGemma's setup [V]:** Gemma-AutoMQM-QE is fine-tuned from Gemma 3 27B-IT, with token-level rewards from default MQM weights (Freitag et al. 2021). The "Naturalness Autorater" is the RL policy's own base model, prompted as an LLM judge that produces span annotations. Neither the fine-tuned judge nor its training data appears to be released [U].
- **Prompted MQM judges:**
  - GEMBA-MQM (Kocmi & Federmann 2023, arXiv 2310.13988) uses GPT-4 with few-shot error-span prompting. GEMBA-MQM V2 at WMT25 uses GPT-4.1-mini with JSON output and ranked first on the WMT24 MQM test sets [S].
  - MQM-APE (arXiv 2409.14335) reports gains for open LLMs (Llama-3, Mixtral) in both high- and low-resource languages, at about 3× the inference cost [S].
  - An EAMT 2026 paper (2026.eamt-1.9) builds GEMBA-MQM-V2-style judging on small open models that fit consumer GPUs. Its low-resource case is en-uk [S].
  - A 2026 span-level MQM study over 9 EU languages finds closed GPT-5.2 agrees best with humans (span F1 about 0.55); open models are worse [S].
- **mk/sq specifically:** I found **no published MQM/GEMBA results for Macedonian or Albanian** [V that none were found; absence is not proof]. Span-level agreement even for high-resource languages is modest (F1 about 0.3–0.55).
- **Cost per 1k scored sentences [U, my estimates]:**
  - Assumptions: a GEMBA-MQM prompt of about 1.2–1.8k input tokens (few-shot) and 100–200 output tokens per item. Prices are from memory, not checked today.
  - GPT-4.1-mini class: about 1.5M input + 0.15M output tokens → about $0.8–1.5 per 1k.
  - GPT-4.1 / Claude Sonnet class: about $5–10 per 1k.
  - An RL run of 2k prompts × 8 samples × 3 epochs ≈ 48k judgments → about $40–80 with a mini-class model, or $250–500 with a frontier model. API latency (seconds per call) needs async batching so it doesn't stall the generation loop.
- **Local judge [U]:**
  - Gemma 3 27B-IT in bf16 is about 54 GB, or about 16–18 GB in 4-bit (AWQ/GPTQ).
  - Generative judging with vLLM: a few hundred judgments per minute on one GPU if the GPU is dedicated.
  - On 2 GPUs (policy + reference + MetricX + judge) it is realistic only if one whole GPU serves judges, which halves training throughput.
  - Using the policy itself as the Naturalness judge (as TranslateGemma does) costs no extra memory, but the policy grades its own outputs, and its mk/sq judging ability is unknown.
- **Recommendation:** leave LLM span judges out of phase-1 RL.
  - Phase 2: pilot a prompted Gemma-3-27B (or API) MQM judge on our human check set. Adopt it only if its error spans clearly correlate with human ones, e.g. segment-level Kendall τ with human MQM ≥ MetricX's.
  - If adopted, use it only for its token-level penalties (the part a sentence-level metric can't give), with a small weight.

## 4. Replacing Gemma's generalist reward model

- Its role in TranslateGemma [V]: keep general abilities (instruction following, reasoning, multilingual chat) from degrading during translation RL.
- Open RMs: Skywork-Reward-V2 (0.6B–8B, arXiv 2507.01352) is evaluated on M-RewardBench, 23 languages including a translation subset [S]. Neither its training nor M-RewardBench targets mk/sq, and M-RewardBench reports up to a 13% drop on non-English languages [S]. A general RM scoring MK/SQ translations is likely noise plus a length bias [U].
- **Recommendation:** drop the generalist RM. Use instead:
  1. A KL penalty to TG-20 (reference policy). The coefficient is researcher_1's call.
  2. 5–10% replay of SFT data (G_REPLAY style) or a small SFT loss term, to keep the prompt format and general behaviour.
  3. Track general ability with a cheap probe, e.g. a few FLORES directions other than mk/sq, to catch regressions.
- We only serve translation, so losing chat ability matters only insofar as it breaks the prompt format. Format stability is what to monitor.

## 5. Reward hacking: documented exploits and guards

**Evidence:**
1. **He et al. 2024, "Improving MT with Human Feedback: An Exploration of QE as a Reward Model"** (NAACL 2024, arXiv 2401.12873) [V]
   - Reward: COMET-QE-DA/MQM, trained with RAFT (best-of-8).
   - QE assigns higher reward to bad outputs. Zh-En example: correct = 2.84, *length error (extra appended content)* = 5.60, *off-target German* = 4.58.
   - Low-resource NLLB-1.3B (Uk<->Cs): COMET +2.4 while BLEURT −18.0 (Uk→Cs BLEURT 61.5 → 29.7). **COMET itself was inflated**, because COMET and the QE model share WMT training data.
   - **Fix that worked:** rule-based gating. Flag a sample if its length ratio |y|/|x| is outside the band covering the most frequent 50% of SFT-data ratios, or if lingua-py language ID ≠ target. Copying counts as off-target. Flagged samples get reward −∞ (excluded) in RAFT, or −1 in MRT. Human study: RAFT+ ≥ SFT in 87–93% of cases.
   - Remaining hole: hallucinations of the right length in the right language are not caught.
2. **Zouhar et al. 2024, "Pitfalls and Outlooks in Using COMET"** (WMT24, arXiv 2408.15366) [V]
   - Empty hypotheses score far above 0: COMET-22 about 0.33–0.39, CometKiwi about 0.31–0.54. In up to 1.45% of segments (Kiwi de-en) an empty output beats the real system.
   - Wrong-language hypotheses keep about 0.54–0.81 under COMET-22 vs 0.83–0.86 for correct ones.
   - Recommendation: set empty and wrong-language outputs to 0 explicitly, and add chrF/BLEU.
3. **Kovacs, Deutsch & Freitag 2024, "Mitigating Metric Bias in MBR Decoding"** (WMT24, arXiv 2411.03524) [S]
   - Optimising for a neural metric inflates that metric *and other neural metrics* relative to human ratings.
   - An **ensemble of utility metrics** beats any single metric in human evaluation.
   - This directly supports (a) a multi-judge reward and (b) not evaluating with the reward metric.
4. **MT-R1-Zero** (arXiv 2504.10160) [V]
   - GRPO with BLEU vs COMETKiwi-23-XL vs a Mix reward.
   - COMETKiwi-only reward: COMETKiwi +7.5, but BLEU 40.1 → 23.1, i.e. the output drifts away from the reference style. The paper calls this a "style" shift, not hacking.
   - **The Mix reward (BLEU + COMETKiwi) keeps BLEU at 41.0 and most of the semantic gain.** This is evidence for a lexical anchor next to a neural reward, the same role chrF plays in TranslateGemma.
   - The only explicit hack they report is format hacking: placeholder text in the think tags.
5. **TranslateGemma report** (arXiv 2601.09012) [V/S]: uses chrF alongside MetricX/AutoMQM for this reason; no hacking numbers are disclosed.

**Added evidence from researcher_1** (their [V]/[S] markers; I have not re-read these papers; full notes in `research_plan/rl_notes/researcher_1_rl_recipes.md` §6):
6. **WALAR** (arXiv 2603.13045, LLaMAX3-8B) [V by r1]. This is the most directly relevant case: **MetricX-24-Hybrid-XXL QE as the only reward**.
   - Wrong-language outputs rise from 7.67% to **92.43%**, mean output length falls from 83 to 40 tokens (reference 62), and spBLEU falls from 15.7 to 1.5.
   - On Qwen2.5-0.5B, 100% of outputs became "self-generated references".
   - A LangID gate (GlotLID + MaskLID, r = −25) cuts wrong-language output to 3.96%. **On its own, though, the gate causes over-translation**: xCOMET goes up while spBLEU goes down. A word-alignment F1 reward (α = 20) restores spBLEU to 18.1.
   - They also ran GRPO on TranslateGemma-4B: xCOMET* 63.2 → 66.1.
   → This confirms that a MetricX-QE-only reward will be hacked, that the LangID gate is necessary but not sufficient, and that a reference/lexical anchor (our chrF) is needed.
7. **MiLMMT** (arXiv 2608.10812, 1B–12B) [V by r1]
   - Reward: ½(XCOMET-XXL + COMETKiwi-XXL), with an OpenLID-v3 gate (wrong language → 0).
   - FLORES+ spBLEU still drops 1.21.
   - A 50/50 weight interpolation with the SFT model recovers 2.8–4.2 spBLEU for about −0.5 XCOMET. Weight interpolation (RL with SFT) is a cheap post-hoc guard.
8. **Hunyuan-MT** (arXiv 2509.05209) [V by r1]: repetition appears late in RL and leads to collapse; an explicit repetition penalty fixes it.
9. **Round-trip RL** (arXiv 2601.12535) [V by r1]: a BLEURT reward was exploited quickly and forward chrF++ collapsed. **A chrF++ reward was safe and the best** (+2.47 vs +1.60 for BLEU).
10. **arXiv 2612.11922** [by r1]: BLEURT rewarded the model for repeating the translation twice; every method exploited this and ended below the base model.
11. **MO-GRPO** (arXiv 2509.22047) [by r1]: GRPO drifted into non-target-language output on MT.
12. **X-ALMA** (arXiv 2410.03115) [S by r1]: plain DPO/SimPO collapse (BLEU 0.7 / 0.0) without a BC/NLL term. This supports the SFT replay / NLL term in §4.

**Implications for our mix:**
- The LangID/script gate stays mandatory (WALAR).
- chrF stays a weighted reward term, not just a check. This guards against the over-translation that a gate alone causes (WALAR, Round-trip RL).
- Add a **repetition gate/penalty** (Hunyuan-MT, 2612.11922).
- Keep **RL↔SFT weight interpolation** as a cheap fallback at the end of training (MiLMMT).

**Exploits to expect in our setting:**

| Exploit | Who rewards it | Guard |
|---|---|---|
| Copying the source | QE metrics (not in MetricX's synthetic data) | **Script gate:** for →mk, the output must be ≥ X% Cyrillic letters; for →sq, ≥ X% Latin. This is nearly free and almost exact for our pair. |
| Wrong language with the right script (→mk output in Bulgarian or Serbian Cyrillic; →sq in another Latin-script language) | QE metrics | Language-ID gate: GlotLID or fastText lid.176. **Caution:** mk/bg/sr confusion is common for short segments [U], so use a gate threshold, not a soft reward, and check its false-positive rate on our references. |
| Empty, truncated or undertranslated output | QE (empty is in MetricX's synthetics, but COMET scores empty ≈ 0.3–0.5) | Length-ratio band from SFT data (He et al.); chrF to the reference. |
| Overlong output, appended extra content, repetition | QE (He et al.: 5.60 > 2.84) | Upper length bound; repetition / n-gram duplication check; max new tokens. |
| Fluent hallucination | QE partly; nothing catches it fully | chrF to the reference; LLM span judge (phase 2); human spot checks. |
| Prompt or format echo (e.g. "Here is the translation:", explanations) | QE often ignores it | Regex strip and gate; Gemma `<end_of_turn>` handling already matters (see TG commit 823744b). |
| Legal-domain drift (numbers, article references, dates altered) | QE metrics are weak on numbers [U] | Cheap **number/punctuation consistency check** (digits and article numbers must match the source). Gazette text is dense with these. |

**Combining and normalising several rewards (recommendation):**
1. **Gates first (multiplicative or hard):** script, language ID, length band, empty output, number mismatch. A failed gate gives the sample a fixed minimum reward (e.g. −1 after normalisation) and skips the other judges. He et al. found exclusion worked better than a soft penalty.
2. **Put each judge on a common scale:**
   - MetricX QE: r_mx = −score (or 25 − score) on the 0–25 scale.
   - chrF: 0–100 → /100.
   - Then **standardise each reward separately** within the group of samples per source (GRPO-style), or with a running batch mean/std, *before* summing. Otherwise MetricX's 0–25 range dominates chrF's 0–1. This is the main undisclosed detail in TranslateGemma: they normalise *after* summing, which implicitly weights by raw scale [V for "after"; weights undisclosed].
3. **Weighted sum:** a starting point is w_MetricX = 1.0 and w_chrF = 0.5–1.0, plus optional LLM-judge token penalties at 0.25 [U]. Tune by checking that the held-out metric, not the reward, improves.
4. **Per-token shaping:** sentence-level rewards go to all tokens; span penalties go only to flagged tokens. Same as the background summary. Only relevant once an LLM span judge is in.
5. **Monitor every reward separately**, plus length ratio, gate failure rate and held-out COMET on a fixed dev set every N steps. Stop when MetricX keeps rising while held-out COMET or chrF falls (the He et al. signature).

## 6. Held-out evaluation

- Rewards (proposed): MetricX-24-QE + chrF + gates.
- Hold out:
  1. **COMET-22-DA (reference-based)**, our existing metric, kept for continuity. Caveat: it shares the WMT-DA training lineage with MetricX, so expect some co-inflation (He et al.). It is not a clean independent check.
  2. **xCOMET-XL (reference-based)**: a different architecture and loss from MetricX; also gives error spans for analysis.
  3. **MetricX-24 reference-based mode**: the same model as the reward, so it is *not* independent. Report it, but don't count it as held-out evidence.
  4. **BLEU and chrF++ (reference-based)**: BLEU is held out; chrF++ is close to the chrF reward, so treat it as partially held out.
  5. **Human MQM/ESA spot check** on 100–200 segments per direction, comparing TG-20 and the RL model blind. This is the only judge that is really independent, and it also serves as the mk/sq judge-validation set (§7).
- Recommended **primary held-out claim:** COMET-22 + xCOMET-XL + BLEU, *and* a human preference/ESA check. Avoid "MetricX improved" as the headline result.

## 7. Proposed next actions (for the orchestrator)

1. Build the **mk/sq judge-validation set** (Gazette + general, both directions, about 200 segments each).
   - Include TG-20 outputs, worse baselines, synthetic corruptions (copied source, wrong language, truncation, number change) and human ESA/MQM scores.
   - Then measure segment-level correlation and pairwise accuracy for MetricX-24 XL/XXL QE, CometKiwi-23-XL, xCOMET-XL QE and a prompted LLM judge. This decides the reward judge on our own evidence.
2. Implement the gates (script, language ID, length band, numbers, empty/format) and run them over TG-20 sampled outputs to calibrate thresholds and false-positive rates.
3. Phase-1 reward = gates + MetricX-24-Hybrid-XL-QE + chrF, each standardised per group, then weighted. KL to TG-20 + SFT replay instead of a generalist RM.
4. Phase 2: add an LLM span judge only if it passes step 1.

## Sources
- TranslateGemma Technical Report, arXiv 2601.09012 — https://arxiv.org/abs/2601.09012
- MetricX-24, arXiv 2410.03983 — https://arxiv.org/abs/2410.03983 ; HF card https://huggingface.co/google/metricx-24-hybrid-xxl-v2p6 ; code https://github.com/google-research/metricx
- MetricX-25 & GemSpanEval, arXiv 2510.24707 — https://arxiv.org/abs/2510.24707
- WMT24++, arXiv 2502.12404 — https://arxiv.org/abs/2502.12404
- CometKiwi-23-XL — https://huggingface.co/Unbabel/wmt23-cometkiwi-da-xl ; CometKiwi-22 — https://huggingface.co/Unbabel/wmt22-cometkiwi-da ; XCOMET-XL — https://huggingface.co/Unbabel/XCOMET-XL ; Scaling up CometKiwi, arXiv 2309.11925 ; xCOMET, arXiv 2310.10482
- He et al. 2024, QE as reward model, arXiv 2401.12873 — https://arxiv.org/abs/2401.12873
- Zouhar et al. 2024, Pitfalls and Outlooks in Using COMET, arXiv 2408.15366 — https://arxiv.org/abs/2408.15366
- Kovacs, Deutsch & Freitag 2024, Mitigating Metric Bias in MBR Decoding, arXiv 2411.03524 — https://arxiv.org/abs/2411.03524
- MT-R1-Zero, arXiv 2504.10160 — https://arxiv.org/abs/2504.10160
- GEMBA-MQM, arXiv 2310.13988 — https://arxiv.org/abs/2310.13988 ; MQM-APE, arXiv 2409.14335 ; EAMT 2026 small-model MQM judge — https://aclanthology.org/2026.eamt-1.9.pdf
- M-RewardBench, arXiv 2410.15522 ; Skywork-Reward-V2, arXiv 2507.01352

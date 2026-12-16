# RL data: quantity, domain mix, forgetting, selection, directions (r2, Task 2)

Date: 2026-12-15. Builds on `researcher_2_reward_judges.md` (Task 1) and r1's `researcher_1_rl_recipes.md` §3/§6.
Markers: **[V]** read on the primary source (the paper's HTML text). **[V-sum]** from the fetch tool's summary of a part of the paper I didn't get verbatim. **[S]** search snippet only. **[r1]** from r1's notes. **[U]** my estimate or inference.

---

## 0. Recommendation (summary)

| Item | Recommendation |
|---|---|
| Base | TG-20. It is the only checkpoint that has seen neither L_ARMS nor L_FRESH (every TG-3x arm trained on L_ARMS; TG-31 also on L_FRESH, per results/RESULTS.md). |
| Unique sources | **About 10–12k after filtering**, from a candidate pool of about 40–60k. 1–2 epochs. |
| Legal : general | **≈ 2 : 1 by prompt count** (≈ 65–70% Gazette, 30–35% general). |
| Legal pool | L_ARMS 36,499 + L_FRESH 36,438 rows (actual counts from slavey). TG-20 saw neither. Prefer `is_high_quality = True` rows (≈ 15k per slice). This is the extraction pipeline's strict alignment flag (dataset card), so it is independent of MetricX/CometKiwi. Never GAZ_DEV/GAZ_TEST. Whole issues are already disjoint from dev/test. |
| General pool | **Human-translated OPUS** (SETIMES, TED2020, GlobalVoices, SciPar, EUbookshop, NeuLab) **+ QED** (user decision 2026-12-15; the RL model is research-only). See §8.4 for shares and filters. No NLLB/HPLT mined pairs, because chrF needs a trustworthy reference. |
| Directions | Same run, both directions. **Legal ≈ 65% mk→sq / 35% sq→mk.** **General 50 / 50** (sq→mk is the direction that lost FLORES in TG-31). After the variance filter, check the realised split. |
| Filters | (1) Reference-quality filter. (2) Length band. (3) **Reward-variance / difficulty filter with TG-20 rollouts** (MiLMMT-style). (4) Exact and 8-gram dedup against all eval sets. |
| chrF reference | Yes: compute chrF only against human references (Gazette official translations, human OPUS). |
| Forgetting monitor | Every ~50–100 steps, run a fixed 300-sentence FLORES_DEV subset in both directions plus a 300-sentence GAZ_DEV subset, scoring chrF++ and COMET-22. At each checkpoint, run full FLORES_DEV + NTREX. **Stop/rollback rule:** FLORES_DEV chrF++ below TG-20 − 1.0 in either direction (the existing arms' retention rule), or COMET-22 below TG-20 − 0.005, on 2 consecutive evals. |
| Fallback | Interpolate RL and TG-20 weights (MiLMMT: α = 0.5 recovers 2.8–4.2 spBLEU for −0.5 XCOMET). Choose α on FLORES_DEV + GAZ_DEV. |

No test data is needed for any of this. FLORES_DEVTEST, NTREX and GAZ_TEST stay report-only. FLORES_DEV and GAZ_DEV are used only for monitoring and selection, never as training prompts.

---

## 1. Quantity: unique sources and epochs

| Paper | RL sources | Epochs / steps | Notes |
|---|---|---|---|
| MT-R1-Zero (2504.10160) [V] | 13,130 EN↔ZH (6,565 per direction), WMT17–20, sources ≥30 chars | **1 epoch**, batch 8, G = 8 | Multilingual variant: about 3–7k per direction, 1 epoch [V-sum] |
| MiLMMT (2608.10812) [V] | 263,982 pool → **31,572 kept** (≈88% removed by the variance filter), 192 directions | 3 epochs [V-sum], 128 prompts/step, G = 8 → ≈717 steps [r1 arithmetic] | Per direction: 1 to 2,205 prompts |
| WALAR (2603.13045) [V] | 250 per direction × 1,016 directions = 254k, monolingual News Crawl | not reported | Batch 1024, G = 8. Its data filter adds only about 0.4 spBLEU [V-sum] |
| Round-trip RL (2601.12535) [r1] | ~6k sources | ~8k steps | — |
| X-ALMA ARPO (2410.03115) [V] | the SFT sources (3–7k per direction) | not reported | Preference pairs: reference vs own output |
| Ramos et al. 2023 (2311.09132) [V/V-sum] | QE-filtered **500k** (EN-DE) / 300k (EN-FR), PPO, T5-Large | — | Performance *declined* beyond about 500k filtered pairs |
| Ramos et al. 2024 (2411.05986) [V-sum] | WMT18 EN-DE 42M available, but "training stops once rewards stabilize, so not all examples are used" | — | — |
| Hunyuan-MT (2509.05209), Tower+ (2506.17080) [V] | not reported | not reported | — |
| TranslateGemma (2601.09012) [r1] | its SFT mixture (minus SMOL/GATITOS) | not reported | — |

**Where gains saturate:** none of these papers ablates RL data size [V, absent in all of them]. Indirect evidence:
- LLM-scale GRPO for MT used **6k–30k unique prompts for 1–3 epochs**. The reward stops rising before large pools run out (Ramos 2024).
- Ramos 2023 (a smaller model, PPO) found that *more* data after filtering hurt beyond 500k. The data has to be high quality; the amount doesn't need to be large.
- Our own SFT already saturates: about 90% of TG-10's gain was in place at ~1.1M of 1.74M examples (results/RESULTS.md).

→ RL budget on one GB10 [U]: plan around about **10k filtered sources × 1–2 epochs** (≈ 160–320 steps at 64 prompts × G = 8). Before committing to a second epoch, read the curve of held-out reward against steps. r1's throughput numbers decide the final count. The LLM error markers (Gemma 4 27B / Qwen 27B, remote) add latency per rollout, which is another reason to keep the prompt count small.

## 2. Domain mix: legal vs general

- **No RL/preference paper for MT ablates a domain/general ratio** [V, absent in MiLMMT, WALAR, MT-R1-Zero, Hunyuan, X-ALMA, Tower+].
  - TranslateGemma reuses its full SFT mixture for RL [r1].
  - Tower+ preserves general ability by **mixing data and merging models**, not with KL [V/r1]. Its SFT is about 22% translation [V], and the RL-stage share is not reported.
- **SFT domain adaptation for MT:** Saunders & DeNeefe (arXiv 2412.17537, legal/medical) report that **<10% general data mixed in mitigates about 80% of forgetting** [S]. This is the strongest ratio evidence, but it is for SFT, not RL.
- **RL itself forgets less** (§3), so RL needs *less* general data than SFT to retain. But the user also wants general quality to *improve* ("better and more fluent"). General prompts are therefore training signal, not just replay. A 2 : 1 legal : general split gives general text a real share of the updates without diluting the legal objective [U].
- Our own data point: TG-20 used ≈ 30% legal / 70% general tokens and lost nothing on FLORES. The TG-3x arms used a 50/50 L_ARMS/G_REPLAY stream plus a treatment and lost 0.6–1.2 chrF++ on FLORES_DEV (results/RESULTS.md). On-policy RL should be gentler than that, but this shows that heavy legal-only pressure does cost general quality on this model.
- **Option to ablate if compute allows:** 2 : 1 vs 4 : 1 legal : general on the same filtered pool, judged by GAZ_DEV gain against the FLORES_DEV retention rule.

## 3. Forgetting: RL vs SFT, and what protects general ability

- **RL's Razor** (Shenfeld et al., arXiv 2509.04259) [V]
  - RL preserves prior capabilities better than SFT.
  - Forgetting tracks the KL between the fine-tuned and base policy *measured on the new task* (R² = 0.71 for LLMs, 0.96 on MNIST).
  - The driver is **on-policy data**, not negative gradients. Their GRPO runs use **no KL penalty**.
  - An SFT "oracle" with minimal KL forgets even less.
  - Tasks: math, science QA, tool use, robotics. **No translation.**
- **Lai et al. 2025** (arXiv 2507.05386, multimodal continual post-training) [V]
  - Sequential SFT: forgetting measure −10.4. GRPO: −2.3.
  - MMLU-Pro: base 47.5, SFT 30.6, GRPO 48.3.
  - The KL penalty is "not primarily" responsible. Without KL, AvgAcc was 59.5 vs 60.0, but training was unstable and needed restarts.
- **Chen et al., "Retaining by Doing"** (arXiv 2510.18874, ICML 2026) [V]
  - Llama-3.1-8B, MMLU target: SFT drops 38.5% on non-target tasks; GRPO −0.2%. Qwen-2.5-7B: 14.6% vs 0.2%.
  - "KL regularization is not a major contributor."
  - **Iterative SFT on self-generated data (approximately on-policy)** also forgets little.
- **MT-specific evidence:**
  - MiLMMT GRPO (β = 1e-3) still loses 1.2 spBLEU on FLORES+. **Weight interpolation** with SFT was the effective fix [V/r1].
  - X-ALMA: plain DPO/SimPO collapse without a BC/NLL term [r1].
  - No MT paper ablates KL against forgetting [r1].
- **Implications for us:**
  1. GRPO/REINFORCE on our own samples already guards against forgetting. Keep it on-policy and avoid large offline preference sets.
  2. A small KL to TG-20 is a *stability* tool (Lai et al.) more than a forgetting tool. Its value is r1's call.
  3. General prompts in the RL mix: yes (§2).
  4. An SFT-replay NLL term is needed only for offline DPO-style methods (X-ALMA). For GRPO it's optional.
  5. Weight interpolation as a post-hoc dial (MiLMMT).
  6. Measure forgetting on general MT itself (FLORES/NTREX), because none of the forgetting papers covers MT.

## 4. Source selection

1. **Reference quality** (this matters most for chrF):
   - Ramos et al. 2023 [V]: RL on COMET-QE-*filtered* data beat unfiltered data with the same reward (WMT16 EN-DE: BLEU 35.96 vs 34.21; COMET 86.7 vs 85.6). A random subset gave no gain.
   - For us: score each (source, human reference) pair with MetricX-24 QE, treating the reference as the hypothesis. Drop the worst ~10–15% and any pair that fails the script, language-ID or number-match gates from Task 1. Gazette pairs already passed OCR/SONAR/alignment filters; this catches residual misalignment.
   - Licence note: CometKiwi would also work for filtering, but it is cc-by-nc-sa (see Task 1).
2. **chrF only against human references:** yes. Mined NLLB/HPLT references (LaBSE ≥ 0.80) are often loose or English-pivoted, so chrF would reward copying their errors. Use only the human OPUS sources plus official Gazette translations.
3. **Length:** source 5–120 words (WALAR-style per-language band; mk 30–120 tokens in WALAR [r1]). Drop fragments such as headings, article numbers alone and lists of names. Very long Gazette sentences raise rollout cost and make chrF less informative [U].
4. **Difficulty / reward-variance filter (recommended):**
   - MiLMMT [V]: sample G = 8 rollouts per source with the current policy and reward, then keep sources with 0.30 < μ < 0.95 and σ ≥ 0.05. 88% were removed.
   - DAPO (2503.14476) [V] does the same thing dynamically: drop groups with zero reward variance, which have zero GRPO advantage. +8 AIME points, and faster convergence.
   - For us: run this offline once with TG-20 on the candidate pool (≈ 40–60k), with our combined reward. Thresholds have to be re-derived for our reward scale, e.g. on chrF: drop sources where all 8 samples have chrF ≥ 95 or the group std is tiny.
   - Expect most **legal sq→mk** sources (already ≈ 89 chrF++) and many short general sentences to be removed. That is desirable, because they carry no learning signal.
   - Optionally re-filter between epochs.
5. **Seen vs unseen general sources:** all human OPUS rows in G were seen by TG-10 (and resampled into TG-20's G_REPLAY). RL on seen sources is acceptable, since the policy is scored on its own samples. But chrF against a reference the model memorised can reward reproducing it.
   - The variance filter removes most memorised (near-perfect) items.
   - Prefer any human-translated rows in G_REST if they exist (slavey has been asked).
6. **Decontamination:** exact match plus 8-gram overlap against FLORES_DEV/DEVTEST, NTREX, GAZ_DEV/GAZ_TEST (WALAR-style) [r1]. The OPUS repo is already deduplicated against dev/test per tg_datasets.csv; re-check after any new sampling.

## 5. Directions

- Train both directions in one run. MT-R1-Zero, MiLMMT, WALAR and X-ALMA all train multi-direction in one RL run [V]. One model serves both directions, and joint training avoids sequential forgetting.
- Proportion:
  - **Legal:** headroom is in mk→sq (GAZ_DEV 76.3 vs 89 for sq→mk), so weight it ≈ 65 / 35. The variance filter will skew further toward mk→sq on its own, so set the pre-filter pool 50/50 and *cap* sq→mk at about 35% after filtering, rather than hand-tuning.
  - **General:** keep **50 / 50**, or even slightly favour sq→mk. FLORES_DEV sq→mk is the direction that broke the retention rule in TG-31 (−1.21).
- Monitor each direction separately. A gain in one direction must not hide a loss in the other.

## 6. Concrete plan

1. **Pools** (all pre-filter):
   - Legal: L_ARMS + L_FRESH `is_high_quality` rows (≈ 30k) minus titles and segments under 5 words, 50/50 directions. Hold back the ≈ 8.3k never-seen L_FRESH rows for judge validation (§8.3).
   - General: human OPUS, ≈ 20k sources, stratified by corpus. Cap SETIMES at ~60% so TED/GlobalVoices/SciPar register variety is kept.
2. **Filters:** reference QE (MetricX ref-as-hyp), Task-1 gates on the reference, length band, decontamination.
3. **Difficulty filter:** TG-20 rollouts at G = 8 → keep σ > threshold and the mean not near the ceiling → target ≈ 7k legal + 3.5k general ≈ 10.5k sources. Direction caps as in §5.
4. **Train** 1 epoch. Continue to epoch 2 only if held-out GAZ_DEV/FLORES_DEV keep rising and the gate-failure rate stays flat.
5. **Monitor:**
   - Every 50–100 steps: FLORES_DEV-300 and GAZ_DEV-300 (fixed subsets), both directions, chrF++ + COMET-22. Also the per-reward means, length ratio and gate failures.
   - At each checkpoint: full FLORES_DEV + GAZ_DEV + NTREX.
   - Stop or roll back if either direction's FLORES_DEV chrF++ falls more than 1.0 below TG-20, or COMET-22 falls more than 0.005 below it, on 2 consecutive evals.
6. **Select:** the best checkpoint on the existing dev metric (mean chrF++ over FLORES_DEV + GAZ_DEV, COMET tiebreak), via the paired bootstrap `select-best`. Then try weight interpolation with TG-20 at α ∈ {0.5, 0.7, 0.9} if FLORES retention is borderline.
7. **Report:** FLORES_DEVTEST, NTREX and GAZ_TEST once at the end, plus the held-out metrics from Task 1 and a human spot check.

## 7. Open items and flags for the orchestrator

- **Base checkpoint:** the brief says L_ARMS and L_FRESH were never seen. That is true for TG-20 only. If the base becomes TG-34 or another arm, L_ARMS is seen data, which leaves L_FRESH (if not TG-31) and possibly unused Gazette train rows.
- Real row counts are resolved: 36,499 / 36,438 (slavey); see §8.
- GAZ_DEV results so far have no COMET for TG-20. A COMET baseline for TG-20 is needed before the COMET stop rule can work.
- No test data is needed.

## 8. Follow-up on the orchestrator's and slavey's inputs (same day)

Facts (slavey):
- L_ARMS 36,499 rows (327 issues) and L_FRESH 36,438 (337). TG-3x arms saw all of L_ARMS; TG-31 saw a 28,161-row sample of L_FRESH.
- mk median 24 words, p90 ≈ 60, ~7.7% titles, ~5% under 5 words.
- All human OPUS rows (221,531) are in G, so TG-10 has seen them. The only unseen human-ish set is QED (25k, research-only licence).
- Each Gazette row carries `metricx24_qe` (median 7.63 on the *human references*, p90 13.05), `cometkiwi22` (mean 0.64), `sonar_cosine` and `is_high_quality`. The direction in which those scores were computed is unknown.

### 8.1 RL on prompts already seen in SFT

- **Works, and is the norm:**
  - MiLMMT builds its RL set from its SFT data by dropping the references [V].
  - X-ALMA's ARPO uses the SFT sources [V].
  - TranslateGemma's RL reuses its SFT mixture [r1].
  - None of them reports a problem from this.
  - RL's signal comes from the policy's own samples. Reference-free judges (MetricX-QE, the 27B error markers) don't see the reference at all, so memorisation can't inflate them.
- **Memorised references:**
  - Where TG-20 reproduces a memorised reference, all G samples look alike. The reward variance then collapses, the GRPO advantage is about 0, and the item contributes nothing. It wastes rollout compute but does no harm (DAPO's rationale [V]).
  - The offline variance filter removes such items up front. This is acceptable, even desirable.
  - The expected loss is mainly SETIMES-style news sentences that TG-20 already does near-perfectly.
- **Reduce memorisation further:** draw general prompts preferentially from human OPUS rows that were *not* in TG-20's G_REPLAY. TG-20 never replayed ≈ 48% of G, so those rows were seen only once, earlier, by TG-10. slavey can compute this from the mixture sampler ids.
- **QED (unseen, 25k, research-only):** acceptable only if the RL model is research-only. Otherwise skip it. Its TED-subtitle register is also close to TED2020, which is already in the pool. Flag to the user; don't assume.
- **Is a seen general pool acceptable?** Yes. The general share mainly protects and polishes general translation (fluency through the error markers); it isn't there to teach new content. Forgetting is then measured on FLORES/NTREX, which no model trained on.

### 8.2 MetricX-QE calibration on legal mk/sq, and reward weights

- A median of 7.6 (p90 13) on *human references* is harsh. For comparison, MetricX-24 scores on WMT24++ ranged roughly 2–6 across languages [V, Task 1]. Possible causes [U]:
  1. Real miscalibration on legal mk/sq, an out-of-domain register in zero-shot languages.
  2. Residual alignment/OCR noise: only 42% of rows are `is_high_quality`. **Compare the score distribution on is_high_quality vs other rows first.**
  3. The direction or segmentation differs from how we'd score (titles, tables, formulas; mk→sq vs sq→mk unknown).
- **Why the absolute level matters less for GRPO:** each reward is standardised within the group of samples for one source (Task 1 §5), so only MetricX's *ranking* of samples for the same source enters the advantage. A constant offset on legal text drops out.
- **What does matter:** whether MetricX ranks samples correctly on legal text. That is what the validation protocol (§8.3) measures.
- **Interim weights until validation [U]:**
  - **Legal:** chrF 1.0, MetricX-QE 0.5, 27B error-marker token penalties 0.5. Official Gazette references are high quality and the domain is formulaic, so chrF is trustworthy there. MetricX is down-weighted until it proves its ranking.
  - **General:** MetricX-QE 1.0, chrF 0.5, error markers 0.5. The references are human but seen in SFT, and the register varies more, so chrF is less informative.
  - Then re-weight each judge in proportion to its measured pairwise accuracy on the perturbation set (§8.3). Drop any judge below about 0.7 accuracy [U].
- **The two 27B judges (Gemma 4 27B, Qwen 27B):** use them as token-level penalties only, as in TranslateGemma's AutoMQM and Ramos 2024.
  - Mark a span only if both judges agree. This lowers false positives, an ensemble idea in the spirit of Kovacs et al. [S].
  - Map severities to penalties with modest ratios (Ramos 2024 preferred 8/4/2/1-style maps over raw MQM 1/5/25 [V-sum]), then apply the group standardisation.
  - They should not carry more weight than chrF on legal text until they pass validation. Their mk/sq ability is unmeasured.
- **Language ID:** agreed that it's unreliable on short or title segments.
  - Gate rule [U]: always use the script check. Apply the language-ID check only to segments of ≥ 5 words. Calibrate it on the human references first, since references should be ~0% wrong-language. Any flag rate on references is the false-positive floor.
  - Exclude titles of under 5 words from RL prompts anyway (§4).

**slavey's breakdown of `metricx24_qe`** (L_ARMS + L_FRESH, n = 72,937; lower is better):
- Overall: p50 7.67.
- is_high_quality = True (30,527 rows): p50 **5.87**. is_high_quality = False: p50 **8.75**.
- Titles: p50 6.13, but bimodal (p90 14.95).
- By length: under 5 words p50 **10.89**; 5–20 words 7.49; 20–60 words 7.67; ≥60 words 6.98.
- The HQ flag is not a score threshold: HQ rows still include MetricX up to 24.6.
- The scoring direction is unknown. The columns were added upstream in `EdonFetaji/slvesnik-mk-sq-clean@e9ed9fb`; ask the user or check that dataset card.

Reading:
- MetricX *does* track alignment quality (2.9 points better on HQ rows), so its signal isn't noise.
- It is harsh at the absolute level (HQ body text ≈ 5.8) and worst on fragments. This supports excluding segments under 5 words and titles from RL prompts (§4), and the interim legal weights above.
- Using `is_high_quality = True` as the legal pool gives about 30.5k rows, which matches the plan.
- Preferring rows that were not replayed is now low priority. It needs a CPU-only reproduction of the sampler on the Spark (mixture.entry_examples, seed 1, complement of idx). It yields about 51k human rows absent from G_REPLAY in both directions, though TG-10 still saw them. QED (§8.4) is the better unseen general source.

### 8.3 Cheapest credible judge-validation protocol

**Source of segments:** about 300 segments per direction from the **≈ 8.3k L_FRESH rows unseen by any model**, plus about 150 per direction of human OPUS that are not used as RL prompts. Both are disjoint from all eval sets and from the RL pool. Do NOT use GAZ_DEV/GAZ_TEST, so the judges are not tuned on selection data.

**A. Automatic perturbation test** (no humans needed; contrastive, in the style of ACES / MetricX's synthetic sets):
- For each human reference, build perturbed versions:
  1. Number/date change (one digit, one article number).
  2. Omission of one clause.
  3. Addition of an unrelated clause.
  4. Negation flip.
  5. Named-entity / institution swap.
  6. Wrong language: a full Serbian or Bulgarian rendering for →mk, made with an LLM or Google; for →sq, a Serbian Latin or English rendering.
  7. **sr/bg word substitution:** 1–3 Macedonian words replaced by Serbian or Bulgarian cognates. This is the subtle case.
  8. Copied source.
  9. Truncation by 30%.
  10. Calque or literal-order version (made by an LLM, for naturalness).
- **Metric:** pairwise accuracy, i.e. how often the judge scores the original above the perturbed version, per judge × perturbation type × direction. Also the *margin* relative to within-group reward noise.
- **Judges:** MetricX-24 QE (XL/XXL), CometKiwi-22/23, chrF, both 27B markers (does a span cover the perturbed tokens?), and the language-ID and script gates.
- **Cost:** about 6k scored pairs, a few GPU hours. Generation via LLM runs on the existing 27B servers.

**B. Small human ESA sample:**
- ESA (Error Span Annotation, Kocmi et al. 2024, arXiv 2406.11580 [U: ID from memory]) is cheaper than full MQM. Annotators mark error spans with minor/major severity and give a 0–100 score.
- Size: 100 sources per direction × 3 outputs (TG-20 greedy, one TG-20 sample at temperature 1, and one weaker system such as TG-10 or Google) = 600 judgments, both directions.
- Annotators: one bilingual mk–sq speaker per direction, ideally with legal background for Gazette. Rough effort [U]: 45–60 s per segment → about 8–10 hours total.
- Use it for (i) segment-level Kendall τ / pairwise accuracy of each judge against human ESA, which picks the reward weights, and (ii) span overlap of the 27B markers with human spans.
- Re-use the same protocol with the RL model's outputs at the end, as the human evaluation from Task 1 §6.

**Decision rule [U]:**
- A judge enters the reward only if its perturbation accuracy is ≥ 0.8 on the gross errors (types 6, 8, 9, 2) and its pairwise agreement with ESA is no worse than chrF's.
- Its weight is proportional to its ESA agreement.

### 8.4 QED in the general pool (user decision: include it; RL model is research-only)

What QED is: the QCRI Educational Domain corpus, subtitles of educational videos (Khan Academy etc.), translated by volunteers on Amara [U, from memory]. That means a spoken, didactic register, lines split at subtitle boundaries, uneven volunteer quality, and many translations made via English rather than directly between mk and sq [U]. About 25,219 pairs, and no model has seen them (slavey).

**QED-specific filters** (applied before the shared filters in §4):
1. Drop non-speech and markup lines: bracketed or parenthesised cues (`[music]`, `(laughter)`, `♪`), HTML/ASS tags, timestamps, URLs.
2. Strip speaker tags and dialogue dashes (`NAME:`, `- `, `>>`). Drop the line if nothing is left.
3. Drop fragments: under 5 words on either side; lines that start in lowercase *and* end without terminal punctuation (mid-sentence subtitle splits); lines that are only numbers or formulas (common in Khan Academy maths).
4. Drop pairs whose length ratio is outside the band (subtitle misalignment), or that fail the Task-1 script or language-ID gates on *either* side. Calibrate language ID on ≥5-word lines only.
5. Collapse near-duplicates: repeated stock phrases such as "Let's do another example" keep one copy.
6. A stricter reference-quality cut than other OPUS sources: drop the worst **≈ 25%** by MetricX ref-as-hypothesis (vs 10–15% elsewhere), because volunteer and English-pivoted references are noisier and chrF would reward copying their errors.
- Expected survivors [U]: about 12–16k of the 25k. Check with slavey's tooling before fixing the numbers.

**Share of the general prompts:**
- Pre-filter general pool ≈ 20k: SETIMES ≈ 50%, **QED ≈ 30%**, TED2020 ≈ 12%, SciPar + GlobalVoices + EUbookshop + NeuLab ≈ 8%.
- After the variance filter, expect QED to make up *more* than 30% of the survivors. Because it is unseen, there are fewer memorised near-perfect items, so more QED sentences keep reward variance. **Cap QED at 40% of the final general prompts** so the general signal doesn't turn into "educational subtitles". Spoken, short-line register differs from FLORES/NTREX (Wikipedia/news), which is what we measure on.
- The combined TED-family share (QED + TED2020 + NeuLab) stays ≤ 50% of the final general prompts.

**QED for judge validation:** yes, and preferably. Being unseen, QED removes the memorisation confound that the seen human-OPUS sentences carry.
- Hold out **≈ 150 QED pairs per direction**, after the filters above, drawn by whole video/document so no talk is split between pools. They replace the "150 general per direction from human OPUS" in §8.3.A/B.
- Pick them from the *upper half* of reference quality, because the contrastive test needs a correct original to perturb.
- Keep these ~300 rows out of the RL pool.
- Optional: hold out another ≈ 500 QED rows as a third general monitor next to FLORES_DEV/NTREX. It is cheap and shows whether gains on the QED register generalise. Don't use it for model selection.

## Sources
- MT-R1-Zero, arXiv 2504.10160 — https://arxiv.org/abs/2504.10160
- MiLMMT, arXiv 2608.10812 — https://arxiv.org/abs/2608.10812
- WALAR, arXiv 2603.13045 — https://arxiv.org/abs/2603.13045
- Hunyuan-MT, arXiv 2509.05209 — https://arxiv.org/abs/2509.05209
- X-ALMA, arXiv 2410.03115 — https://arxiv.org/abs/2410.03115
- Tower+, arXiv 2506.17080 — https://arxiv.org/abs/2506.17080
- Ramos et al. 2023, Aligning NMT Models: Human Feedback in Training and Inference, arXiv 2311.09132 — https://arxiv.org/abs/2311.09132
- Ramos et al. 2024, Fine-Grained Reward Optimization for MT using Error Severity Mappings, arXiv 2411.05986 — https://arxiv.org/abs/2411.05986 . Relevant to the LLM token penalties: token-level xCOMET spans gave more stable reward curves than sentence-level, with their own severity map (8/4/2/1) preferred over raw MQM. Human eval was mixed. [V/V-sum]
- DAPO, arXiv 2503.14476 — https://arxiv.org/abs/2503.14476
- RL's Razor, arXiv 2509.04259 — https://arxiv.org/abs/2509.04259
- Lai et al., RFT Naturally Mitigates Forgetting, arXiv 2507.05386 — https://arxiv.org/abs/2507.05386
- Chen et al., Retaining by Doing, arXiv 2510.18874 — https://arxiv.org/abs/2510.18874
- Saunders & DeNeefe, Domain adapted MT: what does catastrophic forgetting forget and why?, arXiv 2412.17537 — https://arxiv.org/abs/2412.17537 [S]

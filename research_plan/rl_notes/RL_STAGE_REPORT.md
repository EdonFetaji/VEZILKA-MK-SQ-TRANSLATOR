# RL stage for TranslateGemma MK↔SQ: plan

*2026-12-15. Combined from the team's research notes in this folder: `researcher_1_rl_recipes.md`, `researcher_2_reward_judges.md`, `r1_gb10_feasibility.md`, `r2_rl_data_mix.md`, plus slavey's checks of the repo and the data. Figures marked ≈ are estimates and will be replaced by real measurements on the Spark.*

---

> **DEADLINE UPDATE (2026-12-16):** defence 12-19, so RL training must finish 12-18. The judge API key is revoked.
> - GRPO runs with **gates + chrF + MetricX only** (`judges.enabled=false`); no adding judges mid-run.
> - No offline variance filter. Cheap pre-filter instead: drop segments under 5 words, titles, number-only rows and exact duplicates. Optionally, one greedy TG-20 pass to drop rows with chrF ≥ 95 against the reference.
> - Weights (r2): legal chrF 1.0 / MetricX 0.5; general chrF 0.75–1.0 / MetricX 1.0.
> - The number, length and repetition gates are essential. Watch len_ratio and held-out COMET-22 at every eval.
> - ARPO only if time remains.
>
> **Scope decision (2026-12-16, user):** one GRPO run of about a day, from TG-20, **plus one ARPO baseline run (≈half a day)**. No learning-rate sweep, no multi-week programme. Sections below that describe the LR sweep or the longer timeline are background only.
> **ARPO baseline:**
> - Same source pool and the same TG-20 samples (the 8 per source already generated for the variance filter) as GRPO.
> - Same combined reward to choose best vs worst per source. LoRA r32, one epoch, one config.
> - Implementation: a ≈30-line subclass of TRL 1.19's `trl.experimental` CPOTrainer (TRL pinned).
>   - ARPO in the paper's form: τ = min(exp(1.5·z) − 1, 1), detached and clamped to [0, 1]; β = 0.1; NLL on the chosen translation.
>   - X-ALMA's released code uses different constants (c1 = 0.9, c2 = 0.4, no lower clamp); noted in a code comment.
>   - CPO (τ ≡ 1) stays available as a single flag.
> - **Caveat:** it gets one config while GRPO's LR was chosen with more care, so a narrow GRPO win is weak evidence.
> **Must-do before the run** (cheap, and they keep the one run from being wasted):
> 1. Container check on the Spark: vLLM version accepted by TRL 1.19; time one 256-translation step with the judges.
> 2. Reward fixes: no free pass for looping or truncated outputs (penalise instead of masking), a minimum-spread rule before per-judge normalising, number check calibrated on references first.
> 3. Log how often the two LLM judges agree. If it's near zero, drop that term mid-run rather than paying for it.
> 4. TG-20 baseline from the current eval-all (COMET + test sets).
> **Single-run settings (r1, 2026-12-16; these override §3.2 and r1_gb10_feasibility.md §5):**
> - LoRA r32/α64, **LR 5e-6**, constant after 20 warm-up steps. LoRA needs ≈10× the full fine-tuning LR; 2e-6 alone risks a day of barely moving.
> - **KL β = 1e-3 from the start.** Nobody watches the run, so the brake stays on. It costs ≈15% slower steps and no extra memory.
> - Checkpoint every 50 steps. Pick the final one on the held-out L_FRESH editions + FLORES_DEV, using chrF++/COMET.
> - **Fallback:** if the smoke test shows KL > ≈0.1 or a length ratio outside 0.9–1.1 within 100 steps, use LR 2e-6.
> **After the run:** blend RL with TG-20 (0.5/0.7/0.9), then one paired comparison against TG-20 on GAZ_TEST and FLORES_DEVTEST.

## 1. What we are doing, in one paragraph

We start from **TG-20**, our best model, and let it practise translating. For each source sentence it writes 8 slightly different translations. Judges score them. The model is then nudged toward the better translations and away from the worse ones. Over a few hundred rounds it learns what "better" means for our judges. The goal is a model that is **stronger on legal (Gazette) text, more fluent, and no worse on general text** than any earlier checkpoint.

---

## 2. Starting point: TG-20

- TG-20 has the best score on our selection benchmark (68.38 mean chrF++ on the dev sets). The four experiments trained on top of it (TG-31 to TG-34) did not beat it: all were within noise, and TG-31 lost too much on general sq→mk.
- TG-20 has **never seen L_ARMS or L_FRESH**, two slices of Gazette training data (~73k sentence pairs). That gives us fresh legal practice material. Every TG-3x model has already seen L_ARMS.
- **Before RL starts:** TG-20 needs its missing COMET score and its test-set scores. You're re-running the benchmark for that now. Every RL result is compared against these numbers.

---

## 3. How training works

### 3.1 The method
1. **Warm-up baseline: ARPO.** It's cheap and offline. We take TG-20's own best and worst translations of each sentence and train it to prefer the best. This needs no live judges during training and takes a few hours. It's our "is the fancy method worth it?" yardstick.
2. **Main method: GRPO.** It's live: the model writes 8 translations per sentence, the judges score them, and the model moves toward the ones that scored above the group's average. This is the method used by most recent translation RL work (MT-R1-Zero, MiLMMT, WALAR) and is close to what Google did for TranslateGemma.
3. **Rule:** if GRPO doesn't beat ARPO on metrics the model was *not* trained on, we keep ARPO.

### 3.2 Settings (starting values)

| Setting | Value | Why |
|---|---|---|
| Training type | LoRA (small add-on weights, rank 32), bf16 | Full training of 12B doesn't fit on one GB10. LoRA does, and it's easy to undo or blend. |
| Translations per sentence | 8 | Standard in every open recipe |
| Sentences per step | 32 (16 if steps are too slow) | Fits the GB10's memory |
| Learning rate | 2e-6, then try 5e-6 and 1e-5 | The only published LoRA figure is from one paper, so we test three values |
| Sampling temperature | 0.9 | Translations must differ, or there's nothing to compare |
| KL penalty (holds the model close to TG-20) | 0 at first, 1e-3 if outputs drift in length or style | Mainly for speed: it skips a reference pass, ≈15% of each step. Blending back toward TG-20 (§6.2) is the safety net. |
| Max output length | 320 tokens, with source sentences capped at ≈140 tokens by the length filter | Should cover ≈99% of Gazette (word p99 ≈125 mk / 136 sq; not yet measured with the real tokenizer). Evaluation still uses min(1024, 2·src+32), so training and eval lengths differ. |
| Run length | ≈300–600 steps | Matches published runs; we stop earlier if the checks below say so |

### 3.3 Hardware and software
- **Training machine:** one NVIDIA GB10 (DGX Spark, 128 GB), RL only. It holds the model, a second copy used to generate translations quickly, the LoRA training and MetricX: ≈87–109 GB of ≈120 GB usable.
- **The two big judges** (Gemma 4 27B and Qwen 27B) run on separate infrastructure. The training machine calls them over the network.
- **Main risk is software, not memory.** The fast generation library (vLLM) runs on GB10 only from a nightly container, and our repo already had a version clash with it. Day 0 is getting it to work. Fallbacks: Unsloth's Spark container, or slower standard generation (training still possible, ≈2× slower).
- **New code goes in `src/rl/`,** separate from the SFT pipeline. That's the data builder, reward functions, judge client and training script. slavey writes it. It also needs a small hook so `eval`/`eval-all`/`select-best` accept RL checkpoints and blends. Today they only know TG-00 and runs with a config YAML (`training_pipeline.py:509, 604-614`).

---

## 4. The judges (how each translation is scored)

### 4.1 Gates: instant fail checks
A translation that fails any gate gets the lowest score, and no judge is asked about it:
- **Wrong alphabet:** Macedonian must be Cyrillic, Albanian Latin. This also catches copying the source.
- **Wrong language:** e.g. Serbian or Bulgarian passed off as Macedonian. Applied only to sentences of 5+ words, after we calibrate it. Our current language detector flags 13–15% of Gazette outputs. How many of those are false alarms is unknown until we run it on the human references.
- **Wrong numbers (legal text):** digits, dates and article numbers must match the source. Legal text is full of them, and a "fluent but wrong article number" is exactly the error every other judge misses: chrF barely notices one wrong digit, and the quality scorers are weak on numbers. It's a cheap pattern check. Because our current number check scores only 0.73–0.77 on Gazette sq→mk, it is calibrated on the human references first. Until then it is a strong penalty, not an instant fail.
- **Empty output, absurd length, or repetition loops.**

Why gates come first: in published work, a model trained on a quality score *without* them learned to output the wrong language 92% of the time, because the scorer still liked it.

### 4.2 The scorers

| Judge | What it checks | Needs the reference? | Where it runs | Role |
|---|---|---|---|---|
| **chrF** | Character overlap with the human reference | Yes | CPU, free | Anchor: very hard to fool |
| **MetricX-24-XL** | Learned quality score, from the source only | No | On the GB10 (~9 GB) | Sentence-level quality |
| **Gemma 4 27B + Qwen 27B** | Mark specific wrong words or phrases, AutoMQM-style (major/minor) | No | Remote | Penalise the exact mistakes. A phrase counts only if **both** mark it. |

**Starting weights** (to be adjusted after validation):

| | chrF | MetricX | 27B error marks |
|---|---|---|---|
| Legal sentences | 1.0 | 0.5 | 0.5 |
| General sentences | 0.5 | 1.0 | 0.5 |

- **How scores are combined: one reward function, not several.** TRL's built-in multi-reward mode (`normalize_then_sum`) would silently break the plan. All 8 translations in a group share a domain, so per-domain weights cancel out, and a gate becomes just one more score that good chrF and MetricX can outweigh. So a single combined function, with TRL left at its default `sum_then_normalize`, does this:
  1. Runs the gates.
  2. For translations that pass, normalises chrF, MetricX and the judge penalty within the group of 8, multiplies them by that sentence's domain weights, and adds them up.
  3. Gives gated translations a fixed floor below every passing one (e.g. lowest passing − 1, or −3 if none pass).

  Each judge's raw score is still logged separately, so we can see what each one is doing.
- The error marks are applied first as a whole-sentence penalty, then as an A/B test with penalties on the marked words only. Published work found word-level penalties work better; it needs ≈60–100 lines of extra code.
- **Failed judge calls** get the group's average penalty, never "no errors". If more than 10% of calls in a step fail, the step is skipped.

### 4.3 Checking the judges before trusting them
None of these judges has been tested on Macedonian↔Albanian. Evidence so far: MetricX rates our *human* Gazette references fairly harshly (median 7.6, where lower is better), though it does rank good rows above bad ones.

So before training:
1. **Damaged-reference test (automatic, a few hours).** Take ≈300 never-seen Gazette sentences per direction plus general ones. Make broken copies of the reference: wrong number, missing clause, negation flipped, Serbian/Bulgarian words, source copied, cut short. A good judge must prefer the original. Target: ≥80% correct on the obvious errors.
2. **Ranking check.** On 500 sentences × 8 translations, does MetricX order them like chrF and the 27B judges? If agreement is weak (ρ < 0.3), MetricX leaves the reward and becomes an evaluation metric only.
3. **Optional human check.** One bilingual person per direction rates ≈300 translations (≈8–10 hours). It's the only way to *prove* a judge agrees with people.

---

## 5. The data

### 5.1 How much
**≈10–12k source sentences after filtering, one pass.** Published runs used 6k–31k. Nobody has shown that more helps, so this is a sensible start, not a proven best.

### 5.2 What

| Pool | Source | Share | Directions |
|---|---|---|---|
| **Legal** | L_ARMS + L_FRESH rows flagged high quality (30,527), without titles and segments under 5 words | ≈2/3 | ≈65% mk→sq / 35% sq→mk (mk→sq has more room: 76 vs 89 chrF++) |
| **General** | Human-translated OPUS: SETIMES (news), TED2020, SciPar, GlobalVoices, EUbookshop | ≈1/3 | 50/50 |

- **Kept aside, never trained on:** whole L_FRESH issues (Gazette editions), chosen with a fixed seed and removed from the legal pool before anything else. They're for testing judges and monitoring. TG-20 has seen no L_FRESH row, so for this run any L_FRESH issue is new to it.
- **Never used for training:** any evaluation set (GAZ_DEV, GAZ_TEST, FLORES, NTREX).
- **QED is undecided.** slavey's spot-check found much of it machine-translated or misaligned. The recommended default is to leave it out; the alternative is to use only its source sentences, scored without the reference.
- **The general sentences have been seen by TG-20 before.** That's normal and fine for RL. The model learns from its *own* translations, not by copying the reference. Sentences it has memorised get filtered out automatically (next section).

### 5.3 Filters
1. Drop sentences whose human reference looks bad (worst 10–15% by quality score).
   - **Gazette:** uses the stored MetricX/CometKiwi columns, but only after we know which direction they were scored in (open decision 3).
   - **General OPUS:** has no per-row score, so it needs fresh scoring.
2. Keep a sensible length range, with source sentences capped at ≈140 tokens.
3. **Keep only "teachable" sentences:** TG-20 translates each one 8 times, and we keep it only if the translations score *differently*. If all 8 are equally good or equally bad, there's nothing to learn. Published work removed ≈88% of sentences this way and still improved.
4. Remove anything that overlaps an evaluation set (8-word phrase check). This is new code; the existing check only catches exact whole-sentence matches.

---

## 6. How we evaluate it

### 6.1 During training: the forgetting alarm
- **Every 50–100 steps:** a fixed set of 300 FLORES_DEV + 300 GAZ_DEV sentences, both directions, scored with chrF++ and COMET-22.
- **Stop or roll back** if, in either direction on two checks in a row, FLORES_DEV chrF++ falls more than **1.0** below TG-20, or COMET-22 falls more than **0.005** below TG-20.
  - The chrF++ limit is the existing retention rule used for the TG-3x arms (`src/eval/report.py`).
  - The COMET limit is a new, extra training alarm.
- **Also watched:** average output length, wrong-language rate and repetition rate. These are early signs of the model cheating the judges.

### 6.2 At the end
- **Blend:** mix the RL weights with TG-20 at 50/50, 70/30 and 90/10, and pick the best on dev. Published work shows blending recovers most of any loss on general text while keeping most of the gain.
- **Full benchmark:** the same `eval-all` setup as every earlier model (via the small hook in §3.3), on FLORES_DEV/DEVTEST, NTREX and GAZ_DEV/GAZ_TEST, so the numbers line up directly with TG-20 and the TG-3x arms.
- **Metrics the model was never trained on:** COMET-22, xCOMET-XL and BLEU. A model can "learn the test" of its own judges; these catch that.
- **Warning sign:** the reward judges go up while COMET-22 or chrF go down. That means the model is pleasing the judges, not translating better.
- **Optional:** blind human comparison of TG-20 vs RL on 100–200 sentences per direction.

### 6.3 "Success" means
- Better than TG-20 on Gazette (dev and test).
- Not more than the retention limit below TG-20 on FLORES/NTREX, ideally equal or better.
- The gain shows up on metrics **not** used as rewards.
- No rise in wrong-language, copying or length problems.

---

## 7. How long it will take

Estimates; the Day 0 measurements replace them.

| Phase | What | GPU time (GB10) | Notes |
|---|---|---|---|
| 0 | Re-benchmark (you, in progress) | your run | Gives TG-20's COMET and test scores |
| 0 | Build the vLLM + TRL environment on the Spark; speed tests | ≈0.5–1 day | Main risk; fallbacks exist |
| 1 | Calibrate gates; test the judges (damaged references, ranking check) | ≈0.5–1 day | Human ratings, if any, run in parallel (≈8–10 h of a person's time) |
| 2 | Build the data: TG-20 writes 8 translations for the candidate pool, judges score them, filters run | ≈0.5–1 day | Depends on pool size and remote judge speed |
| 3 | ARPO baseline | ≈0.5 day | Reuses the translations from phase 2 |
| 4 | 50-step test run | ≈2–3 hours | Must come in at ≤4 min/step |
| 5 | GRPO main run, ≈300–600 steps at ≈1.5–4 min/step (≈575 steps/day mid-estimate) | **≈0.5–1.5 days per run** | ×3 for the learning-rate test → **≈2–4 days**. Cheaper: short 100-step tests, then one full run. |
| 6 | Blending + full final evaluation | ≈0.5 day | |
| | **Total GPU time** | **≈5–9 days** | |
| | **Calendar time** | **≈1.5–2.5 weeks** | Including slavey writing `src/rl/` and fixing problems |

The single GRPO training run, once everything works, is **about one day**.

---

## 8. Open decisions

1. **QED:** leave it out (recommended), or use only its source sentences?
2. **Human ratings:** can we get ≈8–10 hours from one bilingual person per direction?
3. **MetricX columns in the Gazette dataset:** which direction (mk→sq or sq→mk) were they computed in?
4. **Legal:general ratio:** 2:1 by default. If GPU time allows, also try 4:1.

---

## 9. Will RL make the model better? (in plain words)

### There is no guarantee.
Nobody can promise RL will improve the model. No one has published RL for Macedonian↔Albanian, or for legal translation. We'll know only after we measure.

### But there are good reasons to expect it will help.
- **It has worked elsewhere.** Google did this exact step for TranslateGemma, and other teams did it for other languages. They usually gained a little: about 2–3 points on quality scores.
- **The model practises on its own mistakes.** Until now it only copied perfect translations. In RL it tries, sees what went wrong, and adjusts. That's new information it never had.
- **We start from our best model.** TG-20 already translates well. RL is polishing, not rebuilding.
- **The legal practice sentences are new to it.** About 30,000 good Gazette sentences that TG-20 has never seen.

### Why we don't expect it to forget general translation
- **RL changes the model gently.** Studies found RL forgets far less than normal training, in one case almost nothing (0.2%) versus a lot (38%). Those studies were on general AI tasks, not translation, which is why we measure forgetting on FLORES and NTREX ourselves.
- **A third of the practice is general text,** so general skill keeps getting used.
- **We check general quality every 50–100 steps,** and stop if it drops past the same limit we used before.
- **We can blend back.** Mixing the new model with TG-20 brings back general quality if needed.

### What could go wrong
- **The model could learn to "trick" the judges** instead of translating better, like a student who learns what the examiner likes instead of the subject.
  - *What we do:* several different judges (hard to trick all at once), instant-fail gates for wrong language or copying, a number check for legal text, and a final check with scores the model never trained on.
- **The judges might not understand Macedonian or Albanian well.** No one has tested them on these languages.
  - *What we do:* test each judge before we trust it. A judge that fails doesn't get used.
- **The improvement might be small.** TG-20 is already strong (89 chrF++ on legal sq→mk), so there's less room left.
  - *What we do:* look for gains mainly in legal mk→sq, where there's the most room.
- **The software might not run well on the GB10.**
  - *What we do:* it's the first thing we test, and there are two backup setups.

### How we'll know it worked
The RL model must:
1. Score **better than TG-20 on legal text**;
2. **Not score worse** on general text (beyond the same small limit as before);
3. Show the gain on **scores it was never trained to please**;
4. **Not** produce more wrong-language, copied or broken outputs.

If it fails any of these, we keep TG-20 (or the cheaper ARPO model, if that one passed).

### Bottom line
**It's a reasonable bet with a safety net.** We expect a small but real gain on legal translation and no loss on general translation. If that doesn't happen, we'll see it in the numbers and simply keep the model we already have. We can't end up worse off than today.

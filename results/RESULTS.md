# Results: TranslateGemma-12B MK↔SQ fine-tuning (2026-12-11)

Source: `eval/final/scores.json` of every model on the Hub, copied here as `<RUN>-scores.json`.
Interactive version: `report.html` (`uv run python -m src.eval.results_report` rebuilds both the copies and the page).
All decoding is greedy with the native TranslateGemma prompt. The numbers in brackets are 95% bootstrap intervals for chrF++.

## TL;DR

1. **Domain adaptation (TG-20) is the big win.** On Gazette dev it lifts mk→sq to 76.3 chrF++ and keeps FLORES at TG-10 level.
2. **None of the four arms beat TG-20 on the dev selection metric.** All of them are within 0.3 chrF++ of TG-20, which is inside the noise.
3. **The word/definition arms (TG-32/33/34) give no measurable gain** over the token-matched control (TG-31, fresh Gazette data).
   - On Gazette they sit about 0.3–0.5 chrF++ *below* TG-31.
   - On FLORES/NTREX they are within ±0.25, and every interval overlaps.
   - Term success is also flat (differences of 0.1–0.5 pt).
4. **TG-31 slightly hurts general-domain sq→mk.**
   - FLORES_DEV sq→mk is 54.36, which is 1.21 below TG-20. That fails the arms' retention rule (≥ TG-20 − 1.0).
   - Its interval [53.64, 55.08] still overlaps TG-20's [54.77, 56.27].
5. **The likely RL base is TG-20, or TG-34 if an arm is required.**
   - TG-34 is the best arm that passes retention, and has the best FLORES_DEVTEST.
   - That is provisional. `select-best`, the paired bootstrap on the decoded outputs, has not been run, and TG-20 still has no COMET.

## Models

| Model | What it is | Init | Step | Repo |
|---|---|---|---|---|
| TG-00 | base TranslateGemma-12B | — | — | *no scores on Hub* |
| TG-10 | OPUS mix G, one full pass (1.74M ex.) | TG-00 | 4561 | public, *no scores on Hub* |
| TG-10-CD10 | TG-10 branch cooled down at ~1.0M ex. | TG-10 @2614 | 2875 | public |
| TG-20 | Legal adaptation: L_MAIN (Gazette) + G_REPLAY | TG-10 | 2933 | public |
| TG-31-s1 | Arm, **control**: shared stream + L_FRESH (more Gazette), 13.04M tok | TG-20 | 645 | public |
| TG-32-s1 | Arm: shared + V_TERM (VERBIS/media term pairs ×3) | TG-20 | 529 | private |
| TG-33-s1 | Arm: shared + V_DEF_CTX (term + definition → term ×3), 13.04M tok | TG-20 | 643 | private |
| TG-34-s1 | Arm: shared + V_DEF_PAR (definition → definition), 13.04M tok | TG-20 | 645 | private |

- Every arm shares the same stream: L_ARMS both directions plus G_REPLAY 12M, in the same order.
- Only the treatment differs between arms.
- TG-32 is not token-matched to the others (5.6M treatment tokens).

## 1. Dev ranking: selection sets

The ranking metric is the mean chrF++ over FLORES_DEV and GAZ_DEV, both directions. COMET-22 is the tiebreak.

| # | Model | Mean chrF++ | Δ vs TG-20 | Mean COMET-22 | Retention |
|---|---|---|---|---|---|
| 1 | TG-20 | **68.38** | — | *missing* | — |
| 2 | TG-31-s1 | 68.28 | −0.10 | **0.8849** | ✗ (sq→mk −1.21) |
| 3 | TG-34-s1 | 68.15 | −0.23 | 0.8840 | ✓ |
| 4 | TG-32-s1 | 68.15 | −0.23 | 0.8839 | ✓ |
| 5 | TG-33-s1 | 68.07 | −0.31 | 0.8841 | ✓ |
| – | TG-10-CD10 | — | — | — | no GAZ_DEV |

**Reading:**
- The spread from first to fifth place is 0.31 chrF++ and 0.001 COMET. A per-set interval is about ±0.7 on FLORES and ±2 on GAZ_DEV, so this is effectively a tie.
- The ranking can't separate these models. The paired bootstrap (`select-best`) is the right tool for that.

## 2. FLORES_DEV: general domain, selection

| Model | mk→sq chrF++ | BLEU | COMET | sq→mk chrF++ | BLEU | COMET |
|---|---|---|---|---|---|---|
| TG-00 (base)¹ | 49.37 | 22.48 | — | 51.27 | 21.30 | — |
| TG-10¹ | 52.73 | 27.10 | — | 55.32 | 28.10 | — |
| TG-10-CD10 | 52.47 [51.80, 53.14] | 26.68 | — | 55.18 [54.47, 55.89] | 27.42 | — |
| TG-20 | **52.71** [52.06, 53.38] | **26.89** | — | **55.57** [54.77, 56.27] | **27.61** | — |
| TG-31-s1 | 51.95 [51.29, 52.62] | 26.11 | **0.8646** | 54.36 [53.64, 55.08] | 26.25 | **0.8819** |
| TG-32-s1 | 52.04 [51.36, 52.71] | 26.20 | **0.8646** | 54.58 [53.86, 55.29] | 26.50 | 0.8810 |
| TG-33-s1 | 51.94 [51.27, 52.60] | 26.06 | 0.8643 | 54.60 [53.87, 55.31] | 26.51 | 0.8811 |
| TG-34-s1 | 52.09 [51.41, 52.75] | 26.12 | 0.8645 | 54.60 [53.90, 55.30] | 26.63 | **0.8819** |

¹ From `research_plan/findings.md` (Spark eval; the scores.json is not on the Hub).

**Reading:**
- G fine-tuning gives +3.4 / +4.0 chrF++ over the base.
- Legal adaptation (TG-20) costs nothing on FLORES.
- All four arms lose about 0.6–1.2 chrF++ against TG-20 on FLORES_DEV. That's a small general-domain cost of the extra legal and lexicon training, largest for TG-31.

### Stage 1: TG-00 → TG-10 / TG-10-CD10 (size check, 2026-12-03)

**Setup:**
- **TG-10:** TranslateGemma-12B on the frozen OPUS mix G, one pass over 1,744,871 examples (4,561 updates). WSD schedule: constant LR to step 3877, then a 684-step cooldown.
- **TG-10-CD10:** a branch of TG-10 taken at step 2614 (~1.0M examples, optimizer state carried), plus 261 cooldown steps, so it ends at step ~2875 (~1.1M examples).
- **What differs:** same seed, same stream and order. The only difference is how far into G each model got.
- **Eval:** FLORES_DEV, greedy decoding, native prompt, 95% paired bootstrap (1,000 resamples, seed 1).

| Model | Training on G | mk→sq chrF++ | mk→sq BLEU | sq→mk chrF++ | sq→mk BLEU |
|---|---|---|---|---|---|
| TG-00 (base) | — | 49.37 | 22.48 | 51.27 | 21.30 |
| TG-10-CD10 | ~1.1M ex. (2,875 steps) | 52.47 | 26.68 | 55.18 | 27.42 |
| TG-10 | 1.74M ex., full pass (4,561 steps) | **52.73** | **27.10** | **55.32** | **28.10** |

**Gain over the base:**

| Model | mk→sq chrF++ | mk→sq BLEU | sq→mk chrF++ | sq→mk BLEU |
|---|---|---|---|---|
| TG-10-CD10 − TG-00 | +3.10 | +4.20 | +3.91 | +6.12 |
| TG-10 − TG-00 | +3.36 | +4.62 | +4.05 | +6.80 |

**Paired bootstrap, CD10 − TG-10:**

| Direction | chrF++ Δ [95% CI] | BLEU Δ [95% CI] |
|---|---|---|
| mk→sq | −0.26 [−0.60, +0.08], not significant | −0.43 [−0.93, +0.10], not significant |
| sq→mk | −0.13 [−0.60, +0.32], not significant | −0.68 [−1.29, −0.01], borderline |

**Reading:**
- **Fine-tuning on G gives a large gain:** +3.1 to +4.1 chrF++ and +4.2 to +6.8 BLEU over the base. About 90% of it is already there at ~1.1M examples.
- **The extra data barely helps.** The last ~0.65M examples (~37% of G, ~1,690 extra updates) move every number up slightly. None of the chrF++ gains (the decision metric) is significant, and only 1 of the 4 tests is marginally significant (sq→mk BLEU).
- **Endpoint:** a tie goes to TG-10 by rule, so TG-10 became the init for TG-20. Describe this as diminishing returns or saturation, not "more data hurts": TG-10 is ahead on all four numbers, just within noise.
- **Who saw the extra data:** TG-10, not CD10. The slice to inspect is G steps ~2875–4561.
- **Confound:** the cooldown lengths differ (261 vs. 684 steps), so schedule length changes along with data amount.
- **Open items:**
  - COMET-22 and NTREX for TG-00/TG-10/CD10 aren't in yet.
  - The source-mix trace of steps 2875–4561 (NLLB/CCMatrix web-mined vs. curated) is still to do; see `research_plan/findings.md` (F1).

## 3. GAZ_DEV: legal domain, selection (n = 1000)

| Model | mk→sq chrF++ | BLEU | COMET | sq→mk chrF++ | BLEU | COMET |
|---|---|---|---|---|---|---|
| TG-20 | 76.29 [75.23, 77.38]² | 59.96 | — | 88.94 [87.92, 89.91]² | 81.24 | — |
| TG-31-s1 | **77.54** [75.55, 80.15] | **62.04** | **0.8703** | **89.27** [86.71, 90.94] | **81.89** | **0.9229** |
| TG-32-s1 | 77.06 [75.00, 79.48] | 61.36 | 0.8675 | 88.93 [86.08, 90.85] | 81.42 | 0.9224 |
| TG-33-s1 | 76.97 [74.90, 79.38] | 61.36 | 0.8689 | 88.75 [85.76, 90.72] | 81.22 | 0.9222 |
| TG-34-s1 | 77.03 [74.88, 79.43] | 61.43 | 0.8667 | 88.89 [86.05, 90.78] | 81.41 | 0.9228 |

² TG-20's interval resamples sentences, whereas the arms resample whole documents (10k resamples). Document intervals are wider, so the widths aren't comparable.

**Reading:**
- Every arm improves Gazette mk→sq over TG-20, by +0.7 to +1.3 chrF++ and +1.4 to +2.1 BLEU. TG-31 gains the most, because more in-domain Gazette text helps legal mk→sq.
- sq→mk is already at about 89 and doesn't move.
- **This is the trade-off:** the arms give +1 on legal and −0.6 to −1.2 on FLORES, so the mean comes out flat.

## 4. Test sets: report only, not used for selection

TG-20 and TG-10-CD10 were evaluated before these sets were added, so only the arms are compared here.

### FLORES_DEVTEST (n = 1012)
| Model | mk→sq chrF++ | BLEU | COMET | sq→mk chrF++ | BLEU | COMET |
|---|---|---|---|---|---|---|
| TG-31-s1 | 51.96 | **25.56** | 0.8635 | 55.19 | 27.22 | 0.8809 |
| TG-32-s1 | 51.86 | 25.44 | 0.8634 | 55.23 | 27.20 | 0.8808 |
| TG-33-s1 | 51.84 | 25.42 | 0.8635 | 55.25 | 27.35 | 0.8803 |
| TG-34-s1 | **52.02** | 25.40 | **0.8638** | **55.44** | **27.49** | **0.8818** |

### NTREX (n = 1997)
| Model | mk→sq chrF++ | BLEU | COMET | sq→mk chrF++ | BLEU | COMET |
|---|---|---|---|---|---|---|
| TG-31-s1 | 51.46 | 26.06 | 0.8577 | 53.89 | 26.93 | 0.8744 |
| TG-32-s1 | 51.43 | 26.05 | 0.8580 | **53.91** | 26.90 | **0.8754** |
| TG-33-s1 | **51.52** | **26.13** | **0.8582** | 53.83 | 26.81 | 0.8746 |
| TG-34-s1 | 51.44 | 26.04 | 0.8563 | 53.86 | **27.07** | 0.8737 |

### GAZ_TEST (n = 10,166)
| Model | mk→sq chrF++ | BLEU | COMET | sq→mk chrF++ | BLEU | COMET |
|---|---|---|---|---|---|---|
| TG-31-s1 | **78.88** [77.08, 80.71] | **65.07** | **0.8782** | **87.76** [86.53, 88.85] | **79.01** | **0.9239** |
| TG-32-s1 | 78.44 | 64.36 | 0.8744 | 87.46 | 78.57 | 0.9229 |
| TG-33-s1 | 78.47 | 64.41 | 0.8760 | 87.39 | 78.43 | 0.9234 |
| TG-34-s1 | 78.49 | 64.37 | 0.8749 | 87.45 | 78.53 | 0.9235 |

**Reading:**
- On FLORES and NTREX the four arms are within 0.2 chrF++ and 0.002 COMET of each other, which is noise.
- On Gazette test the control (TG-31) leads every metric by about 0.4 chrF++, 0.5–0.7 BLEU and 0.002–0.004 COMET.
- More in-domain sentences beat the same token budget spent on terms or definitions.
- This repeats GAZ_DEV, so it's consistent, but still inside the document-level interval.

## 5. Term success rate (did the target term appear?)

- **tsr_all:** over every source term occurrence.
- **refconf:** only where the reference also has the target term.

The table shows refconf, the more meaningful one. tsr_all moves by ≤ 0.01 between arms.

| Term set · test set · dir | ref-conf. occ. | TG-31 | TG-32 | TG-33 | TG-34 |
|---|---|---|---|---|---|
| LEG · GAZ_TEST · mk→sq | 31,947 | **0.973** | 0.970 | 0.971 | 0.970 |
| LEG · GAZ_TEST · sq→mk | 32,258 | **0.984** | **0.984** | **0.984** | **0.984** |
| NONLEG · GAZ_TEST · mk→sq | 14,528 | **0.961** | 0.959 | 0.960 | 0.958 |
| NONLEG · FLORES_DEVTEST · sq→mk | 710 | 0.896 | 0.894 | 0.893 | **0.906** |
| NONLEG · NTREX · mk→sq | 1,586 | **0.903** | 0.895 | 0.897 | 0.895 |
| HOLDOUT · GAZ_TEST · mk→sq | 4,285 | 0.950 | 0.946 | 0.946 | **0.950** |
| HOLDOUT · GAZ_TEST · sq→mk | 4,270 | **0.976** | 0.968 | 0.971 | 0.970 |
| HOLDOUT · FLORES_DEVTEST · sq→mk | 159 | **0.950** | 0.925 | 0.943 | 0.925 |

The full 14 rows are in `report.html`.

**Reading:**
- Training on VERBIS terms or definitions did **not** raise term success, not even on legal terms.
- Legal term success was already about 97–98% after TG-20, so there was little room to gain.
- HOLDOUT terms (never trained in any arm) behave the same as trained ones.
- The non-legal term sets on FLORES/NTREX have small counts (150–1,600), so differences of ±0.01 are noise.

## 6. Output checks (same for every arm)

| Check | FLORES | GAZ_DEV / GAZ_TEST | NTREX |
|---|---|---|---|
| Copy rate | 0 | ≤ 0.001 | 0 |
| Wrong-language rate | 0 | **0.13–0.15** ⚠ | ≤ 0.005 |
| Number fidelity | 0.85–0.88 | mk→sq 0.85–0.87, **sq→mk 0.73–0.77** | 0.84–0.91 |
| Negation agree | 0.79–0.87 | 0.87–0.95 | 0.82–0.89 |
| Length drift (hyp/ref) | 0.96 / 1.02 | 0.97–0.99 | 0.96 / 1.01 |

⚠ **Gazette wrong-language rate of 13–15% is identical across all arms**, so it is almost certainly a measurement artifact, not a model problem. Language ID is unreliable on short legal segments (article numbers, «Член 5», names, codes). Check it on a sample before quoting it.

## 7. Known gaps and caveats

- **TG-00 / TG-10:** no scores.json on the Hub. Their FLORES_DEV numbers above come from `findings.md`.
- **COMET missing for TG-20 and TG-10-CD10.** They were evaluated before the `setuptools<81` fix.
- **TG-20 has no test-set scores**, so on FLORES_DEVTEST, NTREX and GAZ_TEST only the arms can be compared.
- **GAZ_TEST_NOVEL = GAZ_TEST** (n = 10,166 for every model). The novel-only filter removed nothing, so either the filter isn't matching or the test set has no training repeats after freeze L. It needs a check before the paper uses it.
- **Negation agree** has false positives, because mk «ни»/«не» are also pronouns and particles. Use it only to compare models.
- **Seed 1 only.** Arm differences of 0.1–0.5 chrF++ can't be separated from seed noise without s2/s3.
- **Bootstrap units differ.** TG-20 and CD10 resample sentences at the default count, while the arms resample documents on Gazette with 10k resamples.

## Next steps

1. Run `eval-all` on the Spark. It fills COMET for TG-20/CD10, scores TG-00 and TG-10, adds test sets for TG-20, and runs `select-best` (paired bootstrap) to get the official RL base.
2. Check GAZ_TEST_NOVEL (`GazetteLoader.novel_indices`) and the Gazette wrong-language rate on a sample.
3. For the paper, run seeds s2/s3 for TG-31 and TG-34 at least. The arm differences are within single-seed noise.

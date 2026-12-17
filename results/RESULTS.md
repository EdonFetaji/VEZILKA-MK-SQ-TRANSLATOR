# MK↔SQ TranslateGemma: evaluation results

*Generated 2026-12-17 07:36 UTC by `python -m src.eval.results_report`. Charts: `results/report.html`. chrF++ (0–100) and COMET-22 (0–1): higher is better; brackets are 95% bootstrap intervals.*

## Summary

- **Best model: TG-20** (official `select-best`, dev sets only). It has the highest mean dev chrF++ (68.38); TG-32-s1, TG-33-s1, TG-34-s1 are statistically tied with it (paired bootstrap), and the tie goes to the highest COMET-22 (0.8858), which is TG-20's.
- **TG-20 on the test sets** (now complete, with COMET): Gazette legal text 78.6 chrF++ mk→sq / 87.6 sq→mk (COMET 0.873 / 0.924); general text FLORES_DEVTEST 52.8 / 56.3, NTREX 52.2 / 54.9.
- **The arms did not help.** Mean dev chrF++ minus TG-20 (paired 95% CI): TG-31 -0.10 [-0.76, +0.38]; TG-32 -0.23 [-0.98, +0.34]; TG-33 -0.31 [-1.09, +0.25]; TG-34 -0.23 [-1.00, +0.35]. None is significantly better; TG-31 also fails the general-text retention rule (FLORES_DEV sq→mk more than 1.0 below TG-20). On the test sets the arms are level with TG-20 on legal text and about one chrF++ below it on general text.
- **Training stages on general text (FLORES_DEV):** OPUS fine-tuning (TG-00 → TG-10) gains +3.4 / +4.0 chrF++ (mk→sq / sq→mk); legal adaptation (TG-10 → TG-20) changes it by +0.0 / +0.3, i.e. it costs nothing. TG-00 and TG-10 have no Gazette scores yet, so the legal-text gain of TG-20 over them is not measured.
- **External baseline Qwen qwen4-14 (ext.):** FLORES_DEV mk→sq: 50.5 vs TG-20 52.7; FLORES_DEV sq→mk: 52.8 vs TG-20 55.6; FLORES_DEVTEST mk→sq: 51.3 vs TG-20 52.8 (chrF++; only the sets it fully translated; no COMET).
- **Google Translate:** no scores yet (the benchmark script exists but has not been run).
- **Noise level:** on Gazette the 95% intervals are about ±1–2 chrF++ (resampled by document), on FLORES/NTREX about ±0.6; differences smaller than that between our models should be read as ties.

## Which model is best? (official `select-best`)

**Selected: TG-20** (tied with the chrF++ leader (paired bootstrap): highest mean COMET-22).

| Rank | Model | Mean dev chrF++ | Mean dev COMET-22 | Δ vs TG-20 (paired 95% CI) | Tied | Retention |
|---|---|---|---|---|---|---|
| 1 | TG-20 ← selected | 68.38 | 0.8858 | — | leader | — |
| 2 | TG-34-s1 | 68.15 | 0.8839 | -0.23 [-1.00, +0.35] | yes | passes |
| 3 | TG-32-s1 | 68.15 | 0.8839 | -0.23 [-0.98, +0.34] | yes | passes |
| 4 | TG-33-s1 | 68.07 | 0.8841 | -0.31 [-1.09, +0.25] | yes | passes |
| 5 | TG-31-s1 | 68.28 | 0.8849 | -0.10 [-0.76, +0.38] | no | **fails** |

Not ranked (dev outputs incomplete): TG-00 lacks GAZ_DEV.mk-sq, GAZ_DEV.sq-mk; TG-10 lacks GAZ_DEV.mk-sq, GAZ_DEV.sq-mk; TG-10-CD10 lacks GAZ_DEV.mk-sq, GAZ_DEV.sq-mk.
TG-31's paired interval is computed by results_report (select-best skips it: it fails retention).

## Legal test (GAZ_TEST, 10,166 sentences/direction, CI by document)

| Model | mk→sq chrF++ | mk→sq COMET | sq→mk chrF++ | sq→mk COMET |
|---|---|---|---|---|
| TG-20 (legal) | 78.65 [76.81, 80.50] | 0.8729 [0.8663, 0.8789] | 87.61 [86.38, 88.73] | 0.9245 [0.9184, 0.9289] |
| TG-31 (L_FRESH) | 78.88 [77.08, 80.71] | 0.8782 [0.8720, 0.8839] | 87.76 [86.53, 88.85] | 0.9239 [0.9184, 0.9281] |
| TG-32 (arm) | 78.44 [76.62, 80.27] | 0.8744 [0.8678, 0.8804] | 87.46 [86.17, 88.62] | 0.9229 [0.9170, 0.9272] |
| TG-33 (arm) | 78.47 [76.65, 80.31] | 0.8760 [0.8694, 0.8820] | 87.39 [86.11, 88.59] | 0.9234 [0.9178, 0.9277] |
| TG-34 (arm) | 78.49 [76.66, 80.34] | 0.8749 [0.8681, 0.8809] | 87.45 [86.20, 88.60] | 0.9235 [0.9179, 0.9278] |

## General test (FLORES_DEVTEST, 1,012/direction)

| Model | mk→sq chrF++ | mk→sq COMET | sq→mk chrF++ | sq→mk COMET |
|---|---|---|---|---|
| TG-20 (legal) | 52.77 [52.08, 53.45] | 0.8666 [0.8627, 0.8705] | 56.27 [55.59, 56.99] | 0.8841 [0.8803, 0.8878] |
| TG-31 (L_FRESH) | 51.96 [51.28, 52.64] | 0.8635 [0.8595, 0.8675] | 55.19 [54.52, 55.89] | 0.8809 [0.8771, 0.8846] |
| TG-32 (arm) | 51.86 [51.19, 52.54] | 0.8634 [0.8595, 0.8674] | 55.23 [54.56, 55.93] | 0.8808 [0.8772, 0.8845] |
| TG-33 (arm) | 51.84 [51.16, 52.54] | 0.8635 [0.8595, 0.8675] | 55.25 [54.56, 55.95] | 0.8803 [0.8765, 0.8840] |
| TG-34 (arm) | 52.02 [51.36, 52.67] | 0.8638 [0.8599, 0.8678] | 55.44 [54.78, 56.13] | 0.8818 [0.8782, 0.8854] |
| Qwen qwen4-14 (ext.) | 51.29 [50.67, 51.93] | — | — | — |

## General news test (NTREX, 1,997/direction)

| Model | mk→sq chrF++ | mk→sq COMET | sq→mk chrF++ | sq→mk COMET |
|---|---|---|---|---|
| TG-20 (legal) | 52.22 [51.67, 52.75] | 0.8602 [0.8568, 0.8636] | 54.87 [54.30, 55.43] | 0.8779 [0.8747, 0.8812] |
| TG-31 (L_FRESH) | 51.46 [50.93, 51.99] | 0.8577 [0.8541, 0.8612] | 53.89 [53.32, 54.46] | 0.8744 [0.8711, 0.8777] |
| TG-32 (arm) | 51.43 [50.88, 51.96] | 0.8580 [0.8545, 0.8614] | 53.91 [53.34, 54.47] | 0.8754 [0.8720, 0.8787] |
| TG-33 (arm) | 51.52 [50.98, 52.05] | 0.8582 [0.8547, 0.8616] | 53.83 [53.27, 54.39] | 0.8746 [0.8713, 0.8779] |
| TG-34 (arm) | 51.44 [50.90, 51.97] | 0.8563 [0.8527, 0.8598] | 53.86 [53.29, 54.43] | 0.8737 [0.8702, 0.8771] |

## General dev (FLORES_DEV, 997/direction)

| Model | mk→sq chrF++ | mk→sq COMET | sq→mk chrF++ | sq→mk COMET |
|---|---|---|---|---|
| TG-00 (base) | 49.37 [48.74, 50.00] | — | 51.27 [50.56, 51.94] | — |
| TG-10 (OPUS) | 52.73 [52.07, 53.40] | — | 55.32 [54.53, 56.09] | — |
| TG-10-CD10 | 52.47 [51.80, 53.14] | — | 55.18 [54.47, 55.89] | — |
| TG-20 (legal) | 52.71 [52.05, 53.37] | 0.8669 [0.8630, 0.8707] | 55.57 [54.84, 56.29] | 0.8845 [0.8809, 0.8880] |
| TG-31 (L_FRESH) | 51.95 [51.29, 52.62] | 0.8646 [0.8606, 0.8685] | 54.36 [53.64, 55.08] | 0.8819 [0.8783, 0.8854] |
| TG-32 (arm) | 52.04 [51.36, 52.71] | 0.8646 [0.8605, 0.8684] | 54.58 [53.86, 55.29] | 0.8810 [0.8773, 0.8846] |
| TG-33 (arm) | 51.94 [51.27, 52.60] | 0.8643 [0.8603, 0.8681] | 54.60 [53.87, 55.31] | 0.8811 [0.8773, 0.8846] |
| TG-34 (arm) | 52.09 [51.41, 52.75] | 0.8645 [0.8603, 0.8683] | 54.60 [53.90, 55.30] | 0.8819 [0.8781, 0.8855] |
| Qwen qwen4-14 (ext.) | 50.52 [49.88, 51.16] | — | 52.84 [52.17, 53.49] | — |

## Legal dev (GAZ_DEV, 1,000/direction, CI by document)

| Model | mk→sq chrF++ | mk→sq COMET | sq→mk chrF++ | sq→mk COMET |
|---|---|---|---|---|
| TG-20 (legal) | 76.29 [73.45, 79.97] | 0.8676 [0.8571, 0.8797] | 88.94 [86.51, 90.53] | 0.9242 [0.9157, 0.9300] |
| TG-31 (L_FRESH) | 77.54 [75.55, 80.15] | 0.8703 [0.8612, 0.8809] | 89.27 [86.71, 90.94] | 0.9229 [0.9137, 0.9292] |
| TG-32 (arm) | 77.06 [75.00, 79.48] | 0.8675 [0.8586, 0.8781] | 88.93 [86.08, 90.85] | 0.9224 [0.9129, 0.9288] |
| TG-33 (arm) | 76.97 [74.90, 79.38] | 0.8689 [0.8602, 0.8791] | 88.75 [85.76, 90.72] | 0.9222 [0.9122, 0.9289] |
| TG-34 (arm) | 77.03 [74.88, 79.43] | 0.8667 [0.8573, 0.8777] | 88.89 [86.05, 90.78] | 0.9228 [0.9133, 0.9291] |

## Models and sources

| Model | Scores from |
|---|---|
| TG-00 (base) | results/ (local) |
| TG-10 (OPUS) | results/ (local) |
| TG-10-CD10 | results/ (local) |
| TG-20 (legal) | results/ (local) |
| TG-31 (L_FRESH) | results/ (local) |
| TG-32 (arm) | results/ (local) |
| TG-33 (arm) | results/ (local) |
| TG-34 (arm) | results/ (local) |
| Qwen qwen4-14 (ext.) | results/ (local) |

## Caveats

1. **Batch size.** TG-20's FLORES_DEVTEST, NTREX and GAZ_TEST outputs were decoded at batch 64 (eval-all on 12-16); every other output, including TG-20's dev sets and all arms, at batch 32. Greedy decoding can differ very slightly between batch sizes (padding, bf16 rounding), so a few hundredths of a point between TG-20 and the arms on those test sets are not meaningful.
2. **Bootstrap unit.** Gazette sets are resampled by document (whole Gazette issues), FLORES and NTREX by sentence. Document resampling gives wider, more honest intervals for Gazette, whose sentences within an issue are correlated; compare interval widths only within a set.
3. **Wrong-language rate.** On Gazette it is ~14% for every model, including TG-20; this is largely an artifact of the language detector on legal text (titles, names, numbers, abbreviations), not real wrong-language output. It is computed on the model output only, never on the reference; use it to compare models, not as an absolute rate.
4. **GAZ_TEST_NOVEL** equals GAZ_TEST for every model (the novel-only filter removes no rows), so it is not shown.
5. **Missing models.** TG-00, TG-10 and TG-10-CD10 have only FLORES_DEV scores (from 12-01): eval-all did not finish them, so they have no Gazette, FLORES_DEVTEST or NTREX numbers and are not in the official ranking.
6. **Arms' scores** (TG-32…34) are the local copies from 12-11: the private HF repo is not readable without a token on this machine. Their outputs were not re-decoded by eval-all (already complete), so the numbers are the same.
7. **Qwen** numbers are chrF++/BLEU on complete sets only (its stored scores.json covered a 20-sentence smoke run; COMET was not recomputed). Google Translate has not been run.

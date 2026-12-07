# Findings for the paper

## F1. TG-10 size check: more G data gave no significant gain past ~1.0M examples (2026-12-03)

**Setup.** TG-10 = TranslateGemma-12B on frozen OPUS mix G, one pass over 1,744,871 examples (4,561 updates), WSD
schedule (constant LR to step 3877, cooldown 684 steps). TG-10-CD10 = branch from TG-10's constant-LR checkpoint at
step 2614 (~1.0M examples, optimizer state carried) + 261 cooldown steps, so it ends at step ~2875 (~1.1M examples).
Same seed, same data stream, same order; the only difference is how far into G each model got.
Eval: FLORES dev, greedy, native TranslateGemma prompt; 95% paired bootstrap (1000 resamples, seed 1).

| Run | mk→sq chrF++ | mk→sq BLEU | sq→mk chrF++ | sq→mk BLEU |
|---|---|---|---|---|
| TG-00 (base) | 49.37 | 22.48 | 51.27 | 21.30 |
| TG-10-CD10 (~1.1M ex.) | 52.47 | 26.68 | 55.18 | 27.42 |
| TG-10 (1.74M ex., full pass) | 52.73 | 27.10 | 55.32 | 28.10 |

Paired bootstrap, CD10 − TG-10:

| Direction | chrF++ Δ [95% CI] | BLEU Δ [95% CI] |
|---|---|---|
| mk→sq | −0.26 [−0.60, +0.08] n.s. | −0.43 [−0.93, +0.10] n.s. |
| sq→mk | −0.13 [−0.60, +0.32] n.s. | −0.68 [−1.29, −0.01] borderline |

**Reading.** Fine-tuning on G gives a large gain over the base (+3.1 to +4.1 chrF++, +4.2 to +6.8 BLEU); almost all
of it is already there at ~1.1M examples. The last ~0.65M examples (~37% of G, ~1,690 extra updates) move every
number up slightly, but none significantly on chrF++ (the decision metric); the one BLEU hit is marginal (1 of 4
tests at 95%). Endpoint by rule: tied → TG-10. Careful wording: "diminishing returns / saturation", not "more
data hurts" — TG-10 is ahead on all four numbers, just within noise.

**Note on direction of the hypothesis.** CD10 did *not* see extra data; TG-10 did. The slice to inspect is what
TG-10 trained on *after* CD10 stopped: global steps ~2875–4561 of the G stream (CD10 itself also saw 2614–2875
during its cooldown).

**To investigate later.**
1. Trace the G stream: map steps 2875–4561 (× 32 packed rows/step) back to examples and their source corpora
   (NLLB / CCMatrix web-mined vs. curated/human sets). Compare source shares and quality-filter scores with steps
   0–2875. G is a seeded uniform shuffle, so the shares should be similar in expectation — if they are, the plateau
   is about the data pool as a whole (e.g. web-mined noise capping what more of the same can teach), not the order.
2. Per-source ablation: does dropping web-mined sources (NLLB-type) at equal steps match or beat TG-10?
3. Re-check with COMET-22 once it runs (currently broken: `pkg_resources`; fix = `--with "setuptools<81"`) and on
   NTREX (report-only) before writing this up.
4. Confound: CD10's cooldown is 261 steps vs. TG-10's 684 — schedule length differs, not only data amount.

Source files (on the Spark): `runs/TG-10/size_check.json`, `runs/{TG-00,TG-10,TG-10-CD10}/eval/final/scores.json`.

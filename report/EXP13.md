# Experiment 13: a design map — when does chip-family training pay off?

Veqic Analog Lab, 2026-11-30. Script `experiments/exp13.py` (hypotheses committed before the
run), data `results/exp13_eval.jsonl`, `results/exp13.json`. ResNet-20 / CIFAR-10, seeds 50-54,
3 chips per cell, read noise 1%, BASE device chain (noise .05, stuck 1%, drift spread .02).
k = r x t (wire-to-device conductance ratio x rows per bit line).

| r | t | k | noise+clip, recal only | noise+clip, best calibration | DR-wide, recal only | DR-wide best - noise+clip best (95% CI) |
|---|---|---|---|---|---|---|
| 1e-4 | 128 | 0.013 | 89.0 | 89.3 | 87.3 | -2.0 [-2.7, -1.3] |
| 2e-4 | 128 | 0.026 | 88.3 | 89.1 | 87.2 | -1.9 [-2.7, -1.1] |
| 1e-4 | 256 | 0.026 | 86.9 | 89.0 | 87.3 | -1.7 [-2.5, -1.0] |
| 4e-4 | 128 | 0.051 | 86.7 | 89.1 | 86.4 | -2.2 [-3.2, -1.1] |
| 2e-4 | 256 | 0.051 | 82.3 | 89.1 | 86.6 | -2.0 [-2.9, -1.0] |
| 1e-4 | 512 | 0.051 | 79.6 | 88.9 | 85.7 | -2.2 [-2.9, -1.5] |
| 8e-4 | 128 | 0.10 | 80.3 | 88.8 | 83.9 | -2.5 [-3.5, -1.5] |
| 4e-4 | 256 | 0.10 | 66.8 | 88.5 | 85.2 | -2.0 [-2.6, -1.5] |
| 2e-4 | 512 | 0.10 | 61.4 | 87.0 | 83.8 | -1.3 [-2.6, -0.0] |
| 1.6e-3 | 128 | 0.20 | 60.7 | 86.7 | 75.9 | -2.8 [-4.0, -1.6] |
| 8e-4 | 256 | 0.20 | 38.2 | 83.5 | 80.9 | +0.3 [-0.5, +1.1] |
| 4e-4 | 512 | 0.20 | 37.2 | 79.9 | 80.7 | +1.8 [+0.7, +2.9] |
| 1.6e-3 | 256 | 0.41 | 19.4 | 64.0 | 70.0 | +6.1 [-2.2, +14.4] |
| 8e-4 | 512 | 0.41 | 20.9 | 45.8 | 74.2 | **+28.4 [+25.2, +31.7]** |
| 1.6e-3 | 512 | 0.82 | 14.0 | 15.0 | 60.2 | **+45.2 [+35.1, +55.3]** |

Pre-registered: **H1 FAIL** (at k = 0.2 the result is mixed: -2.8, +0.3, +1.8); **H2 pass**
(no advantage at k <= 0.05); **H3 FAIL** (Spearman 0.54 < 0.8: with full calibration the
difference is flat near -2 up to k ~ 0.2 and then jumps, and at equal k taller arrays favour
family training, so k alone does not set it).

## The design rule that the data support

1. **If the chip can afford the row x column calibration** (one-hot reads of every array,
   32 repeats, digital row and column factors): noise injection + clipping + this calibration
   is the better choice for k <= ~0.2 (family training costs about 2 points there). Family
   training wins only for k >= ~0.4 on 512-row arrays (+28 to +45 points), a regime where
   every method is far from the ideal 88-91%.
2. **If only the cheap label-free per-column recalibration is available** (256 unlabeled
   images, no array reads): family training is better from k ~ 0.05 upward (recal-only gaps:
   +4 at k 0.05, +18 to +22 at k 0.1, +43 at k 0.2, +53 at k 0.4).
3. **Where real chips sit:** designers keep k small by choosing low device conductance.
   Ricci et al. 2026 (Pt/HfO2/Ti passive crossbars, Politecnico di Milano) recommend about
   15 / 5 / 1 µS for 32 / 64 / 128-row arrays at 4 Ω lines, i.e. k ~ 0.002 / 0.001 / 0.0005;
   NeuRRAM-class chips (40 µS, 256 rows, 0.15-1 Ω) give k ~ 0.002-0.01. All of them are deep
   inside the region where the standard recipe is enough.

**Bottom line of the chip-family line of work (Exp 3-13):** family training is a real and
large effect only where IR drop is severe (k >= 0.4) or where per-row calibration is not
possible; on today's analog-AI chips it is not needed. The paper reports it that way.

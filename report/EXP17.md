# Experiment 17: full-wordline crossbars at the 7 nm node

Veqic Analog Lab, 2026-12-01. Script: `experiments/exp17.py` (H1-H4 committed in 460362a before
any evaluation). Data: `results/exp17_eval.jsonl`, `exp17.json`, `exp17_eval.log`. Background:
`research/premortem_calibration_aware_design.md`.

## Question
At 7 nm, wires have about 50x more resistance than at 45 nm (182 Ω/µm, arXiv 2307.04261), and
row drivers are 500 Ω. Published work (arXiv 2408.05857) loses 10-27 points on ResNet-20 at
128-256 rows without calibration, and recovers by turning on only a few rows per cycle (partial
wordline activation, PWA). PWA costs extra ADC conversions. We ask whether calibration and
chip-family training make PWA unnecessary when all rows are on.

## Setup
* **Chip.** Exp 12 BASE: programming noise 5%, 1% stuck devices, drift spread 0.02.
  * Wire: r = 7.5e-4 (15 Ω per cell, assuming a ~55 nm gate pitch).
  * Row driver: 0.025 (500 Ω × 50 µS).
  * Tiles of 64-512 rows.
* **Reference.** A small-IR cell, NeuRRAM-like (r 2e-5, 256 rows).
* **Read chain.** Read noise 1%, ideal ADC.
* **Networks.** noise+clip and DR-wide, not retrained. The driver lies outside DR-wide's training
  family.
* **Scale.** 5 seeds × 3 chips per cell, 2000 test images. Best of three calibrations per method.

## Results (best calibration per method; d = DR-wide − noise+clip, paired 95% CI)

| cell | noise+clip | DR-wide | d |
|---|---|---|---|
| reference (r 2e-5, 256 rows) | 89.3 | 87.0 | −2.3 [−3.0, −1.6] |
| 7 nm, 64 rows | 88.9 | 86.6 | −2.3 [−3.5, −1.0] |
| 7 nm, 128 rows | 88.5 | 86.6 | −1.9 [−2.7, −1.0] |
| 7 nm, 256 rows | 83.5 | 83.8 | +0.3 [−0.5, +1.1] |
| 7 nm, 512 rows | 41.8 | 74.9 | **+33.1 [+30.8, +35.4]** |
| 7 nm, 128 rows, no driver | 88.8 | 86.8 | −2.0 [−2.9, −1.2] |

Pre-registered:
* **H1 pass.** d > 0 at 512 rows.
* **H2 pass.** d is not positive at 64 rows.
* **H3 FAIL.** At 256 rows the best method is 5.5 points below the reference; the threshold was
  1.5.
* **H4 pass.** The 500 Ω driver costs only 0.3 points after calibration.

## What this means
* **At 7 nm, 64-128-row arrays need no PWA.** Standard training with row × column calibration
  stays within 0.8 points of the small-IR reference with every row on. The published 10-point
  loss at 128 rows is a loss that calibration removes.
* **256 rows and more are not rescued.** At 256 rows, calibration and family training tie and
  both lose 5.5 points. At 512 rows, family training is far better than the standard recipe
  (+33 points) but still 14 points below the reference. So the claim that would have made this
  a paper (H3: full-wordline 256-row arrays at small-array accuracy) is false. **Candidate 17
  fails.**
* **For paper 1.** The 7 nm node places a realistic array size (512 rows) inside the region
  where family training wins by a large margin (+33). The driver resistance is absorbed by
  calibration. Both are motivation facts that paper 1 can cite.
* **Limits.** The gate pitch is assumed. The networks were not retrained for the driver. The ADC
  is ideal (Exp 14 showed an 8-bit ADC changes results by at most 0.35 points).

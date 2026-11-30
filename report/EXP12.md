# Experiment 12: chip-family training with a family anchored to real chips

Veqic Analog Lab, 2026-11-30. Follows [EXP11.md](EXP11.md). Script `experiments/exp12.py`
(hypotheses committed in 080077d before any training or evaluation); data
`results/exp12_eval.jsonl`, `results/exp12.json`. ResNet-20 / CIFAR-10, seeds 50-54, 3 chips per
seed and scenario, 2000 test images, read noise eta = 1% for the tests below.

Two new family-trained networks: **DR-low** (family r 1e-6..1e-4, the range of chips built for
analog AI) and **DR-wide** (r 1e-6..2e-3, adds kOhm-class RRAM); arrays 256 or 512 rows.
Compared with the Exp 10 baseline (noise+clip) and the Exp 10 family network (DR+clip+gain).

## Results (seed means, %; recal only / best of the row x column calibrations)

| scenario | noise+clip | DR (Exp 6 family) | DR-low | DR-wide |
|---|---|---|---|---|
| ideal chip | 90.6 / 90.6 | 88.9 / 88.7 | 89.7 / 89.6 | 88.4 / 88.3 |
| r 2e-6 t512 (IBM PCM) | 89.0 / 89.2 | 87.6 / 87.5 | 88.3 / 88.4 | 86.9 / 87.0 |
| r 2e-5 t256 (NeuRRAM-like) | 88.9 / 89.2 | 87.4 / 87.4 | 88.3 / 88.4 | 87.2 / 87.1 |
| r 8e-5 t256 (Rossetti-like) | 87.8 / 89.2 | 87.4 / 87.5 | 88.0 / 88.5 | 87.5 / 87.2 |
| stuck 5% @ r 2e-5 t256 | 86.4 / 86.8 | 84.8 / 85.2 | 86.3 / 86.7 | 84.6 / 84.8 |
| sigma .10 @ r 2e-5 t256 | 88.4 / 88.6 | 86.7 / 86.8 | 87.8 / 87.9 | 86.4 / 86.1 |
| PCM 1 day @ r 2e-6 t512 * | 89.4 / 89.5 | 87.6 / 87.6 | 88.8 / 88.8 | 87.2 / 87.2 |
| PCM 1 day @ r 2e-5 t256 * | 89.1 / 89.4 | 87.6 / 87.6 | 88.6 / 88.7 | 87.5 / 87.4 |
| r 2e-4 t256 | 82.3 / 89.0 | 85.5 / 87.3 | 84.7 / 88.3 | 86.8 / 86.9 |
| r 6.5e-4 t256 | 46.4 / 84.2 | 73.8 / 84.3 | 58.3 / 85.9 | 82.5 / 85.1 |
| r 6.5e-4 t512 | 23.8 / 62.3 | 76.6 / 67.8 | 35.3 / 64.4 | **76.7** / 66.9 |

\* measured-PCM device model, never used in training.

| | prediction | measured (difference to noise+clip, 95% CI) | verdict |
|---|---|---|---|
| H1 | DR-low, mean over 8 mainstream scenarios >= baseline - 0.5 | -0.72 [-1.38, -0.06] | **FAIL** (narrowly) |
| H2 | DR-low, worst mainstream scenario > baseline, CI > 0 | -0.14 [-1.22, +0.93] | **FAIL** |
| H3 | DR-wide, worst low-resistance scenario >= baseline + 5, CI > 0 | **+14.4 [12.6, 16.2]** | **pass** |
| H4 | DR-wide, mainstream mean >= baseline - 1.5 | -2.11 [-2.79, -1.43] | **FAIL** |
| (extra) | Exp 6 family: mainstream mean / low-resistance worst | -1.76 / +11.5 | |

## What this means

1. **On chips built for analog AI (r <= 1e-4), chip-family training brings nothing.** Anchoring
   the family to real chips cuts its cost from -1.8 to -0.7 points, but it never beats
   noise injection + clipping, which is already enough there. That is a clear negative result
   and it goes in the paper as one.
2. **On low-resistance hardware the advantage is large and robust:** +14.4 [12.6, 16.2] points on
   the worst low-resistance chip, with each method's best calibration. It is largest on tall
   arrays (512 rows: 76.7 vs 62.3) and when the row x column calibration is not used (r 6.5e-4,
   256 rows: 82.5 vs 46.4); with 256-row arrays and full calibration the two are close
   (85.1 vs 84.2).
3. There is a trade-off between the two families: covering low-resistance chips (DR-wide)
   costs 2.1 points on mainstream chips; DR-low costs 0.7 but gives up most of the gain on
   low-resistance chips. One network for every technology costs about 2 points on the good ones.

## Decided next step

Experiment 13 maps exactly where the method starts to pay off. Physics suggests the controlling
quantity is the dimensionless product r x N (wire-to-device ratio times array height). A sweep
over r and array height with a pre-registered threshold prediction turns the two points above
into a design rule that a chip designer can use.

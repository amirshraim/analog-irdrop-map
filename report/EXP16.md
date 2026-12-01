# Experiment 16: does family training add anything on top of short arrays?

2026-12-01. Script `experiments/exp16.py` (hypotheses committed in 05d7996 before any training);
data `results/exp16_eval.jsonl`, `results/exp16.json`, logs `results/exp16_*.log`.
All networks were retrained in a fresh container (noise+clip and DR-128, seeds 50-54, 10 epochs
from the shipped digital checkpoint). Evaluation: 128-row arrays only, 3 chips per seed,
2000 test images, read noise 1%.

| chip (128 rows) | k | noise+clip | DR-128 | d, best calibration | d, recal only |
|---|---|---|---|---|---|
| ideal | 0 | 90.6 | 89.0 | -1.5 [-2.6, -0.5] | -1.6 [-2.7, -0.5] |
| r 2e-5 | 0.003 | 89.2 | 87.7 | -1.5 [-2.0, -1.0] | -1.5 [-2.0, -1.0] |
| r 8e-4 | 0.10 | 88.8 | 87.4 | -1.4 [-2.2, -0.6] | +7.0 [+5.7, +8.3] |
| r 1.6e-3 | 0.20 | 85.7 | 86.2 | +0.5 [-0.6, +1.6] | +24.3 [+22.9, +25.7] |
| r 3.2e-3 | 0.41 | 76.4 | 80.6 | **+4.2 [+3.6, +4.9]** | +45.8 [+43.5, +48.2] |
| r 6.4e-3 | 0.82 | 29.5 | 66.8 | **+37.3 [+33.0, +41.5]** | +48.2 [+43.5, +52.9] |

Pre-registered: **H1 pass** (family training adds to 128-row arrays at k >= 0.41), **H2 FAIL**
(cost on a NeuRRAM-like chip -1.5, threshold -1.0), **H3 pass** (retrained noise+clip
reproduces Exp 13: 88.8 vs 88.8, 85.7 vs 86.7).

Meaning: shorter arrays and family training are complementary. Shorten the arrays first; if
k is still >= ~0.4 at the shortest affordable height, family training adds accuracy at equal
hardware cost. At equal k the gain is smaller on shorter arrays (+4.2 at 128 rows vs +28.4 at
512 rows, k 0.41). Arrays shorter than 128 rows were not tested.

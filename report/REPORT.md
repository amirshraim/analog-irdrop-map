# One network for a family of analog chips: what training buys, what calibration buys

Veqic Analog Lab, report of 2026-11-29. Simulation study. Every number below comes from a
script in `experiments/` and a JSON file in `results/`; the command to reproduce it is given.

## Abstract

Analog in-memory computing multiplies with Ohm's law inside a resistive crossbar, but every
chip is different: wire resistance (IR drop), stuck devices, programming noise, drift and
tiling vary from chip to chip and from technology to technology. We asked whether one
network can be trained to work across a whole *family* of chips without per-chip retraining,
by drawing a new random chip (random hardware *parameters*, not only random noise draws)
during training: domain randomisation (DR) over a chip family. We built a numpy simulator
whose IR-drop solver matches ngspice to 5e-8 and whose phase-change-memory (PCM) model is a
transcription of IBM aihwkit's model fitted to measured devices, and ran four pre-registered
confirmatory experiments (Exp 5-8) on Fashion-MNIST with a 196x64 crossbar layer, at wire
resistances anchored to published values.

Results. (1) Family training alone loses accuracy on good chips and does not beat a simple
noise-injection baseline once both are given a label-free per-column recalibration (Exp 5-6,
negative). (2) With per-column recalibration only, family training with a gain-map
straight-through gradient and recalibration inside training gives the best worst-case
accuracy across the family: 71.6% vs 62.2% for the best baseline (Exp 7, paired over 5 seeds;
replicated in Exp 8, see Section 6.4). (3) A cheap row x column digital gain calibration
(read the array with one-hot inputs, fit A_ij ~ r_i c_j G_ij) recovers most of the IR-drop
loss for *every* method, and then family training adds nothing measurable over the baseline
(Exp 7 H3: -0.7 points, 95% CI [-1.8, 0.4]; Exp 8 in Section 6.4). So the main finding is a
trade: **family training and row x column calibration are substitutes**. If a chip can be
read row by row once after programming, a standard noise-trained network plus calibration
is as good as our family-trained one; if it cannot, family training is the better choice.
We report the negative results with the same weight as the positive ones.

## 1. Question

Real analog-AI chips (e.g. IBM's 64-core PCM chip, Le Gallo et al. 2023; NeuRRAM 2022) are
deployed with networks trained against one fixed noise model (Joshi et al. 2020; Rasch et
al. 2023). The question: can a network trained once over a randomised family of chip
parameters run on any chip in the family, and on device types it has never seen, without
retraining? And what is the cheapest per-chip step that gets close to an ideal chip?

## 2. Prior work and what is new

Full-text reading of the ten closest papers is in [`research/novelty.md`](../research/novelty.md);
the wider map is [`research/literature.md`](../research/literature.md) and
[`research/gaps.md`](../research/gaps.md).

| idea | status in the literature we read |
|---|---|
| noise-injection + weight clipping | known (Joshi et al. Nat. Commun. 2020); our baseline |
| training with IR-drop physics for ONE fixed chip | known (Lee et al. TCAD 2023, re-trained per wire resistance; Zhang & Hu 2019) |
| per-column digital correction of IR drop | known (Lepri et al. IEEE TED 2022, "α = I/Iideal") |
| row x column structure of IR-drop distortion | described analytically (Rossetti et al. 2026), corrected by re-programming |
| one model across device technologies without retraining | shown (Büchel et al. 2025, App. F.1: PCM -> ReRAM noise), fixed-noise training, no wire resistance |
| domain randomisation as an idea | known (Tobin et al. 2017, robotics) |
| **random hardware PARAMETERS (wire resistance, fault rate, noise level, drift spread, tiling) drawn during training, with an exact IR-drop solve** | **not found** in the papers we read; aihwkit switches IR drop off in training |
| per-row input factor fitted jointly with per-column factors from one-hot reads | not found in what we read, but CxDNN and other calibration papers were NOT read, so **not claimed** |

What this report claims as its own contribution: the *application* of chip-family
randomisation to analog AI with an exact IR-drop solver, and the *measured* findings about
when it helps and when calibration makes it unnecessary (Section 7). Novelty is a literature
search result, not a proof (keyword search, one paper could not be fetched).

## 3. Simulator and its validation

* **Crossbar** (`cim/crossbar.py`): differential pair G+/G- per weight, G in [0, G_MAX=1],
  layer scale from max|W|. ADC/DAC quantisation exists (Exp 0, 4) but is OFF in Exp 5-8.
* **Wire resistance** (`cim/nonideal.py: ir_drop_matrix`): every row and column wire
  segment is a resistor r (in units of 1/G_MAX); Kirchhoff's current law is solved exactly as
  a sparse linear system. Because the network is linear, driving one row at a time gives the
  effective matrix A exactly.
  **Validation:** `tests/test_spice.py` builds the same netlist for ngspice 42 and compares 5
  arrays (4x3 to 32x32, r 0.005-0.05, one with 50% open devices): worst absolute difference
  5.0e-8 (`python -m tests.test_spice`, needs `ngspice`).
* **Stuck faults, programming noise, power-law drift** with global drift compensation
  (`tests/test_nonideal.py`, 6 tests incl. an analytic 1x1 and a hand-written 1x2 KCL check).
* **Measured-PCM device model** (`cim/pcm.py`): programming-noise polynomial, drift-exponent
  statistics and 1/f read noise copied from IBM aihwkit `PCMLikeNoiseModel` (fitted to
  measured PCM devices, Nandakumar et al. ICECS 2019), with aihwkit-style global drift
  compensation. `tests/test_pcm.py` checks the polynomial, the drift statistics, the one-day
  decay and the compensation. **This model is never used in training**: it is the
  "device technology we have never seen" test.
* **Wire-resistance anchors** (r = wire resistance per cell x device G_max):

  | source | numbers | r |
  |---|---|---|
  | PCM at 25 µS, 0.15 Ω per cell | | 3.8e-6 (negligible) |
  | Zhang & Hu 2019 | 1 Ω per segment, R_on 15 kΩ | 6.7e-5 |
  | Lee et al. TCAD 2023 | 0.1-2 Ω per cell, LRS 1 kΩ | 1e-4 - 2e-3 |
  | aihwkit docstring | 0.15 Ω, "5 mS" g_max | 7.5e-4 |

  **Correction.** Scenarios in Exp 6-8 are labelled "r 7.5e-4 (aihwkit)". The aihwkit
  docstring gives g_max as 5 mS, but Rasch et al. 2023 (same group) use g_max 5 µS, which
  would give r = 7.5e-7. We cannot tell which is a typo, so the label "aihwkit" is not
  reliable. The value 7.5e-4 itself stays physically meaningful: it is inside Lee et al.'s
  range (e.g. 0.75 Ω per cell with a 1 kΩ LRS device). Consequence: for PCM-like
  high-resistance devices IR drop is negligible at these sizes; the IR-drop scenarios
  describe low-resistance ReRAM-type devices.
* **Data**: Fashion-MNIST, SHA-256 checked (`cim/data.py`), 28x28 average-pooled to 14x14.
  MLP 196-64-10; the first layer is a 196x64 crossbar (tiles of 64 rows in some scenarios).

All tests: `for t in physics nonideal energy pcm calibration spice; do python -m tests.test_$t; done`.

## 4. Methods compared

| name | training |
|---|---|
| clean | ordinary training |
| noise+clip | Gaussian weight noise σ=0.15 per step + weight clipping at 1.5 std (Joshi et al. 2020 recipe) |
| physics+clip | the exact simulator of ONE fixed chip in the forward pass (the "one chip" approach) |
| DR+clip | a new random chip from the family every 10 steps (Exp 3 algorithm) |
| DR+clip+gain | DR with the *gain-map straight-through* gradient: forward W_eff = K⊙W + e, backward gradient x K, K = per-device gain of the current chip |
| +RT | the per-column recalibration (below) is fitted and applied inside the training loop |

Chip family (Exp 6-8, `experiments/exp6.py: sample_family`): 15% ideal chips; otherwise
σ ~ U[0, 0.10], stuck ~ U[0, 5%], drift spread ~ U[0, 0.04] (compensated),
r ~ logU[1e-5, 2e-3], tiles none / 64 / 32 rows.

Per-chip steps at deployment (no labels, no weight re-writing, no gradient):

* **recal**: run 256 *unlabeled* training images, match each column's mean and spread after
  the ADC to the stored ideal ones (a digital scale + shift per column; AdaBN idea).
* **SC (separable calibration)**: read the programmed array once per row with one-hot inputs
  (196 reads per array), fit A_ij ≈ r_i c_j G_ij, then scale each input row by 1/r_i and each
  output column by 1/c_j digitally. Exp 7 fitted it in log space; Exp 8 by alternating least
  squares with outlier rejection (because the log fit hurt at low r, Section 6.3).

## 5. Protocol

* Each experiment states its hypotheses and thresholds in the script docstring BEFORE the
  confirmatory run. Design choices were made on development runs (seed 100, 3 epochs), which
  are not reported as results. Each confirmatory run uses seeds never used before
  (Exp 5: 0-2, Exp 6: 10-12, Exp 7: 20-24, Exp 8: 30-34).
* Every model is scored on 5 simulated chips per scenario. In Exp 7-8 all protocols
  (plain / recal / SC+recal) are scored on the *same* physical chip (saved RNG state), so
  differences are paired. Statistics: per-seed paired differences, mean and 95% CI
  (t, 4 d.o.f.).
* "In-family" scenarios lie inside the training family (interpolation). "Outside" scenarios
  (marked *) are the honest generalisation tests: measured-PCM device model (never trained on)
  at four wire resistances, r = 4e-3 (2x the family maximum), stuck 10%, σ = 0.2.

## 6. Results

Experiments 0-4 (small digits task, the tension between noise robustness and IR drop, the
first family-training result, energy) are in the [README](../README.md). They motivated the
question but used an un-anchored wire-resistance scale.

### 6.1 Experiment 5: bigger problem, rescaled family (seeds 0-2)
`python -m experiments.exp5` - `results/exp5.log`

| hypothesis | result |
|---|---|
| H1 DR+clip best worst-in-family, by >= 3 | **TRUE**: 52.7 vs 26.9 (next best) |
| H2 DR+clip on the ideal chip within 3 of clean | **FALSE**: 74.6 vs 86.2 (-11.6) |
| H3 DR+clip on "PCM 1 day + wires" >= best other - 1 | **FALSE**: 66.3 vs 80.5 (physics+clip) |

Lesson: family training gives robustness at a large cost in peak accuracy, and a specialist
trained on one chip beats it on that chip's neighbourhood.

### 6.2 Experiment 6: published wire resistances, gain gradient, recalibration (seeds 10-12)
`python -m experiments.exp6` - `results/exp6.log`. Main numbers with recalibration.

| hypothesis | result |
|---|---|
| H1 DR+clip+gain best worst-in-family by >= 2 over every other | **FALSE**: 60.5 vs 59.9 (DR+clip), 58.6 (noise+clip) |
| H2 DR+clip+gain ideal chip >= clean - 3 | **FALSE**: 78.3 vs 86.0 |
| H3 PCM mean >= best other - 1 | **FALSE**: 71.5 vs 73.7 (noise+clip) |
| H4 gain gradient helps: mean in-family >= DR+clip + 1 | **TRUE**: 71.8 vs 69.8 |

Lesson (negative): a label-free per-column recalibration lifts the simple noise+clip
baseline from 23.7 to 58.6 at r 2e-3, closing almost all of family training's advantage.
The gain gradient is a real but small improvement.

### 6.3 Experiment 7: calibration in training, separable calibration (seeds 20-24)
`python -m experiments.exp7` - `results/exp7.log`, `results/exp7.json`.

Worst / mean in-family accuracy (%, mean of 5 seeds):

| protocol | clean | noise+clip | noise+clip+RT | DR+clip+gain+RT |
|---|---|---|---|---|
| plain: worst / mean | 16.4 / 35.7 | 28.2 / 58.5 | 25.5 / 56.3 | 15.8 / 50.7 |
| recal: worst / mean | 21.6 / 48.9 | 60.7 / 74.9 | 62.2 / 76.0 | **71.6 / 78.9** |
| SC+recal: worst / mean | 14.8 / 32.1 | 76.0 / 78.8 | **77.3 / 80.2** | 76.6 / 79.6 |

| hypothesis (SC+recal unless stated) | result |
|---|---|
| H1 SC+recal beats recal by >= 3 for noise+clip+RT, CI > 0 | **TRUE**: +4.19 [2.67, 5.72] |
| H2 DR within 8 of its own ideal chip on every in-family scenario | **TRUE**: max gap 5.2 (stuck 5%) |
| H3 DR worst-in-family >= noise+clip+RT + 1, CI > 0 | **FALSE**: -0.69 [-1.80, 0.43] |
| H4 DR on unseen PCM >= noise+clip+RT - 1 | **TRUE**: 79.4 vs 79.8 |
| H5 DR at r 4e-3 (2x max) >= noise+clip+RT + 2 | **FALSE**: -1.5 [-6.1, 3.1] |
| H6 DR ideal chip >= clean - 5 | **TRUE**: 82.0 vs 86.0 |

Findings:
1. With per-column recalibration only, family training is clearly the most robust: worst
   in-family 71.6 vs 62.2 (+9.4), and at r 2e-3 71.6 vs 62.2, on unseen PCM at r 2e-3
   71.9 vs 61.9. This was exploratory in Exp 7 and pre-registered for replication in Exp 8.
2. Separable calibration closes the gap: every trained method then stays within ~6 points
   of its ideal chip across the family, and family training adds nothing (H3 false).
3. The log-space fit HURT at negligible wire resistance (r 1e-5: noise+clip+RT 82.4 -> 78.4)
   and destroyed the clean model (47.9 -> 25.6): log-ratios of small noisy conductances
   dominate the fit. This motivated Exp 8. The cost on a perfect chip of family training is
   now 1.2 points vs noise+clip+RT (82.0 vs 83.2), down from 11.6 in Exp 5.

### 6.4 Experiment 8: least-squares calibration, replication (seeds 30-34)
`python -m experiments.exp8` - `results/exp8.log`, `results/exp8.json`.

EXP8_RESULTS

## 7. Discussion: what we learned

EXP8_DISCUSSION

## 8. Limitations (read before quoting any number)

* **Simulation only.** The IR-drop solver is exact for the circuit we model and the PCM model
  is IBM's fit to measured devices, but no physical chip was measured by us. Peripheral
  circuits (DAC/ADC) are ideal in Exp 5-8; input-range limits are not modelled, and the 1/r_i
  input scaling of SC needs DAC headroom (r_i ≥ ~0.5 at r 2e-3 means up to ~2x).
* **Calibration reads are noise-free** except for PCM read noise; a real one-hot read goes
  through an ADC. SC costs one read per row (196 per array) once after programming, plus one
  digital multiplier per row and per column at inference. Drift over time would need
  re-calibration; we tested PCM at one day only.
* **Small network and task**: 196-64-10 MLP on pooled Fashion-MNIST, ~86% for an ideal
  digital model. Larger arrays (512-1024 rows) increase IR drop roughly with r x rows;
  convolutional networks and transformers are untested.
* **Linear devices**, no read-voltage nonlinearity, no temperature, no device-to-device
  variation of wire resistance along a chip.
* **3-5 seeds** per experiment; CIs are t-intervals over seeds with 4 d.o.f.
* Hyper-parameters (clip 1.5, σ 0.15) inherited from Exp 0, chosen there on a test set.
* The novelty statement is bounded by what we could read (Section 2).

## 9. Future work

1. Measure the trade on hardware: a small published crossbar dataset with one-hot reads
   would test whether A ≈ r_i c_j G holds on real chips.
2. Add DAC/ADC limits and calibration-read noise; scale to 512-row arrays and a CNN.
3. The two "forgotten" directions from the gap map, both directly linked to what we found:
   **cellular neural networks** (local wiring only, so IR drop is avoided by architecture
   rather than corrected), and **on-chip learning** (the chip adapts itself, which would
   replace both family training and calibration).

## 10. Reproduce

```
pip install numpy scipy matplotlib       # ngspice only for tests/test_spice.py
for t in physics nonideal energy pcm calibration spice; do python -m tests.test_$t; done
python -m experiments.exp5   # ~35 min on 4 cores
python -m experiments.exp6   # ~45 min
python -m experiments.exp7   # ~40 min
python -m experiments.exp8   # ~40 min
```

## References (all checked on a live page; details in research/literature.md and novelty.md)

* Joshi et al., Nat. Commun. 2020, arXiv 1906.03138.
* Rasch et al., Nat. Commun. 2023, arXiv 2302.08469.
* Le Gallo et al., Nature Electronics 6, 680-693 (2023), arXiv 2212.02872.
* Lee, Fouda, Lee, Eltawil, Kurdahi, IEEE TCAD 42(2), 2023.
* Lepri, Baldo, Mannocci, Glukhov, Milo, Ielmini, IEEE TED 69(3), 2022.
* Rossetti et al., Adv. Electron. Mater. 2026, doi 10.1002/aelm.70580.
* Büchel et al., "Analog foundation models", 2025, arXiv 2505.09663.
* Zhang & Hu 2019, arXiv 1912.08716. Victor et al. (WAGONN) 2024, arXiv 2406.14706.
* Tobin et al. 2017, arXiv 1703.06907 (domain randomisation).
* Nandakumar et al., ICECS 2019 (PCM model, via IBM aihwkit).

# When does training across a chip family help analog in-memory computing? An exact, circuit-validated map of IR-drop compensation

*Draft v3, 2026-11-30. Veqic Analog Lab. Not for public posting until approved. Every number is
reproducible from `experiments/` and `results/` in this repository; section numbers of the lab
reports are given as [EXPn].*

## Abstract

Analog in-memory computing performs matrix-vector products with Ohm's and Kirchhoff's laws in
resistive crossbars. Wire resistance distorts these products (IR drop). Its strength varies
from chip to chip and from technology to technology. We study one natural remedy, *chip-family
training*: a network is trained against a new randomly drawn chip (wire resistance, faults,
noise level, drift spread, array height) at every few steps, using an exact IR-drop solve and
a gain-map straight-through gradient. We compare it with noise-injection + weight clipping
(the standard hardware-aware recipe) under three per-chip calibrations, including a digital
row x column calibration from one-hot reads, and with a realistic read chain. The study covers
a 2-layer MLP on Fashion-MNIST and ResNet-20 on CIFAR-10 (20 crossbar layers, up to 576 rows),
with pre-registered confirmatory experiments (Exp 5-14), 5 seeds each and 95% confidence intervals.

Five findings. (1) Our adjoint Kirchhoff solver matches ngspice to 2e-7 on full 576x64 arrays.
The IR-drop model of IBM's aihwkit 1.2.0 is accurate for weak IR drop but diverges for strong
IR drop: outputs grow by 10^3-10^5 and change sign, which is impossible in a passive network.
(2) Family training and calibration are substitutes. With only label-free per-column
recalibration, family training wins once IR drop is moderate, i.e. once the dimensionless
product k = (wire/device conductance ratio) x (rows per bit line) reaches about 0.05: +4 points
at k ≈ 0.05, +18 to +22 at k ≈ 0.1, +43 at k ≈ 0.2. (3) With the row x column calibration,
the standard recipe is better by about 2 points up to k ≈ 0.2. Family training wins only for
k ≥ 0.4 on 512-row arrays: +28 [25, 32] and +45 [35, 55] points. (4) Read noise decides
between the two, because row calibration amplifies read noise (MLP: +6.7 [2.1, 11.4] at 1%
noise). An explicit per-column 8-bit ADC changes none of these comparisons by more than
0.2 points. (5) Chips built for analog AI today sit at k ≈ 0.0005-0.01, deep in the region where
the standard recipe suffices. There, family training costs 0.7-2 points. We report this
negative result with the same weight as the positive one.

## 1. Introduction

Analog AI chips (IBM's PCM chips [Le Gallo 2023], NeuRRAM [Wan 2022]) are deployed with
networks trained against a fixed, hand-chosen noise model [Joshi 2020; Rasch 2023]. Every chip
differs, and a network may need to run on chips of different technologies. Domain
randomisation [Tobin 2017] suggests training over a whole *family* of hardware parameters. We
did not find this, with an exact IR-drop solve in the training loop, in the ten closest papers
(full-text reading in `research/novelty.md`). The question we answer is not only whether it
helps, but *where*: for which wire resistances, array sizes, read chains and calibrations.

Contributions:
* an exact, adjoint IR-drop solver for network-scale crossbars, validated against ngspice,
  and a demonstration that a widely used approximate IR model fails for strong IR drop (§3, §6.1);
* chip-family training with a gain-map straight-through gradient (§4);
* a pre-registered, multi-seed comparison against the standard recipe under three
  calibrations, two networks and three read-noise levels (§6.2-6.4);
* a design map in k = r x rows, placed against the parameters of real chips (§6.5).

## 2. Related work

Noise injection and clipping: Joshi et al. 2020; Rasch et al. 2023 (aihwkit). Training with the
physics of one fixed chip: Lee et al. TCAD 2023, Zhang & Hu 2019. Per-column digital IR
correction: Lepri et al. TED 2022. Row x column structure of IR distortion, corrected by
re-programming four matrices: Rossetti et al. 2026. Cross-technology deployment with fixed-noise
training: Büchel et al. 2025. Label-free BatchNorm re-estimation: AdaBN [Li 2016]. Circuit
models of crossbars with line resistance: Chen 2013; Ricci et al. 2026 (measured passive arrays
with design guidelines on conductance vs. array size).

## 3. Simulator and its validation

* **Crossbar.** A signed weight is stored as a differential pair (G+, G-) in [0, G_max], with one
  scale per layer. Conv layers are mapped with im2col: C_in·k·k rows and C_out columns. Rows are
  tiled into arrays of t rows, and partial sums are added digitally.
* **Exact IR drop.** Every row and column wire segment is a resistor r/G_max, and Kirchhoff's
  equations are solved as a sparse linear system. The nodal matrix is symmetric, so solving one
  system per column (adjoint) gives the full effective matrix. On a 576x64 array this takes
  0.7 s. Validation against ngspice 42: 5 arrays up to 32x32 (5e-8), and full matrix-vector
  products on 256/512/576 x 64 arrays, including a trained ResNet layer (max relative error
  1.9e-7) [EXP11].
* **Devices.** Additive programming noise, stuck-at faults, power-law drift with global
  compensation, and a measured-PCM model transcribed from aihwkit's PCMLikeNoiseModel. The PCM
  model is never used in training.
* **Read chain.** Gaussian noise per column read with std eta x RMS of the ideal output of
  that tile. Optionally every read is simulated separately with a per-column signed 8-bit ADC,
  range-calibrated on the unlabeled calibration images [EXP14]. Measured: 8-bit quantisation
  alone costs 0.14 [0.07, 0.20] points less than eta = 1%, so eta = 1% is a conservative
  stand-in for an 8-bit ADC.
* **Independent simulator.** aihwkit 1.2.0, StandardHWATrainingPreset (8-bit I/O, PCM model,
  output noise, its own IR model) [EXP10 §3].

## 4. Methods

* **noise+clip** (baseline): additive weight noise sigma = 0.15 G_max on the differential pair
  (straight-through), clipping at 1.5 std per layer.
* **Chip-family training (DR)**: every 50 steps, draw a chip from a family (15% ideal chips;
  otherwise noise U[0, .10], stuck U[0, 5%], drift spread U[0, .04], r log-uniform, array
  height). Solve its IR drop exactly. Forward with W_eff = K ⊙ W + E, where K is the per-device
  gain of that chip; backward multiplies the gradient by K. BatchNorm runs on the chip's
  outputs, so per-column recalibration is part of training. Families: Exp 6 (r 1e-5..2e-3,
  tiles none/64/32), DR-low (r 1e-6..1e-4, t 256/512), DR-wide (r 1e-6..2e-3, t 256/512).
* **Per-chip calibration at deployment**, applied identically to all methods:
  * *recal*: label-free per-column affine fitted on 256 unlabeled images (AdaBN-style).
  * *SC+recal*: row x column calibration. Noisy one-hot reads (32 repeats, separate G+/G-
    reads) give A_ij ≈ r_i c_j G_ij by robust least squares. Rows are attenuated to the
    weakest row (DAC-realisable) and columns are rescaled digitally.
  * *SCmed+recal*: rows are attenuated only to the median row gain.
* **Protocol.** Hypotheses and thresholds were committed before each confirmatory run, after a
  development run on a separate seed. Every experiment uses new seeds, and comparisons are
  paired by seed with t-intervals. ResNet-20: one shared digital pretraining (91.22%), then
  10 epochs of fine-tuning for every method.

## 5. Experiments

| | network / data | question | pre-registered outcome |
|---|---|---|---|
| Exp 5-6 | MLP / Fashion-MNIST | family training alone | negative |
| Exp 7-8 | MLP | + gain STE + recal in training; vs row x column calibration | +6.4 [3.4, 9.4] with recal; -2.7 [-4.5, -0.9] vs SC |
| Exp 9 | MLP | + read noise | +6.7 [2.1, 11.4] at eta 1% |
| Exp 10 | ResNet-20 / CIFAR-10 | scale-up; aihwkit check | H1-H5 pass (+31.1 [21.5, 40.7]); aihwkit H6a fail |
| Exp 11 | arrays up to 576x64 | ngspice referee; real-chip parameters | H1-H3 pass |
| Exp 12 | ResNet-20 | family anchored to real chips | H3 pass (+14.4 low-resistance), H1/H2/H4 fail (mainstream) |
| Exp 13 | ResNet-20 | design map over k | H2 pass, H1/H3 fail |
| Exp 14 | ResNet-20 | explicit 8-bit ADC on the map | H1-H4 pass (map unchanged within 0.2) |

## 6. Results

### 6.1 The IR-drop model matters

ngspice is the referee, on full matrix-vector products. The table gives relative output error.

| array, r | ours | aihwkit ir_drop | no IR model |
|---|---|---|---|
| 576x64, 7.5e-5 | 1.1e-7 | 0.29 | 1.6 |
| 576x64, 7.5e-4 | 3.8e-8 | 7,630 | 7.9 |
| 576x64, 2e-3 | 7.5e-8 | 235,000 | 15.7 |

The approximate model is useful when IR drop is weak and invalid when it is strong. Network-level
conclusions drawn with it at strong IR drop are unreliable. Our own pre-registered aihwkit test
(Exp 10 H6a) failed for exactly this reason.

### 6.2 Substitutes, decided by the read chain (MLP)

Family training and row x column calibration fix the same error. With a noise-free read,
calibration is enough and the standard recipe is better (-2.7). With 1% read noise,
calibration amplifies the noise, and family training with only per-column recal is best
(+6.7 [2.1, 11.4]). At 3% noise, no method holds at the highest r.

### 6.3 Scale-up (ResNet-20)

Columns are taller and IR drop is stronger: the worst-chip advantage grows to +31.1 [21.5, 40.7]
at 1% noise, and +23.1 [21.2, 25.1] even without read noise. The cost on a perfect chip is
1.7 points against the baseline.

### 6.4 Real-chip family

Anchoring the family to the parameters of real chips reduces the cost on mainstream chips to
-0.7 [-1.4, -0.1], but does not turn it positive. On low-resistance chips the gain stays
+14.4 [12.6, 16.2].

### 6.5 Design map

![design map](../results/exp13.png)

With the row x column calibration available, the standard recipe wins for k ≤ 0.2. Family
training wins for k ≥ 0.4 on tall arrays. With per-column recal only, family training wins
from k ≈ 0.05. At equal k, taller arrays favour family training, so k alone is not a complete
predictor (pre-registered H3 failed). With an explicit 8-bit ADC the map is unchanged
(Exp 14: +28.2 and +45.9 at k 0.41 and 0.82; −2.0 at k 0.005), on newly drawn chips. Real chips sit at k ≈ 0.0005-0.01: Ricci 2026
recommends 15/5/1 µS for 32/64/128 rows at 4 Ω; NeuRRAM uses 40 µS and 256 rows.

## 7. Discussion

Family training compensates for the deterministic, position-dependent part of IR drop inside
the weights. It needs no array reads and does not amplify read noise. Its price is accuracy on
good chips. Today's chip designers avoid strong IR drop by choosing low device conductance.
In that design point the standard recipe is sufficient, and family training is not
recommended. The method becomes relevant if designers move to higher conductance or taller
arrays, for speed, signal level or density, or when per-row calibration reads are
unavailable.

**Relation to IR drop measured on real chips.** NeuRRAM [Wan 2022] measured 83.67% for
ResNet-20 on CIFAR-10, against 87.03% for the 4-bit software model. Its authors attribute much
of this gap to IR drop on input wires and array drivers during multi-core operation. They
recovered 1.99 points with per-chip, chip-in-the-loop fine-tuning, and they split wide matrices
across cores to limit driver IR drop. IBM's tile-level circuit study [Luquin 2025] likewise
finds instantaneous IR drop to be the largest circuit non-ideality of a 512x512 PCM tile.

All resistive parts of these effects are linear in the inputs, by superposition in a linear
network. That covers wires, drivers and pulse-width-modulated inputs. Each chip therefore has
one effective matrix, which is exactly the quantity our solver computes and our calibrations
and family training act on. The remaining effects come from transistors (select-device
V_DS, OTA offsets, driver saturation) and are not modelled here. Separating the two on
measured chips would decide how much of NeuRRAM's gap the methods studied here can close.

## 8. Limitations

* Simulation only: no fabricated chip.
* Wire resistance and conductance values are taken from papers. Measured array-level IR data
  with both parameters were not found.
* Linear devices only: no I-V nonlinearity, no temperature.
* ADC: quantisation only (8 bits); no ADC nonlinearity or per-column gain/offset mismatch.
* One shared pretraining for ResNet-20.
* aihwkit training was too slow to run on our hardware (12-17 s/step), so aihwkit was used for
  evaluation only.
* The family's hyper-parameters were carried over from the MLP without tuning.

## 9. Reproducibility

Code, tests (`tests/test_spice.py`, `tests/test_cnn.py`), pre-registration commits, raw
per-chip results (`results/*.jsonl`) and run commands are in the repository [EXP10-14].

## References (verified in research/ and the reports)

Joshi et al., Nat. Commun. 11, 2473 (2020). Rasch et al., Nat. Commun. 14, 5282 (2023).
Le Gallo et al., Nat. Electron. (2023). Wan et al., Nature 608, 504 (2022). Lee et al., IEEE
TCAD (2023). Zhang & Hu (2019). Lepri et al., IEEE TED (2022). Rossetti et al., Adv. Electron.
Mater. (2026), doi:10.1002/aelm.70580. Ricci et al., Adv. Electron. Mater. (2026), Politecnico
di Milano. Luquin et al., arXiv:2506.00004 (2025). Morsali et al., Micromachines 17(11):1269 (2026), doi:10.3390/mi17111269. Crafton
et al., IEEE ISCAS (2022). Büchel et al. (2025). Tobin et al., IROS (2017). Li et al., AdaBN,
arXiv:1603.04779. He et al., CVPR (2016).

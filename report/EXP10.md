# Experiment 10: does chip-family training scale to ResNet-20 on CIFAR-10?

Veqic Analog Lab, 2026-11-30. Simulation study. Every number comes from a script in
`experiments/` and a file in `results/`; commands at the end. Arabic summary:
[SUMMARY10_ar.md](SUMMARY10_ar.md). Earlier experiments: [REPORT.md](REPORT.md).

## Summary

Exp 5-9 used a 2-layer MLP (one 196x64 crossbar layer) on Fashion-MNIST. Here the same
chip family, scenarios, device chain, read-noise model and calibration protocols are applied,
unchanged, to a ResNet-20 (0.27 M weights, 20 crossbar layers, up to 576 rows per layer) on
CIFAR-10, with 5 new seeds, 3 chips per seed and scenario, and seven hypotheses written down
before any confirmatory evaluation (commit `23285c2`). A second, independent simulator, IBM
aihwkit 1.2.0, was used to score the same networks.

* **In our simulator, all five pre-registered hypotheses pass, with larger margins than on the
  small network.** Worst chip of the family, realistic read noise (eta = 1%): ours 44.4% vs
  the noise-injection baseline 13.3% with its best calibration, **+31.1 points, 95% CI
  [21.5, 40.7]** (Exp 9, small net: +6.7 [2.1, 11.4]). Unlike the small network, ours also
  wins without read noise and with the full row x column calibration: +23.1 [21.2, 25.1].
  Unseen measured-PCM device model: +17.7 [15.6, 19.9]. Cost on a perfect chip: 88.9% vs
  90.6% (baseline) and 91.4% (digital).
* **In aihwkit, the advantage does not appear (pre-registered H6a FAILS).** With aihwkit's
  PCM model, 8-bit converters and its IR-drop model, ours is 2.7 points *below* the baseline
  at r 7.5e-4 (CI [-3.8, -1.5]) and 1.6 below with no IR drop.
* **Why the two disagree (exploratory, after the fact).** Not the array height: tiling our
  simulator to aihwkit's 512 rows keeps the gap (+53.6 [51.6, 55.6] recal-only). The two
  IR-drop models themselves disagree: on one 576x64 array at r 7.5e-4 our ngspice-validated
  Kirchhoff solver gives an 89% output error, aihwkit's approximation gives 89,000% (outputs
  blow up), at r 7.5e-5 they roughly agree (61% vs 75%). So aihwkit's IR model is outside its
  valid range exactly where our method's advantage lives, and its network-level numbers at
  r >= 7.5e-4 cannot settle the question either way.
* **Where the advantage is real and where it is not (in our simulator).** It comes from chips
  with strong IR drop on tall arrays (r >= 7.5e-4 with 512-576-row bit lines) and from 5% stuck
  devices. With short tiles (256 or 64 rows) and the row x column calibration the baseline is
  equal or better (256 rows, eta 1%: best 84.2 vs ours 83.6; 64 rows: 88.2 vs 84.1). On the worst
  chips (r 2e-3, untiled) no method is usable: 44% is far from 91%.

Main finding: **the result of Exp 9 holds, and grows, on a 10x deeper network, in the
simulator it was designed in; it is not confirmed by an independent simulator whose IR-drop
model is not valid at these wire resistances. The next decisive step is a check against
measured IR drop on a real array, or against ngspice at network scale.**

## 1. What was run

| item | setting |
|---|---|
| network | ResNet-20 (He et al. 2016, CIFAR version, option-A shortcuts without weights): 19 convolutions + the classifier = 20 analog layers; BatchNorm, ReLU, adds, pooling digital |
| crossbar mapping | im2col: conv (C_out, C_in, 3, 3) -> matrix of C_in*9 rows x C_out columns; differential G+/G- pairs; one weight scale per layer; rows tiled in (C_in, k, k) order |
| data | CIFAR-10, official archive, MD5 checked (c58f3010...) against the author's page |
| digital pretraining | 60 epochs, SGD 0.1 cosine, wd 5e-4, seed 0: **91.22%** test (He et al. report 91.25%) |
| fine-tuning | every method starts from that network: 10 epochs, SGD 0.01 cosine, batch 128, standard augmentation; seeds 50-54 |
| methods | clean; noise+clip (sigma 0.15, clip 1.5 std; Joshi et al. 2020, the strongest baseline of Exp 9); DR+clip+gain (ours: new random chip from the Exp 6 family every 50 steps, exact IR solve, gain-map straight-through) |
| recal in training | BatchNorm in training mode on the chip's outputs = per-column affine fitted on the current chip (the CNN form of Exp 7's "RT"), for all methods |
| chips | 12 scenarios (Exp 6 in-family list, measured-PCM model after 1 day at 4 wire resistances, r 4e-3) x 3 chips x 5 seeds x 3 methods = 540 chips, each read at eta 0 / 1% / 3% under 3 calibration protocols |
| calibration | recal (label-free per-column affine on 256 unlabeled images = AdaBN + classifier affine); SC+recal; SCmed+recal (Exp 9 definitions, from noisy one-hot reads) |
| test set | 2000 fixed test images per chip (same images for every method) |
| statistics | paired by seed, two-sided 95% t-intervals, 4 d.o.f. |

New code is checked against the code earlier experiments validated (`python -m tests.test_cnn`,
5 tests): the adjoint IR solver equals the ngspice-validated one to 1e-15; the training chip
equals `chip_weights_and_gain`; the folded calibrated layer equals Exp 9's per-tile ChipLayer
(exactly at eta 0, same noise variance at eta > 0); a chip convolution equals explicit im2col
products; an ideal chip reproduces the digital network.

## 2. Results in our simulator (seed means, %)

Worst in-family accuracy (minimum over the 7 in-family scenarios, then mean over seeds):

| read noise eta | clean (best protocol) | noise+clip (best protocol) | ours, recal only | ours (best protocol) |
|---|---|---|---|---|
| 0 | 17.1 (SC) | 37.5 (SCmed) | 56.0 | 60.6 (SCmed) |
| 1% | 15.6 (SCmed) | 13.3 (recal) | **44.4** | 44.4 (recal) |
| 3% | 12.8 (SCmed) | 11.4 (recal) | 15.1 | 15.1 (recal) |

Per scenario, eta = 1%, recal only (baseline's SCmed+recal in brackets where it is higher):

| scenario | clean | noise+clip | ours |
|---|---|---|---|
| ideal chip | 91.3 | 90.6 | 88.8 |
| r 1e-5 (PCM-like) | 65.5 | 88.9 (89.2) | 87.5 |
| r 6.7e-5 (Zhang & Hu) | 63.8 | 82.8 (88.7) | 87.0 |
| r 7.5e-4 (aihwkit value) | 26.1 | 17.6 (31.4) | **74.4** |
| r 2e-3 (Lee, high) | 14.0 | 13.3 | **44.4** |
| stuck 5% (r 7.5e-4) | 12.4 | 16.2 (26.5) | **70.3** |
| tiles 64 @ r 2e-3 | 64.9 | 83.7 (88.2) | 84.1 |
| PCM 1 day, r 1e-5 * | 54.7 | 89.2 (89.4) | 87.7 |
| PCM 1 day, r 6.7e-5 * | 51.3 | 82.9 (88.7) | 87.1 |
| PCM 1 day, r 7.5e-4 * | 23.4 | 17.1 (33.5) | **75.1** |
| PCM 1 day, r 2e-3 * | 14.1 | 13.4 | **45.4** |
| r 4e-3 (2x family max) * | 11.8 | 12.1 | 16.2 |

\* outside the training family. The "clean" network loses ~25 points even at r 1e-5 because
BASE contains 5% programming noise and 1% stuck devices; it is reported for reference only.

Pre-registered hypotheses (text in `experiments/exp10.py`, `HYPOTHESES`):

| | prediction | measured | verdict |
|---|---|---|---|
| H1 | eta 1%: ours (recal) - baseline (best protocol), worst in-family, >= +5 and CI > 0 | +31.1 [21.5, 40.7] | **pass** |
| H2 | eta 0, both with best protocol: difference > 0, CI > 0 (small net: -2.7) | +23.1 [21.2, 25.1] | **pass** |
| H3 | perfect chip: ours >= clean - 4 and >= baseline - 3 | 88.9 vs 91.4 / 90.6 | **pass** |
| H4 | 4 unseen PCM scenarios, eta 1%: ours - baseline (best) >= +5, CI > 0 | +17.7 [15.6, 19.9] | **pass** |
| H5 | advantage (recal only) shrinks with noise | +41.9 > +31.1 > +3.7 | **pass** |
| H6a | aihwkit r 7.5e-4: ours - baseline > 0, CI > 0 (dev run pointed the other way) | -2.7 [-3.8, -1.5] | **FAIL** |
| H6b | aihwkit no IR drop: ours >= baseline - 3 | -1.6 [-2.8, -0.5] | **pass** |

## 3. Independent simulator: IBM aihwkit (part B)

aihwkit's StandardHWATrainingPreset inference chain (Rasch et al. 2023): columnwise weight
mapping, tiles <= 512 rows, PCMLikeNoiseModel read after 1 day with global drift
compensation, 8-bit DAC/ADC, output noise 4%, PCM read noise on every MVM, its own input-
dependent IR-drop model with wire/device conductance ratio 1/r; input ranges calibrated with
aihwkit's own `calibrate_input_ranges`; the same label-free recal. 2 chips x 5 seeds.

| setting | clean | noise+clip | ours | ours - noise+clip |
|---|---|---|---|---|
| no IR drop | 87.8 | 89.9 | 88.3 | -1.6 [-2.8, -0.5] |
| r 7.5e-4 | 87.4 | 87.0 | 84.3 | -2.7 [-3.8, -1.5] |
| r 2e-3 | 61.0 | 8.9 | 9.1 | +0.2 [-0.7, 1.2] |

Not run: training inside aihwkit. Measured on this machine (4 CPU cores, no GPU) its HWA
training takes 12-17 s per step with the C++ tiles and 5.3 s with the torch tiles (which do not
support its weight-noise type), i.e. 20-70 h per fine-tuning run. So aihwkit is used here as an
independent *evaluator*, not as a trainer.

## 4. Why the simulators disagree (exploratory, added after the results)

1. **Array height is not the reason.** Our simulator with the 576-row layers split into tiles
   of 512 rows (aihwkit's size) at r 7.5e-4, eta 1%: baseline 21.6 (recal) / 51.4 (SCmed),
   ours 75.2 / 58.3; difference recal-only +53.6 [51.6, 55.6]. With 256-row tiles: baseline
   40.2 / 84.2 (SC), ours 70.9 / 83.6 (SCmed); with the best calibration each, the two are
   within a point (84.2 vs 83.6; same protocol SCmed: +0.9 [-0.1, 1.8]). (`results/exp10_explore.jsonl`)
2. **The IR-drop models disagree.** One array, same conductances (uniform 0-0.5 g_max), 200
   random inputs, aihwkit with every other effect switched off (`results/exp10_irmodel_check.json`):

| array, r | aihwkit relative output error | ours (exact Kirchhoff, ngspice-validated) |
|---|---|---|
| 144x16, 7.5e-5 | 0.06 | 0.12 |
| 144x16, 7.5e-4 | 0.38 | 0.53 |
| 144x16, 2e-3 | 2.87 | 0.70 |
| 576x64, 7.5e-5 | 0.75 | 0.61 |
| 576x64, 7.5e-4 | 894 | 0.89 |
| 576x64, 2e-3 | 13,847 | 0.94 |

   An error above 1 means the output grew instead of shrinking: physically impossible for a
   passive resistor network, where IR drop can only lower the currents. aihwkit's model is a
   first-order approximation; at strong drop it diverges. Our solver solves Kirchhoff's
   equations exactly and matches ngspice to 5e-8. In the network setting aihwkit's ir_drop
   is applied after its own input/weight normalisation, so the effective drop there is not the
   same as in this raw test; we did not trace that code path further. **What we can say:** the
   two models agree at small r and diverge at large r; the regime where our method wins is the
   regime where aihwkit's IR model is not physical. **What we cannot say:** that real chips
   behave like our model at these r; that needs measured data.

## 5. Discussion

* On the larger network the IR-drop problem is much worse: a 576-row bit line at r 7.5e-4
  leaves the baseline at 17-31% even with calibration under 1% read noise, where the small
  network still worked. Family training keeps 74%. That is the reason the advantage grew from
  +6.7 to +31.1, and it is why H2 flipped sign compared with the small network.
* The advantage is a substitute for good hardware and good calibration, not an addition to
  them (consistent with Exp 7-9): with short tiles and row x column calibration the baseline is
  as good or better. Its value is for chips where tiling is not available (area, ADC count) or
  where calibration reads are too noisy.
* The cost on good chips is 1.7 points vs the baseline (88.9 vs 90.6) and 2.5 vs digital.
* The independent simulator neither confirms nor clearly refutes the claim: its no-IR-drop
  number shows the method costs ~1.6 points there (same as in ours); at IR drop its physics
  is not trustworthy. This is the single most important open point.

## 6. Limitations

* Simulation only. Wire-resistance values are taken from papers, not from a measured array.
* One digital pretraining run shared by all seeds: seeds vary fine-tuning, chips and noise,
  not the pretrained network.
* 2000 test images and 3 chips per (seed, scenario); worst-case statistics over 7 scenarios.
* The read-noise model is Gaussian per column read; no DAC/ADC quantisation in our simulator
  (aihwkit part has 8-bit I/O). No temperature, no device non-linearity (I-V), no sneak paths
  beyond the linear network.
* aihwkit networks were not trained in aihwkit (cost); its own HWA recipe might do better on its
  own simulator.
* The family's hyper-parameters (ranges, sigma 0.15, clip 1.5) were carried over from the small
  network without tuning; neither method was tuned for ResNet.
* Section 4 is exploratory: decided after seeing the confirmatory results.

## 7. Reproduce

```
pip install torch torchvision scipy matplotlib aihwkit==1.2.0 tqdm
python -m tests.test_cnn                    # 5 checks against validated code
python -m experiments.exp10 pretrain        # ~1 h on 4 cores
python -m experiments.exp10 train           # ~3 h
python -m experiments.exp10 eval            # ~3.5 h -> results/exp10_eval.jsonl
python -m experiments.exp10_aihwkit         # ~1.5 h -> results/exp10_aihwkit.jsonl
python -m experiments.exp10 judge           # -> results/exp10.json
python -m experiments.exp10 explore         # exploratory tiling check
python -m experiments.exp10_irmodel_check   # exploratory IR-model check
python -m experiments.plot_exp10            # -> results/exp10.png
```
The digital pretrained network is in `results/exp10_pretrained.pt` (seed 0, 91.22%).

## References

He, Zhang, Ren, Sun, "Deep residual learning for image recognition", CVPR 2016 (ResNet-20:
91.25% on CIFAR-10). Joshi et al., Nat. Commun. 11, 2473 (2020). Rasch et al., "Hardware-aware
training for large-scale and diverse deep learning inference workloads using in-memory
computing-based accelerators", Nat. Commun. 14, 5282 (2023), arXiv 2302.08469 (cited in
aihwkit's StandardHWATrainingPreset docstring). aihwkit 1.2.0 source (presets/inference.py,
parameters/io.py), read 2026-11-29. Li et al., AdaBN, arXiv 1603.04779 (2016). Wire-resistance
sources as in REPORT.md section 3.

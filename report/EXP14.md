# Experiment 14: does the design map survive a real 8-bit ADC?

Veqic Analog Lab, 2026-11-30. Follows [EXP13.md](EXP13.md). Script: `experiments/exp14.py`
(hypotheses committed in 248297b before any evaluation); data: `results/exp14_eval.jsonl`,
`exp14.json`, `exp14_eval.log`, `exp14_judge.log`.

## Why
Up to Exp 13 the read chain was an ideal ADC plus Gaussian read noise. The paper claimed that
"eta = 1% ≈ an ideal 8-bit ADC" without testing it. Quantisation is not Gaussian. Under row x
column calibration it also happens *before* the digital column rescaling, so calibration could
amplify it, as it amplifies read noise (Exp 9).

## What was simulated
Every analog column read is now computed explicitly (`cim/cnn.py`, mode `chipq`; equality
with the folded model for an ideal ADC is tested in `tests/test_cnn.py::test_adc_mode`).

* **Reads per tile.** recal uses one read per tile, with G+ − G− subtracted in analog. The SC
  protocols use two reads per tile, G+ and G− separately, with DAC row attenuation.
* **ADC.** Per column, signed and symmetric, 8 bits (255 levels). Full scale is the largest
  |read| on the 256 unlabeled calibration images. The ADC range is calibrated after the
  BatchNorm statistics are re-estimated with an ideal ADC; BatchNorm and the logit affine are
  then re-estimated with the ADC in place.
* **Pairing.** The ideal and 8-bit runs share the chip, the calibration reads and the noise
  seed.
* **Grid.** Five k = r x rows cells, from NeuRRAM-like (k 0.005) to strong IR drop (k 0.82).
  Networks: noise+clip and DR-wide (Exp 12), seeds 50-54, 3 new chips per cell, 2000 test
  images.

## Results (eta = 1%, best protocol per method, paired 95% CI over 5 seeds)

| cell | k | d, ideal ADC | d, 8-bit ADC | d(8-bit) − d(ideal) | noise+clip / DR, 8-bit |
|---|---|---|---|---|---|
| r 2e-5 t256 | 0.005 | −2.0 [−2.7, −1.2] | −2.0 [−2.7, −1.4] | −0.07 | 89.2 / 87.2 |
| r 2e-4 t256 | 0.051 | −1.7 [−2.2, −1.2] | −1.7 [−2.0, −1.3] | +0.05 | 88.4 / 86.8 |
| r 4e-4 t512 | 0.205 | +1.9 [+0.3, +3.5] | +1.8 [+0.6, +3.1] | −0.05 | 80.0 / 81.9 |
| r 8e-4 t512 | 0.41 | +28.1 [+26.4, +29.9] | +28.2 [+26.5, +29.9] | +0.05 | 45.6 / 73.8 |
| r 1.6e-3 t512 | 0.82 | +45.7 [+35.5, +56.0] | +45.9 [+36.7, +55.1] | +0.17 | 14.8 / 60.8 |

d = DR-wide − noise+clip.

**Cost of the 8-bit ADC.** For any method, protocol and cell, the ADC changes accuracy by at
most 0.35 points.

**Equivalence check (H4).** For noise+clip with recal, accuracy with an 8-bit ADC and no read
noise, minus accuracy with an ideal ADC and 1% read noise, averaged over the five cells, is
+0.14 [+0.07, +0.20] points.

Pre-registered: **H1 pass, H2 pass, H3 pass, H4 pass.**

## What this means
* **The map holds with a real ADC.** An 8-bit ADC leaves the design map of Exp 13 unchanged,
  to within 0.2 points.
* **The model's read-noise level is the stronger effect.** 1% read noise already costs more
  than 8-bit quantisation. The paper's statement "eta 1% ≈ 8-bit ADC" is therefore
  conservative, and the paper now says so.
* **Exp 13 replicates.** These cells use new chips, and the values match Exp 13 to within
  0.3 points: +28.4 vs +28.1, +45.2 vs +45.7, +1.8 vs +1.9.
* **Limits of this test.** The ADC here is ideal apart from quantisation: no
  differential/integral nonlinearity and no per-column gain or offset mismatch. Bit widths
  below 8 were not tested.

## Decision
This closes the IR-drop line. The paper (draft v2) is wrapped as an honest design map plus the
finding about the IR-drop model, and this line is not extended. The next research line targets
a problem that today's chips actually have. Its literature check is in
`research/next_direction.md`.

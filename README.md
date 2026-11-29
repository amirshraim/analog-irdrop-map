# Veqic Analog Lab — Experiment 0

Simulator of a resistive crossbar (I = G·V, differential G⁺/G⁻ pairs) with programming
noise and ADC quantisation, in pure numpy. Goal: measure how neural nets break under
analog non-idealities, and what makes them survive.

```
python -m tests.test_physics        # 5 physics sanity checks (must pass first)
python -m experiments.exp0          # accuracy vs noise, accuracy vs ADC bits  -> results/
python -m experiments.ablation_clip # noise vs weight-clipping ablation
```

## Results (sklearn digits 8x8, 2-layer MLP, 5 seeds x 40 simulated chips)

| σ (noise / full range) | clean-trained | noise injection | noise + clip k=2.5 | noise + clip k=1.5 |
|---|---|---|---|---|
| 0.00 | 97.6 | 93.7 | 97.9 | 97.7 |
| 0.10 | 80.0 | 91.5 | 96.7 | 97.4 |
| 0.20 | 37.8 | 72.2 | 90.1 | 95.8 |
| 0.30 | 21.2 | 44.5 | 71.3 | 90.1 |

Clip-only (no injected noise), k=2.5: 95.5 @ σ=0.1, 82.6 @ σ=0.2, 59.1 @ σ=0.3.

## What we learned (and what we did NOT)

* Conductance scale is set by max|W| per layer. Clean nets have max|W|/std ≈ 6.1 / 4.6;
  clipping to 1.5σ gives 1.5 / 1.5 → the same absolute noise is ~3–4x smaller relative
  to the signal. This mechanism is consistent with the ablation (clipping alone gives most
  of the gain) but is a measured correlation, not yet an isolated proof.
* The noise model has a systematic bias: a device programmed to G=0 can only err upward
  (clipped at 0), mean error −σ·s/√(2π) per weight. Verified against theory in tests.
* Weight clipping and noise-aware training are KNOWN techniques (e.g. Joshi et al.,
  Nat. Commun. 2020). Nothing here is novel yet — this is a validated baseline.
* Caveats: tiny dataset (digits), small net; clip k was compared on the test set (mild
  selection bias); only programming noise + ADC modelled (no drift, read noise, IR drop,
  stuck faults, DAC); no energy model yet.

## Experiment 1 — where does the strongest baseline break?

New physics (`cim/nonideal.py`, 6 tests in `tests/test_nonideal.py`): stuck-at faults,
power-law conductance drift (with optional global compensation), and wire resistance solved
EXACTLY from Kirchhoff's equations (analytic 1x1 check + hand-written 1x2 KCL check).

```
python -m tests.test_nonideal
python -m experiments.exp1                # results/exp1.png, exp1.json
python -m experiments.diag_ir_mechanism   # why clipping hurts under IR drop
```

Hypotheses written before running: H1 noise+clip handles random effects; H2 it does not
handle the systematic one (wire resistance). Both held; H2 was stronger than expected.

| effect (alone) | clean-trained | noise inj. | noise inj. + clip k=1.5 |
|---|---|---|---|
| stuck faults 10% | 30.8 | 56.4 | **93.1** |
| drift spread ν_std=0.06 (compensated) | 93.4 | 92.5 | 94.5 |
| wire resistance r=0.005 | 91.7 | **92.4** | 50.3 |
| wire resistance r=0.01 | **79.6** | 76.9 | 11.4 |
| combined realistic* | 80.3 | **87.6** | 63.2 |

*σ=0.05, 1% stuck, drift ν_std=0.02 compensated, r=0.005. 5 seeds; ± in results/exp1.json.

### Finding: noise robustness and wire-resistance robustness are in tension
Clipping shrinks max|W| → each weight uses a larger fraction of G_MAX. Measured
(`diag_ir_mechanism.py`): mean conductance 0.125 (clean) vs 0.576 (clipped), 4.6x higher;
at r=0.005 only 22% of the ideal current survives (clean: 51%). More current on a wire =
more IR drop. The best known fix for noise makes the physical-layout problem worse.

### Physics notes
* Wire resistance does NOT only attenuate element-wise: sneak paths give a G=0 cell a
  positive current (0.029 in an all-ones array at r=0.05). What holds (Rayleigh monotonicity)
  is that the TOTAL current per row can only drop. Initial test assumed element-wise; the
  test caught it, the physics was right, my expectation was wrong.
* Compensated drift is nearly harmless here; uncompensated uniform decay barely hurts
  clean/clip nets (argmax is scale-invariant) but costs the noise-trained net 4 points.

### Caveats (read before believing anything)
* r is in units of R_on. For a 64-row array r=0.005 is pessimistic for real devices
  (R_on ~10 kΩ, wire ~1–2 Ω per cell → r~1e-4); IR effects scale roughly with r·N, so these
  numbers are the right ORDER for much larger arrays (~512 rows), not 64. Not verified.
* Tiny net, 8x8 digits; one tile per layer (no tiling); single device model.
* Unexplained: the noise-injection net gets slightly BETTER at r=0.001–0.002 (95.2 vs 93.7
  at r=0). Differences are small vs seed spread; no explanation yet.
* k=1.5 was chosen from Experiment 0's ablation on the test set.

## Experiment 2 — can one method survive both?

```
python -m experiments.exp2        # ~8 min; results/exp2.png, exp2.json, exp2.log
```
Protocol fixed beforehand; L1 strength chosen on a validation split (test untouched);
physics-aware methods trained on the COMBINED hardware (σ=.05, 1% stuck, drift, r=.005)
and evaluated also on hardware they never saw. 5 seeds x 10 chips. Test accuracy %:

| scenario | clean | noise | noise+clip | +L1 | physics | physics+clip |
|---|---|---|---|---|---|---|
| combined (r=.005, trained-on) | 80.3 | 88.8 | 64.1 | 41.3 | 92.0 | **96.6** |
| r=.002 (unseen) | 82.9 | 90.7 | 84.9 | 74.7 | 90.3 | 90.4 |
| r=.01 (unseen) | 72.8 | 80.9 | 28.7 | 19.9 | **89.2** | 77.9 |
| stuck 5% (unseen) | 49.9 | 71.3 | 60.3 | 38.1 | 67.7 | **94.1** |
| combined + tiles of 32 | 82.4 | 90.3 | 89.7 | 69.9 | 85.8 | 69.7 |
| combined + tiles of 16 | 81.6 | 90.0 | **91.7** | 74.9 | 85.4 | 70.8 |
| ideal hardware (digital) | 97.6 | 93.7 | 97.7 | 96.9 | 93.9 | **63.9** |

### What it says
1. **Physics-aware training works on the hardware it was trained for**: physics+clip 96.6±0.2
   vs 64.1 for the old best baseline (+32 points) and 88.8 for the best baseline overall.
   This is in-distribution (same hardware model, new noise draws, test images).
2. **It is co-designed with that hardware, and that is a cost.** physics+clip falls to 63.9 on an
   ideal chip and to ~70 with tiling: the network learned to rely on the specific IR-drop
   pattern. With r x2 (unseen) it drops to 77.9. physics WITHOUT clip is less peaked but the
   most robust across mismatches (89–92 on r changes and tiling).
3. **Tiling alone rescues the old baseline (64 -> 92) with no retraining** — but each tile
   needs its own ADC reads, and ADCs dominate energy. Cost not modelled yet: this is not a
   free win and must not be compared with the others on accuracy only.
4. **Negative result: the L1 conductance penalty hurt** (41.3 vs 64.1; even the smallest λ in
   the grid was worst). The mechanism hypothesis (lower mean G -> less IR drop) did not
   translate into a working method; not understood.

### Caveats
Same as Exp 1 (tiny data, small net, normalised r, one device model). Plus: physics training
uses the evaluation scenario's own hardware model — real chips will not match any simulator
exactly, so (2) is the central risk, not a footnote. No claim of novelty: hardware-aware /
in-situ training exists in the literature; what is ours is the measured tension and tradeoffs.

## Experiment 3 — domain-randomised physics training (DR)

```
python -m experiments.exp3        # ~15 min; results/exp3.png, exp3.json, exp3.log
```
A new random chip is drawn every 5 training steps from a fixed family
(`cim.nonideal.sample_hardware`: 15% ideal chip, else r in [5e-4,1.5e-2] log-uniform,
stuck 0–5%, σ 0–0.10, drift spread 0–0.04, tiles none/32/16). Ranges were fixed before any
result. **Success criterion pre-registered in the script**: accuracy on 'combined' ≥ 92% AND
worst accuracy over all in-range scenarios ≥ 85%. 5 seeds x 10 chips, test accuracy %:

| scenario | noise | noise+clip | physics | physics+clip | DR | **DR+clip** |
|---|---|---|---|---|---|---|
| ideal chip | 93.7 | 97.7 | 93.9 | 63.9 | 92.3 | **96.9** |
| combined | 88.1 | 63.2 | 91.4 | **96.7** | 87.0 | 94.3 |
| r=.002 | 89.9 | 84.3 | 89.7 | 90.5 | 87.0 | **96.3** |
| r=.01 | 80.1 | 28.5 | 88.8 | 78.3 | 83.8 | **88.9** |
| stuck 5% | 69.8 | 59.6 | 67.0 | **94.5** | 67.0 | 91.6 |
| tiles 32 / 16 | 90.0 / 89.4 | 89.3 / 91.4 | 84.9 / 84.4 | 68.8 / 69.0 | 86.6 / 86.0 | **95.6 / 95.3** |
| *worst in-range* | 69.8 | 28.5 | 67.0 | 63.9 | 67.0 | **88.9** |
| *pre-reg success* | no | no | no | no | no | **YES** |
| r=.03 (beyond range) | 10.6 | 10.5 | **64.6** | 13.4 | 37.7 | 22.6 |
| stuck 10% (beyond) | 50.9 | 55.4 | 43.6 | **89.6** | 48.4 | 88.3 |
| σ=.2 (beyond) | 60.6 | 56.0 | 53.1 | **92.0** | 58.3 | 90.2 |
| multiplicative noise (unseen form) | 88.2 | 63.8 | 93.2 | **96.2** | 88.4 | 94.0 |

### What it says
1. **Only DR+clip met the pre-registered criterion** (94.3 on combined, worst in-range 88.9).
   It also recovers the ideal chip (96.9, vs 63.9 for physics+clip) and tiling (95+).
2. **Neither ingredient alone works.** DR without clip: worst in-range 67 (stuck faults
   kill it). Clip without physics-awareness: 28.5 at r=.01 (Exp 1). The combination resolves
   the tension found in Exp 1: clip handles random effects, DR teaches the net the systematic
   IR-drop pattern.
3. **Generality costs peak accuracy**: 94.3 vs 96.7 for the specialist physics+clip on its
   own hardware (-2.4 points).
4. **It does NOT extrapolate in r**: at r=.03 (2x the trained maximum) DR+clip collapses to
   22.6. The trained family must COVER the real hardware, so the real device must be
   characterised. It does handle stuck 10%, σ=.2 and an unseen (multiplicative) noise form
   (88–94), though those are mild extrapolations on effects that clipping already handles.

### Caveats (important)
* Tile sizes 32/16, r=.002/.01 and stuck 5% are INSIDE the training family: those columns are
  interpolation, not generalisation. Honest generalisation evidence = the 'beyond' rows.
* Thresholds (92/85) were set by me before running, but are arbitrary; DR+clip's margin is
  2.3 / 3.9 points. Clip k=1.5 inherited from Exp 0 (chosen on test there: mild bias).
* Everything depends on the fidelity of MY hardware model; sim-to-real gap is unknown.
* Training cost: an exact circuit solve per chip draw; fine for 64x64 tiles, open for large
  arrays. Tiling still costs extra ADC reads (energy not modelled).
* Tiny data/net; 5 seeds; no significance tests beyond seed spread.

## Next
1. Energy model (ADC reads per tile, array size) so accuracy can be traded against energy.
2. Harder data (CIFAR-10) and bigger nets; check whether DR+clip survives.
3. Sim-to-real: build a small physical crossbar, measure r / noise / faults, test the
   prediction directly. This is the experiment that can falsify all of the above.
4. Understand why L1 failed.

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

## Next
1. Method that is robust to BOTH: candidates — physics-aware training through the solver
   (forward uses the real IR-dropped matrix, STE backward), a penalty on total conductance
   alongside clipping, smaller tiles. Compare on the combined scenario.
2. CIFAR-10 / larger nets; 3. energy model incl. ADC and tile size.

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

## Next
1. Add drift, read noise, IR drop; 2. CIFAR-10 / larger nets; 3. energy model incl. ADC;
4. look for a method that beats noise+clip at equal constraints (that would be the contribution).

# Meta-review of ideas 73-83 (2026-12-02, 12:20 UTC)

All eleven failed. Failure types (from META_review_55_72.md): 1 prior art, 2 hardware/proprietary scope,
3 measured gain below gate, 4 unverifiable. New in this batch: type 3 dominates (78, 80, 81, 82, 83),
with gains of 0.8-1.12x against 2x gates, i.e. not near-misses.

What the measurements now establish (our own data, aihwkit PCM model, GPT-2 / Qwen2.5-0.5B, 1 day):
- The analog-digital gap is a persistent, per-chip, zero-mean weight error (programming + random drift
  variability + 1/f), not read noise (76), not the systematic nu(g) part (78), not activation outliers
  after centering (81), not attention softmax bias (82), and it does not grow with context (83).
- Digital parameters cannot absorb it beyond per-column affine calibration (77, 80: gain = domain adaptation).
- Hence only four levers act on it: reprogramming quality (GDP / 49), extra digital compute (57),
  noise-robust training (HWA/AFM), device redundancy (62). Each is owned by IBM or covered by recent
  prior art; our 49 (activation-aware error feedback) was the best measured lever (2.4x vs our GDP sim).

Decision: stop single-trick candidates on the PCM persistent-error problem. Next candidates must come from
a generator that changes the problem, not the trick: (a) a different, measured device class with public
data and a different dominant error, or (b) a workload whose structure changes which error matters.
Each still goes through prior art (last 12 months) -> pre-registered gate -> cheapest decisive test.

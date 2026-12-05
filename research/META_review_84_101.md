# Meta-review of rows 84-101 (2026-12-02, 19:15 UTC)

## What the measure-first (Mutlu-style) phase showed
Rows 90 and 95-101 searched all public MEASURED analog-chip data we could find and characterized it with pre-registered "overlooked behavior" criteria:
- NeuRRAM, 559k cells (row 98). After write-verify, the error is uniform inside the verify band. It is flat in the target, with no row or column structure. The 0.23% failed cells carry about 50% of the weight-error variance.
- NeuRRAM neuron calibration (row 99). The gain spread is removed by per-column affine calibration, which is already the baseline.
- Wang et al. NMI 2019 1T1R in-situ training, 3400 cells x 240 cycles (row 100). Open-loop SET has a persistent per-cell offset. Fixing it gives 1.55x, but only with per-cell calibration storage, and write-verify makes it moot.
- Tsinghua edge-learning repo (row 101). It holds no raw array data.
- 3072-cell crossbar (row 101). VMM error is 1.9% rms with no structure.
- 3072-cell crossbar pulse counts (row 103). The pulse count per cell is mostly random (R2 0.24 from target and layer), with a heavy tail: the top 10% of cells use 30-36% of the pulses.

## Conclusion
On real, write-verified chips, the programming step behaves as designed. Every structured error component we found is either:
- already removed by standard practice (per-column calibration, write-verify), or
- too small or too costly to fix. The failed-cell tail gives at most 1.41x rms if removed entirely, and stuck/failed-cell compensation is a large existing literature.

This agrees with META_review_73_83: the analog-digital gap is a per-chip, zero-mean weight error, and the known levers cover it.

The remaining unknowns are the time-domain behaviors (drift, relaxation, read noise across many reads, temperature) on large arrays. Public data does not contain them. That is exactly what the three data requests (Xia, Wu, Le Gallo; sent ~16:48 UTC) ask for.

## Single next direction
1. While waiting for the requested data, stop searching for new public datasets. The phase is exhausted (8 sources).
2. When any reply arrives, run tools/characterize.py on it first, with the pre-registered criteria from row 96.
3. Until then, the loop continues with first-principles candidates that change the WORKLOAD (not the PCM device trick):
   - Numeric gate (unchanged): at least 2x quantified win against the best published or patented industry method, and a prior-art check over the last 12 months first.

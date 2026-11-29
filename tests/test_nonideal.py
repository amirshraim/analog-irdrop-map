"""Physics checks for wire resistance, stuck faults and drift.
Run:  python -m tests.test_nonideal"""
import numpy as np
from cim.crossbar import effective_weights
from cim.nonideal import NonIdeal, ir_drop_matrix, chip_weights, _array


def test_ir_single_cell_analytic():
    """1x1: driver wire + device + ground wire in series -> I = 1/(2r + 1/G)."""
    for G, r in [(1.0, 0.01), (0.3, 0.05), (0.05, 0.2)]:
        A = ir_drop_matrix(np.array([[G]]), r)[0, 0]
        assert abs(A - 1 / (2 * r + 1 / G)) < 1e-12, (A, G, r)


def test_ir_matches_hand_written_kcl_1x2():
    """1x2 array: write the 4 KCL equations by hand and compare to the solver."""
    G1, G2, r = 0.7, 0.4, 0.03
    g = 1 / r
    # unknowns: r1, r2, c1, c2 ; source = 1 V on the row
    M = np.array([
        [g + g + G1, -g, -G1, 0],
        [-g, g + G2, 0, -G2],
        [-G1, 0, G1 + g, 0],
        [0, -G2, 0, G2 + g]])
    rhs = np.array([g, 0, 0, 0])
    r1, r2, c1, c2 = np.linalg.solve(M, rhs)
    A = ir_drop_matrix(np.array([[G1, G2]]), r)
    assert np.allclose(A, [[g * c1, g * c2]], atol=1e-12)


def test_ir_limits_and_geometry():
    rng = np.random.default_rng(0)
    G = rng.random((16, 12))
    e6 = np.abs(ir_drop_matrix(G, 1e-6) - G).max()
    e8 = np.abs(ir_drop_matrix(G, 1e-8) - G).max()
    assert e8 < 1e-5, "r -> 0 must give G"
    assert 80 < e6 / e8 < 120, "first-order regime: error is linear in r"
    A = ir_drop_matrix(G, 0.02)
    # NOT true element-wise: sneak paths can give a G=0 cell a positive current.
    # What IS a theorem (Rayleigh monotonicity): extra wire resistance can only
    # reduce the TOTAL current a row source delivers.
    assert np.all(A >= 0)
    assert np.all(A.sum(1) <= G.sum(1) + 1e-12), "total current per row can only drop"
    S = np.ones((4, 4)); S[0, 3] = 0.0
    assert ir_drop_matrix(S, 0.05)[0, 3] > 0.01, "sneak path: G=0 cell still conducts"
    U = np.ones((16, 12))                       # uniform array: look at geometry
    R = ir_drop_matrix(U, 0.02) / U
    assert R[0, -1] < R[-1, 0], "far from driver (right) AND far from ground (top) hurts most"
    assert R[-1, 0] == R.max(), "cell next to driver and ground is least attenuated"


def test_stuck_fraction():
    rng = np.random.default_rng(1)
    G = np.full((1000, 1000), 0.5)
    out = _array(G, NonIdeal(stuck=0.1), rng)
    assert abs((out == 0.0).mean() - 0.05) < 0.002
    assert abs((out == 1.0).mean() - 0.05) < 0.002
    assert abs((out == 0.5).mean() - 0.90) < 0.002


def test_drift():
    rng = np.random.default_rng(2)
    W = rng.standard_normal((30, 20))
    ratio, nu = 1e4, 0.05
    assert np.allclose(chip_weights(W, NonIdeal(drift_ratio=ratio, nu_mean=nu), rng), W), \
        "uniform drift fully removed by global compensation"
    raw = chip_weights(W, NonIdeal(drift_ratio=ratio, nu_mean=nu, drift_comp=False), rng)
    assert np.allclose(raw, W * ratio ** (-nu)), "uncompensated: everything shrinks by ratio^-nu"
    G = np.full((500, 500), 0.5)
    out = _array(G, NonIdeal(drift_ratio=ratio, nu_mean=nu, nu_std=0.01), rng)
    assert abs(np.log(out / G).std() / (0.01 * np.log(ratio)) - 1) < 0.02, \
        "spread of log-decay must equal nu_std * ln(ratio)"


def test_defaults_are_ideal_and_backward_compatible():
    rng = np.random.default_rng(3)
    W = rng.standard_normal((20, 10))
    assert np.allclose(chip_weights(W, NonIdeal(), rng), W)
    a = effective_weights(W, 0.1, np.random.default_rng(7))
    b = chip_weights(W, NonIdeal(sigma=0.1), np.random.default_rng(7))
    assert np.allclose(a, b), "sigma-only chain must reproduce Experiment 0 exactly"


def test_tiling():
    from cim.nonideal import ir_tiled
    rng = np.random.default_rng(4)
    G = rng.random((32, 8))
    assert np.allclose(ir_tiled(G, 0.01, 0), ir_drop_matrix(G, 0.01))
    assert np.allclose(ir_tiled(G, 0.01, 32), ir_drop_matrix(G, 0.01))
    assert np.allclose(ir_tiled(G, 1e-9, 8), G, atol=1e-6)
    U = np.ones((32, 8))
    full = ir_tiled(U, 0.02, 0).sum(1)
    half = ir_tiled(U, 0.02, 16).sum(1)
    quarter = ir_tiled(U, 0.02, 8).sum(1)
    assert np.all(half > full) and np.all(quarter > half), "shorter bit lines lose less current"
    assert np.allclose(ir_tiled(G, 0.01, 8)[:8], ir_drop_matrix(G[:8], 0.01)), "tiles are independent"


def test_physics_training_plumbing():
    """With an ideal chip config, 'physics' training must equal 'clean' training."""
    from cim.mlp import train
    from cim.data import load
    Xtr, _, ytr, _ = load()
    a = train(Xtr, ytr, 'clean', epochs=3, seed=0)
    b = train(Xtr, ytr, 'physics', phys_cfg=NonIdeal(), epochs=3, seed=0)
    assert np.allclose(a.W1, b.W1) and np.allclose(a.W2, b.W2)
    c = train(Xtr, ytr, 'clean', epochs=3, seed=0, l1=1e-3)
    assert np.abs(c.W1).sum() < np.abs(a.W1).sum(), "l1 must shrink weights"


def test_multiplicative_noise_and_sampler():
    from cim.nonideal import sample_hardware
    rng = np.random.default_rng(5)
    G = np.full((500, 500), 0.5)
    out = _array(G, NonIdeal(sigma_rel=0.1), rng)
    assert abs(out.mean() - 0.5) < 2e-3 and abs(out.std() - 0.05) < 1e-3
    draws = [sample_hardware(rng) for _ in range(4000)]
    ideal = np.mean([d == NonIdeal() for d in draws])
    assert abs(ideal - 0.15) < 0.02, ideal
    real = [d for d in draws if d != NonIdeal()]
    assert all(5e-4 <= d.r_wire <= 1.5e-2 and 0 <= d.stuck <= 0.05 and 0 <= d.sigma <= 0.10
               and 0 <= d.nu_std <= 0.04 and d.tile_rows in (0, 32, 16) for d in real)
    assert abs(np.mean([d.tile_rows == 0 for d in real]) - 0.5) < 0.03
    assert abs(np.mean([np.log(d.r_wire) for d in real]) - np.mean(np.log([5e-4, 1.5e-2]))) < 0.05, \
        "r_wire must be log-uniform"


def test_per_tile_adc():
    from cim.mlp import train
    from cim.data import load
    Xtr, Xte, ytr, yte = load()
    m = train(Xtr, ytr, 'clean', epochs=40, seed=0)
    base, _ = m.forward(Xte)
    for t in (8, 16, 32):                      # no ADC: tiling is exact, just regrouping
        assert np.allclose(m.forward(Xte, tile_rows=t)[0], base)
    # Quantisation only: widen every ADC range x10 so nothing saturates. (With the
    # normal 99.9-percentile calibration ~5-24% of logits DO saturate on test data;
    # that is a real design effect, kept out of this quantisation check.)
    m.adc_range = tuple(10 * r for r in m.adc_range)
    m.tile_ranges = {k: [10 * r for r in v] for k, v in m.tile_ranges.items()}
    for t in (0, 8, 16, 32):
        hi, _ = m.forward(Xte, adc_bits=16, tile_rows=t)    # 16-bit per-tile ADC ~ lossless
        assert np.abs(hi - base).max() < 5e-2, (t, np.abs(hi - base).max())
    errs = [np.abs(m.forward(Xte, adc_bits=b, tile_rows=16)[0] - base).mean() for b in (3, 5, 8)]
    assert errs[0] > errs[1] > errs[2], errs                # fewer bits -> more error
    assert len(m.tile_ranges[(0, 16)]) == 4 and len(m.tile_ranges[(1, 32)]) == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

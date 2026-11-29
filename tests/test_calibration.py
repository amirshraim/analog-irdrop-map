"""Tests of the per-chip calibrations (Experiments 6-7).
    python -m tests.test_calibration"""
import numpy as np
from cim.nonideal import NonIdeal, chip_weights, ir_drop_matrix, _fit_separable
from cim.crossbar import weights_to_conductances
from cim.mlp import MLP


def test_separable_fit_recovers_exact_gains():
    """If A really is r_i * c_j * G, the fit must recover it (up to the r/c scale swap)."""
    rng = np.random.default_rng(0)
    G1, G2 = rng.random((40, 12)), rng.random((40, 9))
    r, c1, c2 = rng.uniform(.3, 1, 40), rng.uniform(.3, 1, 12), rng.uniform(.3, 1, 9)
    A1, A2 = r[:, None] * c1 * G1, r[:, None] * c2 * G2
    rf, (cf1, cf2) = _fit_separable([A1, A2], [G1, G2], iters=200)
    for A, G, cf in ((A1, G1, cf1), (A2, G2, cf2)):
        assert np.allclose(rf[:, None] * cf[None, :] * G, A, rtol=1e-6)
    print("PASS test_separable_fit_recovers_exact_gains")


def test_separable_calibration_reduces_ir_error():
    """On the exact (ngspice-checked) IR-drop solver, row x column calibration must cut the
    relative weight error by at least 2x at r = 7.5e-4 and 2e-3 (196x64, no other effects)."""
    rng = np.random.default_rng(1)
    W = np.clip(rng.standard_normal((196, 64)), -1.5, 1.5)
    for r in (7.5e-4, 2e-3):
        e_raw = np.linalg.norm(chip_weights(W, NonIdeal(r_wire=r, col_comp=True), rng) - W)
        e_sep = np.linalg.norm(chip_weights(W, NonIdeal(r_wire=r, sep_comp=True), rng) - W)
        assert e_sep < 0.5 * e_raw, (r, e_raw, e_sep)
        print(f"   r={r:g}: |error| column-only {e_raw / np.linalg.norm(W):.3f}"
              f" -> row x column {e_sep / np.linalg.norm(W):.3f}")
    print("PASS test_separable_calibration_reduces_ir_error")


def test_recalibration_is_identity_on_ideal_chip():
    """On a perfect chip the label-free recalibration must change nothing."""
    rng = np.random.default_rng(2)
    m = MLP(20, 16, 5, rng)
    m.b1, m.b2 = rng.standard_normal(16), rng.standard_normal(5)
    Xc = rng.random((256, 20))
    (a1, c1), (a2, c2) = m.recalibrate(Xc, m.W1, m.W2)
    assert np.allclose(a1, 1, atol=1e-4) and np.allclose(c1, 0, atol=1e-4)
    assert np.allclose(a2, 1, atol=1e-4) and np.allclose(c2, 0, atol=1e-4)
    print("PASS test_recalibration_is_identity_on_ideal_chip")




def test_ls_separable_is_harmless_without_ir_drop():
    """Exp 8 fix: with negligible wire resistance the calibration must not ADD error
    (the Exp 7 log-space estimator did: noisy small conductances)."""
    rng = np.random.default_rng(4)
    W = np.clip(rng.standard_normal((196, 64)), -1.5, 1.5)
    base = dict(sigma=0.05, stuck=0.01, drift_ratio=1e4, nu_mean=0.05, nu_std=0.02, drift_comp=True)
    e = {}
    for name, kw in (("none", {}), ("log", dict(sep_comp=True)), ("ls", dict(sep_comp=True, sep_fit="ls"))):
        We = chip_weights(W, NonIdeal(r_wire=1e-5, **base, **kw), np.random.default_rng(5))
        e[name] = np.linalg.norm(We - W) / np.linalg.norm(W)
    assert e["ls"] <= e["none"] * 1.02, e
    print(f"   rel. error at r=1e-5: none {e['none']:.3f}, log-fit {e['log']:.3f}, ls-fit {e['ls']:.3f}")
    print("PASS test_ls_separable_is_harmless_without_ir_drop")


def test_ls_separable_finite_on_tiny_remainder_tile():
    """Regression (Exp 9 development run): 196 rows in tiles of 64 leave a 4-row tile, where
    a column can hold a single device. If that device is stuck OFF (G 0.27 programmed, A 0
    read) the old fit gave c = 0 and the calibration divided by zero (NaN outputs); if it is
    stuck ON with a tiny target (G 0.002, A 0.033) it gave c = 37. Both factors must now be
    left uncorrected (1.0), and normal columns must still be fitted."""
    from cim.nonideal import _fit_separable_ls
    G = np.array([[0.00, 0.000, .5, .3], [0.00, 0.000, .4, .6],
                  [0.27, 0.002, .7, .2], [0.00, 0.000, .3, .5]])
    A = 0.6 * G * np.array([1, 1, 0.8, 0.9])
    A[2, 0], A[2, 1] = 0.0, 0.033
    r, (c,) = _fit_separable_ls([A], [G])
    assert np.isfinite(r).all() and np.isfinite(c).all() and (c > 0).all(), (r, c)
    assert c[0] == 1.0 and c[1] == 1.0, c
    assert np.allclose(r[:, None] * c[None, 2:] * G[:, 2:], A[:, 2:], rtol=1e-6)
    print(f"PASS test_ls_separable_finite_on_tiny_remainder_tile (c = {np.round(c, 3)})")


if __name__ == "__main__":
    test_separable_fit_recovers_exact_gains()
    test_separable_calibration_reduces_ir_error()
    test_recalibration_is_identity_on_ideal_chip()
    test_ls_separable_is_harmless_without_ir_drop()
    test_ls_separable_finite_on_tiny_remainder_tile()

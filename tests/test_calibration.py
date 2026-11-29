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


if __name__ == "__main__":
    test_separable_fit_recovers_exact_gains()
    test_separable_calibration_reduces_ir_error()
    test_recalibration_is_identity_on_ideal_chip()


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


if __name__ == "__main__":
    test_ls_separable_is_harmless_without_ir_drop()

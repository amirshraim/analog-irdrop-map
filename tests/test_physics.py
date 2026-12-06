"""Physics sanity checks. Run:  python -m tests.test_physics
If any of these fail, no experiment result is trustworthy."""
import numpy as np
from cim.crossbar import effective_weights, adc, weights_to_conductances, G_MAX
from cim.mlp import train
from cim.data import load


def test_zero_noise_is_exact():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((20, 10))
    We = effective_weights(W, 0.0, rng)
    assert np.allclose(We, W), "sigma=0 must reproduce the digital weights exactly"


def test_conductances_in_physical_range():
    W = np.random.default_rng(1).standard_normal((50, 50))
    Gp, Gn, s = weights_to_conductances(W)
    assert Gp.min() >= 0 and Gn.min() >= 0 and Gp.max() <= G_MAX and Gn.max() <= G_MAX
    assert np.allclose(s * (Gp - Gn), W), "G+ - G- must encode W exactly"
    assert np.all((Gp == 0) | (Gn == 0)), "one device of each pair stays at zero"


def test_noise_matches_theory():
    """Entry with |W|/s = 0.5: G+ = 0.5 (noisy, never clipped for small sigma),
    G- = 0 (noise CLIPPED at 0 -> half-normal). Theory:
        mean error = -s*sigma/sqrt(2*pi)            (a systematic bias!)
        var  error =  s^2 * sigma^2 * (1 + 1/2 - 1/(2*pi))"""
    sigma, s, n = 0.05, 1.0, 400_000
    rng = np.random.default_rng(2)
    W = np.full((n, 1), 0.5 * s)
    W[0, 0] = s  # make max|W| = s exactly
    We = effective_weights(W, sigma, rng)[1:, 0]
    err = We - 0.5 * s
    mean_th = -s * sigma / np.sqrt(2 * np.pi)
    var_th = s ** 2 * sigma ** 2 * (1 + 0.5 - 1 / (2 * np.pi))
    assert abs(err.mean() - mean_th) < 3e-4, (err.mean(), mean_th)
    assert abs(err.var() / var_th - 1) < 0.02, (err.var(), var_th)


def test_adc():
    x = np.linspace(-3, 3, 10_001)
    assert np.array_equal(adc(x, None, 3.0), x)
    step16 = 2 * 3.0 / (2 ** 16 - 2)
    assert np.max(np.abs(adc(x, 16, 3.0) - x)) <= step16 / 2 + 1e-12
    assert len(np.unique(adc(x, 3, 3.0))) <= 2 ** 3
    assert adc(np.array([10.0]), 4, 3.0)[0] <= 3.0 + 1e-9, "saturation must clip"


def test_digital_limit_and_learning():
    Xtr, Xte, ytr, yte = load()
    m = train(Xtr, ytr, 'clean', epochs=60)
    logits, _ = m.forward(Xte)
    acc_digital = np.mean(np.argmax(logits, 1) == yte)
    acc_chip0 = m.accuracy_on_chip(Xte, yte, 0.0, None, np.random.default_rng(0))
    assert acc_digital > 0.93, acc_digital
    assert acc_chip0 == acc_digital, "perfect chip must equal digital model"
    acc_adc16 = m.accuracy_on_chip(Xte, yte, 0.0, 16, np.random.default_rng(0))
    assert abs(acc_adc16 - acc_digital) < 0.005, "16-bit ADC should be ~lossless"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

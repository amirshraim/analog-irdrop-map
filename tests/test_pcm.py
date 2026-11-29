"""Checks of the measured-PCM model (cim/pcm.py) against the aihwkit formulas it copies.
    python -m tests.test_pcm"""
import numpy as np
from cim import pcm
from cim.nonideal import NonIdeal, chip_weights


def test_programming_noise_matches_polynomial():
    rng = np.random.default_rng(0)
    for g in (0.5, 1.0):   # away from 0 so the clip at 0 does not bias the std
        Gp, _ = pcm.program(np.full(400_000, g), rng)
        want = (0.26348 + 1.9650 * g - 1.1731 * g * g) / 25.0
        assert abs(Gp.std() / want - 1) < 0.01, (g, Gp.std(), want)
        assert abs(Gp.mean() - g) < 1e-3
    print("PASS test_programming_noise_matches_polynomial")


def test_drift_exponent_statistics():
    rng = np.random.default_rng(1)
    for g, mu, sd in ((1.0, 0.049, 0.008), (1e-3, -0.0155 * np.log(1e-3) + 0.0244,
                                             -0.0125 * np.log(1e-3) - 0.0059)):
        mu, sd = np.clip(mu, 0.049, 0.1), np.clip(sd, 0.008, 0.045)
        _, nu = pcm.program(np.full(400_000, g), rng)
        # nu = |mu + sd N|; with mu >> sd the abs() is negligible
        assert abs(nu.mean() - mu) < 2e-3 and abs(nu.std() - sd) < 2e-3, (g, nu.mean(), nu.std())
    print("PASS test_drift_exponent_statistics")


def test_drift_decay_one_day():
    rng = np.random.default_rng(2)
    Gp, nu = pcm.program(np.full(200_000, 0.5), rng)
    Gt = pcm.at_time(Gp, nu, 86400.0, rng)
    want = np.median(Gp * ((86400 + 20) / 20) ** (-nu))
    assert abs(np.median(Gt) / want - 1) < 0.01
    assert np.median(Gt) < 0.5 * 0.7      # ~(4321)^-0.049 = 0.66: clearly decayed
    print("PASS test_drift_decay_one_day")


def test_global_compensation_restores_scale():
    rng = np.random.default_rng(3)
    W = rng.standard_normal((64, 32))
    We = chip_weights(W, NonIdeal(pcm_t=86400.0), rng)
    ratio = np.abs(We).mean() / np.abs(W).mean()
    corr = np.corrcoef(We.ravel(), W.ravel())[0, 1]
    assert 0.95 < ratio < 1.05, ratio
    assert corr > 0.9, corr
    print(f"PASS test_global_compensation_restores_scale (scale {ratio:.3f}, corr {corr:.3f})")


if __name__ == "__main__":
    test_programming_noise_matches_polynomial()
    test_drift_exponent_statistics()
    test_drift_decay_one_day()
    test_global_compensation_restores_scale()

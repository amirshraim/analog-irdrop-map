"""
pcm.py -- a device model fitted to MEASURED phase-change-memory (PCM) devices.

We did not invent these numbers. They are copied from IBM's open-source simulator aihwkit
(file aihwkit/inference/noise/pcm.py, class PCMLikeNoiseModel, version 1.1.0, wheel
sha256 b7eb748c...ea5b, read 2026-11-29). Its docstring says: "The statistical noise model is
based on measured PCM devices. See also Nandakumar et al. ICECS (2019)"
(https://ieeexplore.ieee.org/abstract/document/8964852).

Units: aihwkit works in microsiemens with g_max = 25 uS. Our simulator normalises G_MAX = 1,
so g = G * 25 uS. Every formula below is the aihwkit formula with that substitution.

    programming noise   sigma_prog(uS) = 0.26348 + 1.9650 x - 1.1731 x^2,  x = g/g_max
                        g_prog = max(g + sigma_prog * N(0,1), 0)
    drift exponent      mu = clip(-0.0155 ln x + 0.0244, 0.049, 0.1)
                        sd = clip(-0.0125 ln x - 0.0059, 0.008, 0.045)
                        nu = |mu + sd * N(0,1)|          (x clipped at 1e-7)
    drift               g_drift = g_prog * ((t + t0)/t0)^(-nu),   t0 = 20 s
    1/f read noise      q = min(0.0088 / max((g_prog/g_max)^0.65, 1e-3), 0.2)
                        g = g_drift + |g_drift| * q * sqrt(ln((t + t0 + t_read)/(2 t_read))) * N(0,1)
                        t_read = 250 ns; result clipped at 0
    global drift comp.  aihwkit GlobalDriftCompensation: read the array with one-hot inputs,
                        take mean |output| right after programming and at time t, and scale all
                        outputs by the ratio (done in nonideal.chip_weights).

Different from our generic model in two ways that matter: noise DEPENDS ON THE CONDUCTANCE
(small G = small absolute noise), and the noise grows with time (read noise + drift spread).
"""
import numpy as np

G_MAX_US = 25.0
PROG_COEFF = (0.26348, 1.9650, -1.1731)
T0 = 20.0
T_READ = 250.0e-9
ZERO_CLIP = 1e-7


def program(G, rng):
    """G normalised (0..1) -> programmed G (normalised), plus the drift exponents."""
    x = G  # g/g_max
    sig = (PROG_COEFF[0] + PROG_COEFF[1] * x + PROG_COEFF[2] * x * x) / G_MAX_US
    Gp = np.maximum(G + sig * rng.standard_normal(G.shape), 0.0)
    xr = np.maximum(np.abs(G), ZERO_CLIP)
    mu = np.clip(-0.0155 * np.log(xr) + 0.0244, 0.049, 0.1)
    sd = np.clip(-0.0125 * np.log(xr) - 0.0059, 0.008, 0.045)
    nu = np.abs(mu + sd * rng.standard_normal(G.shape))
    return Gp, nu


def at_time(Gp, nu, t_inference, rng):
    """Conductance read t_inference seconds after programming (drift + 1/f read noise)."""
    t = t_inference + T0
    Gd = Gp * (t / T0) ** (-nu) if t > T0 else Gp
    q = np.minimum(0.0088 / np.maximum(np.abs(Gp) ** 0.65, 1e-3), 0.2)
    s = q * np.sqrt(np.log((t + T_READ) / (2 * T_READ)))
    return np.maximum(Gd + np.abs(Gd) * s * rng.standard_normal(Gp.shape), 0.0)

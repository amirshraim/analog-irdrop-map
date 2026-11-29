"""
crossbar.py -- the physics core.

Physical picture (one layer):
    * Each weight W_ij is stored as TWO conductances, because G >= 0 always:
          W_ij  ~  s * (G+_ij - G-_ij),      0 <= G <= G_MAX (normalised to 1)
    * Input values are applied as voltages V_i.
    * Ohm's law + Kirchhoff's current law:   I_j = sum_i G_ij * V_i
      so one column wire computes one dot product, all columns in parallel.
    * An ADC reads I_j and turns it into a number (limited bits).

Non-idealities modelled in this first version:
    1. Programming noise: when we "write" a conductance, we land at
       G + sigma * G_MAX * N(0,1)  (additive, relative to the full range),
       then clip to the physical range [0, G_MAX]. It is FROZEN after
       programming (same chip = same errors every time we read).
    2. Output ADC quantisation with `adc_bits` over a fixed range.

NOT modelled yet (next experiments): read noise, conductance drift over time,
wire resistance (IR drop), stuck-at faults, DAC quantisation.
"""
import numpy as np

G_MAX = 1.0  # conductance range normalised to [0, 1]


def weights_to_conductances(W):
    """Map a real weight matrix to a differential pair (G_pos, G_neg) in [0,1].
    One scale per layer: s = max|W|. Returns (G_pos, G_neg, s)."""
    s = np.max(np.abs(W))
    if s == 0:
        s = 1.0
    G_pos = np.clip(W, 0, None) / s * G_MAX
    G_neg = np.clip(-W, 0, None) / s * G_MAX
    return G_pos, G_neg, s


def program(G, sigma, rng):
    """'Write' conductances onto a device with additive programming noise."""
    if sigma == 0:
        return G.copy()
    noisy = G + sigma * G_MAX * rng.standard_normal(G.shape)
    return np.clip(noisy, 0.0, G_MAX)


def effective_weights(W, sigma, rng):
    """The weights the chip ACTUALLY implements after programming W with noise
    level sigma (fraction of full conductance range)."""
    G_pos, G_neg, s = weights_to_conductances(W)
    return s * (program(G_pos, sigma, rng) - program(G_neg, sigma, rng)) / G_MAX


def adc(x, bits, x_range):
    """Uniform symmetric ADC: clip to [-x_range, x_range], quantise to
    2^bits - 1 levels (symmetric around an exact zero; one code unused).
    bits=None means 'ideal' (no quantisation)."""
    if bits is None:
        return x
    levels = 2 ** bits - 2          # number of intervals
    step = 2 * x_range / levels
    return np.round(np.clip(x, -x_range, x_range) / step) * step

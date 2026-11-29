"""
nonideal.py -- three more physical effects, and one function that applies
the whole chain to a weight matrix.

Chain applied to EACH of the two arrays (G+ and G-) of a layer:
    1. programming noise      G -> clip(G + sigma*N(0,1), 0, 1)
    2. stuck-at faults        a fraction p of devices is frozen: half at 0
                              (stuck-off), half at G_MAX (stuck-on)
    3. conductance drift      G -> G * ratio^(-nu_i),  nu_i ~ N(nu_mean, nu_std)
                              (ratio = t / t0; PCM-like power law).
                              Optional GLOBAL compensation: the chip multiplies
                              all outputs by ratio^(+nu_mean), which removes the
                              average decay but NOT the device-to-device spread.
    4. wire resistance (IR)   solved EXACTLY: the crossbar is a linear resistor
                              network, so we solve Kirchhoff's equations for all
                              2*N*M node voltages and read off the effective
                              matrix A (output current per unit input voltage).
                              r_wire = resistance of one wire segment, in units
                              of the ON-state device resistance (1/G_MAX).
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from .crossbar import G_MAX, weights_to_conductances, program


@dataclass(frozen=True)
class NonIdeal:
    sigma: float = 0.0        # programming noise (fraction of G_MAX)
    stuck: float = 0.0        # fraction of stuck devices
    drift_ratio: float = 1.0  # t / t0  (1.0 = no drift)
    nu_mean: float = 0.05
    nu_std: float = 0.0
    drift_comp: bool = True   # global compensation of the mean decay
    r_wire: float = 0.0       # wire segment resistance / R_on
    tile_rows: int = 0        # >0: split each array into tiles of this many rows
                              # (shorter bit lines; partial sums added digitally,
                              # costs one ADC read per tile)
    sigma_rel: float = 0.0    # MULTIPLICATIVE programming noise G*(1+s*N): a different
                              # noise FORM, used only to test generalisation


def ir_drop_matrix(G, r_wire):
    """Effective matrix A (N x M) of an N x M crossbar with wire resistance.

    Word line i is driven at its left end; bit line j ends in a virtual ground
    at the bottom. Unknowns: row-wire node voltages Vr[i,j] and column-wire
    node voltages Vc[i,j]. A[i,j] = current into column j's ground when 1 V is
    applied to row i alone (others 0). For r_wire -> 0, A -> G."""
    if r_wire <= 1e-12:
        return G.copy()
    N, M = G.shape
    g = 1.0 / r_wire
    n = N * M
    ridx = np.arange(n).reshape(N, M)
    cidx = n + ridx
    Gf = G.ravel()
    diag = np.zeros(2 * n)
    I, J, V = [], [], []

    def couple(a, b, c):  # conductance c between nodes a and b
        np.add.at(diag, a, c)
        np.add.at(diag, b, c)
        I.extend([a, b]); J.extend([b, a]); V.extend([-c, -c])

    couple(ridx.ravel(), cidx.ravel(), Gf)                      # devices
    couple(ridx[:, :-1].ravel(), ridx[:, 1:].ravel(), np.full(N * (M - 1), g))   # row wire
    couple(cidx[:-1, :].ravel(), cidx[1:, :].ravel(), np.full((N - 1) * M, g))   # column wire
    diag[ridx[:, 0]] += g           # row driver (source) at left end
    diag[cidx[-1, :]] += g          # bit-line ground at the bottom
    I = np.concatenate([np.atleast_1d(a) for a in I] + [np.arange(2 * n)])
    J = np.concatenate([np.atleast_1d(a) for a in J] + [np.arange(2 * n)])
    V = np.concatenate([np.atleast_1d(a) for a in V] + [diag])
    A = coo_matrix((V, (I, J)), shape=(2 * n, 2 * n)).tocsc()
    B = np.zeros((2 * n, N))
    B[ridx[np.arange(N), 0], np.arange(N)] = g     # unit source on row i
    X = splu(A).solve(B)
    return g * X[cidx[-1, :], :].T                  # (N x M)


def ir_tiled(G, r_wire, tile_rows):
    """IR-dropped effective matrix, optionally with the rows split into tiles."""
    if tile_rows <= 0 or tile_rows >= G.shape[0]:
        return ir_drop_matrix(G, r_wire)
    return np.vstack([ir_drop_matrix(G[i:i + tile_rows], r_wire)
                      for i in range(0, G.shape[0], tile_rows)])


def _array(G, cfg, rng):
    """One physical array through the chain: noise -> stuck -> drift."""
    G = program(G, cfg.sigma, rng)
    if cfg.sigma_rel > 0:
        G = np.clip(G * (1 + cfg.sigma_rel * rng.standard_normal(G.shape)), 0.0, G_MAX)
    if cfg.stuck > 0:
        hit = rng.random(G.shape) < cfg.stuck
        on = rng.random(G.shape) < 0.5
        G = np.where(hit, np.where(on, G_MAX, 0.0), G)
    if cfg.drift_ratio != 1.0:
        nu = np.clip(cfg.nu_mean + cfg.nu_std * rng.standard_normal(G.shape), 0.0, None)
        G = G * cfg.drift_ratio ** (-nu)
    return G


def sample_hardware(rng):
    """Domain randomisation: draw one random chip from a fixed family.
    Ranges were fixed BEFORE any Experiment-3 result and are not tuned:
      15%  ideal chip (keeps the net usable on perfect hardware)
      else r_wire ~ logU[5e-4, 1.5e-2], stuck ~ U[0, .05], sigma ~ U[0, .10],
           drift nu_std ~ U[0, .04] (ratio 1e4, nu_mean .05, compensated),
           tiles: none 50% / 32 rows 25% / 16 rows 25%."""
    if rng.random() < 0.15:
        return NonIdeal()
    return NonIdeal(sigma=rng.uniform(0, 0.10), stuck=rng.uniform(0, 0.05),
                    drift_ratio=1e4, nu_mean=0.05, nu_std=rng.uniform(0, 0.04),
                    drift_comp=True,
                    r_wire=float(np.exp(rng.uniform(np.log(5e-4), np.log(1.5e-2)))),
                    tile_rows=int(rng.choice([0, 0, 32, 16])))


def chip_weights(W, cfg, rng):
    """Weights the simulated chip actually implements after the full chain."""
    G_pos, G_neg, s = weights_to_conductances(W)
    A_pos = ir_tiled(_array(G_pos, cfg, rng), cfg.r_wire, cfg.tile_rows)
    A_neg = ir_tiled(_array(G_neg, cfg, rng), cfg.r_wire, cfg.tile_rows)
    We = s * (A_pos - A_neg) / G_MAX
    if cfg.drift_ratio != 1.0 and cfg.drift_comp:
        We = We * cfg.drift_ratio ** cfg.nu_mean
    return We

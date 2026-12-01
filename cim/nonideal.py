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
    r_driver: float = -1.0    # >=0: row-driver resistance / R_on (Exp 17, 7 nm); <0 = one
                              # wire segment, the original ngspice-validated model
    tile_rows: int = 0        # >0: split each array into tiles of this many rows
                              # (shorter bit lines; partial sums added digitally,
                              # costs one ADC read per tile)
    sigma_rel: float = 0.0    # MULTIPLICATIVE programming noise G*(1+s*N): a different
                              # noise FORM, used only to test generalisation
    pcm_t: float = -1.0       # >=0: REPLACE noise+drift by the measured-PCM model
                              # (cim/pcm.py), read pcm_t seconds after programming,
                              # with aihwkit-style global drift compensation
    sep_comp: bool = False    # Exp 7: separable row x column gain calibration. After
                              # programming, read the array once per row (one-hot inputs:
                              # the network is linear, so this measures the effective
                              # matrix A exactly), fit A_ij ~= r_i * c_j * G_target_ij in
                              # log space, then scale each INPUT by 1/r_i (shared by the
                              # G+ and G- arrays, which share word lines) and each OUTPUT
                              # column by 1/c_j (per tile). Digital only, no re-writing.
    sep_fit: str = "log"      # estimator for sep_comp: "log" (Exp 7: log-space mean,
                              # noisy for small conductances) or "ls" (Exp 8: least squares
                              # in linear space + one outlier-rejection pass for stuck cells)
    col_comp: bool = False    # per-column gain calibration with an exact reference:
                              # after programming, read each physical column once with
                              # an all-ones input, compare with the target sum, and scale
                              # that column digitally (like aihwkit's
                              # GlobalDriftCompensationWithExactReference, per column)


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


def _col_comp(A, G_target, cfg):
    """Per-physical-column digital gain: target column sum / measured column sum."""
    if not cfg.col_comp:
        return A
    return A * (G_target.sum(0) / np.maximum(A.sum(0), 1e-6))


def _fit_separable(A_list, G_list, iters=30, thr=0.05):
    """log A_ij - log G_ij ~= log r_i + log c^(k)_j, shared row factors r over the arrays
    in A_list (same word lines), one column-factor vector per array. Cells with target
    G <= thr (or non-positive A) are ignored; returns (r, [c_k])."""
    N = A_list[0].shape[0]
    Ls, Ms = [], []
    for A, G in zip(A_list, G_list):
        m = (G > thr) & (A > 1e-9)
        Ls.append(np.where(m, np.log(np.maximum(A, 1e-9) / np.maximum(G, 1e-9)), 0.0))
        Ms.append(m)
    lr = np.zeros(N)
    lcs = [np.zeros(A.shape[1]) for A in A_list]
    for _ in range(iters):
        num = sum(((L - lc[None, :]) * m).sum(1) for L, m, lc in zip(Ls, Ms, lcs))
        den = sum(m.sum(1) for m in Ms)
        lr = np.where(den > 0, num / np.maximum(den, 1), 0.0)
        lcs = [np.where(m.sum(0) > 0, ((L - lr[:, None]) * m).sum(0) / np.maximum(m.sum(0), 1), 0.0)
               for L, m in zip(Ls, Ms)]
    return np.exp(lr), [np.exp(lc) for lc in lcs]


def _fit_separable_ls(A_list, G_list, iters=30):
    """Least-squares version: minimise sum (A_ij - r_i c_j G_ij)^2 by alternating closed
    forms (large conductances weigh more, so noisy small ones cannot dominate), then drop
    cells with residual > 4 robust sigmas (stuck devices) and refit once."""
    N = A_list[0].shape[0]
    r = np.ones(N)
    cs = [np.ones(A.shape[1]) for A in A_list]
    masks = [np.ones(G.shape, bool) for G in G_list]
    for rnd in range(2):
        for _ in range(iters):
            num = sum(((A * G * m) * c[None, :]).sum(1) for A, G, c, m in zip(A_list, G_list, cs, masks))
            den = sum(((G * G * m) * (c * c)[None, :]).sum(1) for G, c, m in zip(G_list, cs, masks))
            r = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 1.0)
            cs = []
            for A, G, m in zip(A_list, G_list, masks):
                d = ((G * G * m) * (r * r)[:, None]).sum(0)
                cs.append(np.where(d > 1e-12, ((A * G * m) * r[:, None]).sum(0) / np.maximum(d, 1e-12), 1.0))
        if rnd == 0:
            masks = []
            for A, G, c in zip(A_list, G_list, cs):
                R = A - r[:, None] * c[None, :] * G
                masks.append(np.abs(R) <= 4 * 1.4826 * np.median(np.abs(R)) + 1e-12)
    # Guard (found in the Exp 9 development run): in a tiny remainder tile (196 = 3x64 + 4
    # rows) a column can carry almost no conductance, and its factor is then unidentifiable
    # (fits of 0 or 37 were seen; 1/0 gave NaN outputs). A factor is kept only if its
    # column's weight in the fit is >= 1% of the median column weight and it is positive.
    out = []
    for G, c, m in zip(G_list, cs, masks):
        d = ((G * G * m) * (r * r)[:, None]).sum(0)
        ok = np.isfinite(c) & (c > 0) & (d >= 0.01 * np.median(d[d > 0]) if (d > 0).any() else False)
        out.append(np.where(ok, c, 1.0))
    r = np.where(np.isfinite(r) & (r > 0), r, 1.0)
    return r, out


def _sep_comp(A_pos, A_neg, G_pos, G_neg, cfg):
    """Apply the separable calibration; with tiling, each tile (own column wires and
    ADCs) gets its own fit."""
    if not cfg.sep_comp:
        return A_pos, A_neg
    N = A_pos.shape[0]
    t = cfg.tile_rows if 0 < cfg.tile_rows < N else N
    out_p, out_n = np.empty_like(A_pos), np.empty_like(A_neg)
    for i in range(0, N, t):
        sl = slice(i, i + t)
        fit = _fit_separable_ls if cfg.sep_fit == "ls" else _fit_separable
        r, (cp, cn) = fit([A_pos[sl], A_neg[sl]], [G_pos[sl], G_neg[sl]])
        out_p[sl] = A_pos[sl] / (r[:, None] * cp[None, :])
        out_n[sl] = A_neg[sl] / (r[:, None] * cn[None, :])
    return out_p, out_n


def _faults(G, cfg, rng):
    """Stuck-at faults; returns (G, stuck_values) where stuck_values is NaN for healthy
    devices. Stuck devices are frozen: they neither drift nor show read noise."""
    stuck_vals = np.full(G.shape, np.nan)
    if cfg.stuck > 0:
        hit = rng.random(G.shape) < cfg.stuck
        on = rng.random(G.shape) < 0.5
        stuck_vals = np.where(hit, np.where(on, G_MAX, 0.0), np.nan)
        G = np.where(hit, stuck_vals, G)
    return G, stuck_vals


def _chip_weights_pcm(W, cfg, rng):
    """Measured-PCM chain: program (state-dependent noise) -> stuck faults -> drift +
    read noise at time t -> wire resistance; then global drift compensation as in
    aihwkit (mean |one-hot readout| right after programming / at time t)."""
    from . import pcm
    G_pos, G_neg, s = weights_to_conductances(W)
    arrays_t, arrays_0 = [], []
    for G in (G_pos, G_neg):
        Gp, nu = pcm.program(G, rng)
        Gp, sv = _faults(Gp, cfg, rng)
        Gt = pcm.at_time(Gp, nu, cfg.pcm_t, rng)
        Gt = np.where(np.isnan(sv), Gt, sv)
        arrays_0.append(ir_tiled(Gp, cfg.r_wire, cfg.tile_rows))
        # col_comp is measured at READ time against the exact target (it then also
        # removes the mean drift of each column, so the global step is skipped)
        arrays_t.append(_col_comp(ir_tiled(Gt, cfg.r_wire, cfg.tile_rows), G, cfg))
    if cfg.sep_comp:
        Ap, An = _sep_comp(arrays_t[0], arrays_t[1], G_pos, G_neg, cfg)
        return s * (Ap - An) / G_MAX
    Wt = arrays_t[0] - arrays_t[1]
    if cfg.col_comp:
        return s * Wt / G_MAX
    W0 = arrays_0[0] - arrays_0[1]
    alpha = max(np.abs(W0).mean(), 1e-4) / max(np.abs(Wt).mean(), 1e-4)
    return s * alpha * Wt / G_MAX


def chip_weights(W, cfg, rng):
    """Weights the simulated chip actually implements after the full chain."""
    if cfg.pcm_t >= 0:
        return _chip_weights_pcm(W, cfg, rng)
    G_pos, G_neg, s = weights_to_conductances(W)
    A_pos = _col_comp(ir_tiled(_array(G_pos, cfg, rng), cfg.r_wire, cfg.tile_rows), G_pos, cfg)
    A_neg = _col_comp(ir_tiled(_array(G_neg, cfg, rng), cfg.r_wire, cfg.tile_rows), G_neg, cfg)
    if cfg.sep_comp:   # measured at read time against the target: also removes mean drift
        A_pos, A_neg = _sep_comp(A_pos, A_neg, G_pos, G_neg, cfg)
        return s * (A_pos - A_neg) / G_MAX
    We = s * (A_pos - A_neg) / G_MAX
    if cfg.drift_ratio != 1.0 and cfg.drift_comp and not cfg.col_comp:
        We = We * cfg.drift_ratio ** cfg.nu_mean
    return We


def chip_weights_and_gain(W, cfg, rng):
    """Like chip_weights, plus a per-weight GAIN map K for the training surrogate
    W_eff ~= K * W + e  (Experiment 6, 'gain-map straight-through').
    K_ij = effective / programmed conductance of the device that carries W_ij (the G+ device
    for W_ij > 0, the G- device for W_ij < 0), from the SAME chip draw. It captures the
    position-dependent IR-drop attenuation (and per-column calibration); what K cannot
    express (noise, faults, sneak currents) is kept as the additive residual e."""
    if cfg.pcm_t >= 0:
        We = _chip_weights_pcm(W, cfg, rng)
        return We, np.ones_like(W)
    G_pos, G_neg, s = weights_to_conductances(W)
    P_pos, P_neg = _array(G_pos, cfg, rng), _array(G_neg, cfg, rng)
    A_pos = _col_comp(ir_tiled(P_pos, cfg.r_wire, cfg.tile_rows), G_pos, cfg)
    A_neg = _col_comp(ir_tiled(P_neg, cfg.r_wire, cfg.tile_rows), G_neg, cfg)
    if cfg.sep_comp:
        A_pos, A_neg = _sep_comp(A_pos, A_neg, G_pos, G_neg, cfg)
    We = s * (A_pos - A_neg) / G_MAX
    if cfg.drift_ratio != 1.0 and cfg.drift_comp and not cfg.sep_comp:
        We = We * cfg.drift_ratio ** cfg.nu_mean
    P = np.where(W >= 0, P_pos, P_neg)
    A = np.where(W >= 0, A_pos, A_neg)
    K = np.where(P > 1e-3, A / np.maximum(P, 1e-3), 1.0)
    if cfg.drift_ratio != 1.0 and cfg.drift_comp and not cfg.sep_comp:
        K = K * cfg.drift_ratio ** cfg.nu_mean
    return We, np.clip(K, 0.0, 2.0)

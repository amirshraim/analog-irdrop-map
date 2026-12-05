"""Faithful re-implementation of IBM GDP (Buechel et al., IEDM 2022, arXiv 2305.16647; JETCAS 2023)
and of the conventional iterative programming baseline (Papandreou et al., ISCAS 2011), on a
simulated 14nm PCM AIMC core (HERMES-like, 256x256, 1 or 2 PCM devices per polarity).

Key mechanism differences vs our old gdp_sim.py (which used incremental SET pulses):
* PCM is programmed by pulse AMPLITUDE: every write re-melts the device, and the new conductance is
  h_d(U) + write noise, where h_d is a per-device (persistent) transfer curve and the write noise is
  fresh at every write (cycle-to-cycle). Writes can move the conductance up or down (RESET+partial).
* GDP (paper Fig. 1c pseudo-code): A_t = clip(A_{t-1} - eta*grad_t); I = A_t - U_{t-1};
  cells with |I| >= delta get U_t = U_{t-1} + I and are rewritten. grad_t = (1/B) sum 2 x_i^T
  (ytilde_i - y_i)/||y_i||^2, with on-chip MVMs on random inputs, B = 512.
* Iterative baseline: per device, read (single-device read noise + ADC quantization), adjust the
  amplitude by the read error, rewrite, until within margin or max iterations; converged devices
  are left alone (and later drift/relax -- not modelled here, conservative for iterative).
* Two devices per polarity (paper Fig. 7): first device of the active polarity is fully SET (or left
  RESET) to the nearest coarse level, GDP/iterative runs on the second device.
* MVM non-idealities: 8-bit signed PWM inputs, output read noise, per-column ADC with finite bits
  and range, mild IR-drop-like compressive nonlinearity -> sets the "nonlinear error" floor.
Units: conductance in units of one device's g_max (=1).
"""
import torch, math
DT = torch.float64

class Core:
    def __init__(s, W, ndev=1, p=None, seed=0):
        s.p = dict(sig_w=0.05, sig_a=0.10, sig_b=0.02, sig_rd=0.02, q_rd=1/64, out_noise=0.004,
                   adc_bits=9, adc_range=0.5, irdrop=0.03, in_bits=8, gmax_set=1.0)
        if p: s.p.update(p)
        s.g = torch.Generator().manual_seed(seed); s.ndev = ndev
        s.Wt = W.to(DT); s.r, s.c = W.shape
        s.wmax = s.Wt.abs().max()
        s.T = s.Wt / s.wmax * ndev                      # target in device-g units (per polarity)
        s.sign = torch.sign(s.Wt)
        # per-device persistent transfer h(U) = a*U + b for the tuned device
        s.a = 1 + s.p['sig_a'] * torch.randn(s.r, s.c, generator=s.g, dtype=DT)
        s.b = s.p['sig_b'] * torch.randn(s.r, s.c, generator=s.g, dtype=DT)
        # fixed device (2-device mode): SET to ~1 if |T|>1 else RESET (0); SET level has its own spread
        s.fixed = torch.zeros(s.r, s.c, dtype=DT)
        if ndev == 2:
            big = s.T.abs() > 1
            s.fixed = torch.where(big, s.p['gmax_set'] + 0.03 * torch.randn(s.r, s.c, generator=s.g, dtype=DT), s.fixed).clamp(0, 1.2)
        s.tune_t = (s.T.abs() - s.fixed).clamp(0, 1.2)  # target of the tuned device
        s.U = s.tune_t.clone(); s.G = s.write(s.U, torch.ones_like(s.U, dtype=torch.bool), init=True)
        s.writes = 0; s.mvms = 0; s.reads = 0
    def write(s, U, mask, init=False):
        new = (s.a * U + s.b + s.p['sig_w'] * torch.randn(s.r, s.c, generator=s.g, dtype=DT)).clamp(0, 1.2)
        if init: return new
        s.writes += int(mask.sum()); return torch.where(mask, new, s.G)
    def weights(s):                                     # effective signed weight in device units
        return s.sign * (s.fixed + s.G)
    def read_dev(s):                                    # single-device read (iterative algorithm)
        s.reads += s.r * s.c
        v = s.G + s.p['sig_rd'] * torch.randn(s.r, s.c, generator=s.g, dtype=DT)
        return torch.round(v / s.p['q_rd']) * s.p['q_rd']
    def mvm(s, X):                                      # X: (B, r) in [-1,1]
        s.mvms += X.shape[0]
        L = 2 ** (s.p['in_bits'] - 1) - 1; Xq = torch.round(X * L) / L
        Y = Xq @ s.weights()
        ymax = s.ymax if getattr(s, 'ymax', None) else s.p['adc_range'] * math.sqrt(s.r) * s.ndev
        Y = Y * (1 - s.p['irdrop'] * (Y.abs() / ymax).clamp(max=1))          # compressive nonlinearity
        Y = Y + s.p['out_noise'] * ymax * torch.randn(Y.shape, generator=s.g, dtype=DT)
        Lq = 2 ** (s.p['adc_bits'] - 1) - 1
        return torch.round((Y / ymax).clamp(-1, 1) * Lq) / Lq * ymax
    def ideal(s, X): return X @ s.T

def iterative(core, iters=20, margin=0.02, beta=1.0):
    conv = torch.zeros(core.r, core.c, dtype=torch.bool)
    for _ in range(iters):
        rd = core.read_dev(); err = core.tune_t - rd
        conv |= err.abs() <= margin
        m = ~conv
        if not m.any(): break
        core.U = torch.where(m, (core.U + beta * err).clamp(0, 1.3), core.U)
        core.G = core.write(core.U, m)
    return core

def gdp(core, iters=200, B=512, eta=None, delta=0.01, inputs=None, ymax=None, precond=None):
    A = core.U.clone(); old = getattr(core, 'ymax', None); core.ymax = ymax
    for t in range(iters):
        X = inputs(B) if inputs else (2 * torch.rand(B, core.r, generator=core.g, dtype=DT) - 1)
        Yt = core.mvm(X); Y = core.ideal(X)
        nrm = Y.pow(2).sum(1, keepdim=True).mean().clamp(min=1e-12)   # batch-mean norm (robust for sparse real inputs)
        grad = 2 * X.T @ ((Yt - Y) / nrm) / B          # dL/dW (signed weights)
        if precond is not None:                          # diagonal (per-row) preconditioned LS step: scale-free
            H = X.T @ X; H = H + 0.05 * H.diagonal().mean() * torch.eye(core.r, dtype=DT); step = precond * torch.linalg.solve(H, X.T @ (Yt - Y))   # damped Gauss-Newton (activation-aware) step
            A = (A - step * core.sign * (core.ndev / core.ndev)).clamp(0, 1.3)
            I = A - core.U; m = I.abs() >= delta
            core.U = torch.where(m, core.U + I, core.U); core.G = core.write(core.U, m); continue
        grad_dev = grad * core.sign                     # chain rule to tuned-device conductance
        e = (eta if eta is not None else 30.0) * (core.r / 3) / X.pow(2).sum(1).mean().item()  # input-energy normalised lr
        A = (A - e * grad_dev).clamp(0, 1.3)
        I = A - core.U; m = I.abs() >= delta
        core.U = torch.where(m, core.U + I, core.U); core.G = core.write(core.U, m)
    core.ymax = old
    return core

def errors(core, X):
    """paper Fig. 2 metrics: total MVM error, nonlinear error (vs least-squares estimated weights),
    weight error. Relative L2 norms."""
    Yt = core.mvm(X); Y = core.ideal(X)
    Ge = torch.linalg.lstsq(X, Yt).solution; Ye = X @ Ge
    tot = ((Yt - Y).norm() / Y.norm()).item(); nl = ((Yt - Ye).norm() / Y.norm()).item()
    werr = ((Ge - core.T).norm() / core.T.norm()).item()
    return dict(total=tot, nonlinear=nl, weight=werr)

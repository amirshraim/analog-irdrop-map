"""
rotate.py -- input centring and Hadamard rotations of a crossbar layer (the representation
change of Karfakis & Gupta, arXiv 2611.08693), and a time series of the measured-PCM chip so
that one programmed chip can be read at several ages.

The layer computes y = x W (x: 1 x N input patch, W: N x M). We store instead
    W' = T_in^T  W_pad  H_out
and drive the array with x~ T_in, where x~ = x - mu (centring; mu W is added back digitally
with the ideal weights) and
    T_in  : N x Np, block diagonal per tile, rows of an orthonormal randomised Hadamard
            matrix H_k D_k of size Np_k = next power of two >= tile height (extra array rows
            carry the rotated input; the matching rows of W_pad are zero),
    H_out : Mp x Mp orthonormal randomised Hadamard, Mp = next power of two >= M
            (W_pad has Mp - M zero columns); undone digitally after the ADC.
Because T_in T_in^T = I and H_out H_out^T = I, x~ T_in W' H_out^T = x~ W exactly (tested in
tests/test_rotate.py). Without rotation T_in = I, H_out = I and nothing changes.
"""
import numpy as np
import torch
import torch.nn.functional as F

from . import pcm
from .crossbar import weights_to_conductances, G_MAX
from .nonideal import _faults
from .irfast import ir_tiled_fast


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(n)


def _p2(n):
    return 1 << int(np.ceil(np.log2(max(n, 1))))


def transforms(N, M, tile_rows, rotate, rng):
    """(T_in N x Np, H_out Mp x Mp, physical tile slices over Np)."""
    t = tile_rows if 0 < tile_rows < N else N
    starts = list(range(0, N, t))
    if not rotate:
        return np.eye(N), np.eye(M), [slice(s, min(s + t, N)) for s in starts]
    sizes = [_p2(min(s + t, N) - s) for s in starts]
    Np = sum(sizes)
    T = np.zeros((N, Np))
    tiles, c = [], 0
    for s, sz in zip(starts, sizes):
        n = min(s + t, N) - s
        HD = hadamard(sz) * rng.choice([-1.0, 1.0], sz)[None, :]
        T[s:s + n, c:c + sz] = HD[:n]
        tiles.append(slice(c, c + sz))
        c += sz
    Mp = _p2(M)
    Ho = hadamard(Mp) * rng.choice([-1.0, 1.0], Mp)[None, :]
    return T, Ho, tiles


def stored_matrix(W, T, Ho):
    Wp = np.zeros((W.shape[0], Ho.shape[0]))
    Wp[:, :W.shape[1]] = W
    return T.T @ Wp @ Ho


def pcm_series(Ws, cfg, ages, rng):
    """Program the stored matrix Ws once on a measured-PCM chip (differential pair, stuck
    faults frozen) and read it at t = 0 (just after programming) and at each age.
    Returns dict(s, A={age: (A_pos, A_neg)}, gdc={age: mean|A0| / mean|At|})."""
    G_pos, G_neg, s = weights_to_conductances(Ws)
    prog = []
    for G in (G_pos, G_neg):
        Gp, nu = pcm.program(G, rng)
        Gp, sv = _faults(Gp, cfg, rng)
        prog.append((Gp, nu, sv))
    A = {}
    for t in (0.0, *ages):
        pair = []
        for Gp, nu, sv in prog:
            Gt = Gp if t == 0.0 else np.where(np.isnan(sv), pcm.at_time(Gp, nu, t, rng), sv)
            pair.append(ir_tiled_fast(Gt, cfg.r_wire, cfg.tile_rows))
        A[t] = tuple(pair)
    W0 = np.abs(A[0.0][0] - A[0.0][1]).mean()
    gdc = {t: W0 / max(np.abs(A[t][0] - A[t][1]).mean(), 1e-12) for t in A}
    return dict(s=s, A=A, gdc=gdc)


class RotState:
    """Everything one layer needs in mode 'rot' (set on the layer as m.rot)."""

    def __init__(self, m, T, Ho, tiles, mu, M):
        self.M, self.T, self.Ho, self.tiles = M, T, Ho, tiles
        self.mu = mu                                   # per input channel (or feature), or None
        self.Hout_t = torch.as_tensor(Ho.T[:, :M], dtype=torch.float32)   # Mp x M
        self.kernels, self.scale, self.std = None, 1.0, []
        self.bits, self.record, self.rms_rec = None, False, False
        self.fs, self.rms = [None] * len(tiles), [None] * len(tiles)
        self.fs_scale = 1.0

    def load(self, m, A_pair, s, gain, std, conv_shape):
        """Analog kernels seen by the ADC of each tile read: x~ (T_in R_k), with R_k the tile's
        G+ - G- difference (read in analog, recal protocol), scaled to weight units."""
        D = s * (A_pair[0] - A_pair[1]) / G_MAX                       # Np x Mp
        ks = []
        for sl in self.tiles:
            R = np.zeros_like(D)
            R[sl] = D[sl]
            K = self.T @ R                                            # N x Mp
            ks.append(torch.as_tensor(K.T.reshape(conv_shape), dtype=torch.float32))
        self.kernels = torch.cat(ks, 0)
        self.scale, self.std = gain, std


def rot_forward(m, x, op):
    """Mode 'rot': centring, one analog op per tile read, read noise, per-column ADC, digital
    gain, digital output rotation back, digital mu W term."""
    st = m.rot
    if st.mu is not None:
        shape = (1, -1, 1, 1) if x.dim() == 4 else (1, -1)
        mu = st.mu.view(shape)
        xc = x - mu
    else:
        xc = x
    Y = op(xc, st.kernels)
    Mp = st.Ho.shape[0]
    out = 0.0
    for k in range(len(st.tiles)):
        y = Y[:, k * Mp:(k + 1) * Mp]
        shape = (1, -1, 1, 1) if y.dim() == 4 else (1, -1)
        dims = [d for d in range(y.dim()) if d != 1]
        if st.rms_rec:
            st.rms[k] = float(y.pow(2).mean().sqrt())
        sd = st.std[k] if st.std else 0.0
        if sd > 0:
            y = y + sd * torch.randn_like(y)
        if st.record:
            mx = y.abs().amax(dim=dims)
            st.fs[k] = mx if st.fs[k] is None else torch.maximum(st.fs[k], mx)
        elif st.bits is not None:
            L = 2 ** (st.bits - 1) - 1
            d = (st.fs[k] * st.fs_scale / L).clamp_min(1e-12).view(shape)
            y = torch.clamp(torch.round(y / d), -L, L) * d
        out = out + y
    out = out * st.scale
    if out.dim() == 4:
        out = torch.einsum("bphw,pm->bmhw", out, st.Hout_t)
    else:
        out = out @ st.Hout_t
    if st.mu is not None:                 # digital mu W term (same for every image)
        out = out + op(mu.expand(1, *x.shape[1:]).contiguous(), m.weight)
    return out


def conv_shape(m, Mp):
    w = m.weight
    return (Mp, *w.shape[1:])


def prepare(model, X, tile_rows, rotate, center, rng):
    """Per analog layer: transforms, centring means (per input channel/feature, from the
    IDEAL network on the calibration images X) and the stored matrix W'. Sets m.rot."""
    from .cnn import layer_inputs
    ins = layer_inputs(model, X) if center else None
    out = []
    for i, m in enumerate(model.analog()):
        W = m.matrix()
        N, M = W.shape
        T, Ho, tiles = transforms(N, M, tile_rows, rotate, rng)
        mu = None
        if center:
            a = ins[i]
            mu = (a.mean(dim=(0, 2, 3)) if a.dim() == 4 else a.mean(0)).float()
        m.rot = RotState(m, T, Ho, tiles, mu, M)
        m.mode = "rot"
        out.append(stored_matrix(W, T, Ho))
    return out


def load_ideal(model, stored):
    """Ideal chip (A = programmed conductances exactly): for tests and RMS estimation."""
    for m, Ws in zip(model.analog(), stored):
        Gp, Gn, s = weights_to_conductances(Ws)
        m.rot.load(m, (Gp, Gn), s, 1.0, [], conv_shape(m, m.rot.Ho.shape[0]))

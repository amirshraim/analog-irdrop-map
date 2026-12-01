"""
cnn.py -- a ResNet-20 (He et al. 2016, CIFAR version, 0.27 M weights, 20 analog layers) whose
matrix multiplies run on the simulated crossbar chip of cim.nonideal / cim.pcm.

How a convolution goes onto a crossbar (standard "im2col" mapping, as in aihwkit):
    a conv weight of shape (C_out, C_in, k, k) becomes a matrix W with
    N = C_in * k * k rows (one word line per input value of a k x k patch) and
    M = C_out columns (one bit line per output channel). Each output pixel is one
    matrix-vector product x_patch @ W read on the bit lines. Because the crossbar is a
    LINEAR resistor network (cim.nonideal.ir_drop_matrix, ngspice-validated), the chip
    implements x_patch @ A for an effective matrix A, the same for every patch; so the chip
    convolution is exactly conv2d with the kernel reshaped from A. The 64 -> 10 classifier is a
    crossbar too. BatchNorm, ReLU, the residual adds and the pooling are digital.

Rows are split into tiles in (C_in, k, k) order (each tile = its own array, own bit lines
and own ADC; partial sums added digitally), exactly as cim.nonideal.ir_tiled does.

Read chain (as in Experiment 9): each analog column read (per tile) adds Gaussian noise of
std eta x RMS(ideal output of that layer/tile on the calibration images). Every effect is
linear in the input, so a whole tiled, calibrated layer folds into ONE effective kernel plus
ONE Gaussian noise term per output channel (independent per pixel and image); the folding is
checked against the explicit per-tile computation in tests/test_cnn.py.
"""
import dataclasses
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .crossbar import weights_to_conductances, G_MAX
from .nonideal import _array, _faults, _fit_separable_ls
from .irfast import ir_tiled_fast
from . import pcm


# ------------------------------------------------------------------ analog layers
class _Analog:
    """Mixin: the weight actually used in forward() depends on the mode.
        chip    : self.w_chip (a fixed chip's effective kernel) + output noise self.n_std
        gain    : W_eff = K * W + E  (gain-map straight-through, Exp 6); backward through K
        noise   : additive programming noise on the differential pair, straight-through
        None    : ideal digital weight"""
    mode = None

    def init_analog(self):
        self.mode, self.w_chip, self.n_std, self.K, self.E = None, None, None, None, None
        self.sigma_train = 0.0

    def eff_weight(self):
        w = self.weight
        if self.mode == "chip":
            return self.w_chip
        if self.mode == "gain":
            return self.K * w + self.E
        if self.mode == "noise":
            with torch.no_grad():
                s = w.abs().max().clamp_min(1e-12)
                gp = (w.clamp_min(0) / s + self.sigma_train * torch.randn_like(w)).clamp(0, 1)
                gn = ((-w).clamp_min(0) / s + self.sigma_train * torch.randn_like(w)).clamp(0, 1)
                wn = s * (gp - gn)
            return w + (wn - w).detach()
        return w

    def add_noise(self, out):
        if self.mode == "chip" and self.n_std is not None:
            shape = (1, -1, 1, 1) if out.dim() == 4 else (1, -1)
            out = out + self.n_std.view(shape) * torch.randn_like(out)
        return out

    def adc_sum(self, op):
        """Mode 'chipq': sum over reads of scale * ADC(analog read + read noise). All reads
        of the layer are computed in ONE op on the stacked kernels (same result, faster)."""
        M = self.weight.shape[0]
        Y = op(self.w_reads)
        out = 0.0
        for k, (sc, sd) in enumerate(self.read_meta):
            y = Y[:, k * M:(k + 1) * M]
            shape = (1, -1, 1, 1) if y.dim() == 4 else (1, -1)
            if sd > 0:
                y = y + sd * torch.randn_like(y)
            dims = [d for d in range(y.dim()) if d != 1]
            if self.record:                                  # ADC range calibration
                mx = y.abs().amax(dim=dims)
                self.fs[k] = mx if self.fs[k] is None else torch.maximum(self.fs[k], mx)
            elif self.bits is not None:
                L = 2 ** (self.bits - 1) - 1                # signed, symmetric levels
                d = (self.fs[k] / L).clamp_min(1e-12).view(shape)
                y = torch.clamp(torch.round(y / d), -L, L) * d
            out = out + sc.view(shape) * y
        return out

    # crossbar view: rows = inputs (C_in*k*k), cols = outputs
    def matrix(self):
        return self.weight.detach().reshape(self.weight.shape[0], -1).T.double().numpy()

    def from_matrix(self, A):
        return torch.as_tensor(A.T.reshape(self.weight.shape), dtype=self.weight.dtype)


class AConv(nn.Conv2d, _Analog):
    def __init__(self, *a, **k):
        super().__init__(*a, bias=False, **k)
        self.init_analog()

    def forward(self, x):
        if self.mode == "chipq":
            return self.adc_sum(lambda w: F.conv2d(x, w, None, self.stride, self.padding))
        if self.mode == "rot":
            from .rotate import rot_forward
            return rot_forward(self, x, lambda a, w: F.conv2d(a, w, None, self.stride, self.padding))
        return self.add_noise(F.conv2d(x, self.eff_weight(), None, self.stride, self.padding))


class ALinear(nn.Linear, _Analog):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.init_analog()

    def forward(self, x):
        if self.mode == "chipq":
            return self.adc_sum(lambda w: F.linear(x, w)) + self.bias
        if self.mode == "rot":
            from .rotate import rot_forward
            return rot_forward(self, x, lambda a, w: F.linear(a, w)) + self.bias
        return self.add_noise(F.linear(x, self.eff_weight())) + self.bias   # bias is digital


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1, self.b1 = AConv(cin, cout, 3, stride=stride, padding=1), nn.BatchNorm2d(cout)
        self.c2, self.b2 = AConv(cout, cout, 3, stride=1, padding=1), nn.BatchNorm2d(cout)
        self.stride, self.pad = stride, cout - cin

    def forward(self, x):
        y = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        sc = x[:, :, ::self.stride, ::self.stride] if self.stride > 1 else x
        if self.pad:                        # 'option A' shortcut: no weights (He et al.)
            sc = F.pad(sc, (0, 0, 0, 0, 0, self.pad))
        return F.relu(y + sc)


class ResNet20(nn.Module):
    def __init__(self, width=16, n_cls=10):
        super().__init__()
        self.conv, self.bn = AConv(3, width, 3, padding=1), nn.BatchNorm2d(width)
        blocks, c = [], width
        for cout, st in ((width, 1), (2 * width, 2), (4 * width, 2)):
            for k in range(3):
                blocks.append(Block(c, cout, st if k == 0 else 1))
                c = cout
        self.blocks = nn.Sequential(*blocks)
        self.fc = ALinear(c, n_cls)

    def forward(self, x):
        x = self.blocks(F.relu(self.bn(self.conv(x))))
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))

    def analog(self):
        return [m for m in self.modules() if isinstance(m, _Analog)]

    def set_mode(self, mode):
        for m in self.analog():
            m.mode = mode

    def clip_(self, k):
        """Weight clipping to +-k * std, per layer (Joshi et al. 2020), after each step."""
        with torch.no_grad():
            for m in self.analog():
                c = k * m.weight.std()
                m.weight.clamp_(-c, c)


# ------------------------------------------------------------------ training-time chip
def chip_gain(W, cfg, rng):
    """Same as cim.nonideal.chip_weights_and_gain (non-PCM path) with the fast exact solver:
    returns (W_eff, K) with W_eff ~= K * W + e. Checked against the original in tests."""
    G_pos, G_neg, s = weights_to_conductances(W)
    P_pos, P_neg = _array(G_pos, cfg, rng), _array(G_neg, cfg, rng)
    A_pos = ir_tiled_fast(P_pos, cfg.r_wire, cfg.tile_rows, _rd(cfg))
    A_neg = ir_tiled_fast(P_neg, cfg.r_wire, cfg.tile_rows, _rd(cfg))
    We = s * (A_pos - A_neg) / G_MAX
    drift = cfg.drift_ratio ** cfg.nu_mean if (cfg.drift_ratio != 1.0 and cfg.drift_comp) else 1.0
    We = We * drift
    P = np.where(W >= 0, P_pos, P_neg)
    A = np.where(W >= 0, A_pos, A_neg)
    K = np.where(P > 1e-3, A / np.maximum(P, 1e-3), 1.0) * drift
    return We, np.clip(K, 0.0, 2.0)


def set_train_chip(model, cfg, rng):
    """Draw one chip and load its gain map K and residual E into every analog layer."""
    for m in model.analog():
        W = m.matrix()
        We, K = chip_gain(W, cfg, rng)
        m.K = m.from_matrix(K)
        m.E = m.from_matrix(We - K * W)
        m.mode = "gain"


# ------------------------------------------------------------------ evaluation-time chip
def tiles_of(n, t):
    t = t if 0 < t < n else n
    return [slice(i, min(i + t, n)) for i in range(0, n, t)]


def _rd(cfg):
    rd = getattr(cfg, "r_driver", -1.0)
    return None if rd is None or rd < 0 else rd


def raw_layer(W, cfg, rng):
    """Program W onto one chip; return raw effective arrays (same chain as Exp 9's
    raw_layer, with the fast exact IR solver)."""
    G_pos, G_neg, s = weights_to_conductances(W)
    if cfg.pcm_t >= 0:
        At, A0 = [], []
        for G in (G_pos, G_neg):
            Gp, nu = pcm.program(G, rng)
            Gp, sv = _faults(Gp, cfg, rng)
            Gt = pcm.at_time(Gp, nu, cfg.pcm_t, rng)
            Gt = np.where(np.isnan(sv), Gt, sv)
            A0.append(ir_tiled_fast(Gp, cfg.r_wire, cfg.tile_rows, _rd(cfg)))
            At.append(ir_tiled_fast(Gt, cfg.r_wire, cfg.tile_rows, _rd(cfg)))
        W0, Wt = A0[0] - A0[1], At[0] - At[1]
        g = max(np.abs(W0).mean(), 1e-4) / max(np.abs(Wt).mean(), 1e-4)
        return dict(A=At, G=(G_pos, G_neg), s=s, g=g)
    A = [ir_tiled_fast(_array(G, cfg, rng), cfg.r_wire, cfg.tile_rows, _rd(cfg)) for G in (G_pos, G_neg)]
    g = cfg.drift_ratio ** cfg.nu_mean if (cfg.drift_ratio != 1.0 and cfg.drift_comp) else 1.0
    return dict(A=A, G=(G_pos, G_neg), s=s, g=g)


def tile_reads(raw, tiles, rms, eta, protocol, rng, repeats=32):
    """The analog column READS of one calibrated chip layer, one entry per (tile, G+/G- read):
    (R, scale, std) with R the N x M analog matrix seen by that read (zero outside its tile;
    DAC row attenuation included), scale the per-column DIGITAL factor applied after the ADC,
    std the read-noise std of that read. The layer output is sum_k scale_k * ADC(x R_k + n_k).
       recal       : no row/column correction in analog; G+ and G- subtracted in analog
                     (one noisy read per tile), global drift factor g applied digitally.
       SC+recal    : row x column calibration from NOISY one-hot reads (each averaged over
                     `repeats` reads; separate G+ / G- reads), rows attenuated to the weakest
                     row of the tile (s_i = r_min / r_i <= 1, DAC-realisable), columns scaled
                     back digitally -- which also scales their read noise.
       SCmed+recal : rows attenuated only down to the median row gain."""
    s = raw["s"]
    noise = [eta * r for r in rms]
    N, M = raw["A"][0].shape
    reads = []
    if protocol == "recal":
        D = s * (raw["A"][0] - raw["A"][1]) / G_MAX
        for k, sl in enumerate(tiles):
            R = np.zeros((N, M))
            R[sl] = D[sl]
            reads.append((R, np.full(M, raw["g"]), noise[k]))
        return reads
    for k, sl in enumerate(tiles):
        meas = []
        for A in raw["A"]:
            n = noise[k] / np.sqrt(repeats) * G_MAX / s
            meas.append(A[sl] + n * rng.standard_normal(A[sl].shape))
        r, (cp, cn) = _fit_separable_ls(meas, [raw["G"][0][sl], raw["G"][1][sl]])
        r = np.maximum(r, 1e-6)
        ref = r.min() if protocol == "SC+recal" else np.median(r)
        srow = np.minimum(1.0, ref / r)
        for A, col in ((raw["A"][0], 1.0 / (ref * cp)), (raw["A"][1], -1.0 / (ref * cn))):
            R = np.zeros((N, M))
            R[sl] = srow[:, None] * s / G_MAX * A[sl]
            reads.append((R, col, noise[k]))
    return reads


def fold_layer(raw, tiles, rms, eta, protocol, rng, repeats=32):
    """Effective matrix (N x M) and per-column noise std of one calibrated chip layer with an
    ideal (unquantised) ADC: all reads are linear, so they fold into one kernel plus one
    Gaussian term per column. Identical to experiments.exp9.ChipLayer (tests/test_cnn.py)."""
    reads = tile_reads(raw, tiles, rms, eta, protocol, rng, repeats)
    Weff = sum(sc[None, :] * R for R, sc, _ in reads)
    var = sum(sc ** 2 * sd ** 2 for _, sc, sd in reads)
    return Weff, np.sqrt(var)


def set_adc_layer(m, reads, bits):
    """Load the per-read form of a chip layer (mode 'chipq'): each read is computed
    separately, gets its read noise, is quantised by a per-column ADC with `bits` bits
    (None = ideal ADC) and full scale m.fs[k], then scaled digitally and summed."""
    m.w_reads = torch.cat([m.from_matrix(R) for R, _, _ in reads], 0)
    m.read_meta = [(torch.as_tensor(sc, dtype=torch.float32), float(sd)) for _, sc, sd in reads]
    m.bits, m.fs, m.record = bits, [None] * len(reads), False
    m.mode = "chipq"


def layer_inputs(model, X):
    """Inputs seen by every analog layer of the IDEAL network (eval mode) on X."""
    ins, hooks = {}, []
    for i, m in enumerate(model.analog()):
        hooks.append(m.register_forward_hook(lambda mod, a, o, i=i: ins.__setitem__(i, a[0])))
    model.set_mode(None)
    model.eval()
    with torch.no_grad():
        model(X)
    for h in hooks:
        h.remove()
    return ins


def tile_rms(model, X, tile_rows):
    """RMS of the ideal analog output of each tile of each layer on X (Exp 9 noise scale)."""
    ins = layer_inputs(model, X)
    out = []
    for i, m in enumerate(model.analog()):
        W = m.weight.detach()
        flat = W.reshape(W.shape[0], -1)
        res = []
        for sl in tiles_of(flat.shape[1], tile_rows):
            mask = torch.zeros_like(flat)
            mask[:, sl] = 1
            Wt = (flat * mask).reshape(W.shape)
            with torch.no_grad():
                y = (F.conv2d(ins[i], Wt, None, m.stride, m.padding) if isinstance(m, AConv)
                     else F.linear(ins[i], Wt))
            res.append(float(y.pow(2).mean().sqrt()))
        out.append(res)
    return out


@torch.no_grad()
def recalibrate(model, Xc, ref_logits):
    """Label-free per-chip recalibration (Exp 6 idea, AdaBN): re-estimate every BatchNorm's
    statistics on the chip from the unlabeled calibration images (this is a per-column affine
    after each analog conv that matches the chip's column mean/std to the ideal ones), then a
    per-column affine on the analog classifier's outputs matching the stored ideal logit
    mean/std. Returns the classifier affine (a, c)."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None                  # cumulative average = exact batch statistics
            m.train()
    model(Xc)
    model.eval()
    z = model(Xc)
    mu, sd = ref_logits
    a = sd / (z.std(0) + 1e-6)
    c = mu - a * z.mean(0)
    return a, c


def accuracy(model, X, y, aff=None, bs=1000):
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            z = model(X[i:i + bs])
            if aff is not None:
                z = aff[0] * z + aff[1]
            correct += int((z.argmax(1) == y[i:i + bs]).sum())
    return correct / len(X)

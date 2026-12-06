"""
mlp.py -- a tiny 2-layer network in pure numpy (no frameworks, on purpose:
every line is visible, nothing hidden), plus three ways to train it:

    'clean'       : ordinary training, as if hardware were perfect
    'noise'       : noise injection -- every step, run forward/backward through
                    weights as a noisy chip would hold them, but update the
                    clean weights (straight-through)
    'noise_clip'  : 'noise' + clip weights to +-k*std. Reason: the conductance
                    scale is set by max|W|; outliers shrink everyone else's
                    signal relative to the (fixed) noise floor.

Biases and ReLU are treated as digital/ideal. Only the matrix multiplies
(the part a crossbar would do) are analog.
"""
import numpy as np
from .crossbar import effective_weights, adc


class MLP:
    def __init__(self, n_in, n_hid, n_out, rng):
        self.W1 = rng.standard_normal((n_in, n_hid)) * np.sqrt(2.0 / n_in)
        self.b1 = np.zeros(n_hid)
        self.W2 = rng.standard_normal((n_hid, n_out)) * np.sqrt(2.0 / n_hid)
        self.b2 = np.zeros(n_out)
        self.adc_range = None  # filled by calibrate()

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    # ---- forward -------------------------------------------------------
    def _adc_matmul(self, x, W, layer, bits, tile_rows):
        """x @ W read through ADCs. With tile_rows > 0 the rows are split into
        tiles; EACH tile has its own ADC (own calibrated range) and the digitised
        partial sums are added digitally -- this is what tiling really costs."""
        n = W.shape[0]
        if tile_rows <= 0 or tile_rows >= n:
            return adc(x @ W, bits, self.adc_range[layer])
        out = 0.0
        for k, i in enumerate(range(0, n, tile_rows)):
            out = out + adc(x[:, i:i + tile_rows] @ W[i:i + tile_rows], bits,
                            self.tile_ranges[(layer, tile_rows)][k])
        return out

    def forward(self, X, W1=None, W2=None, adc_bits=None, tile_rows=0):
        """Forward pass. W1/W2 default to the clean weights; pass the 'chip'
        weights to simulate hardware. Returns logits and cache for backprop."""
        W1 = self.W1 if W1 is None else W1
        W2 = self.W2 if W2 is None else W2
        z1 = X @ W1 if adc_bits is None else self._adc_matmul(X, W1, 0, adc_bits, tile_rows)
        z1 = z1 + self.b1
        a1 = np.maximum(z1, 0)
        z2 = a1 @ W2 if adc_bits is None else self._adc_matmul(a1, W2, 1, adc_bits, tile_rows)
        z2 = z2 + self.b2
        return z2, (X, z1, a1, W1, W2)

    def calibrate(self, X, pct=99.9, tile_sizes=(8, 16, 32)):
        """Choose ADC input ranges from the ideal (noise-free) activations:
        one range per layer, and one per tile for each tile size."""
        z1 = X @ self.W1
        a1 = np.maximum(z1 + self.b1, 0)
        z2 = a1 @ self.W2
        self.adc_range = (np.percentile(np.abs(z1), pct),
                          np.percentile(np.abs(z2), pct))
        self.tile_ranges = {}
        for t in tile_sizes:
            for layer, (x, W) in enumerate(((X, self.W1), (a1, self.W2))):
                self.tile_ranges[(layer, t)] = [
                    np.percentile(np.abs(x[:, i:i + t] @ W[i:i + t]), pct)
                    for i in range(0, W.shape[0], t)]

    # ---- label-free per-chip recalibration (Experiment 6) ----------------
    def reference_stats(self, Xc):
        """Per-column mean/std of the IDEAL (digital) pre-activations on a small unlabeled
        calibration set. Computed once at design time; 2 numbers per column are stored."""
        z1 = Xc @ self.W1 + self.b1
        a1 = np.maximum(z1, 0)
        z2 = a1 @ self.W2 + self.b2
        return [(z1.mean(0), z1.std(0) + 1e-6), (z2.mean(0), z2.std(0) + 1e-6)]

    def recalibrate(self, Xc, W1c, W2c, adc_bits=None, tile_rows=0):
        """On ONE chip, with ~256 unlabeled inputs and no gradient / no weight change:
        choose a digital per-column affine (scale, shift) after the ADC so that each
        column's pre-activation mean/std on the chip match the stored ideal ones
        (layer 1 first, then layer 2 on the corrected layer-1 outputs). This is the
        AdaBN idea (Li et al. 2016) applied to the analog columns."""
        ref = self.reference_stats(Xc)
        aff = []
        x = Xc
        for layer, (W, (mu_r, sd_r)) in enumerate(((W1c, ref[0]), (W2c, ref[1]))):
            z = x @ W if adc_bits is None else self._adc_matmul(x, W, layer, adc_bits, tile_rows)
            z = z + (self.b1 if layer == 0 else self.b2)
            a = sd_r / (z.std(0) + 1e-6)
            b = mu_r - a * z.mean(0)
            aff.append((a, b))
            x = np.maximum(a * z + b, 0)
        return aff

    # ---- evaluation ----------------------------------------------------
    def accuracy_on_chip(self, X, y, sigma, adc_bits, rng, cfg=None, recal_X=None):
        """Program this network onto one simulated chip, measure accuracy.
        cfg (cim.nonideal.NonIdeal) enables the full chain (faults, drift,
        wire resistance); otherwise only programming noise `sigma`."""
        if cfg is None:
            W1 = effective_weights(self.W1, sigma, rng)
            W2 = effective_weights(self.W2, sigma, rng)
        else:
            from .nonideal import chip_weights
            W1 = chip_weights(self.W1, cfg, rng)
            W2 = chip_weights(self.W2, cfg, rng)
        tiles = cfg.tile_rows if cfg is not None else 0
        if recal_X is not None:
            (a1, c1), (a2, c2) = self.recalibrate(recal_X, W1, W2, adc_bits, tiles)
            z1 = (X @ W1 if adc_bits is None else self._adc_matmul(X, W1, 0, adc_bits, tiles)) + self.b1
            h = np.maximum(a1 * z1 + c1, 0)
            z2 = (h @ W2 if adc_bits is None else self._adc_matmul(h, W2, 1, adc_bits, tiles)) + self.b2
            logits = a2 * z2 + c2
        else:
            logits, _ = self.forward(X, W1, W2, adc_bits, tiles)
        return float(np.mean(np.argmax(logits, 1) == y))


def softmax_xent_grad(logits, y):
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    n = len(y)
    loss = -np.mean(np.log(p[np.arange(n), y] + 1e-12))
    g = p.copy()
    g[np.arange(n), y] -= 1
    return loss, g / n


def train(X, y, mode, sigma_train=0.0, clip_k=None, n_hid=64, epochs=150,
          lr=0.01, batch=64, seed=0, l1=0.0, phys_cfg=None, refresh=5, ste='additive',
          recal_train=False, n_calib=256):
    """Extra modes/options (Experiment 2):
      l1        : L1 penalty on the weights (lowers mean conductance)
      mode='physics': forward through the FULL simulated chip (phys_cfg:
                  noise, faults, drift, wire resistance solved exactly); the chip
                  is re-sampled every `refresh` steps (the solver is the slow
                  part); backward is straight-through to the clean weights."""
    rng = np.random.default_rng(seed)
    model = MLP(X.shape[1], n_hid, int(y.max()) + 1, rng)
    m = [np.zeros_like(p) for p in model.params()]
    v = [np.zeros_like(p) for p in model.params()]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            xb, yb = X[idx], y[idx]
            if mode == 'clean':
                W1, W2 = model.W1, model.W2
            elif mode == 'physics':
                if t % refresh == 0:   # re-sample chip; cache its DEVIATION from ideal
                    from .nonideal import chip_weights
                    cfg = phys_cfg(rng) if callable(phys_cfg) else phys_cfg  # callable = random chip
                    if ste == 'gain':   # Exp 6: W_eff = K*W + e, backward through K
                        from .nonideal import chip_weights_and_gain
                        (E1, K1), (E2, K2) = (chip_weights_and_gain(model.W1, cfg, rng),
                                              chip_weights_and_gain(model.W2, cfg, rng))
                        dev = (E1 - K1 * model.W1, E2 - K2 * model.W2)
                    else:
                        K1 = K2 = 1.0
                        dev = (chip_weights(model.W1, cfg, rng) - model.W1,
                               chip_weights(model.W2, cfg, rng) - model.W2)
                W1, W2 = K1 * model.W1 + dev[0], K2 * model.W2 + dev[1]
            else:  # noise injection: forward through a freshly 'programmed' chip
                W1 = effective_weights(model.W1, sigma_train, rng)
                W2 = effective_weights(model.W2, sigma_train, rng)
            if recal_train:
                # Exp 7: train WITH the label-free recalibration that will be used on the
                # chip. Per-column affine (s1,c1),(s2,c2) fitted on n_calib unlabeled training
                # images for the current chip (re-fitted when the chip changes, every step for
                # noise modes); treated as constants in the backward pass.
                if mode != 'physics' or t % refresh == 0:
                    Xc = X[rng.choice(len(X), n_calib, replace=False)]
                    (s1, c1), (s2, c2) = model.recalibrate(Xc, W1, W2)
                z1r = xb @ W1 + model.b1
                z1 = s1 * z1r + c1
                a1 = np.maximum(z1, 0)
                logits = s2 * (a1 @ W2 + model.b2) + c2
                _, g2 = softmax_xent_grad(logits, yb)
                g2 = g2 * s2
                gW2 = a1.T @ g2
                gb2 = g2.sum(0)
                gz1 = (g2 @ W2.T) * (z1 > 0) * s1
                gW1 = xb.T @ gz1
                gb1 = gz1.sum(0)
            else:
                logits, (X_, z1, a1, W1u, W2u) = model.forward(xb, W1, W2)
                _, g2 = softmax_xent_grad(logits, yb)
                gW2 = a1.T @ g2
                gb2 = g2.sum(0)
                ga1 = g2 @ W2u.T            # backprop THROUGH the noisy weights
                gz1 = ga1 * (z1 > 0)
                gW1 = X_.T @ gz1
                gb1 = gz1.sum(0)
            if mode == 'physics' and ste == 'gain':   # chain rule through W_eff = K*W + e
                gW1, gW2 = K1 * gW1, K2 * gW2
            if l1:
                gW1 = gW1 + l1 * np.sign(model.W1)
                gW2 = gW2 + l1 * np.sign(model.W2)
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for k, (p, g) in enumerate(zip(model.params(), grads)):  # Adam
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                p -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
            if mode in ('noise_clip', 'physics') and clip_k is not None:
                for W in (model.W1, model.W2):
                    c = clip_k * W.std()
                    np.clip(W, -c, c, out=W)
    model.calibrate(X)
    return model

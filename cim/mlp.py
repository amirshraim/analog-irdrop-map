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
    def forward(self, X, W1=None, W2=None, adc_bits=None):
        """Forward pass. W1/W2 default to the clean weights; pass the 'chip'
        weights to simulate hardware. Returns logits and cache for backprop."""
        W1 = self.W1 if W1 is None else W1
        W2 = self.W2 if W2 is None else W2
        z1 = X @ W1
        if adc_bits is not None:
            z1 = adc(z1, adc_bits, self.adc_range[0])
        z1 = z1 + self.b1
        a1 = np.maximum(z1, 0)
        z2 = a1 @ W2
        if adc_bits is not None:
            z2 = adc(z2, adc_bits, self.adc_range[1])
        z2 = z2 + self.b2
        return z2, (X, z1, a1, W1, W2)

    def calibrate(self, X, pct=99.9):
        """Choose ADC input ranges from the ideal (noise-free) activations."""
        z1 = X @ self.W1
        a1 = np.maximum(z1 + self.b1, 0)
        z2 = a1 @ self.W2
        self.adc_range = (np.percentile(np.abs(z1), pct),
                          np.percentile(np.abs(z2), pct))

    # ---- evaluation ----------------------------------------------------
    def accuracy_on_chip(self, X, y, sigma, adc_bits, rng, cfg=None):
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
        logits, _ = self.forward(X, W1, W2, adc_bits)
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
          lr=0.01, batch=64, seed=0, l1=0.0, phys_cfg=None, refresh=5):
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
                    dev = (chip_weights(model.W1, cfg, rng) - model.W1,
                           chip_weights(model.W2, cfg, rng) - model.W2)
                W1, W2 = model.W1 + dev[0], model.W2 + dev[1]
            else:  # noise injection: forward through a freshly 'programmed' chip
                W1 = effective_weights(model.W1, sigma_train, rng)
                W2 = effective_weights(model.W2, sigma_train, rng)
            logits, (X_, z1, a1, W1u, W2u) = model.forward(xb, W1, W2)
            _, g2 = softmax_xent_grad(logits, yb)
            gW2 = a1.T @ g2
            gb2 = g2.sum(0)
            ga1 = g2 @ W2u.T            # backprop THROUGH the noisy weights
            gz1 = ga1 * (z1 > 0)
            gW1 = X_.T @ gz1
            gb1 = gz1.sum(0)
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

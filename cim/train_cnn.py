"""
train_cnn.py -- training loops for the ResNet-20 of cim.cnn on CIFAR-10.

Protocol (the usual one for hardware-aware training, e.g. Rasch et al. Nat. Commun. 2023):
one digital network is trained first ("pretraining"), then EVERY method starts from that
same network and gets the same fine-tuning budget (epochs, learning rate, data order seed).
So differences between methods come from the fine-tuning method only.

Methods (fine-tuning):
  clean          : ordinary training, ideal weights.
  noise+clip     : forward through weights with additive programming noise on the
                   differential pair (sigma_train x G_MAX, straight-through), weights clipped
                   to +-clip_k x std after each step (Joshi et al. Nat. Commun. 2020).
  DR+clip+gain   : ours (Exp 3-9): every `refresh` steps a NEW random chip is drawn from the
                   chip family (experiments.exp6.sample_family: wire resistance, stuck devices,
                   noise level, drift spread, tiling) and solved exactly for IR drop; forward
                   uses W_eff = K*W + E (gain map K of that chip), backward goes through K.
BatchNorm runs in training mode during fine-tuning: its per-channel normalisation of the
chip's outputs is the CNN form of "recalibration inside training" (RT of Exp 7-9).
"""
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import cnn


def augment(xb, rng):
    """Standard CIFAR augmentation: random crop 32 from zero-padded 40, random h-flip."""
    B = xb.shape[0]
    p = F.pad(xb, (4, 4, 4, 4))
    dx, dy = rng.integers(0, 9, B), rng.integers(0, 9, B)
    out = torch.stack([p[i, :, dy[i]:dy[i] + 32, dx[i]:dx[i] + 32] for i in range(B)])
    flip = torch.from_numpy(rng.random(B) < 0.5)
    out[flip] = out[flip].flip(3)
    return out


def set_bn_reference(model, X, n=2000, seed=0):
    """Ideal-network BatchNorm statistics (the stored 'reference' of the deployed model)."""
    idx = np.random.default_rng(seed).choice(len(X), n, replace=False)
    model.set_mode(None)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.reset_running_stats()
                m.momentum = None
                m.train()
        for i in range(0, n, 500):
            model(torch.from_numpy(X[idx[i:i + 500]]))
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = 0.1
    model.eval()


def run(model, X, y, epochs, lr, seed, method="clean", sigma_train=0.15, clip_k=None,
        family=None, refresh=50, bs=128, wd=5e-4, log=None):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True,
                          weight_decay=wd)
    steps = epochs * (len(X) // bs)
    t, t0, chip_s = 0, time.time(), 0.0
    for m in model.analog():
        m.sigma_train = sigma_train
    for ep in range(epochs):
        order = rng.permutation(len(X))
        model.train()
        tot, n = 0.0, 0
        for i in range(0, len(X) - bs + 1, bs):
            for g in opt.param_groups:
                g["lr"] = 0.5 * lr * (1 + math.cos(math.pi * t / steps))
            if method == "DR+clip+gain" and t % refresh == 0:
                tc = time.time()
                cnn.set_train_chip(model, family(rng), rng)
                chip_s += time.time() - tc
            elif method == "noise+clip":
                model.set_mode("noise")
            elif method == "clean":
                model.set_mode(None)
            idx = order[i:i + bs]
            xb = augment(torch.from_numpy(X[idx]), rng)
            loss = F.cross_entropy(model(xb), torch.from_numpy(y[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if clip_k is not None:
                model.clip_(clip_k)
            tot, n, t = tot + float(loss.detach()), n + 1, t + 1
        if log:
            log(f"    [{method} s{seed}] epoch {ep + 1}/{epochs} loss {tot / n:.3f} "
                f"({time.time() - t0:.0f}s, chip draws {chip_s:.0f}s)")
    model.set_mode(None)
    for m in model.analog():
        m.K = m.E = None
    set_bn_reference(model, X, seed=seed)
    return model

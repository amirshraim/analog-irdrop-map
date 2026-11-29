"""Diagnostic for Experiment 1: why does weight clipping hurt under wire resistance?
Hypothesis: clipping shrinks max|W|, so every weight maps to a LARGER fraction of
G_MAX -> higher mean conductance -> more current on each wire -> more IR drop.
Run: python -m experiments.diag_ir_mechanism"""
import numpy as np
from cim.mlp import train
from cim.data import load
from cim.crossbar import weights_to_conductances
from cim.nonideal import ir_drop_matrix

Xtr, Xte, ytr, yte = load()
cfgs = {"clean": dict(mode="clean"),
        "noise": dict(mode="noise", sigma_train=0.15),
        "noise_clip": dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5)}
r = 0.005
print(f"{'method':<11}{'mean G (G+ + G-)':>18}{'max col-sum G':>15}{'sum A/sum G @r=.005 (layer1)':>32}")
for n, c in cfgs.items():
    mg, cs, sr = [], [], []
    for s in range(3):
        m = train(Xtr, ytr, seed=s, **c)
        Gp, Gn, _ = weights_to_conductances(m.W1)
        mg.append((Gp + Gn).mean()); cs.append(max(Gp.sum(0).max(), Gn.sum(0).max()))
        sr.append(ir_drop_matrix(Gp, r).sum() / Gp.sum())
    print(f"{n:<11}{np.mean(mg):>18.3f}{np.mean(cs):>15.1f}{np.mean(sr):>32.3f}")

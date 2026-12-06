"""
Ablation: is it the injected NOISE or the weight CLIPPING that helps?
  clip only   : mode='noise_clip' with sigma_train=0  (clipping, no noise)
  noise only  : mode='noise'
  both        : mode='noise_clip', sigma_train=0.15
  and clip strength k in {1.5, 2.0, 2.5, 3.5}
Same protocol as exp0 (5 seeds x 40 chips). Run: python -m experiments.ablation_clip
"""
import numpy as np
from cim.mlp import train
from cim.data import load

Xtr, Xte, ytr, yte = load()
EVAL = [0.0, 0.1, 0.2, 0.3]


def evaluate(cfg):
    out = []
    for s in EVAL:
        accs = []
        for seed in range(5):
            m = train(Xtr, ytr, seed=seed, **cfg)
            rng = np.random.default_rng(1000 + seed)
            accs.append(np.mean([m.accuracy_on_chip(Xte, yte, s, None, rng) for _ in range(40)]))
        out.append(np.mean(accs) * 100)
    return out


print(f"{'config':<34}" + "".join(f"sigma={s:<6}" for s in EVAL))
rows = {
    "clean (reference)": dict(mode="clean"),
    "noise only (0.15)": dict(mode="noise", sigma_train=0.15),
    "clip only k=2.5": dict(mode="noise_clip", sigma_train=0.0, clip_k=2.5),
    "noise 0.15 + clip k=1.5": dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5),
    "noise 0.15 + clip k=2.0": dict(mode="noise_clip", sigma_train=0.15, clip_k=2.0),
    "noise 0.15 + clip k=2.5": dict(mode="noise_clip", sigma_train=0.15, clip_k=2.5),
    "noise 0.15 + clip k=3.5": dict(mode="noise_clip", sigma_train=0.15, clip_k=3.5),
}
for name, cfg in rows.items():
    print(f"{name:<34}" + "".join(f"{a:<12.1f}" for a in evaluate(cfg)))

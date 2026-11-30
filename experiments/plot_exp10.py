"""Figure for Experiment 10:  python -m experiments.plot_exp10  -> results/exp10.png"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "results"
st = json.loads((OUT / "exp10.json").read_text())
M = {"clean": ("clean (digital)", "#9e9e9e"), "noise+clip": ("noise+clip (baseline)", "#3b75af"),
     "DR+clip+gain": ("DR+clip+gain (ours)", "#d1495b")}
ETAS, PROT = ("0.0", "0.01", "0.03"), ("recal", "SC+recal", "SCmed+recal")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for n, (lab, c) in M.items():
    w = st["worst"][n]
    ax[0].plot([0, 1, 3], [max(w[f"{e}|{p}"] for p in PROT) for e in ETAS], "-o", color=c, label=lab)
    ax[0].plot([0, 1, 3], [w[f"{e}|recal"] for e in ETAS], ":", color=c)
ax[0].set(xlabel="read noise eta (% of RMS output)", ylabel="worst in-family accuracy (%)",
          title="A. our simulator: worst chip of the family\n(solid: best calibration, dotted: per-column only)")
ax[0].legend(fontsize=8)
sc = list(st["table"])
x = np.arange(len(sc))
for k, (n, (lab, c)) in enumerate(M.items()):
    v = [st["table"][s][n]["0.01|recal"] for s in sc]
    ax[1].bar(x + (k - 1) * 0.27, v, 0.27, color=c, label=lab)
ax[1].set_xticks(x, [s.replace(" (", "\n(") for s in sc], rotation=70, fontsize=6.5)
ax[1].set(ylabel="accuracy (%)", title="B. our simulator, eta 1%, per-column recal, every scenario")
B = st.get("aihwkit", {})
ks = list(B)
x = np.arange(len(ks))
for k, (n, (lab, c)) in enumerate(M.items()):
    ax[2].bar(x + (k - 1) * 0.27, [B[s][n] for s in ks], 0.27, color=c, label=lab)
ax[2].set_xticks(x, [s.replace("aihwkit PCM 1 day, ", "") for s in ks])
ax[2].set(ylabel="accuracy (%)", title="C. independent simulator: IBM aihwkit\n(PCM, 1 day, 8-bit I/O, its IR-drop model)")
for a in ax:
    a.grid(alpha=.3)
    a.set_ylim(0, 100)
fig.tight_layout()
fig.savefig(OUT / "exp10.png", dpi=130)
print("wrote", OUT / "exp10.png")

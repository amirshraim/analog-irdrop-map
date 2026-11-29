"""Figure for Experiment 9: worst in-family accuracy vs read noise.
    python -m experiments.plot_exp9      -> results/exp9.png"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.exp6 import IN_FAMILY

R = Path(__file__).resolve().parent.parent / "results"
d = json.loads((R / "exp9.json").read_text())
raw, etas = d["raw"], (0.0, 0.01, 0.03)
SERIES = [  # (method, protocol, label, colour, marker) - fixed categorical order
    ("noise+clip+RT", "recal", "noise+clip+RT, column recal", "#257de0", "o", 6),
    ("noise+clip+RT", "SC+recal", "noise+clip+RT, row x column (exact)", "#f47230", "s", 0),
    ("noise+clip+RT", "SCmed+recal", "noise+clip+RT, row x column (median)", "#f2a600", "D", 0),
    ("DR+clip+gain+RT", "recal", "DR+clip+gain+RT (family), column recal", "#00b894", "^", -6),
]


def worst(n, p, e):
    k = f"{e}|{p}"
    seeds = raw[k]["ideal chip"][n].keys()
    v = [100 * min(raw[k][sc][n][s] for sc in IN_FAMILY) for s in seeds]
    return np.mean(v), np.std(v, ddof=1)


fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
x = np.array(etas) * 100
for n, p, lab, col, mk, dy in SERIES:
    m, s = np.array([worst(n, p, e) for e in etas]).T
    ax.errorbar(x, m, yerr=s, color=col, marker=mk, markersize=7, lw=2, capsize=3,
                markeredgecolor="white", markeredgewidth=1.2)
    ax.annotate(lab, (x[-1], m[-1]), xytext=(8, dy), textcoords="offset points",
                va="center", fontsize=7.5, color="#191919")
ax.set_xlabel("read-chain noise, % of ideal column RMS (1% ~ an ideal 8-bit ADC)")
ax.set_ylabel("worst in-family accuracy, %")
ax.set_title("Exp 9: row x column calibration needs a quiet read chain; family training does not",
             fontsize=9, loc="left")
ax.set_xticks(x)
ax.set_xlim(-0.2, 5.6)
ax.set_ylim(0, 85)
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.text(0, 2, "mean of 5 seeds x 5 chips per scenario; bars = seed std", fontsize=7, color="#666666")
fig.tight_layout()
fig.savefig(R / "exp9.png")
print("wrote", R / "exp9.png")

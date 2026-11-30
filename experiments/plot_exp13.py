"""Design-map figure for Exp 13:  python -m experiments.plot_exp13 -> results/exp13.png"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.exp10 import SEEDS

OUT = Path(__file__).resolve().parent.parent / "results"
cells = json.loads((OUT / "exp13.json").read_text())["cells"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
col = {128: "#9e9e9e", 256: "#3b75af", 512: "#d1495b"}
for t in (128, 256, 512):
    c = sorted([x for x in cells if x["t"] == t], key=lambda x: x["k"])
    k = [x["k"] for x in c]
    for a, key, title in ((ax[0], "d", "with each method's best calibration"),
                          (ax[1], "d_recal_only", "per-column recal only (no array reads)")):
        m = np.array([x[key][0] for x in c]); lo = np.array([x[key][1] for x in c]); hi = np.array([x[key][2] for x in c])
        a.plot(k, m, "-o", color=col[t], label=f"{t} rows per bit line")
        a.fill_between(k, lo, hi, color=col[t], alpha=.15)
        a.set_title(f"family training - baseline, read noise 1%\n{title}", fontsize=10)
for a in ax:
    a.axhline(0, color="k", lw=.8)
    a.axvspan(4e-4, 1.2e-2, color="#2e7d32", alpha=.08)
    a.text(5e-4, a.get_ylim()[1] * .85 if a.get_ylim()[1] > 0 else 1, "real chips\n(NeuRRAM, Ricci 2026)", fontsize=7, color="#2e7d32")
    a.set_xscale("log"); a.set_xlabel("k = r x rows (IR-drop strength)"); a.set_ylabel("accuracy difference (points)")
    a.grid(alpha=.3); a.legend(fontsize=8)
ax[0].set_xlim(3e-4, 1); ax[1].set_xlim(3e-4, 1)
fig.tight_layout(); fig.savefig(OUT / "exp13.png", dpi=130); print("ok")

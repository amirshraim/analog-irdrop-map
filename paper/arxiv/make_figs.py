"""Figures for the arXiv version of the paper, made only from files in results/.
Run from the repository root:  python paper/arxiv/make_figs.py
fig_irmodel.pdf : relative output error vs ngspice (results/exp11.json)
fig_designmap.pdf : design map over k = r x rows (results/exp13_eval.jsonl via results/exp13.json)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})

# ---- Fig. 1: IR-drop model accuracy against ngspice -------------------------------------
res = json.load(open(ROOT / "results/exp11.json"))["results"]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
cases = ["uniform 256x64", "uniform 512x64", "uniform 576x64"]
for ax, case in zip(axs, cases):
    rows = sorted([x for x in res if x["case"] == case], key=lambda x: x["r"])
    r = [x["r"] for x in rows]
    for key, lab, c, m in (("ours", "exact Kirchhoff solve (ours)", "#2a6fb0", "o"),
                           ("aihwkit", "aihwkit 1.2.0 ir_drop model", "#c0392b", "s"),
                           ("ideal", "no IR-drop model", "#888888", "^")):
        ax.plot(r, [np.median(x[key]) for x in rows], marker=m, color=c, label=lab, lw=1.2, ms=4)
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(case.replace("uniform ", "") + " array", fontsize=8)
    ax.set_xlabel(r"$r$ = wire resistance per cell $\times\,G_{\max}$")
    ax.grid(alpha=0.25, which="major")
axs[0].set_ylabel("relative output error vs ngspice")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7, loc="upper center", ncol=3)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(OUT / "fig_irmodel.pdf")

# ---- Fig. 2: design map --------------------------------------------------------------------
cells = json.load(open(ROOT / "results/exp13.json"))["cells"]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
cols = {128: "#999999", 256: "#2a6fb0", 512: "#c0392b"}
for ax, key, title in ((axs[0], "d", "(a) each method with its best calibration"),
                       (axs[1], "d_recal_only", "(b) label-free per-column recal only")):
    ax.axvspan(4e-4, 1.2e-2, color="#2e8b57", alpha=0.10, lw=0)
    ax.text(5e-4, 0.92, "real analog-AI\nchips", transform=ax.get_xaxis_transform(),
            fontsize=6.5, color="#2e6b47", va="top")
    for t in (128, 256, 512):
        cs = sorted([c for c in cells if c["t"] == t], key=lambda c: c["k"])
        k = [c["k"] for c in cs]; m = [c[key][0] for c in cs]
        lo = [c[key][1] for c in cs]; hi = [c[key][2] for c in cs]
        ax.plot(k, m, marker="o", ms=3.5, lw=1.2, color=cols[t], label=f"{t} rows per bit line")
        ax.fill_between(k, lo, hi, color=cols[t], alpha=0.15, lw=0)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xscale("log"); ax.set_xlim(3e-4, 1.0)
    ax.set_xlabel(r"$k = r \times$ rows (IR-drop strength)")
    ax.set_title(title, fontsize=8); ax.grid(alpha=0.25)
axs[0].set_ylabel("accuracy: family training $-$\nnoise+clip (points)")
axs[0].legend(frameon=False, fontsize=6.5, loc="center left")
fig.tight_layout()
fig.savefig(OUT / "fig_designmap.pdf")
print("figures written to", OUT)

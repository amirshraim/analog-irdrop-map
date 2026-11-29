"""Plot Experiment 4 from results/exp4.json (small multiples: one panel per method).
Run: python -m experiments.plot_exp4"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "results"


def make_plot():
    r = json.loads((OUT / "exp4.json").read_text())
    g, thresh = r["grid"], r["threshold"]
    sram = r["digital_nJ"]["sram_total"]
    tile_col = {"none": "#257de0", "32": "#f47230", "16": "#00b894", "8": "#f2a600"}
    tile_mk = {"none": "o", "32": "s", "16": "^", "8": "D"}
    bits = ["4", "5", "6", "7", "8"]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.4), dpi=150, sharey=True)
    for ax, n in zip(axs, g):
        ax.set_facecolor("white")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bbbbbb")
        ax.grid(color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
        ax.tick_params(colors="#666666")
        for t, row in g[n].items():
            xs = [row[b]["energy_nJ"] for b in bits]
            ys = [row[b]["acc"] for b in bits]
            ax.plot(xs, ys, color=tile_col[t], marker=tile_mk[t], ms=5.5, lw=1.6,
                    markeredgecolor="white", markeredgewidth=0.8,
                    label=f"tiles: {'none' if t == 'none' else t + ' rows'}")
        ax.axhline(thresh, color="#999999", lw=0.9, ls=":")
        ax.axvline(sram, color="#666666", lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xlim(0.4, 12)
        ax.set_ylim(0, 100)
        ax.set_title(n, loc="left", color="#191919", fontsize=12)
        ax.set_xlabel("Energy / inference (nJ)", color="#666666")
    axs[0].set_ylabel("Test accuracy, combined hardware (%)", color="#666666")
    axs[0].text(sram * 0.93, 4, "digital 8-bit, SRAM weights", color="#666666", fontsize=8,
                ha="right", rotation=90, va="bottom")
    axs[0].text(0.42, thresh + 1.2, f"{thresh:.0f}% target", color="#888888", fontsize=8)
    axs[0].legend(frameon=False, loc="lower left", fontsize=8.5, labelcolor="#191919")
    fig.text(0.5, 0.005, "Each line: ADC bits 4 -> 8 (left to right). Same energy-model assumptions for all panels.",
             ha="center", color="#888888", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / "exp4.png", facecolor="white")


if __name__ == "__main__":
    make_plot()

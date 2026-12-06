"""
Experiment 0 -- where does a neural net break under crossbar noise?

Question 1: accuracy vs programming noise sigma (ADC ideal), 3 training methods.
Question 2: accuracy vs ADC bits at a fixed sigma.

Protocol (fixed BEFORE looking at results):
  * data: sklearn digits, 70/30 split, test set never used for training
  * 5 training seeds per method; for each trained net, 40 independent 'chips'
    (fresh noise draws) per setting. Reported: mean over all 200 chips and
    the std across the 5 training seeds (error bar = how much the METHOD
    varies, not just the noise).
  * methods: clean | noise (sigma_train=0.15) | noise_clip (sigma_train=0.15, k=2.5)
Run:  python -m experiments.exp0
"""
import json
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cim.mlp import train
from cim.data import load

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)

SIGMAS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
ADC_BITS = [2, 3, 4, 5, 6, 8, None]
SIGMA_FOR_ADC = 0.1
SEEDS = range(5)
N_CHIPS = 40
METHODS = {
    "clean":      dict(mode="clean"),
    "noise":      dict(mode="noise", sigma_train=0.15),
    "noise_clip": dict(mode="noise_clip", sigma_train=0.15, clip_k=2.5),
}


def main():
    Xtr, Xte, ytr, yte = load()
    t0 = time.time()
    models = {name: [train(Xtr, ytr, seed=s, **cfg) for s in SEEDS]
              for name, cfg in METHODS.items()}
    print(f"trained {sum(len(v) for v in models.values())} nets in {time.time()-t0:.0f}s")

    def measure(model, sigma, bits, seed):
        rng = np.random.default_rng(1000 + seed)
        return np.mean([model.accuracy_on_chip(Xte, yte, sigma, bits, rng)
                        for _ in range(N_CHIPS)])

    res = {"sigma": SIGMAS, "adc_bits": [b if b else 0 for b in ADC_BITS],
           "sigma_for_adc": SIGMA_FOR_ADC, "q1": {}, "q2": {}, "digital": {}}
    for name, ms in models.items():
        per_seed = np.array([[measure(m, s, None, i) for s in SIGMAS] for i, m in enumerate(ms)])
        res["q1"][name] = dict(mean=per_seed.mean(0).tolist(), std=per_seed.std(0).tolist())
        per_seed = np.array([[measure(m, SIGMA_FOR_ADC, b, i) for b in ADC_BITS] for i, m in enumerate(ms)])
        res["q2"][name] = dict(mean=per_seed.mean(0).tolist(), std=per_seed.std(0).tolist())
        res["digital"][name] = float(np.mean([np.mean(np.argmax(m.forward(Xte)[0], 1) == yte) for m in ms]))

    (OUT / "exp0.json").write_text(json.dumps(res, indent=1))

    # ---------- plot (validated default palette slots 1-3, light surface) ----------
    col = {"clean": "#257de0", "noise": "#f47230", "noise_clip": "#00b894"}
    mk = {"clean": "o", "noise": "s", "noise_clip": "^"}
    ls = {"clean": "-", "noise": "--", "noise_clip": "-."}
    lab = {"clean": "Trained clean", "noise": "Noise injection",
           "noise_clip": "Noise injection + weight clip"}
    ink, sub = "#191919", "#666666"
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150)
    for ax in axs:
        ax.set_facecolor("white")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bbbbbb")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.tick_params(colors=sub)
    ax = axs[0]
    for n in METHODS:
        m, s = np.array(res["q1"][n]["mean"]) * 100, np.array(res["q1"][n]["std"]) * 100
        ax.plot(SIGMAS, m, color=col[n], ls=ls[n], marker=mk[n], ms=6, lw=2, label=lab[n],
                markeredgecolor="white", markeredgewidth=1.2)
        ax.fill_between(SIGMAS, m - s, m + s, color=col[n], alpha=0.12, lw=0)
    ax.set_xlabel("Programming noise  σ  (fraction of full conductance range)", color=sub)
    ax.set_ylabel("Test accuracy (%)", color=sub)
    ax.set_title("Accuracy vs hardware noise", loc="left", color=ink, fontsize=12)
    ax.legend(frameon=False, labelcolor=ink, loc="lower left")
    ax = axs[1]
    xs = np.arange(len(ADC_BITS))
    for n in METHODS:
        m = np.array(res["q2"][n]["mean"]) * 100
        ax.plot(xs, m, color=col[n], ls=ls[n], marker=mk[n], ms=6, lw=2,
                markeredgecolor="white", markeredgewidth=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(b) if b else "ideal" for b in ADC_BITS])
    ax.set_xlabel(f"ADC bits   (noise fixed at σ = {SIGMA_FOR_ADC})", color=sub)
    ax.set_title("Accuracy vs ADC resolution", loc="left", color=ink, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "exp0.png", facecolor="white")

    # ---------- table ----------
    print("\nQ1  accuracy % (mean over 5 seeds x 40 chips)")
    print("sigma      " + "  ".join(f"{n:>10}" for n in METHODS))
    for i, s in enumerate(SIGMAS):
        print(f"{s:<10} " + "  ".join(f"{res['q1'][n]['mean'][i]*100:10.1f}" for n in METHODS))
    print("\nQ2  accuracy % at sigma =", SIGMA_FOR_ADC)
    print("bits       " + "  ".join(f"{n:>10}" for n in METHODS))
    for i, b in enumerate(ADC_BITS):
        print(f"{str(b):<10} " + "  ".join(f"{res['q2'][n]['mean'][i]*100:10.1f}" for n in METHODS))
    print("\ndigital (no analog) accuracy:", {k: round(v * 100, 1) for k, v in res["digital"].items()})


if __name__ == "__main__":
    main()

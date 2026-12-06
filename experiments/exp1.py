"""
Experiment 1 -- where does the strongest known baseline break?

Methods (trained exactly as before, 5 seeds each):
    clean | noise (sigma_train=0.15) | noise_clip (sigma_train=0.15, k=1.5)
Each non-ideality is swept ALONE (programming noise sigma=0, ADC ideal), then a
combined "realistic" scenario. Hypothesis written BEFORE running:
    H1: noise+clip handles random effects (faults, drift spread) well,
    H2: but NOT the systematic one (wire resistance / sneak paths).
Run:  python -m experiments.exp1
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
from cim.nonideal import NonIdeal

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
SEEDS = range(5)
METHODS = {
    "clean":      dict(mode="clean"),
    "noise":      dict(mode="noise", sigma_train=0.15),
    "noise_clip": dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5),
}
STUCK = [0.0, 0.01, 0.02, 0.05, 0.1]
NU_STD = [0.0, 0.01, 0.02, 0.04, 0.06]
RATIO, NU_MEAN = 1e4, 0.05
R_WIRE = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02]
COMBINED = NonIdeal(sigma=0.05, stuck=0.01, drift_ratio=RATIO, nu_mean=NU_MEAN,
                    nu_std=0.02, drift_comp=True, r_wire=0.005)


def main():
    Xtr, Xte, ytr, yte = load()
    t0 = time.time()
    models = {n: [train(Xtr, ytr, seed=s, **c) for s in SEEDS] for n, c in METHODS.items()}
    print(f"trained in {time.time()-t0:.0f}s")

    def run(cfg, n_chips):
        out = {}
        for name, ms in models.items():
            per_seed = []
            for i, m in enumerate(ms):
                rng = np.random.default_rng(2000 + i)
                per_seed.append(np.mean([m.accuracy_on_chip(Xte, yte, 0, None, rng, cfg)
                                         for _ in range(n_chips)]))
            out[name] = (100 * np.mean(per_seed), 100 * np.std(per_seed))
        return out

    res = {"stuck": {}, "drift": {}, "ir": {}, "combined": None, "drift_uncomp": None}
    for p in STUCK:
        res["stuck"][p] = run(NonIdeal(stuck=p), 40)
    for sd in NU_STD:
        res["drift"][sd] = run(NonIdeal(drift_ratio=RATIO, nu_mean=NU_MEAN, nu_std=sd), 40)
    res["drift_uncomp"] = run(NonIdeal(drift_ratio=RATIO, nu_mean=NU_MEAN, nu_std=0.0,
                                       drift_comp=False), 1)
    for r in R_WIRE:
        res["ir"][r] = run(NonIdeal(r_wire=r), 1)       # deterministic: one chip is exact
    res["combined"] = run(COMBINED, 10)
    print(f"all evaluated in {time.time()-t0:.0f}s")

    (OUT / "exp1.json").write_text(json.dumps(
        {k: ({str(a): b for a, b in v.items()} if isinstance(v, dict) and k in ("stuck", "drift", "ir") else v)
         for k, v in res.items()}, indent=1))

    # ---------------- table ----------------
    def table(title, xname, d):
        print(f"\n{title}")
        print(f"{xname:<10}" + "".join(f"{n:>16}" for n in METHODS))
        for x, v in d.items():
            print(f"{x:<10}" + "".join(f"{v[n][0]:>11.1f}±{v[n][1]:<4.1f}" for n in METHODS))
    table("Stuck-at faults (fraction of devices)", "stuck", res["stuck"])
    table("Drift, compensated (nu_std; t/t0=1e4, nu_mean=0.05)", "nu_std", res["drift"])
    print("\nDrift UNcompensated (nu_std=0):", {n: round(v[0], 1) for n, v in res["drift_uncomp"].items()})
    table("Wire resistance (r / R_on)", "r_wire", res["ir"])
    print("\nCombined realistic (sigma=.05, stuck=1%, drift nu_std=.02 compensated, r=.005):",
          {n: f"{v[0]:.1f}±{v[1]:.1f}" for n, v in res["combined"].items()})

    # ---------------- plot ----------------
    col = {"clean": "#257de0", "noise": "#f47230", "noise_clip": "#00b894"}
    mk = {"clean": "o", "noise": "s", "noise_clip": "^"}
    ls = {"clean": "-", "noise": "--", "noise_clip": "-."}
    lab = {"clean": "Trained clean", "noise": "Noise injection",
           "noise_clip": "Noise injection + clip (k=1.5)"}
    ink, sub = "#191919", "#666666"
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)
    panels = [("Stuck-at faults", "fraction of devices stuck", STUCK, res["stuck"]),
              ("Conductance drift (compensated)", "device-to-device spread of drift exponent ν",
               NU_STD, res["drift"]),
              ("Wire resistance (IR drop)", "wire segment resistance / ON resistance", R_WIRE, res["ir"])]
    for ax, (title, xl, xs, d) in zip(axs, panels):
        ax.set_facecolor("white")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bbbbbb")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.tick_params(colors=sub)
        for n in METHODS:
            m = np.array([d[x][n][0] for x in xs]); s = np.array([d[x][n][1] for x in xs])
            ax.plot(xs, m, color=col[n], ls=ls[n], marker=mk[n], ms=6, lw=2, label=lab[n],
                    markeredgecolor="white", markeredgewidth=1.2)
            ax.fill_between(xs, m - s, m + s, color=col[n], alpha=0.12, lw=0)
        ax.set_title(title, loc="left", color=ink, fontsize=12)
        ax.set_xlabel(xl, color=sub)
        ax.set_ylim(0, 100)
    axs[0].set_ylabel("Test accuracy (%)", color=sub)
    axs[0].legend(frameon=False, labelcolor=ink, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "exp1.png", facecolor="white")


if __name__ == "__main__":
    main()

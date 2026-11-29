"""
Experiment 2 -- can one training method survive BOTH random noise/faults and wire resistance?

Protocol (fixed before running):
  * Hyper-parameter (L1 strength) chosen on a VALIDATION split of the training set,
    never on test.
  * Methods, 5 seeds each, trained on the full training set:
      clean | noise | noise_clip(k=1.5)                      (baselines, as Exp 1)
      noise_clip+L1(lambda*)   penalty on weights -> lower mean conductance
      physics                  forward through the full simulated chip (known hardware)
      physics+clip(k=1.5)
  * 'physics' methods are trained on the COMBINED scenario's hardware. To check they
    are not just memorising it, evaluation includes MISMATCHED hardware (r x0.4, r x2,
    5% stuck) they never saw.
  * Hardware-side mitigation (no retraining): split arrays into row tiles of 32 / 16.
    Cost: one ADC read per tile -- NOT free; reported as accuracy only.
Run:  python -m experiments.exp2
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from cim.mlp import train
from cim.data import load
from cim.nonideal import NonIdeal

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
SEEDS = list(range(5))
COMBINED = NonIdeal(sigma=0.05, stuck=0.01, drift_ratio=1e4, nu_mean=0.05,
                    nu_std=0.02, drift_comp=True, r_wire=0.005)
SCEN = {
    "combined (r=.005)":         COMBINED,
    "r=.002 (unseen)":           NonIdeal(**{**COMBINED.__dict__, "r_wire": 0.002}),
    "r=.01 (unseen)":            NonIdeal(**{**COMBINED.__dict__, "r_wire": 0.01}),
    "stuck 5% (unseen)":         NonIdeal(**{**COMBINED.__dict__, "stuck": 0.05}),
    "combined + tiles of 32":    NonIdeal(**{**COMBINED.__dict__, "tile_rows": 32}),
    "combined + tiles of 16":    NonIdeal(**{**COMBINED.__dict__, "tile_rows": 16}),
}
L1_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


def log(*a):
    print(*a, flush=True)


def fit(job):
    name, cfg, seed, X, y = job
    return name, seed, train(X, y, seed=seed, **cfg)


def score(model, X, y, cfg, n_chips, seed):
    rng = np.random.default_rng(3000 + seed)
    return np.mean([model.accuracy_on_chip(X, y, 0, None, rng, cfg) for _ in range(n_chips)])


def main():
    Xtr, Xte, ytr, yte = load()
    t0 = time.time()

    # ---- A. choose L1 on validation (seed 0 only; test untouched) ----
    Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=1)
    val = {}
    jobs = [(f"l1={l}", dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5, l1=l), 0, Xf, yf)
            for l in L1_GRID]
    with ProcessPoolExecutor(2) as ex:
        for name, seed, m in ex.map(fit, jobs):
            dig = float(np.mean(np.argmax(m.forward(Xv)[0], 1) == yv))
            val[name] = (dig, float(score(m, Xv, yv, COMBINED, 10, 0)))
            log(f"  val {name:<10} digital {dig*100:.1f}  combined {val[name][1]*100:.1f}")
    best = max(L1_GRID, key=lambda l: val[f"l1={l}"][1])
    log(f"chosen lambda = {best}   ({time.time()-t0:.0f}s)")

    # ---- B. final training on full train set ----
    METHODS = {
        "clean":            dict(mode="clean"),
        "noise":            dict(mode="noise", sigma_train=0.15),
        "noise+clip":       dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5),
        "noise+clip+L1":    dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5, l1=best),
        "physics":          dict(mode="physics", phys_cfg=COMBINED),
        "physics+clip":     dict(mode="physics", phys_cfg=COMBINED, clip_k=1.5),
    }
    jobs = [(n, c, s, Xtr, ytr) for n, c in METHODS.items() for s in SEEDS]
    models = {n: {} for n in METHODS}
    with ProcessPoolExecutor(2) as ex:
        for name, seed, m in ex.map(fit, jobs):
            models[name][seed] = m
            log(f"  trained {name} seed {seed}  ({time.time()-t0:.0f}s)")

    # ---- C. evaluate on TEST ----
    res = {"lambda": best, "val": val, "digital": {}, "scen": {}}
    for n in METHODS:
        res["digital"][n] = 100 * np.mean([np.mean(np.argmax(models[n][s].forward(Xte)[0], 1) == yte)
                                           for s in SEEDS])
    jobs = [(n, s, sc) for sc in SCEN for n in METHODS for s in SEEDS]
    for sc, cfg in SCEN.items():
        res["scen"][sc] = {}
        for n in METHODS:
            per_seed = [score(models[n][s], Xte, yte, cfg, 10, s) for s in SEEDS]
            res["scen"][sc][n] = (100 * float(np.mean(per_seed)), 100 * float(np.std(per_seed)))
        log(f"  evaluated '{sc}'  ({time.time()-t0:.0f}s)")
    (OUT / "exp2.json").write_text(json.dumps(res, indent=1))

    # ---- table ----
    names = list(METHODS)
    log("\nDigital (ideal hardware) test accuracy %:", {n: round(res['digital'][n], 1) for n in names})
    log(f"\n{'scenario':<26}" + "".join(f"{n:>17}" for n in names))
    for sc in SCEN:
        log(f"{sc:<26}" + "".join(f"{res['scen'][sc][n][0]:>11.1f}±{res['scen'][sc][n][1]:<4.1f}" for n in names))

    # ---- plot: grouped bars (validated default palette, slots 1-6, adjacent order) ----
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    fig, ax = plt.subplots(figsize=(14, 4.8), dpi=150)
    sc_names = list(SCEN)
    w = 0.13
    for i, n in enumerate(names):
        xs = np.arange(len(sc_names)) + (i - 2.5) * w
        m = [res["scen"][s][n][0] for s in sc_names]
        e = [res["scen"][s][n][1] for s in sc_names]
        ax.bar(xs, m, w * 0.92, color=cols[i], label=n, yerr=e,
               error_kw=dict(ecolor="#666666", lw=0.8, capsize=1.5))
    ax.set_xticks(np.arange(len(sc_names)))
    ax.set_xticklabels(sc_names, color="#666666", fontsize=9)
    ax.set_ylabel("Test accuracy (%)", color="#666666")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.12), labelcolor="#191919")
    fig.tight_layout()
    fig.savefig(OUT / "exp2.png", facecolor="white")


if __name__ == "__main__":
    main()

"""
Experiment 3 -- domain-randomised physics training: one network for a FAMILY of chips.

Idea: instead of training on one fixed hardware model (Exp 2: great peak, fragile),
re-draw a random chip every `refresh` steps from cim.nonideal.sample_hardware.

PRE-REGISTERED success criterion (written before running):
    a method SUCCEEDS iff   accuracy on 'combined' >= 92%   AND
                            worst accuracy over ALL in-range scenarios >= 85%
    (in-range = ideal chip, combined, r=.002, r=.01, stuck 5%, tiles 32, tiles 16)
Out-of-range scenarios are reported separately with no threshold:
    r=.03 and stuck 10% (beyond the trained ranges), sigma=.2 (beyond), and
    MULTIPLICATIVE noise (a noise form never seen in training).
Same protocol as before: 5 seeds x 10 chips, test set only for the final numbers.
Run:  python -m experiments.exp3     (~12 min)
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cim.mlp import train
from cim.data import load
from cim.nonideal import NonIdeal, sample_hardware

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
SEEDS = list(range(5))
COMBINED = NonIdeal(sigma=0.05, stuck=0.01, drift_ratio=1e4, nu_mean=0.05,
                    nu_std=0.02, drift_comp=True, r_wire=0.005)


def var(**kw):
    return NonIdeal(**{**COMBINED.__dict__, **kw})


IN_RANGE = {
    "ideal chip":     NonIdeal(),
    "combined":       COMBINED,
    "r=.002":         var(r_wire=0.002),
    "r=.01":          var(r_wire=0.01),
    "stuck 5%":       var(stuck=0.05),
    "tiles 32":       var(tile_rows=32),
    "tiles 16":       var(tile_rows=16),
}
OUT_RANGE = {
    "r=.03":          var(r_wire=0.03),
    "stuck 10%":      var(stuck=0.10),
    "sigma=.2":       var(sigma=0.2),
    "mult. noise .2": var(sigma=0.0, sigma_rel=0.2),
}
METHODS = {
    "clean":         dict(mode="clean"),
    "noise":         dict(mode="noise", sigma_train=0.15),
    "noise+clip":    dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5),
    "physics":       dict(mode="physics", phys_cfg=COMBINED),
    "physics+clip":  dict(mode="physics", phys_cfg=COMBINED, clip_k=1.5),
    "DR":            dict(mode="physics", phys_cfg=sample_hardware),
    "DR+clip":       dict(mode="physics", phys_cfg=sample_hardware, clip_k=1.5),
}


def log(*a):
    print(*a, flush=True)


def fit(job):
    name, cfg, seed, X, y = job
    return name, seed, train(X, y, seed=seed, **cfg)


def main():
    Xtr, Xte, ytr, yte = load()
    t0 = time.time()
    jobs = [(n, c, s, Xtr, ytr) for n, c in METHODS.items() for s in SEEDS]
    models = {n: {} for n in METHODS}
    with ProcessPoolExecutor(2) as ex:
        for name, seed, m in ex.map(fit, jobs):
            models[name][seed] = m
            log(f"  trained {name} seed {seed} ({time.time()-t0:.0f}s)")

    def score(m, cfg, seed):
        rng = np.random.default_rng(4000 + seed)
        return np.mean([m.accuracy_on_chip(Xte, yte, 0, None, rng, cfg) for _ in range(10)])

    res = {}
    for group, scens in (("in", IN_RANGE), ("out", OUT_RANGE)):
        for sc, cfg in scens.items():
            res[sc] = {"group": group}
            for n in METHODS:
                ps = [score(models[n][s], cfg, s) for s in SEEDS]
                res[sc][n] = (100 * float(np.mean(ps)), 100 * float(np.std(ps)))
            log(f"  evaluated {sc} ({time.time()-t0:.0f}s)")

    summ = {}
    for n in METHODS:
        i = [res[s][n][0] for s in IN_RANGE]
        o = [res[s][n][0] for s in OUT_RANGE]
        summ[n] = dict(worst_in=min(i), mean_in=float(np.mean(i)), worst_out=min(o),
                       mean_out=float(np.mean(o)), combined=res["combined"][n][0],
                       success=bool(res["combined"][n][0] >= 92 and min(i) >= 85))
    (OUT / "exp3.json").write_text(json.dumps({"scenarios": res, "summary": summ}, indent=1))

    names = list(METHODS)
    log(f"\n{'scenario':<16}" + "".join(f"{n:>15}" for n in names))
    for sc in list(IN_RANGE) + list(OUT_RANGE):
        tag = "" if res[sc]["group"] == "in" else " (OOD)"
        log(f"{sc+tag:<16}" + "".join(f"{res[sc][n][0]:>9.1f}±{res[sc][n][1]:<4.1f}" for n in names))
    log("\nSUMMARY            " + "".join(f"{n:>15}" for n in names))
    for k in ("worst_in", "mean_in", "worst_out", "mean_out"):
        log(f"{k:<19}" + "".join(f"{summ[n][k]:>15.1f}" for n in names))
    log(f"{'PRE-REG SUCCESS':<19}" + "".join(f"{str(summ[n]['success']):>15}" for n in names))

    # ---- plot: in-range | out-of-range grouped bars (palette slots 1-7) ----
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.8), dpi=150, gridspec_kw=dict(width_ratios=[7, 4]))
    for ax, scens, title in ((axs[0], list(IN_RANGE), "Hardware inside the trained family"),
                             (axs[1], list(OUT_RANGE), "Outside the family / unseen noise form")):
        w = 0.8 / len(names)
        for i, n in enumerate(names):
            xs = np.arange(len(scens)) + (i - (len(names) - 1) / 2) * w
            ax.bar(xs, [res[s][n][0] for s in scens], w * 0.92, color=cols[i], label=n,
                   yerr=[res[s][n][1] for s in scens],
                   error_kw=dict(ecolor="#666666", lw=0.8, capsize=1.2))
        ax.set_xticks(np.arange(len(scens)))
        ax.set_xticklabels(scens, color="#666666", fontsize=9)
        ax.set_ylim(0, 100)
        ax.set_title(title, loc="left", color="#191919", fontsize=12)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bbbbbb")
        ax.tick_params(colors="#666666")
    axs[0].set_ylabel("Test accuracy (%)", color="#666666")
    axs[0].legend(frameon=False, ncol=7, loc="upper center", bbox_to_anchor=(0.9, 1.17),
                  labelcolor="#191919", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "exp3.png", facecolor="white")


if __name__ == "__main__":
    main()

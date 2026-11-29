"""
Experiment 5 -- does "train on a family of chips" (DR+clip) survive a bigger problem,
and does it work on a device model fitted to MEASURED chips that it never saw?

Everything below was written BEFORE the first full run (a timing pilot of 1 epoch on one
method was run first, results not looked at beyond speed).

Problem: Fashion-MNIST (60k/10k), 28x28 average-pooled to 14x14 = 196 inputs; MLP 196-64-10.
The input layer is a 196x64 crossbar (3x the rows of Experiments 0-4) -> IR drop is stronger.

Hardware family (sample_family below). Mechanical rescaling of Exp 3's family, no tuning:
  * wire resistance: Exp 3 used r in [5e-4, 1.5e-2] for 64-row arrays. IR drop grows with
    r x rows, so r is scaled by 64/196: r ~ logU[1.63e-4, 4.90e-3].
  * tiles: Exp 3 used none / 32 / 16 rows for 64-row arrays; here none / 64 / 32 rows.
  * all other ranges identical to Exp 3 (15% ideal chip, stuck U[0,.05], sigma U[0,.10],
    drift spread U[0,.04] compensated).
Training: 10 epochs, batch 64, Adam lr .01, a new chip every 10 steps (Exp 3: every 5;
the solver is 9x slower here). Hyper-parameters inherited, none tuned: clip k=1.5,
noise sigma .15. 3 seeds x 5 chips per scenario, test set only.

Scenarios.
  IN-FAMILY: ideal; combined (sigma .05, stuck 1%, drift spread .02, r=1.63e-3, i.e.
  Exp 3's r=.005 rescaled); r low (6.5e-4); r high (3.27e-3); stuck 5%; tiles 64; tiles 32.
  OUTSIDE: r = 9.8e-3 (2x the family max); stuck 10%; sigma .2; and the MEASURED-PCM device
  model (cim/pcm.py, copied from IBM aihwkit, fitted to measured PCM devices) - a noise
  FORM never used in training - read after 1 hour, 1 day, 1 year, with r = 1.63e-3 and
  1% stuck, plus 1 day on ideal wires.

PRE-REGISTERED HYPOTHESES (seed means, test accuracy):
  H1 DR+clip has the highest WORST in-family accuracy, at least 3 points above every
     other method.
  H2 DR+clip on the ideal chip is within 3 points of 'clean' on the ideal chip.
  H3 On "PCM 1 day + wires" (never seen in training) DR+clip is >= best other method - 1.
  Outside-family rows other than H3 are reported with no threshold.
Methods: clean, noise+clip (noise injection + clipping, the Joshi et al. 2020 recipe),
physics+clip (one FIXED hardware model in the loop = the 'one chip' approach, as in Lee
et al. TCAD 2023 / our Exp 2), DR (family, no clip), DR+clip (family + clip, ours).

Run:  python -m experiments.exp5            (~1 h on 4 cores)
      python -m experiments.exp5 --pilot    (timing only)
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from cim.mlp import train
from cim.data import load_fashion
from cim.nonideal import NonIdeal

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
SEEDS = [0, 1, 2]
CHIPS = 5
EPOCHS = 10
REFRESH = 10
R_LO, R_HI = 5e-4 * 64 / 196, 1.5e-2 * 64 / 196
R_COMB = 0.005 * 64 / 196


def sample_family(rng):
    if rng.random() < 0.15:
        return NonIdeal()
    return NonIdeal(sigma=rng.uniform(0, 0.10), stuck=rng.uniform(0, 0.05),
                    drift_ratio=1e4, nu_mean=0.05, nu_std=rng.uniform(0, 0.04),
                    drift_comp=True, r_wire=float(np.exp(rng.uniform(np.log(R_LO), np.log(R_HI)))),
                    tile_rows=int(rng.choice([0, 0, 64, 32])))


COMBINED = NonIdeal(sigma=0.05, stuck=0.01, drift_ratio=1e4, nu_mean=0.05,
                    nu_std=0.02, drift_comp=True, r_wire=R_COMB)


def var(**kw):
    return NonIdeal(**{**COMBINED.__dict__, **kw})


IN_FAMILY = {
    "ideal chip": NonIdeal(),
    "combined": COMBINED,
    "r low": var(r_wire=6.5e-4),
    "r high": var(r_wire=0.01 * 64 / 196),
    "stuck 5%": var(stuck=0.05),
    "tiles 64": var(tile_rows=64),
    "tiles 32": var(tile_rows=32),
}
HOUR, DAY, YEAR = 3600.0, 86400.0, 3.15e7
OUTSIDE = {
    "r 2x max": var(r_wire=2 * R_HI),
    "stuck 10%": var(stuck=0.10),
    "sigma .2": var(sigma=0.2),
    "PCM 1 day, ideal wires": NonIdeal(pcm_t=DAY),
    "PCM 1 hour + wires": NonIdeal(pcm_t=HOUR, stuck=0.01, r_wire=R_COMB),
    "PCM 1 day + wires": NonIdeal(pcm_t=DAY, stuck=0.01, r_wire=R_COMB),
    "PCM 1 year + wires": NonIdeal(pcm_t=YEAR, stuck=0.01, r_wire=R_COMB),
}
METHODS = {
    "clean": dict(mode="clean"),
    "noise+clip": dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5),
    "physics+clip": dict(mode="physics", phys_cfg=COMBINED, clip_k=1.5),
    "DR": dict(mode="physics", phys_cfg=sample_family),
    "DR+clip": dict(mode="physics", phys_cfg=sample_family, clip_k=1.5),
}


def log(*a):
    print(*a, flush=True)


def fit(job):
    name, seed, epochs = job
    Xtr, _, ytr, _ = load_fashion()
    t = time.time()
    m = train(Xtr, ytr, seed=seed, epochs=epochs, refresh=REFRESH, **METHODS[name])
    return name, seed, m, time.time() - t


def evaluate(job):
    name, seed, m, sc, cfg = job
    _, Xte, _, yte = load_fashion()
    rng = np.random.default_rng(5000 + seed)
    return name, seed, sc, float(np.mean([m.accuracy_on_chip(Xte, yte, 0, None, rng, cfg)
                                          for _ in range(CHIPS)]))


def main():
    if "--pilot" in sys.argv:
        for name in ("clean", "DR+clip"):
            _, _, _, dt = fit((name, 0, 1))
            log(f"pilot {name}: 1 epoch {dt:.0f}s")
        return
    t0 = time.time()
    jobs = [(n, s, EPOCHS) for n in reversed(list(METHODS)) for s in SEEDS]
    models = {n: {} for n in METHODS}
    with ProcessPoolExecutor(4) as ex:
        for name, seed, m, dt in ex.map(fit, jobs):
            models[name][seed] = m
            log(f"  trained {name} seed {seed} in {dt:.0f}s ({time.time()-t0:.0f}s)")
    scen = {**IN_FAMILY, **OUTSIDE}
    ejobs = [(n, s, models[n][s], sc, cfg) for sc, cfg in scen.items()
             for n in METHODS for s in SEEDS]
    raw = {sc: {n: {} for n in METHODS} for sc in scen}
    with ProcessPoolExecutor(4) as ex:
        for n, s, sc, acc in ex.map(evaluate, ejobs):
            raw[sc][n][s] = acc
    log(f"  evaluated ({time.time()-t0:.0f}s)")

    res = {sc: {"group": "in" if sc in IN_FAMILY else "out",
                **{n: (100 * float(np.mean(list(raw[sc][n].values()))),
                       100 * float(np.std(list(raw[sc][n].values())))) for n in METHODS}}
           for sc in scen}
    worst_in = {n: min(res[s][n][0] for s in IN_FAMILY) for n in METHODS}
    others = [n for n in METHODS if n != "DR+clip"]
    H1 = all(worst_in["DR+clip"] >= worst_in[n] + 3 for n in others)
    H2 = res["ideal chip"]["DR+clip"][0] >= res["ideal chip"]["clean"][0] - 3
    pc = "PCM 1 day + wires"
    H3 = res[pc]["DR+clip"][0] >= max(res[pc][n][0] for n in others) - 1
    out = {"scenarios": res, "raw": raw, "worst_in": worst_in,
           "hypotheses": {"H1": H1, "H2": H2, "H3": H3}, "runtime_s": time.time() - t0}
    (OUT / "exp5.json").write_text(json.dumps(out, indent=1))

    names = list(METHODS)
    log(f"\n{'scenario':<24}" + "".join(f"{n:>15}" for n in names))
    for sc in scen:
        tag = "" if sc in IN_FAMILY else " *"
        log(f"{sc+tag:<24}" + "".join(f"{res[sc][n][0]:>9.1f}±{res[sc][n][1]:<4.1f}" for n in names))
    log(f"{'WORST in-family':<24}" + "".join(f"{worst_in[n]:>15.1f}" for n in names))
    log(f"\nH1 {H1}   H2 {H2}   H3 {H3}   (* = outside the training family)")


if __name__ == "__main__":
    main()

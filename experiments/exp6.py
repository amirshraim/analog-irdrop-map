"""
Experiment 6 -- iteration 2: physically grounded chip family, a better training gradient,
and label-free per-chip recalibration. CONFIRMATORY run on NEW seeds (10, 11, 12).

What changed since Experiment 5 and why (all decided from DEVELOPMENT runs on seed 100,
3 epochs, which are not reported as results; scripts kept in the PR description):
  1. Wire-resistance range is now taken from published numbers instead of a rescaled guess.
     r = (wire resistance per cell) x (device G_max):
       * aihwkit IR-drop defaults (io.py): 0.15 ohm per cell, 5 mS g_max -> 7.5e-4;
         its ir_drop_g_ratio default "5mS ... and 0.35 Ohm" -> 1.75e-3
       * Zhang & Hu 2019: 1 ohm per segment, R_on 15 kOhm -> 6.7e-5
       * Lee et al. TCAD 2023: Rw 0.1..2 ohm per cell, LRS 1 kOhm -> 1e-4 .. 2e-3
       * PCM at 25 uS with 0.15 ohm -> 3.8e-6 (negligible IR drop)
     Family: r ~ logU[1e-5, 2e-3]. Everything else as in Exp 5.
  2. 'gain-map straight-through' (cim.nonideal.chip_weights_and_gain): between chip
     re-draws the forward pass uses W_eff = K*W + e (K = per-device IR-drop gain of the
     current chip) instead of a stale additive offset, and the backward pass multiplies the
     gradient by K (chain rule of that surrogate).
  3. Label-free recalibration (cim.mlp.MLP.recalibrate): per chip, 256 UNLABELED images,
     no gradient, no weight change; a digital per-column scale+shift after the ADC matches the
     column statistics to stored ideal ones (AdaBN idea). Applied to EVERY method, so the
     comparison stays fair. Development runs showed it helps the baselines a lot.

Scenarios. IN-FAMILY (sigma .05, stuck 1%, drift spread .02 unless stated):
  ideal chip; r 1e-5 (PCM-like); r 6.7e-5 (Zhang&Hu); r 7.5e-4 (aihwkit); r 2e-3 (Lee,
  high); stuck 5% at r 7.5e-4; tiles 64 at r 2e-3.
  OUTSIDE: measured-PCM device model (never trained on) after 1 day at r = 1e-5, 6.7e-5,
  7.5e-4, 2e-3; r 4e-3 (2x max); stuck 10%; sigma .2 (both at r 7.5e-4).

Methods: clean, noise+clip, physics+clip (one fixed chip: r 7.5e-4 + combined noise),
DR+clip (Exp 3/5 algorithm), DR+clip+gain (new). Every method is scored WITH recalibration
(main numbers) and without (reported).

PRE-REGISTERED HYPOTHESES (seed means; main numbers = with recalibration):
  H1 DR+clip+gain has the highest WORST in-family accuracy, >= 2 points above every other.
  H2 DR+clip+gain on the ideal chip >= clean on the ideal chip - 3.
  H3 On the 4 measured-PCM scenarios (mean), DR+clip+gain >= best other method - 1.
  H4 DR+clip+gain >= DR+clip + 1 on the mean in-family accuracy (the new gradient helps).

Run:  python -m experiments.exp6      (~45 min on 4 cores)
"""
import json
import time
import dataclasses
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from cim.mlp import train
from cim.data import load_fashion
from cim.nonideal import NonIdeal

OUT = Path(__file__).resolve().parent.parent / "results"
SEEDS = [10, 11, 12]
CHIPS = 5
EPOCHS = 10
REFRESH = 10
R_LO, R_HI = 1e-5, 2e-3
R_AIHW = 7.5e-4


def sample_family(rng):
    if rng.random() < 0.15:
        return NonIdeal()
    return NonIdeal(sigma=rng.uniform(0, 0.10), stuck=rng.uniform(0, 0.05),
                    drift_ratio=1e4, nu_mean=0.05, nu_std=rng.uniform(0, 0.04),
                    drift_comp=True, r_wire=float(np.exp(rng.uniform(np.log(R_LO), np.log(R_HI)))),
                    tile_rows=int(rng.choice([0, 0, 64, 32])))


BASE = NonIdeal(sigma=0.05, stuck=0.01, drift_ratio=1e4, nu_mean=0.05, nu_std=0.02,
                drift_comp=True, r_wire=R_AIHW)


def var(**kw):
    return dataclasses.replace(BASE, **kw)


IN_FAMILY = {
    "ideal chip": NonIdeal(),
    "r 1e-5 (PCM-like)": var(r_wire=1e-5),
    "r 6.7e-5 (Zhang&Hu)": var(r_wire=6.7e-5),
    "r 7.5e-4 (aihwkit)": BASE,
    "r 2e-3 (Lee, high)": var(r_wire=2e-3),
    "stuck 5%": var(stuck=0.05),
    "tiles 64 @ r 2e-3": var(r_wire=2e-3, tile_rows=64),
}
DAY = 86400.0
PCM = {f"PCM 1 day, r {r:g}": NonIdeal(pcm_t=DAY, stuck=0.01, r_wire=r)
       for r in (1e-5, 6.7e-5, R_AIHW, 2e-3)}
OUTSIDE = {**PCM, "r 4e-3 (2x max)": var(r_wire=4e-3), "stuck 10%": var(stuck=0.10),
           "sigma .2": var(sigma=0.2)}
METHODS = {
    "clean": dict(mode="clean"),
    "noise+clip": dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5),
    "physics+clip": dict(mode="physics", phys_cfg=BASE, clip_k=1.5),
    "DR+clip": dict(mode="physics", phys_cfg=sample_family, clip_k=1.5),
    "DR+clip+gain": dict(mode="physics", phys_cfg=sample_family, clip_k=1.5, ste="gain"),
}


def log(*a):
    print(*a, flush=True)


def fit(job):
    name, seed = job
    Xtr, _, ytr, _ = load_fashion()
    t = time.time()
    return name, seed, train(Xtr, ytr, seed=seed, epochs=EPOCHS, refresh=REFRESH,
                             **METHODS[name]), time.time() - t


def evaluate(job):
    name, seed, m, sc, cfg = job
    Xtr, Xte, _, yte = load_fashion()
    Xc = Xtr[np.random.default_rng(900 + seed).choice(len(Xtr), 256, replace=False)]
    rng = np.random.default_rng(6000 + seed)
    plain, recal = [], []
    for _ in range(CHIPS):
        # same chip for both numbers: draw it once, score with and without recalibration
        state = rng.bit_generator.state
        plain.append(m.accuracy_on_chip(Xte, yte, 0, None, rng, cfg))
        rng.bit_generator.state = state
        recal.append(m.accuracy_on_chip(Xte, yte, 0, None, rng, cfg, recal_X=Xc))
    return name, seed, sc, float(np.mean(plain)), float(np.mean(recal))


def main():
    t0 = time.time()
    models = {n: {} for n in METHODS}
    with ProcessPoolExecutor(4) as ex:
        for name, seed, m, dt in ex.map(fit, [(n, s) for n in reversed(list(METHODS)) for s in SEEDS]):
            models[name][seed] = m
            log(f"  trained {name} seed {seed} in {dt:.0f}s ({time.time()-t0:.0f}s)")
    scen = {**IN_FAMILY, **OUTSIDE}
    raw = {k: {sc: {n: {} for n in METHODS} for sc in scen} for k in ("plain", "recal")}
    with ProcessPoolExecutor(4) as ex:
        for n, s, sc, p, r in ex.map(evaluate, [(n, s, models[n][s], sc, c) for sc, c in scen.items()
                                                 for n in METHODS for s in SEEDS]):
            raw["plain"][sc][n][s], raw["recal"][sc][n][s] = p, r
    log(f"  evaluated ({time.time()-t0:.0f}s)")

    def stat(k):
        return {sc: {n: (100 * float(np.mean(list(raw[k][sc][n].values()))),
                         100 * float(np.std(list(raw[k][sc][n].values())))) for n in METHODS} for sc in scen}
    res = {"recal": stat("recal"), "plain": stat("plain")}
    R = res["recal"]
    worst_in = {n: min(R[s][n][0] for s in IN_FAMILY) for n in METHODS}
    mean_in = {n: float(np.mean([R[s][n][0] for s in IN_FAMILY])) for n in METHODS}
    pcm_mean = {n: float(np.mean([R[s][n][0] for s in PCM])) for n in METHODS}
    me = "DR+clip+gain"
    others = [n for n in METHODS if n != me]
    H = {"H1": all(worst_in[me] >= worst_in[n] + 2 for n in others),
         "H2": R["ideal chip"][me][0] >= R["ideal chip"]["clean"][0] - 3,
         "H3": pcm_mean[me] >= max(pcm_mean[n] for n in others) - 1,
         "H4": mean_in[me] >= mean_in["DR+clip"] + 1}
    (OUT / "exp6.json").write_text(json.dumps(
        {"results": res, "raw": raw, "worst_in": worst_in, "mean_in": mean_in,
         "pcm_mean": pcm_mean, "hypotheses": H, "runtime_s": time.time() - t0}, indent=1))
    for k in ("recal", "plain"):
        log(f"\n[{k}] {'scenario':<24}" + "".join(f"{n:>14}" for n in METHODS))
        for sc in scen:
            log(f"{sc + ('' if sc in IN_FAMILY else ' *'):<32}" +
                "".join(f"{res[k][sc][n][0]:>8.1f}±{res[k][sc][n][1]:<4.1f}" for n in METHODS))
    log("worst_in", worst_in, "\nmean_in", mean_in, "\npcm_mean", pcm_mean, "\n", H)


if __name__ == "__main__":
    main()

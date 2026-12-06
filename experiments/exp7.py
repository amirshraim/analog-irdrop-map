"""
Experiment 7 -- iteration 3, CONFIRMATORY (new seeds 20-24): a full deployment recipe.

Recipe = training + a two-step, label-free calibration on each chip after programming:
  (a) SEPARABLE GAIN CALIBRATION (cim.nonideal, sep_comp): read the array once per row
      (one-hot inputs; the resistor network is linear, so these reads give the effective
      matrix A), fit A_ij ~= r_i * c_j * G_target_ij, then scale each input row by 1/r_i and
      each output column by 1/c_j digitally. Motivation (measured, development only): at
      r = 7.5e-4 / 2e-3 a 196x64 array's effective weights correlate 0.84 / 0.66 with the
      target; after removing row x column gains, 0.995 / 0.96.
  (b) label-free per-column affine recalibration on 256 unlabeled images (Exp 6).
Training variants: noise+clip (Joshi et al. 2020 recipe), the same with the recalibration
inside the training loop (RT), and DR+clip+gain+RT (family randomisation + gain-map
straight-through + RT). 'clean' as reference. Family, scenarios and epochs as Exp 6.

Decided from DEVELOPMENT runs (seed 100, 3 epochs; not results): RT helps both noise+clip
and DR (+2 mean); SC helps every method by +7..+13 points at high r; training the DR
family WITH SC applied gave no extra gain, so it is not included.

Every model is scored on the SAME simulated chips under 3 protocols: plain, recal,
SC+recal (paired comparison). 5 seeds x 5 chips. Statistics: per-seed paired differences,
mean and 95% CI (t, 4 d.o.f.).

PRE-REGISTERED HYPOTHESES (main protocol SC+recal unless stated; in-family = Exp 6 list):
  H1 Calibration works: for noise+clip+RT, SC+recal beats recal-only on mean in-family
     accuracy by >= 3 points, 95% CI excluding 0.
  H2 Near-ideal everywhere: for DR+clip+gain+RT, EVERY in-family scenario is within
     8 points of the same model's ideal-chip accuracy.
  H3 Family training adds value: DR+clip+gain+RT worst in-family >= noise+clip+RT worst
     in-family + 1, 95% CI of the per-seed difference excluding 0.
  H4 Unseen measured-PCM devices: DR+clip+gain+RT mean over the 4 PCM scenarios
     >= noise+clip+RT - 1 (non-inferiority).
  H5 Beyond the trained range (r 4e-3): DR+clip+gain+RT >= noise+clip+RT + 2.
  H6 Cost on a perfect chip: DR+clip+gain+RT ideal-chip accuracy >= clean - 5.

Run:  python -m experiments.exp7      (~40 min on 4 cores)
"""
import json
import time
import dataclasses
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from cim.mlp import train
from cim.data import load_fashion
from experiments.exp6 import IN_FAMILY, OUTSIDE, PCM, sample_family

OUT = Path(__file__).resolve().parent.parent / "results"
SEEDS = [20, 21, 22, 23, 24]
CHIPS = 5
EPOCHS = 10
REFRESH = 10
METHODS = {
    "clean": dict(mode="clean"),
    "noise+clip": dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5),
    "noise+clip+RT": dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5, recal_train=True),
    "DR+clip+gain+RT": dict(mode="physics", phys_cfg=sample_family, clip_k=1.5, ste="gain",
                            recal_train=True),
}
PROTOCOLS = ("plain", "recal", "SC+recal")
T_CRIT = 2.776  # two-sided 95% t, 4 d.o.f.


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
    rng = np.random.default_rng(7000 + seed)
    acc = {p: [] for p in PROTOCOLS}
    for _ in range(CHIPS):
        state = rng.bit_generator.state          # same physical chip for all protocols
        for p in PROTOCOLS:
            rng.bit_generator.state = state
            c = dataclasses.replace(cfg, sep_comp=(p == "SC+recal"))
            acc[p].append(m.accuracy_on_chip(Xte, yte, 0, None, rng, c,
                                             recal_X=None if p == "plain" else Xc))
    return name, seed, sc, {p: float(np.mean(v)) for p, v in acc.items()}


def ci(diffs):
    d = np.asarray(diffs, float)
    h = T_CRIT * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def main():
    t0 = time.time()
    models = {n: {} for n in METHODS}
    with ProcessPoolExecutor(4) as ex:
        for name, seed, m, dt in ex.map(fit, [(n, s) for n in reversed(list(METHODS)) for s in SEEDS]):
            models[name][seed] = m
            log(f"  trained {name} seed {seed} in {dt:.0f}s ({time.time()-t0:.0f}s)")
    scen = {**IN_FAMILY, **OUTSIDE}
    raw = {p: {sc: {n: {} for n in METHODS} for sc in scen} for p in PROTOCOLS}
    with ProcessPoolExecutor(4) as ex:
        for n, s, sc, a in ex.map(evaluate, [(n, s, models[n][s], sc, c) for sc, c in scen.items()
                                              for n in METHODS for s in SEEDS]):
            for p in PROTOCOLS:
                raw[p][sc][n][s] = a[p]
    log(f"  evaluated ({time.time()-t0:.0f}s)")

    def per_seed(p, n, f):   # f maps {scenario: acc} of one seed -> number
        return [100 * f({sc: raw[p][sc][n][s] for sc in scen}) for s in SEEDS]

    worst = lambda d: min(d[s] for s in IN_FAMILY)
    mean_in = lambda d: float(np.mean([d[s] for s in IN_FAMILY]))
    pcm = lambda d: float(np.mean([d[s] for s in PCM]))
    me, base = "DR+clip+gain+RT", "noise+clip+RT"
    P = "SC+recal"
    table = {p: {sc: {n: (100 * float(np.mean(list(raw[p][sc][n].values()))),
                          100 * float(np.std(list(raw[p][sc][n].values()))))
                      for n in METHODS} for sc in scen} for p in PROTOCOLS}
    h1 = ci(np.subtract(per_seed(P, base, mean_in), per_seed("recal", base, mean_in)))
    gaps = {sc: table[P]["ideal chip"][me][0] - table[P][sc][me][0] for sc in IN_FAMILY}
    h3 = ci(np.subtract(per_seed(P, me, worst), per_seed(P, base, worst)))
    pcm_me, pcm_base = np.mean(per_seed(P, me, pcm)), np.mean(per_seed(P, base, pcm))
    r4 = "r 4e-3 (2x max)"
    h5 = ci(np.subtract(per_seed(P, me, lambda d: d[r4]), per_seed(P, base, lambda d: d[r4])))
    h6 = (table[P]["ideal chip"][me][0], table[P]["ideal chip"]["clean"][0])
    H = {"H1": h1[0] >= 3 and h1[1] > 0,
         "H2": max(gaps.values()) <= 8,
         "H3": h3[0] >= 1 and h3[1] > 0,
         "H4": bool(pcm_me >= pcm_base - 1),
         "H5": h5[0] >= 2,
         "H6": h6[0] >= h6[1] - 5}
    stats = {"H1_diff_ci": h1, "H2_gaps_to_ideal": gaps, "H3_diff_ci": h3,
             "H4_pcm_means": (float(pcm_me), float(pcm_base)), "H5_diff_ci": h5,
             "H6_ideal": h6,
             "worst_in": {p: {n: float(np.mean(per_seed(p, n, worst))) for n in METHODS} for p in PROTOCOLS},
             "mean_in": {p: {n: float(np.mean(per_seed(p, n, mean_in))) for n in METHODS} for p in PROTOCOLS}}
    (OUT / "exp7.json").write_text(json.dumps(
        {"table": table, "raw": raw, "stats": stats, "hypotheses": H,
         "runtime_s": time.time() - t0}, indent=1))
    for p in PROTOCOLS:
        log(f"\n[{p}] {'scenario':<26}" + "".join(f"{n:>17}" for n in METHODS))
        for sc in scen:
            log(f"{sc + ('' if sc in IN_FAMILY else ' *'):<34}" +
                "".join(f"{table[p][sc][n][0]:>11.1f}±{table[p][sc][n][1]:<4.1f}" for n in METHODS))
    log("\n" + json.dumps(stats, indent=1))
    log(json.dumps(H))


if __name__ == "__main__":
    main()

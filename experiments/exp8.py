"""
Experiment 8 -- iteration 4, CONFIRMATORY (new seeds 30-34). Same as Experiment 7 except the
separable calibration uses the least-squares estimator (sep_fit="ls").

Why: in Exp 7 the log-space estimator HURT at negligible wire resistance (r 1e-5:
noise+clip+RT 82.4 -> 78.4, DR 81.6 -> 78.4; clean collapsed), because log-ratios of small
noisy conductances dominate the fit. tests/test_calibration.py shows the LS estimator adds no
error at r = 1e-5 (0.259 -> 0.260) while the log one does (0.391). No training change.

PRE-REGISTERED HYPOTHESES (seed means; SC = least-squares separable calibration):
  H1 The fix works: on "r 1e-5 (PCM-like)", SC+recal >= recal - 0.5 for EVERY method.
  H2 Near-ideal everywhere: for DR+clip+gain+RT under SC+recal, every in-family scenario is
     within 5 points of the same model's ideal-chip accuracy.
  H3 (predicted NEGATIVE, from Exp 7) Under SC+recal, DR+clip+gain+RT does NOT beat
     noise+clip+RT on worst in-family by >= 1 point with a CI excluding 0.
  H4 (replication of an Exp 7 exploratory finding) Under recal only (no SC), DR+clip+gain+RT
     worst in-family >= noise+clip+RT worst in-family + 5, 95% CI excluding 0.
  H5 Unseen measured-PCM model at the highest family r (2e-3), SC+recal: both
     DR+clip+gain+RT and noise+clip+RT within 5 points of their own ideal-chip accuracy.

Run log. The first launch was stopped during evaluation, before any Exp 8 result was
looked at, because the Exp 9 development run exposed a bug in the LS estimator: in the
4-row remainder tile (196 = 3x64 + 4) a column with one stuck device got a factor of 0
(-> NaN outputs) or 37. Fixed in cim.nonideal._fit_separable_ls (unidentifiable factors are
left at 1), regression test tests/test_calibration.py; then re-run unchanged otherwise.

Run:  python -m experiments.exp8      (~40 min on 4 cores)
"""
import json
import time
import pickle
import dataclasses
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from cim.mlp import train
from cim.data import load_fashion
from experiments.exp6 import IN_FAMILY, OUTSIDE, PCM, sample_family

OUT = Path(__file__).resolve().parent.parent / "results"
SEEDS = [30, 31, 32, 33, 34]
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
    """Trained models are cached (training is deterministic given the seed), so an
    interrupted run does not have to re-train."""
    name, seed = job
    f = Path("/tmp/veqic_exp8_models") / f"{name}_{seed}.pkl"
    if f.exists():
        return name, seed, pickle.loads(f.read_bytes()), 0.0
    Xtr, _, ytr, _ = load_fashion()
    t = time.time()
    m = train(Xtr, ytr, seed=seed, epochs=EPOCHS, refresh=REFRESH, **METHODS[name])
    f.parent.mkdir(exist_ok=True)
    f.write_bytes(pickle.dumps(m))
    return name, seed, m, time.time() - t


def evaluate(job):
    name, seed, m, sc, cfg = job
    Xtr, Xte, _, yte = load_fashion()
    Xc = Xtr[np.random.default_rng(900 + seed).choice(len(Xtr), 256, replace=False)]
    rng = np.random.default_rng(8000 + seed)
    acc = {p: [] for p in PROTOCOLS}
    for _ in range(CHIPS):
        state = rng.bit_generator.state          # same physical chip for all protocols
        for p in PROTOCOLS:
            rng.bit_generator.state = state
            c = dataclasses.replace(cfg, sep_comp=(p == "SC+recal"), sep_fit="ls")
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
    lo = "r 1e-5 (PCM-like)"
    h1 = {n: (table[P][lo][n][0], table["recal"][lo][n][0]) for n in METHODS}
    gaps = {sc: table[P]["ideal chip"][me][0] - table[P][sc][me][0] for sc in IN_FAMILY}
    h3 = ci(np.subtract(per_seed(P, me, worst), per_seed(P, base, worst)))
    h4 = ci(np.subtract(per_seed("recal", me, worst), per_seed("recal", base, worst)))
    hi = "PCM 1 day, r 0.002"
    h5 = {n: table[P]["ideal chip"][n][0] - table[P][hi][n][0] for n in (me, base)}
    H = {"H1": all(v[0] >= v[1] - 0.5 for v in h1.values()),
         "H2": max(gaps.values()) <= 5,
         "H3": not (h3[0] >= 1 and h3[1] > 0),
         "H4": h4[0] >= 5 and h4[1] > 0,
         "H5": all(v <= 5 for v in h5.values())}
    stats = {"H1_r1e-5_screcal_vs_recal": h1, "H2_gaps_to_ideal": gaps, "H3_diff_ci": h3,
             "H4_diff_ci": h4, "H5_gap_ideal_minus_pcm_r2e-3": h5,
             "worst_in": {p: {n: float(np.mean(per_seed(p, n, worst))) for n in METHODS} for p in PROTOCOLS},
             "mean_in": {p: {n: float(np.mean(per_seed(p, n, mean_in))) for n in METHODS} for p in PROTOCOLS},
             "pcm_mean": {p: {n: float(np.mean(per_seed(p, n, pcm))) for n in METHODS} for p in PROTOCOLS}}
    (OUT / "exp8.json").write_text(json.dumps(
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

"""
Experiment 9 -- iteration 5: does the row x column calibration survive a REAL read chain?

Why. Exp 7-8 found that the separable (row x column) calibration SC makes family training
unnecessary. But SC divides each input row by its fitted gain r_i, and at high wire
resistance those gains are tiny: for the 196x64 layer the fitted r_i span 0.12-0.79 at
r = 7.5e-4, 0.023-0.61 at r = 2e-3 and 0.005-0.46 at r = 4e-3 (measured with
_fit_separable_ls on a clipped random weight matrix). A DAC cannot amplify a row beyond full
scale, so the only realisable form is to ATTENUATE the strong rows (s_i = r_min / r_i <= 1),
which shrinks the analog signal, and then multiply back digitally - which also multiplies
the read noise. Exp 5-8 had a noise-free read chain, so they could not see this cost.

Read-chain model (new, used for EVERY method and protocol, on the same chips):
  * each analog column read (per tile) gets additive Gaussian noise of std
    eta x RMS(ideal output of that layer/tile on the calibration images): thermal + ADC
    noise referred to the column, FIXED in absolute terms, so an attenuated signal loses SNR;
  * differential pairs are subtracted in analog (one noisy read per column) for 'recal';
    SC needs separate G+ and G- reads (their column gains differ), i.e. two noisy reads;
  * SC is fitted from NOISY one-hot reads (each averaged over 32 repeats);
  * recal is fitted on noisy outputs of the 256 unlabeled images.
Protocols: recal (per-column affine only); SC+recal (exact-inverse rows, s_i = r_min/r_i per
tile); SCmed+recal (s_i = min(1, r_med/r_i): rows stronger than the median are attenuated to
the median, weaker rows are left partly uncorrected; less signal loss, some distortion left).
eta in {0, 0.01, 0.03}. At eta = 0, SC+recal equals Exp 8's SC+recal exactly (selfcheck).
Scale of eta: an ideal 8-bit ADC with range +-4 x RMS (8 RMS wide) has quantisation noise
8 / (2^8 sqrt(12)) = 0.9% of RMS; so eta = 1% is about an ideal 8-bit ADC alone and 3% about
6.3 bits (simple arithmetic, not a measured chip number; real chains add thermal noise).
The development run also exposed a NaN bug in the LS estimator (4-row remainder tile, single
stuck device per column); fixed in cim.nonideal before Exp 8 and this run.

Training (unchanged from Exp 8): noise+clip, noise+clip+RT, DR+clip+gain+RT.
Scenarios: Exp 6 in-family list; outside: measured-PCM 1 day at 4 wire resistances, r 4e-3.

PRE-REGISTERED HYPOTHESES: see HYPOTHESES below (written after the development run on
seed 100 / 3 epochs, before the confirmatory run on new seeds 40-44).

Run:  python -m experiments.exp9 --check    (exactness check of the eta=0 path)
      python -m experiments.exp9 --dev      (development run, seed 100, 3 epochs)
      python -m experiments.exp9            (confirmatory, ~30 min on 4 cores)
"""
import sys
import json
import time
import pickle
import dataclasses
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from cim.mlp import train
from cim.data import load_fashion
from cim.crossbar import weights_to_conductances, G_MAX
from cim.nonideal import (NonIdeal, ir_tiled, _array, _faults, _fit_separable_ls,
                          chip_weights)
from cim import pcm
from experiments.exp6 import IN_FAMILY, PCM, sample_family, var

OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/tmp/veqic_exp9_models")
SEEDS = [40, 41, 42, 43, 44]
CHIPS = 5
EPOCHS = 10
REFRESH = 10
ETAS = (0.0, 0.01, 0.03)
REPEATS = 32
METHODS = {
    "noise+clip": dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5),
    "noise+clip+RT": dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5, recal_train=True),
    "DR+clip+gain+RT": dict(mode="physics", phys_cfg=sample_family, clip_k=1.5, ste="gain",
                            recal_train=True),
}
PROTOCOLS = ("recal", "SC+recal", "SCmed+recal")
SCEN = {**IN_FAMILY, **PCM, "r 4e-3 (2x max) *": var(r_wire=4e-3)}
T_CRIT = 2.776
# Written after the development run (seed 100, 3 epochs; not reported as results),
# before the confirmatory run. 'worst' = worst in-family accuracy, mean over seeds;
# nRT = noise+clip+RT, DR = DR+clip+gain+RT.
# Dev run showed: exact SC collapses with read noise at high r (nRT worst 77.8 -> 34.6 at
# eta .01); SCmed degrades less; DR under recal-only was best or tied at eta .01.
HYPOTHESES = {
    "H1": "noise kills exact SC: nRT worst under SC+recal at eta .01 <= the same at eta 0 - 10",
    "H2": "SC stops paying at realistic noise: at eta .01, nRT best of (SC+recal, SCmed+recal)"
          " worst <= nRT recal worst + 2",
    "H3a": "at eta .01, DR under recal-only worst >= nRT worst under nRT's BEST protocol"
           " (chosen by seed mean) - non-inferiority, mean paired difference >= 0",
    "H3b": "same difference, 95% CI excluding 0 (superiority)",
    "H4": "DR's recal-only advantage over nRT recal-only (worst) shrinks as eta grows:"
          " adv(0) > adv(.01) > adv(.03)",
}


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- the chip, read raw
def raw_layer(W, cfg, rng):
    """Program one layer onto a chip and return its raw effective arrays (no calibration):
    A_pos, A_neg, the targets G_pos, G_neg, the weight scale s, and the global digital
    drift factor g that the uncalibrated path applies (same chain as cim.nonideal)."""
    G_pos, G_neg, s = weights_to_conductances(W)
    if cfg.pcm_t >= 0:
        At, A0 = [], []
        for G in (G_pos, G_neg):
            Gp, nu = pcm.program(G, rng)
            Gp, sv = _faults(Gp, cfg, rng)
            Gt = pcm.at_time(Gp, nu, cfg.pcm_t, rng)
            Gt = np.where(np.isnan(sv), Gt, sv)
            A0.append(ir_tiled(Gp, cfg.r_wire, cfg.tile_rows))
            At.append(ir_tiled(Gt, cfg.r_wire, cfg.tile_rows))
        W0, Wt = A0[0] - A0[1], At[0] - At[1]
        g = max(np.abs(W0).mean(), 1e-4) / max(np.abs(Wt).mean(), 1e-4)
        return dict(A=At, G=(G_pos, G_neg), s=s, g=g)
    A = [ir_tiled(_array(G, cfg, rng), cfg.r_wire, cfg.tile_rows) for G in (G_pos, G_neg)]
    g = cfg.drift_ratio ** cfg.nu_mean if (cfg.drift_ratio != 1.0 and cfg.drift_comp) else 1.0
    return dict(A=A, G=(G_pos, G_neg), s=s, g=g)


def tiles_of(n, t):
    t = t if 0 < t < n else n
    return [slice(i, min(i + t, n)) for i in range(0, n, t)]


class ChipLayer:
    """One layer on one chip, read through a noisy chain, with a given calibration."""

    def __init__(self, raw, tiles, ref_rms, eta, protocol, rng):
        self.raw, self.tiles, self.eta, self.rng = raw, tiles, eta, rng
        self.noise = [eta * r for r in ref_rms]          # absolute noise std per tile
        s = raw["s"]
        self.sc = protocol in ("SC+recal", "SCmed+recal")
        if not self.sc:
            self.Wd = s * (raw["A"][0] - raw["A"][1]) / G_MAX
            return
        self.row, self.colp, self.coln = [], [], []
        for k, sl in enumerate(tiles):
            # one-hot reads, each averaged over REPEATS noisy reads (separate G+ / G- reads)
            meas = []
            for A in raw["A"]:
                n = self.noise[k] / np.sqrt(REPEATS) * G_MAX / s
                meas.append(A[sl] + n * rng.standard_normal(A[sl].shape))
            r, (cp, cn) = _fit_separable_ls(meas, [raw["G"][0][sl], raw["G"][1][sl]])
            r = np.maximum(r, 1e-6)
            ref = r.min() if protocol == "SC+recal" else np.median(r)
            srow = np.minimum(1.0, ref / r)              # attenuation only: DAC-realisable
            self.row.append(srow)
            self.colp.append(1.0 / (ref * cp))
            self.coln.append(1.0 / (ref * cn))

    def __call__(self, x):
        raw, s, out = self.raw, self.raw["s"], 0.0
        for k, sl in enumerate(self.tiles):
            nz = lambda: self.noise[k] * self.rng.standard_normal((x.shape[0], raw["A"][0].shape[1]))
            if not self.sc:
                out = out + x[:, sl] @ self.Wd[sl] + nz()
            else:
                xs = x[:, sl] * self.row[k]
                up = xs @ (s * raw["A"][0][sl] / G_MAX) + nz()
                un = xs @ (s * raw["A"][1][sl] / G_MAX) + nz()
                out = out + up * self.colp[k] - un * self.coln[k]
        return out if self.sc else raw["g"] * out


def ref_rms(m, Xc, tile_rows):
    """RMS of the IDEAL analog output per layer and tile on the calibration images."""
    a1 = np.maximum(Xc @ m.W1 + m.b1, 0)
    res = []
    for x, W in ((Xc, m.W1), (a1, m.W2)):
        res.append([float(np.sqrt(np.mean((x[:, sl] @ W[sl]) ** 2)))
                    for sl in tiles_of(W.shape[0], tile_rows)])
    return res


def accuracy(m, L1, L2, Xc, Xte, yte):
    """Label-free per-column recalibration on noisy reads, then test accuracy."""
    ref = m.reference_stats(Xc)
    x, aff = Xc, []
    for L, b, (mu, sd) in ((L1, m.b1, ref[0]), (L2, m.b2, ref[1])):
        z = L(x) + b
        a = sd / (z.std(0) + 1e-6)
        c = mu - a * z.mean(0)
        aff.append((a, c))
        x = np.maximum(a * z + c, 0)
    h = np.maximum(aff[0][0] * (L1(Xte) + m.b1) + aff[0][1], 0)
    logits = aff[1][0] * (L2(h) + m.b2) + aff[1][1]
    return float(np.mean(np.argmax(logits, 1) == yte))


def evaluate(job):
    name, seed, m, sc, cfg, base_rng = job
    Xtr, Xte, _, yte = load_fashion()
    Xc = Xtr[np.random.default_rng(900 + seed).choice(len(Xtr), 256, replace=False)]
    rng = np.random.default_rng(base_rng + seed)
    rms = ref_rms(m, Xc, cfg.tile_rows)
    acc = {(e, p): [] for e in ETAS for p in PROTOCOLS}
    for _ in range(CHIPS):
        raws = [raw_layer(m.W1, cfg, rng), raw_layer(m.W2, cfg, rng)]
        for e in ETAS:
            for p in PROTOCOLS:
                nrng = np.random.default_rng(rng.integers(1 << 62))
                L = [ChipLayer(raws[i], tiles_of(W.shape[0], cfg.tile_rows), rms[i], e, p, nrng)
                     for i, W in enumerate((m.W1, m.W2))]
                acc[(e, p)].append(accuracy(m, L[0], L[1], Xc, Xte, yte))
    return name, seed, sc, {f"{e}|{p}": float(np.mean(v)) for (e, p), v in acc.items()}


def fit(job):
    name, seed, epochs = job
    f = CACHE / f"{name}_{seed}_{epochs}.pkl"
    if f.exists():
        return name, seed, pickle.loads(f.read_bytes()), 0.0
    Xtr, _, ytr, _ = load_fashion()
    t = time.time()
    m = train(Xtr, ytr, seed=seed, epochs=epochs, refresh=REFRESH, **METHODS[name])
    CACHE.mkdir(exist_ok=True)
    f.write_bytes(pickle.dumps(m))
    return name, seed, m, time.time() - t


def selfcheck():
    """At eta = 0 the attenuate-then-multiply SC path must equal cim.nonideal's SC exactly
    (same arrays), and the recal path must equal chip_weights' uncalibrated weights."""
    rng = np.random.default_rng(3)
    W = np.clip(rng.standard_normal((196, 64)), -1.5, 1.5)
    x = rng.random((50, 196))
    for cfg in (var(r_wire=2e-3), var(r_wire=2e-3, tile_rows=64), PCM["PCM 1 day, r 0.002"]):
        st = rng.bit_generator.state
        raw = raw_layer(W, cfg, rng)
        rng.bit_generator.state = st
        W_sc = chip_weights(W, dataclasses.replace(cfg, sep_comp=True, sep_fit="ls"), rng)
        rng.bit_generator.state = st
        W_pl = chip_weights(W, cfg, rng)
        t = tiles_of(196, cfg.tile_rows)
        y_sc = ChipLayer(raw, t, [1.0] * len(t), 0.0, "SC+recal", rng)(x)
        y_pl = ChipLayer(raw, t, [1.0] * len(t), 0.0, "recal", rng)(x)
        e1 = np.abs(y_sc - x @ W_sc).max() / np.abs(x @ W_sc).max()
        e2 = np.abs(y_pl - x @ W_pl).max() / np.abs(x @ W_pl).max()
        assert e1 < 1e-9 and e2 < 1e-9, (cfg, e1, e2)
        print(f"PASS selfcheck r={cfg.r_wire:g} tiles={cfg.tile_rows} pcm={cfg.pcm_t >= 0}: "
              f"SC rel.err {e1:.1e}, plain rel.err {e2:.1e}")


def ci(diffs):
    d = np.asarray(diffs, float)
    h = T_CRIT * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def main(dev=False):
    seeds, epochs, base = ([100], 3, 9100) if dev else (SEEDS, EPOCHS, 9000)
    t0 = time.time()
    models = {n: {} for n in METHODS}
    with ProcessPoolExecutor(4) as ex:
        for name, seed, m, dt in ex.map(fit, [(n, s, epochs) for n in reversed(list(METHODS))
                                              for s in seeds]):
            models[name][seed] = m
            log(f"  trained {name} seed {seed} in {dt:.0f}s ({time.time()-t0:.0f}s)")
    raw = {}
    with ProcessPoolExecutor(4) as ex:
        for n, s, sc, a in ex.map(evaluate, [(n, s, models[n][s], sc, c, base)
                                             for sc, c in SCEN.items()
                                             for n in METHODS for s in seeds]):
            for k, v in a.items():
                raw.setdefault(k, {}).setdefault(sc, {}).setdefault(n, {})[s] = v
    log(f"  evaluated ({time.time()-t0:.0f}s)")
    table = {k: {sc: {n: 100 * float(np.mean(list(raw[k][sc][n].values()))) for n in METHODS}
                 for sc in SCEN} for k in raw}
    for k in raw:
        log(f"\n[eta {k.replace('|', ', ')}] " + "".join(f"{n:>17}" for n in METHODS))
        for sc in SCEN:
            log(f"{sc:<26}" + "".join(f"{table[k][sc][n]:>17.1f}" for n in METHODS))

    def per_seed(k, n, f):
        return [100 * f({sc: raw[k][sc][n][s] for sc in SCEN}) for s in seeds]
    worst = lambda d: min(d[s] for s in IN_FAMILY)
    summary = {k: {n: float(np.mean(per_seed(k, n, worst))) for n in METHODS} for k in raw}
    log("\nworst in-family:\n" + json.dumps(summary, indent=1))
    res = {"table": table, "raw": raw, "worst_in": summary, "runtime_s": time.time() - t0}
    if not dev:
        res["stats"], res["hypotheses"] = judge(raw, per_seed, worst, seeds)
        log(json.dumps(res["stats"], indent=1))
        log(json.dumps(res["hypotheses"]))
    (OUT / ("exp9_dev.json" if dev else "exp9.json")).write_text(json.dumps(res, indent=1))


def judge(raw, per_seed, worst, seeds):
    nrt, dr = "noise+clip+RT", "DR+clip+gain+RT"
    W = lambda e, p, n: np.array(per_seed(f"{e}|{p}", n, worst))
    h1 = (float(W(0.01, "SC+recal", nrt).mean()), float(W(0.0, "SC+recal", nrt).mean()))
    sc_best = max(W(0.01, "SC+recal", nrt).mean(), W(0.01, "SCmed+recal", nrt).mean())
    h2 = (float(sc_best), float(W(0.01, "recal", nrt).mean()))
    best_p = max(PROTOCOLS, key=lambda p: W(0.01, p, nrt).mean())
    h3 = ci(W(0.01, "recal", dr) - W(0.01, best_p, nrt))
    adv = {e: ci(W(e, "recal", dr) - W(e, "recal", nrt)) for e in ETAS}
    stats = {"H1_sc_eta01_vs_eta0": h1, "H2_best_sc_vs_recal": h2, "H3_baseline_protocol": best_p,
             "H3_diff_ci": h3, "H4_adv_ci_by_eta": {str(e): v for e, v in adv.items()},
             "best_protocol_by_eta": {str(e): {n: max(PROTOCOLS, key=lambda p: W(e, p, n).mean())
                                               for n in METHODS} for e in ETAS}}
    H = {"H1": h1[0] <= h1[1] - 10, "H2": h2[0] <= h2[1] + 2, "H3a": h3[0] >= 0,
         "H3b": h3[1] > 0, "H4": adv[0.0][0] > adv[0.01][0] > adv[0.03][0]}
    return stats, H


if __name__ == "__main__":
    if "--check" in sys.argv:
        selfcheck()
    else:
        main(dev="--dev" in sys.argv)

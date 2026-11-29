"""
Experiment 4 -- accuracy vs energy.

Question: on the combined hardware (sigma .05, 1% stuck, drift, r=.005), what is the
cheapest configuration (tile size x ADC bits) that reaches >= 90% accuracy, per method?
Methods: noise | noise+clip | DR | DR+clip   (5 seeds each, 10 chips each).
Per-tile ADCs are simulated (each tile quantises its own partial sum).

PRE-REGISTERED expectations (written before running; to be judged after):
  E1  DR+clip reaches 90% with fewer ADC conversions (larger tiles / fewer bits) than
      noise+clip, and therefore at LOWER energy, because tiling multiplies ADC cost.
  E2  That ordering does not flip across the ADC-FOM x G_on sensitivity grid.
  E3  Analog beats the 8-bit digital baseline only when its weights come from DRAM;
      against on-chip SRAM the margin is small or negative at this tiny network size.
If any of these is false, we report it as false.
Run:  python -m experiments.exp4     (~12 min; models cached in /tmp/exp4_models.pkl)
"""
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cim.mlp import train
from cim.data import load
from cim.nonideal import NonIdeal, sample_hardware, chip_weights
from cim.energy import EnergyParams, analog_energy, digital_energy

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
CACHE = Path("/tmp/exp4_models.pkl")
SEEDS = list(range(5))
COMBINED = NonIdeal(sigma=0.05, stuck=0.01, drift_ratio=1e4, nu_mean=0.05,
                    nu_std=0.02, drift_comp=True, r_wire=0.005)
TILES = [0, 32, 16, 8]
BITS = [4, 5, 6, 7, 8]
THRESH = 90.0
METHODS = {
    "noise":      dict(mode="noise", sigma_train=0.15),
    "noise+clip": dict(mode="noise_clip", sigma_train=0.15, clip_k=1.5),
    "DR":         dict(mode="physics", phys_cfg=sample_hardware),
    "DR+clip":    dict(mode="physics", phys_cfg=sample_hardware, clip_k=1.5),
}


def log(*a):
    print(*a, flush=True)


def fit(job):
    name, cfg, seed, X, y = job
    return name, seed, train(X, y, seed=seed, **cfg)


def tname(t):
    return "none" if t == 0 else str(t)


def main():
    Xtr, Xte, ytr, yte = load()
    t0 = time.time()
    if CACHE.exists():
        models = pickle.loads(CACHE.read_bytes())
        log("loaded cached models")
    else:
        jobs = [(n, c, s, Xtr, ytr) for n, c in METHODS.items() for s in SEEDS]
        models = {n: {} for n in METHODS}
        with ProcessPoolExecutor(2) as ex:
            for name, seed, m in ex.map(fit, jobs):
                models[name][seed] = m
                log(f"  trained {name} seed {seed} ({time.time()-t0:.0f}s)")
        CACHE.write_bytes(pickle.dumps(models))

    # ---- accuracy on the combined hardware, every (tile, bits) ----
    acc = {n: {t: {b: [] for b in [0] + BITS} for t in TILES} for n in METHODS}   # bits 0 = ideal ADC
    for n in METHODS:
        for s in SEEDS:
            m = models[n][s]
            for t in TILES:
                cfg = NonIdeal(**{**COMBINED.__dict__, "tile_rows": t})
                rng = np.random.default_rng(5000 + s)
                per = {b: [] for b in [0] + BITS}
                for _ in range(10):
                    W1, W2 = chip_weights(m.W1, cfg, rng), chip_weights(m.W2, cfg, rng)
                    for b in per:
                        logits, _ = m.forward(Xte, W1, W2, None if b == 0 else b, t)
                        per[b].append(np.mean(np.argmax(logits, 1) == yte))
                for b in per:
                    acc[n][t][b].append(100 * float(np.mean(per[b])))
        log(f"  evaluated {n} ({time.time()-t0:.0f}s)")

    def acc_mean(n, t, b):
        return float(np.mean(acc[n][t][b]))

    def energy(n, t, b, p):
        return float(np.mean([analog_energy(models[n][s], Xte, b, t, p)["total"] for s in SEEDS]))

    def cheapest(n, p, thresh=THRESH):
        best = None
        for t in TILES:
            for b in BITS:
                if acc_mean(n, t, b) >= thresh:
                    e = energy(n, t, b, p)
                    if best is None or e < best[0]:
                        best = (e, t, b)
        return best

    P0 = EnergyParams()
    dig = digital_energy(models["noise"][0], P0)
    res = {"threshold": THRESH, "digital_nJ": {k: v * 1e9 for k, v in dig.items()}, "default": {},
           "sensitivity": {}, "grid": {}}
    log(f"\nDigital 8-bit reference (nJ/inference): compute {dig['compute']*1e9:.2f}  "
        f"SRAM-weights {dig['sram_total']*1e9:.2f}  DRAM-weights {dig['dram_total']*1e9:.1f}")
    log(f"\nCheapest config reaching >= {THRESH}% on combined hardware (default energy params):")
    for n in METHODS:
        c = cheapest(n, P0)
        if c is None:
            best_acc = max(acc_mean(n, t, b) for t in TILES for b in BITS)
            log(f"  {n:<11} NEVER reaches {THRESH}%  (best {best_acc:.1f}%)")
            res["default"][n] = None
            continue
        e, t, b = c
        parts = np.mean([[analog_energy(models[n][s], Xte, b, t, P0)[k] for k in
                          ("array", "adc", "dac", "digital_add")] for s in SEEDS], axis=0)
        res["default"][n] = dict(energy_nJ=e * 1e9, tiles=t, adc_bits=b, acc=acc_mean(n, t, b),
                                 parts_nJ=dict(zip(("array", "adc", "dac", "digital_add"), (parts * 1e9).tolist())))
        log(f"  {n:<11} {e*1e9:7.3f} nJ  tiles={tname(t):<4} bits={b}  acc={acc_mean(n, t, b):.1f}%  "
            f"[array {parts[0]*1e9:.3f} | adc {parts[1]*1e9:.3f} | dac {parts[2]*1e9:.3f} | add {parts[3]*1e9:.3f} nJ]")

    log("\nSensitivity: cheapest method (and its energy, nJ) at >= 90% for each assumption set")
    log(f"{'ADC FOM fJ':>10}{'G_on uS':>9}   " + "".join(f"{n:>12}" for n in METHODS) + "   winner")
    flips = set()
    for fom in (10, 50, 250):
        for gon in (1, 10, 100):
            p = EnergyParams(adc_fom_fj=fom, dac_fom_fj=fom, g_on_us=gon)
            row, cells = {}, []
            for n in METHODS:
                c = cheapest(n, p)
                row[n] = None if c is None else c[0] * 1e9
                cells.append("     never" if c is None else f"{c[0]*1e9:>12.3f}")
            valid = {n: v for n, v in row.items() if v is not None}
            winner = min(valid, key=valid.get)
            flips.add(winner)
            res["sensitivity"][f"fom{fom}_gon{gon}"] = dict(energy_nJ=row, winner=winner)
            log(f"{fom:>10}{gon:>9}   " + "".join(cells) + f"   {winner}")
    res["winners_across_grid"] = sorted(flips)
    log(f"winners across the grid: {sorted(flips)}")

    res["grid"] = {n: {tname(t): {str(b): dict(acc=acc_mean(n, t, b),
                                                std=float(np.std(acc[n][t][b])),
                                                energy_nJ=(energy(n, t, b, P0) * 1e9 if b else None))
                                  for b in [0] + BITS} for t in TILES} for n in METHODS}
    (OUT / "exp4.json").write_text(json.dumps(res, indent=1))

    from experiments.plot_exp4 import make_plot
    make_plot()


if __name__ == "__main__":
    main()

"""
Experiment 14 -- does the design map survive a real ADC?

Why: up to Exp 13 the read chain is an ideal (unquantised) ADC plus Gaussian read noise, and
the paper states "eta = 1% ~ an ideal 8-bit ADC" without testing it. Quantisation is not
Gaussian and, under row x column calibration, it happens BEFORE the digital column rescaling,
so calibration could amplify it like read noise (Exp 9). Here every analog column read is
simulated explicitly (cim.cnn mode 'chipq', tests/test_cnn.py::test_adc_mode):
  output = sum over reads k of  scale_k * ADC_k( x R_k + read noise )
with one read per tile (recal: G+ - G- subtracted in analog) or two (SC protocols: G+ and G-
read separately), per-column signed symmetric 8-bit ADC (255 levels), full scale = the largest
|read| on the 256 unlabeled calibration images (range calibration on the chip, after BN
re-estimation with an ideal ADC; BN and the logit affine are then re-estimated with the ADC).

Cells (Exp 12 BASE chain: sigma .05, stuck 1%, drift spread .02), k = r x rows:
  r 2e-5 t256 (k .005, NeuRRAM-like) ; r 2e-4 t256 (k .051) ; r 4e-4 t512 (k .205) ;
  r 8e-4 t512 (k .41) ; r 1.6e-3 t512 (k .82)
Methods: noise+clip and DR-wide (Exp 12 files, seeds 50-54), 3 chips, 2000 test images,
eta in {0, .01}, protocols recal / SC+recal / SCmed+recal, ADC in {ideal, 8-bit}; ideal and
8-bit share the chip, the calibration reads and the noise seed (paired).
d = DR-wide (best protocol) - noise+clip (best protocol), best = highest seed mean, per cell.

PRE-REGISTERED (written before any Exp 14 evaluation; seed-paired 95% t-intervals, 4 d.o.f.):
  H1  map kept, positive side: with the 8-bit ADC at eta .01, d > 0 with CI excluding 0 in
      both k >= 0.4 cells
  H2  map kept, negative side: with the 8-bit ADC at eta .01, d is NOT significantly
      positive (CI lower bound <= 0) in the k = .005 cell
  H3  the ADC changes the comparison little: at eta .01, |mean(d_8bit - d_ideal)| < 3 points
      in every cell (same protocols as chosen for each)
  H4  the paper's equivalence: for noise+clip with recal, acc(8-bit ADC, eta 0) -
      acc(ideal ADC, eta .01), averaged over the 5 cells, lies in [-1.5, +1.5] points
Run:  python -m experiments.exp14 eval ; python -m experiments.exp14 judge
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

from experiments import exp10
from experiments.exp10 import OUT, SEEDS, FT_EPOCHS, PROTOCOLS, CHIPS, N_TEST, ci, log
from experiments.exp12 import B

CELLS = {"r 2e-05 t256": B(r_wire=2e-5, tile_rows=256),
         "r 0.0002 t256": B(r_wire=2e-4, tile_rows=256),
         "r 0.0004 t512": B(r_wire=4e-4, tile_rows=512),
         "r 0.0008 t512": B(r_wire=8e-4, tile_rows=512),
         "r 0.0016 t512": B(r_wire=1.6e-3, tile_rows=512)}
K = {sc: c.r_wire * c.tile_rows for sc, c in CELLS.items()}
METHODS = ("noise+clip", "DR-wide")
ETAS = (0.0, 0.01)
ADCS = (None, 8)
FILE = OUT / "exp14_eval.jsonl"


def eval_job(job):
    name, seed, sc, out = job
    from cim import cnn
    torch.set_num_threads(1)
    cfg = {**CELLS, "dev r 1e-4 t128": B(r_wire=1e-4, tile_rows=128)}[sc]
    Xtr, Xte, _, yte = exp10.data()
    Xc = torch.from_numpy(Xtr[np.random.default_rng(900 + seed).choice(len(Xtr), 256, replace=False)])
    te = np.random.default_rng(1).choice(len(Xte), N_TEST, replace=False)
    Xt, yt = torch.from_numpy(Xte[te]), torch.from_numpy(yte[te])
    model = exp10.load_model(name, seed, FT_EPOCHS)
    import copy
    saved = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        z = model(Xc)
    ref = (z.mean(0), z.std(0))
    rms = cnn.tile_rms(model, Xc, cfg.tile_rows)
    layers = model.analog()
    rng = np.random.default_rng(50_000 + 1000 * seed + zlib.crc32(sc.encode()) % 997)
    res = {f"{e}|{p}|{a}": [] for e in ETAS for p in PROTOCOLS for a in ADCS}
    for _ in range(CHIPS):
        raws = [cnn.raw_layer(m.matrix(), cfg, rng) for m in layers]
        for e in ETAS:
            for p in PROTOCOLS:
                cal_seed, noise_seed = int(rng.integers(1 << 62)), int(rng.integers(1 << 31))
                for a in ADCS:
                    nrng = np.random.default_rng(cal_seed)
                    for m, raw, rr in zip(layers, raws, rms):
                        tiles = cnn.tiles_of(raw["A"][0].shape[0], cfg.tile_rows)
                        cnn.set_adc_layer(m, cnn.tile_reads(raw, tiles, rr, e, p, nrng), None)
                    torch.manual_seed(noise_seed)
                    with torch.no_grad():
                        aff = cnn.recalibrate(model, Xc, ref)
                        if a is not None:                  # ADC range calibration, then re-estimate
                            for m in layers:
                                m.record = True
                            model.eval()
                            model(Xc)
                            for m in layers:
                                m.record, m.bits = False, a
                            aff = cnn.recalibrate(model, Xc, ref)
                    res[f"{e}|{p}|{a}"].append(cnn.accuracy(model, Xt, yt, aff))
                    model.load_state_dict(saved)
    rec = dict(method=name, seed=seed, scenario=sc, acc={k: float(np.mean(v)) for k, v in res.items()},
               chips=res)
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def run(jobs):
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        for k, r in enumerate(ex.map(eval_job, jobs)):
            log(f"  [{k + 1}/{len(jobs)}] {r['method']:>10} s{r['seed']} {r['scenario']:<16} "
                + " ".join(f"{v * 100:5.1f}" for v in r["acc"].values()) + f"  ({time.time() - t0:.0f}s)")


def evaluate():
    done = set()
    if FILE.exists():
        for line in FILE.read_text().splitlines():
            r = json.loads(line)
            done.add((r["method"], r["seed"], r["scenario"]))
    run([(n, s, sc, FILE) for sc in CELLS for n in METHODS for s in SEEDS if (n, s, sc) not in done])


def dev():
    """Timing / crash check on a cell OUTSIDE the grid; not reported."""
    run([("noise+clip", 50, "dev r 1e-4 t128", OUT / "exp14_dev.jsonl")])


def judge():
    R = {}
    for line in FILE.read_text().splitlines():
        x = json.loads(line)
        R[(x["method"], x["seed"], x["scenario"])] = x["acc"]
    a = lambda n, sc, p, e, q: np.array([100 * R[(n, s, sc)][f"{e}|{p}|{q}"] for s in SEEDS])
    cells, h3 = [], True
    for sc in CELLS:
        row = dict(scenario=sc, k=K[sc])
        for q in ADCS:
            bn = {n: max(PROTOCOLS, key=lambda p: a(n, sc, p, 0.01, q).mean()) for n in METHODS}
            row[f"d_{q}"] = ci(a("DR-wide", sc, bn["DR-wide"], 0.01, q) - a("noise+clip", sc, bn["noise+clip"], 0.01, q))
            row[f"best_{q}"] = bn
            row[f"acc_{q}"] = {n: float(a(n, sc, bn[n], 0.01, q).mean()) for n in METHODS}
        b8 = row["best_8"]
        dd = (a("DR-wide", sc, b8["DR-wide"], 0.01, 8) - a("noise+clip", sc, b8["noise+clip"], 0.01, 8)) \
            - (a("DR-wide", sc, b8["DR-wide"], 0.01, None) - a("noise+clip", sc, b8["noise+clip"], 0.01, None))
        row["d8_minus_dideal"] = ci(dd)
        h3 &= abs(row["d8_minus_dideal"][0]) < 3
        row["adc_cost"] = {n: {p: float((a(n, sc, p, 0.01, 8) - a(n, sc, p, 0.01, None)).mean()) for p in PROTOCOLS}
                           for n in METHODS}
        cells.append(row)
        log(f"{sc:<15} k={K[sc]:<6.3f} d ideal {row['d_None'][0]:+5.1f} [{row['d_None'][1]:+5.1f},{row['d_None'][2]:+5.1f}]"
            f"  d 8bit {row['d_8'][0]:+5.1f} [{row['d_8'][1]:+5.1f},{row['d_8'][2]:+5.1f}]  diff {row['d8_minus_dideal'][0]:+5.2f}"
            f"  nc/DR 8bit {row['acc_8']['noise+clip']:5.1f}/{row['acc_8']['DR-wide']:5.1f}")
    eq = np.mean([a("noise+clip", sc, "recal", 0.0, 8) - a("noise+clip", sc, "recal", 0.01, None) for sc in CELLS], 0)
    h4 = ci(eq)
    H = {"H1": all(c["d_8"][1] > 0 for c in cells if c["k"] >= 0.4),
         "H2": all(c["d_8"][1] <= 0 for c in cells if c["k"] <= 0.01),
         "H3": bool(h3), "H4": bool(-1.5 <= h4[0] <= 1.5)}
    log(json.dumps({"H4_equivalence": h4, **H}))
    (OUT / "exp14.json").write_text(json.dumps({"cells": cells, "H4_equivalence": h4, "hypotheses": H}, indent=1))


if __name__ == "__main__":
    {"eval": evaluate, "dev": dev, "judge": judge}[sys.argv[1]]()

"""
Experiment 17 -- full-wordline crossbars at the 7 nm node: does calibration + chip-family
training make partial wordline activation unnecessary?

Why. At 7 nm, Cu M1-M3 wires are 182 Ohm/um (vs 3.3 at 45 nm; arXiv 2307.04261, Part 1), and
row drivers are 500 Ohm. With ReRAM G_max 50 uS this puts 64-512-row arrays at
k = r x rows ~ 0.05-0.38 plus a strong per-row driver drop. Part 2 (arXiv 2408.05857) reports
ResNet-20 losses of 10.5 / 27.5 points at 128 / 256 rows WITHOUT calibration or hardware-aware
training, and turns on only a few rows per cycle (partial wordline activation, PWA) to recover.
PWA multiplies ADC conversions. Here all rows are on.
Dev check (experiments/dev17_7nm.py): with the driver, our solver = ngspice to 1e-7; the sinh
device I-V adds < 0.1% after one gain per column, so the linear model is used.
Exact IR-drop de-embedding (Gao et al. TED 2022) is NOT a usable baseline at strong IR drop:
at k 0.41 / 512 rows it is feasible only by shrinking conductances to <= 2% of range, and with
5% programming noise its MVM error is 87% vs 10.5% for a per-column gain (research/
premortem_calibration_aware_design.md). It is therefore not evaluated here.

Chip (Exp 12 BASE: sigma .05, stuck 1%, drift spread .02) with r_wire = 7.5e-4 (15 Ohm per
cell; ASSUMED gate pitch ~55 nm, 1.5-pitch cell) and r_driver = 0.025 (500 Ohm x 50 uS);
tile rows 64 / 128 / 256 / 512. Reference cell (small IR drop, NeuRRAM-like): r 2e-5, t256,
no separate driver. Read noise eta = 1%, ideal ADC (Exp 14: an 8-bit ADC changes results by
<= 0.35 points). Networks: noise+clip and DR-wide (Exp 12 files, seeds 50-54; NOT retrained,
the driver is outside the DR-wide training family), 3 chips per cell, 2000 test images,
protocols recal / SC+recal / SCmed+recal, best protocol = highest seed mean per method & cell.
d = DR-wide(best) - noise+clip(best).

PRE-REGISTERED (written before any Exp 17 evaluation; seed-paired 95% t-intervals, 4 d.o.f.):
  H1  at 512 rows, d > 0 with CI excluding 0
  H2  at 64 rows, d is NOT significantly positive (CI lower bound <= 0)
  H3  (the paper-worthy claim) the best method at 256 rows is within 1.5 points of
      noise+clip(best) at the reference cell (seed means)
  H4  the driver is absorbed by calibration: noise+clip with SC+recal at 128 rows, with
      r_driver 0.025 minus with no separate driver (same r_wire), seed mean > -1.0 point
Run:  python -m experiments.exp17 dev ; python -m experiments.exp17 eval ; ... judge
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import copy
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

from experiments import exp10
from experiments.exp10 import OUT, SEEDS, FT_EPOCHS, PROTOCOLS, CHIPS, N_TEST, ci, log
from experiments.exp12 import B

R7, RD7 = 7.5e-4, 0.025
CELLS = {"ref r 2e-05 t256": B(r_wire=2e-5, tile_rows=256),
         "7nm t64": B(r_wire=R7, r_driver=RD7, tile_rows=64),
         "7nm t128": B(r_wire=R7, r_driver=RD7, tile_rows=128),
         "7nm t256": B(r_wire=R7, r_driver=RD7, tile_rows=256),
         "7nm t512": B(r_wire=R7, r_driver=RD7, tile_rows=512),
         "7nm t128 nodriver": B(r_wire=R7, tile_rows=128)}
DEV = {"dev 7nm t96": B(r_wire=R7, r_driver=RD7, tile_rows=96)}
METHODS = ("noise+clip", "DR-wide")
ETA = 0.01
FILE = OUT / "exp17_eval.jsonl"


def eval_job(job):
    name, seed, sc, out = job
    from cim import cnn
    torch.set_num_threads(1)
    cfg = {**CELLS, **DEV}[sc]
    Xtr, Xte, _, yte = exp10.data()
    Xc = torch.from_numpy(Xtr[np.random.default_rng(900 + seed).choice(len(Xtr), 256, replace=False)])
    te = np.random.default_rng(1).choice(len(Xte), N_TEST, replace=False)
    Xt, yt = torch.from_numpy(Xte[te]), torch.from_numpy(yte[te])
    model = exp10.load_model(name, seed, FT_EPOCHS)
    saved = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        z = model(Xc)
    ref = (z.mean(0), z.std(0))
    rms = cnn.tile_rms(model, Xc, cfg.tile_rows)
    layers = model.analog()
    rng = np.random.default_rng(70_000 + 1000 * seed + zlib.crc32(sc.encode()) % 997)
    res = {p: [] for p in PROTOCOLS}
    for _ in range(CHIPS):
        raws = [cnn.raw_layer(m.matrix(), cfg, rng) for m in layers]
        for p in PROTOCOLS:
            cal_seed, noise_seed = int(rng.integers(1 << 62)), int(rng.integers(1 << 31))
            nrng = np.random.default_rng(cal_seed)
            for m, raw, rr in zip(layers, raws, rms):
                tiles = cnn.tiles_of(raw["A"][0].shape[0], cfg.tile_rows)
                cnn.set_adc_layer(m, cnn.tile_reads(raw, tiles, rr, ETA, p, nrng), None)
            torch.manual_seed(noise_seed)
            with torch.no_grad():
                aff = cnn.recalibrate(model, Xc, ref)
            res[p].append(cnn.accuracy(model, Xt, yt, aff))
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
            log(f"  [{k + 1}/{len(jobs)}] {r['method']:>10} s{r['seed']} {r['scenario']:<18} "
                + " ".join(f"{v * 100:5.1f}" for v in r["acc"].values()) + f"  ({time.time() - t0:.0f}s)")


def evaluate():
    done = set()
    if FILE.exists():
        for line in FILE.read_text().splitlines():
            r = json.loads(line)
            done.add((r["method"], r["seed"], r["scenario"]))
    run([(n, s, sc, FILE) for sc in CELLS for n in METHODS for s in SEEDS if (n, s, sc) not in done])


def dev():
    """Timing / crash check on a cell OUTSIDE the grid (96-row tiles); not reported."""
    run([("noise+clip", 50, "dev 7nm t96", OUT / "exp17_dev.jsonl")])


def judge():
    R = {}
    for line in FILE.read_text().splitlines():
        x = json.loads(line)
        R[(x["method"], x["seed"], x["scenario"])] = x["acc"]
    a = lambda n, sc, p: np.array([100 * R[(n, s, sc)][p] for s in SEEDS])
    best = {sc: {n: max(PROTOCOLS, key=lambda p: a(n, sc, p).mean()) for n in METHODS} for sc in CELLS}
    acc = {sc: {n: float(a(n, sc, best[sc][n]).mean()) for n in METHODS} for sc in CELLS}
    d = {sc: ci(a("DR-wide", sc, best[sc]["DR-wide"]) - a("noise+clip", sc, best[sc]["noise+clip"])) for sc in CELLS}
    for sc in CELLS:
        log(f"{sc:<18} nc {acc[sc]['noise+clip']:5.1f} ({best[sc]['noise+clip']})  DR {acc[sc]['DR-wide']:5.1f} "
            f"({best[sc]['DR-wide']})  d {d[sc][0]:+5.1f} [{d[sc][1]:+5.1f},{d[sc][2]:+5.1f}]")
    refv = acc["ref r 2e-05 t256"]["noise+clip"]
    h3 = max(acc["7nm t256"].values()) - refv
    h4 = float((a("noise+clip", "7nm t128", "SC+recal") - a("noise+clip", "7nm t128 nodriver", "SC+recal")).mean())
    H = {"H1": d["7nm t512"][1] > 0, "H2": d["7nm t64"][1] <= 0, "H3": h3 >= -1.5, "H4": h4 > -1.0}
    st = dict(best=best, acc=acc, d=d, H3_gap=h3, H4_driver=h4, hypotheses=H)
    log(json.dumps({k: v for k, v in st.items() if k in ("d", "H3_gap", "H4_driver", "hypotheses")}))
    (OUT / "exp17.json").write_text(json.dumps(st, indent=1))


if __name__ == "__main__":
    {"eval": evaluate, "dev": dev, "judge": judge}[sys.argv[1]]()

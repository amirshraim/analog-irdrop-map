"""
Experiment 16 -- does chip-family training add anything ON TOP of short arrays?

Why: the paper's strongest critique (review pass, 2026-11-30). Exp 13 shows that splitting
columns into 128-row arrays with the standard recipe (noise+clip) beats family training on
512-row arrays at every r tested. The fair question is therefore not "family training vs short
arrays" but "short arrays + family training vs short arrays alone", at EQUAL hardware cost
(same array height, same number of ADC conversions). The DR-wide network of Exp 12/13 was trained
on 256/512-row arrays only, so at 128 rows it was evaluated outside its family. Here a family is
trained for 128-row arrays, and the r range is extended until even 128-row arrays suffer.
(Numbered 16 because Exp 15 is reserved for the drift line of work.)

Networks (fine-tuned from the same Exp 10 digital network, 10 epochs, seeds 50-54):
  noise+clip : Exp 10 baseline, unchanged recipe (retrained in this container)
  DR-128     : family as DR-wide (Exp 12) but array height fixed at 128 rows and
               r ~ logU[1e-6, 8e-3]; 15% ideal chips; sigma U[0,.10], stuck U[0,.05],
               drift spread U[0,.04]

Scenarios: all at t = 128 rows, Exp 12 BASE chain (sigma .05, stuck 1%, drift spread .02):
  ideal chip; r 2e-5 (k .0026, NeuRRAM-like); r 8e-4 (k .10); r 1.6e-3 (k .20);
  r 3.2e-3 (k .41); r 6.4e-3 (k .82).  Read noise eta .01 for all tests below.
Quantity: d = DR-128 (its best protocol) - noise+clip (its best protocol), per scenario,
paired 95% t-interval over 5 seeds (3 chips per seed, 2000 test images), as in Exp 13.

PRE-REGISTERED (written and committed before any Exp 16 training or evaluation):
  H1  family training adds to short arrays at strong IR drop: d > 0 with CI excluding 0
      at BOTH r 3.2e-3 and r 6.4e-3 (k >= 0.41 on 128-row arrays)
  H2  little cost on mainstream chips: d >= -1.0 (point estimate) at r 2e-5
  H3  reproduction: noise+clip at r 8e-4 t128 and r 1.6e-3 t128 (best protocol) within 1.0
      point of Exp 13 (88.8 and 86.7) although every network is retrained in a new container
Run:  python -m experiments.exp16 train ; python -m experiments.exp16 eval ; python -m experiments.exp16 judge
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

from cim.nonideal import NonIdeal
from experiments import exp10
from experiments.exp10 import CACHE, OUT, SEEDS, FT_EPOCHS, FT_LR, REFRESH, PROTOCOLS, ci, log
from experiments.exp12 import B

T = 128
RS = (2e-5, 8e-4, 1.6e-3, 3.2e-3, 6.4e-3)
SCEN = {"ideal chip": NonIdeal(), **{f"r {r:g} t{T}": B(r_wire=r, tile_rows=T) for r in RS}}
METHODS = ("noise+clip", "DR-128")
STRONG = (f"r 0.0032 t{T}", f"r 0.0064 t{T}")


def family128(rng):
    if rng.random() < 0.15:
        return NonIdeal()
    return NonIdeal(sigma=rng.uniform(0, 0.10), stuck=rng.uniform(0, 0.05),
                    drift_ratio=1e4, nu_mean=0.05, nu_std=rng.uniform(0, 0.04), drift_comp=True,
                    r_wire=float(np.exp(rng.uniform(np.log(1e-6), np.log(8e-3)))), tile_rows=T)


def finetune(job):
    name, seed = job
    if name == "noise+clip":
        return exp10.finetune((name, seed, FT_EPOCHS, exp10.METHODS[name]))
    f = CACHE / f"{name}_{seed}_{FT_EPOCHS}.pt"
    if f.exists():
        return name, seed, 0.0
    from cim import cnn, train_cnn
    torch.set_num_threads(1)
    Xtr, _, ytr, _ = exp10.data()
    model = cnn.ResNet20()
    model.load_state_dict(torch.load(CACHE / "pretrained.pt"))
    t = time.time()
    train_cnn.run(model, Xtr, ytr, FT_EPOCHS, FT_LR, seed=seed, method="DR+clip+gain",
                  clip_k=1.5, family=family128, refresh=REFRESH, log=log)
    torch.save(model.state_dict(), f)
    return name, seed, time.time() - t


def train():
    jobs = [("DR-128", s) for s in SEEDS] + [("noise+clip", s) for s in SEEDS]   # slowest first
    with ProcessPoolExecutor(4) as ex:
        for n, s, dt in ex.map(finetune, jobs):
            log(f"  fine-tuned {n} seed {s} in {dt:.0f}s")


def evaluate():
    exp10.scenarios = lambda: SCEN            # workers are forked: they see this binding
    exp10.eval_all(SEEDS, FT_EPOCHS, OUT / "exp16_eval.jsonl", base=60_000,
                   methods={m: None for m in METHODS}, scen=list(SCEN))


def judge():
    R = {}
    for line in (OUT / "exp16_eval.jsonl").read_text().splitlines():
        x = json.loads(line)
        R[(x["method"], x["seed"], x["scenario"])] = x["acc"]
    a = lambda n, sc, p: np.array([100 * R[(n, s, sc)][f"0.01|{p}"] for s in SEEDS])
    cells = {}
    for sc in SCEN:
        bn = {n: max(PROTOCOLS, key=lambda p: a(n, sc, p).mean()) for n in METHODS}
        d = ci(a("DR-128", sc, bn["DR-128"]) - a("noise+clip", sc, bn["noise+clip"]))
        dr = ci(a("DR-128", sc, "recal") - a("noise+clip", sc, "recal"))
        cells[sc] = dict(d=d, d_recal_only=dr, best=bn,
                         nc=float(a("noise+clip", sc, bn["noise+clip"]).mean()),
                         dr=float(a("DR-128", sc, bn["DR-128"]).mean()),
                         nc_recal=float(a("noise+clip", sc, "recal").mean()),
                         dr_recal=float(a("DR-128", sc, "recal").mean()))
        c = cells[sc]
        log(f"{sc:<16} nc {c['nc']:5.1f} DR-128 {c['dr']:5.1f}  d {d[0]:+5.1f} [{d[1]:+5.1f},{d[2]:+5.1f}]"
            f"  recal-only d {dr[0]:+5.1f} [{dr[1]:+5.1f},{dr[2]:+5.1f}]")
    H = {"H1": all(cells[sc]["d"][1] > 0 for sc in STRONG),
         "H2": cells[f"r 2e-05 t{T}"]["d"][0] >= -1.0,
         "H3": abs(cells[f"r 0.0008 t{T}"]["nc"] - 88.8) <= 1.0 and abs(cells[f"r 0.0016 t{T}"]["nc"] - 86.7) <= 1.0}
    log(json.dumps(H))
    (OUT / "exp16.json").write_text(json.dumps({"cells": cells, "hypotheses": H}, indent=1))


if __name__ == "__main__":
    {"train": train, "eval": evaluate, "judge": judge}[sys.argv[1]]()

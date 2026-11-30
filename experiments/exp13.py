"""
Experiment 13 -- where does chip-family training start to pay off? A design map.

Hypothesis from physics: IR drop on a bit line is controlled by the dimensionless product
k = r x t (wire-to-device conductance ratio times the number of rows on one bit line);
in a uniform line the far-end attenuation grows with r*t (plus higher-order terms).
So the advantage of family training (DR-wide, Exp 12) over noise injection + clipping
(noise+clip) should depend mainly on k.

Grid: r in {1e-4, 2e-4, 4e-4, 8e-4, 1.6e-3} x array height t in {128, 256, 512}
(k from 0.0128 to 0.82); every scenario has the Exp 12 BASE chain (sigma .05, stuck 1%, drift
spread .02). Same networks (Exp 10 / Exp 12 files), seeds 50-54, 3 chips, 2000 test images.
Quantity: at eta = 1%, d = DR-wide (its best protocol) - noise+clip (its best protocol),
protocols chosen per cell by seed mean; paired 95% t-interval over seeds.

PRE-REGISTERED (written before running this grid):
  H1  in every cell with k >= 0.2:  d > 0 with CI excluding 0
  H2  in every cell with k <= 0.05: d is NOT significantly positive (CI lower bound <= 0)
  H3  d increases with k: Spearman rank correlation between k and mean d over the 15 cells >= 0.8
Run:  python -m experiments.exp13 eval ; python -m experiments.exp13 judge
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import json
import numpy as np
from experiments import exp10
from experiments.exp10 import OUT, SEEDS, FT_EPOCHS, PROTOCOLS, ci, log
from experiments.exp12 import B

RS = (1e-4, 2e-4, 4e-4, 8e-4, 1.6e-3)
TS = (128, 256, 512)
SCEN = {f"r {r:g} t{t}": B(r_wire=r, tile_rows=t) for r in RS for t in TS}
METHODS = ("noise+clip", "DR-wide")


def evaluate():
    exp10.scenarios = lambda: SCEN
    exp10.eval_all(SEEDS, FT_EPOCHS, OUT / "exp13_eval.jsonl", base=40_000,
                   methods={m: None for m in METHODS}, scen=list(SCEN))


def judge():
    R = {}
    for line in (OUT / "exp13_eval.jsonl").read_text().splitlines():
        x = json.loads(line)
        R[(x["method"], x["seed"], x["scenario"])] = x["acc"]
    a = lambda n, sc, p: np.array([100 * R[(n, s, sc)][f"0.01|{p}"] for s in SEEDS])
    cells = []
    for r in RS:
        for t in TS:
            sc = f"r {r:g} t{t}"
            bn = {n: max(PROTOCOLS, key=lambda p: a(n, sc, p).mean()) for n in METHODS}
            d = ci(a("DR-wide", sc, bn["DR-wide"]) - a("noise+clip", sc, bn["noise+clip"]))
            dr = ci(a("DR-wide", sc, "recal") - a("noise+clip", sc, "recal"))
            cells.append(dict(scenario=sc, r=r, t=t, k=r * t, d=d, d_recal_only=dr,
                              best=bn, nc=float(a("noise+clip", sc, bn["noise+clip"]).mean()),
                              dr=float(a("DR-wide", sc, bn["DR-wide"]).mean())))
            log(f"{sc:<14} k={r*t:<7.4f} nc {cells[-1]['nc']:5.1f} DR {cells[-1]['dr']:5.1f} "
                f"d {d[0]:+5.1f} [{d[1]:+5.1f},{d[2]:+5.1f}]  recal-only d {dr[0]:+5.1f}")
    from scipy.stats import spearmanr
    rho = float(spearmanr([c["k"] for c in cells], [c["d"][0] for c in cells])[0])
    H = {"H1": all(c["d"][1] > 0 for c in cells if c["k"] >= 0.2),
         "H2": all(c["d"][1] <= 0 for c in cells if c["k"] <= 0.05),
         "H3": rho >= 0.8}
    log(json.dumps({"spearman": rho, **H}))
    (OUT / "exp13.json").write_text(json.dumps({"cells": cells, "spearman": rho, "hypotheses": H}, indent=1))


if __name__ == "__main__":
    {"eval": evaluate, "judge": judge}[sys.argv[1]]()

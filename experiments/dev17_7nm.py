"""
Development check for Exp 17 (7 nm crossbars) -- NOT a confirmatory experiment.

Allowed under the pre-mortem rule to quantify Q1 (research/premortem_calibration_aware_design.md).
Parameters, 7 nm node (arXiv 2307.04261, Part 1): ReRAM G_max = 50 uS (R_on,min 20 kOhm),
read at 0.25 V, sinh I-V with V0 = 0.35 V, driver 500 Ohm, Cu wire 182 Ohm/um; with an ASSUMED
gate pitch of ~55 nm and a 1.5-gate-pitch cell this is ~15 Ohm of wire per cell.

Checks (square N x N arrays, all rows driven at once, binary inputs):
  1. our exact linear solver with driver resistance == ngspice (linear devices)
  2. size of the device-nonlinearity error: ngspice with sinh devices vs the linear chord model
     (I = G V at V = 0.25 V), and the part of it NO per-chip linear matrix can absorb
     (residual of the best least-squares linear map, fitted on held-out-split inputs)
Run: python -m experiments.dev17_7nm
"""
import os
import re
import sys
import json
import shutil
import tempfile
import subprocess
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from cim.irfast import ir_drop_matrix_fast

NGSPICE = shutil.which("ngspice")
GMAX, VREAD, V0 = 50e-6, 0.25, 0.35
R_SEG, R_DRV = 15.0, 500.0
r_norm, rdrv_norm = R_SEG * GMAX, R_DRV * GMAX


def netlist(G, x, nonlinear):
    """G normalised to G_max, x binary in {0,1}; absolute units inside."""
    N, M = G.shape
    L = [f"VIN{i} src{i} 0 DC {VREAD * x[i]:.6g}" for i in range(N)]
    for i in range(N):
        L.append(f"RIN{i} src{i} r{i}_0 {R_DRV}")
        L += [f"RR{i}_{j} r{i}_{j} r{i}_{j+1} {R_SEG}" for j in range(M - 1)]
    for j in range(M):
        L += [f"RC{i}_{j} c{i}_{j} c{i+1}_{j} {R_SEG}" for i in range(N - 1)]
        L.append(f"ROUT{j} c{N-1}_{j} m{j} {R_SEG}")
        L.append(f"VM{j} m{j} 0 DC 0")
    a = VREAD / np.sinh(VREAD / V0)
    for i in range(N):
        for j in range(M):
            g = G[i, j] * GMAX
            if g < 1e-15:
                continue
            if nonlinear:
                L.append(f"B{i}_{j} r{i}_{j} c{i}_{j} I={g * a:.9g}*sinh(V(r{i}_{j},c{i}_{j})/{V0})")
            else:
                L.append(f"RD{i}_{j} r{i}_{j} c{i}_{j} {1.0 / g:.12g}")
    ctl = [".options reltol=1e-7 abstol=1e-15 vntol=1e-10 gmin=1e-15", ".control", "op",
           "print " + " ".join(f"i(vm{j})" for j in range(M)), ".endc", ".end"]
    return "* xbar\n" + "\n".join(L + ctl) + "\n"


def spice(job):
    G, x, nonlinear = job
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.cir")
        open(p, "w").write(netlist(G, x, nonlinear))
        out = subprocess.run([NGSPICE, "-b", p], capture_output=True, text=True, timeout=3600).stdout
    vals = dict(re.findall(r"i\(vm(\d+)\)\s*=\s*([-+0-9.eE]+)", out))
    if len(vals) != G.shape[1]:
        raise RuntimeError(out[-1500:])
    return np.array([float(vals[str(j)]) for j in range(G.shape[1])]) / (GMAX * VREAD)


def rel(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))


def main(sizes=(64, 128), n_lin=4, n_nl=None):
    rng = np.random.default_rng(0)
    out = {}
    with ProcessPoolExecutor(4) as ex:
        for N in sizes:
            G = rng.uniform(0.0, 1.0, (N, N))
            K = n_nl or 2 * N + 30
            X = (rng.random((K, N)) < 0.5).astype(float)
            A = ir_drop_matrix_fast(G, r_norm, rdrv_norm)
            Ylin_model = X @ A
            Ysp_lin = np.array(list(ex.map(spice, [(G, x, False) for x in X[:n_lin]])))
            Ynl = np.array(list(ex.map(spice, [(G, x, True) for x in X])))
            ideal = X @ G
            tr, te = slice(0, 2 * K // 3), slice(2 * K // 3, K)
            # best per-chip linear map (+ bias) fitted to the nonlinear chip on 2/3 of inputs
            Xa = np.hstack([X, np.ones((K, 1))])
            Afit, *_ = np.linalg.lstsq(Xa[tr], Ynl[tr], rcond=None)
            # per-column gain fitted on the linear model (what column calibration gives)
            col = (Ynl[tr] * Ylin_model[tr]).sum(0) / (Ylin_model[tr] ** 2).sum(0)
            res = dict(
                k=r_norm * N,
                solver_vs_spice_linear=rel(Ylin_model[:n_lin], Ysp_lin),
                ir_linear_vs_ideal=rel(Ylin_model[te], ideal[te]),
                nonlinear_vs_ideal=rel(Ynl[te], ideal[te]),
                nonlinear_vs_linear_model=rel(Ynl[te], Ylin_model[te]),
                nonlinear_vs_linear_model_colgain=rel(Ynl[te], Ylin_model[te] * col),
                nonlinear_vs_best_linear_map=rel(Ynl[te], Xa[te] @ Afit),
                inputs=K)
            out[N] = res
            print(N, json.dumps(res), flush=True)
    return out


if __name__ == "__main__":
    sizes = tuple(int(s) for s in sys.argv[1:]) or (64, 128)
    res = main(sizes)
    from experiments.exp10 import OUT
    (OUT / "dev17_7nm.json").write_text(json.dumps(res, indent=1))

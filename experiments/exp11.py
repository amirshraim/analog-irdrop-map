"""
Experiment 11 -- which wire-resistance (IR-drop) model is right at network scale?

Exp 10 found that our simulator (exact Kirchhoff solve) and IBM aihwkit (its ir_drop model)
disagree strongly at r >= 7.5e-4, exactly where chip-family training wins. Our solver was
checked against ngspice only up to 32 x 32 (tests/test_spice.py). Here ngspice, a standard
circuit simulator that knows nothing about either code, is the referee, on the array sizes
the ResNet-20 actually uses (256, 512, 576 rows x 64 columns).

Setup (same topology as cim.nonideal.ir_drop_matrix / cim.spice): every row driven at its
left end through one wire segment, every column ends at the bottom in one segment into a
virtual ground; r = wire segment resistance x G_max. ALL rows driven at once with an input
vector (not one-hot): this is a real matrix-vector product. Conductances: (a) uniform random
in [0, 0.5] G_max; (b) the G+ array of a TRAINED layer (ResNet-20 last stage, 576 x 64,
noise+clip seed 50, Exp 10). Inputs: uniform [0, 1] (post-ReLU-like), 3 vectors per case.
Metric: relative error  e(model) = ||y_model - y_spice|| / ||y_spice||  per input.

PRE-REGISTERED (written before the first ngspice run of this experiment):
  H1  ours matches ngspice at network scale: max e(ours) < 1e-5 over all cases.
  H2  aihwkit's ir_drop is NOT accurate where the method's advantage lies: for arrays with
      >= 512 rows at r >= 7.5e-4, median e(aihwkit) > 0.10.
  H3  at small wire resistance (r = 7.5e-5) aihwkit is closer to ngspice than the
      ideal (no IR drop) matrix product is: median e(aihwkit) < median e(ideal).
Run:  python -m experiments.exp11      -> results/exp11.json
"""
import os
import re
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import torch

from cim.irfast import ir_drop_matrix_fast
from experiments.exp10_irmodel_check import aihwkit_out

OUT = Path(__file__).resolve().parent.parent / "results"
NGSPICE = shutil.which("ngspice")


def spice_mvm(G, r, X):
    """Column currents for each input row-vector x in X, solved by ngspice."""
    N, M = G.shape
    Y = np.zeros((len(X), M))
    base = []
    for i in range(N):
        base.append(f"RIN{i} src{i} r{i}_0 {r}")
        for j in range(M - 1):
            base.append(f"RR{i}_{j} r{i}_{j} r{i}_{j+1} {r}")
    for j in range(M):
        for i in range(N - 1):
            base.append(f"RC{i}_{j} c{i}_{j} c{i+1}_{j} {r}")
        base.append(f"ROUT{j} c{N-1}_{j} m{j} {r}")
        base.append(f"VM{j} m{j} 0 DC 0")
    for i in range(N):
        for j in range(M):
            g = G[i, j]
            base.append(f"RD{i}_{j} r{i}_{j} c{i}_{j} {1.0 / g if g > 1e-12 else 1e12:.12g}")
    with tempfile.TemporaryDirectory() as d:
        for k, x in enumerate(X):
            src = [f"VIN{i} src{i} 0 DC {x[i]:.12g}" for i in range(N)]
            ctl = [".options reltol=1e-9 abstol=1e-15 vntol=1e-12", ".control", "op",
                   "print " + " ".join(f"i(vm{j})" for j in range(M)), ".endc", ".end"]
            p = os.path.join(d, f"x{k}.cir")
            open(p, "w").write("* mvm\n" + "\n".join(src + base + ctl) + "\n")
            out = subprocess.run([NGSPICE, "-b", p], capture_output=True, text=True,
                                 timeout=3600).stdout
            vals = dict(re.findall(r"i\(vm(\d+)\)\s*=\s*([-+0-9.eE]+)", out))
            if len(vals) != M:
                raise RuntimeError("could not parse ngspice output:\n" + out[-2000:])
            Y[k] = [float(vals[str(j)]) for j in range(M)]
    return Y


def trained_layer():
    from experiments.exp10 import load_model
    from cim.crossbar import weights_to_conductances
    m = load_model("noise+clip", 50, 10)
    W = m.blocks[-1].c2.matrix()                         # 576 x 64
    G_pos, _, _ = weights_to_conductances(W)
    return G_pos


def one(job):
    name, G, X, r = job
    torch.set_num_threads(1)
    N = G.shape[0]
    ys = spice_mvm(G, r, X)
    yo = X @ ir_drop_matrix_fast(G, r)
    ya = aihwkit_out(G, X, r)
    yi = X @ G
    e = lambda y: [float(np.linalg.norm(y[k] - ys[k]) / np.linalg.norm(ys[k])) for k in range(len(X))]
    rec = dict(case=name, rows=N, r=r, ours=e(yo), aihwkit=e(ya), ideal=e(yi),
               spice_over_ideal=float(np.linalg.norm(ys) / np.linalg.norm(yi)))
    print(f"{name:<40} r={r:<7g} e(ours) {max(rec['ours']):.1e}  e(aihwkit) "
          f"{np.median(rec['aihwkit']):.3g}  e(ideal) {np.median(rec['ideal']):.3g}  "
          f"|y_spice|/|y_ideal| {rec['spice_over_ideal']:.3f}", flush=True)
    return rec


def main():
    rng = np.random.default_rng(11)
    cases = []
    for N in (256, 512, 576):
        cases.append((f"uniform {N}x64", rng.random((N, 64)) * 0.5))
    cases.append(("trained 576x64 (ResNet-20 layer, G+)", trained_layer()))
    jobs = []
    for name, G in cases:
        X = rng.random((3, G.shape[0]))
        for r in (7.5e-5, 7.5e-4, 2e-3):
            jobs.append((name, G, X, r))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(one, jobs))
    H = {"H1": max(max(x["ours"]) for x in res) < 1e-5,
         "H2": all(np.median(x["aihwkit"]) > 0.10 for x in res if x["rows"] >= 512 and x["r"] >= 7.5e-4),
         "H3": all(np.median(x["aihwkit"]) < np.median(x["ideal"]) for x in res if x["r"] == 7.5e-5)}
    print(json.dumps(H))
    (OUT / "exp11.json").write_text(json.dumps({"results": res, "hypotheses": H}, indent=1))


if __name__ == "__main__":
    main()

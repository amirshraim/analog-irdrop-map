"""
Experiment 12 -- chip-family training with a family anchored to REAL chips.

Why (Exp 11): chips built for analog AI sit at r ~ 1e-6 .. 1e-4 (IBM PCM model 1.8e-6,
aihwkit PCM 4e-6..9e-6, NeuRRAM-class 6e-6..4e-5, Rossetti 2026 hardware parameters 7.9e-5);
kOhm-class RRAM reaches 2e-4 .. 2e-3. Real arrays are 256 (NeuRRAM cores) or 512 (aihwkit
tiles) rows high. The Exp 6 family (r 1e-5..2e-3, untiled or 64/32-row tiles) puts most of its
mass on harsh chips, and in Exp 10 the method lost 1.3-1.6 points to the baseline at
r <= 6.7e-5. Exp 12 asks whether a family anchored to the sourced range fixes that.

New methods (fine-tuned from the same Exp 10 digital network, 10 epochs, seeds 50-54, every
other setting as Exp 10):
  DR-low  : family r ~ logU[1e-6, 1e-4]  (mainstream analog-AI chips)
  DR-wide : family r ~ logU[1e-6, 2e-3]  (mainstream + kOhm-class RRAM)
  both    : array height 256 or 512 rows (50/50); 15% ideal chips; sigma U[0,.10],
            stuck U[0,.05], drift spread U[0,.04] as in Exp 6.
Reused from Exp 10 (same files): noise+clip (baseline), DR+clip+gain (Exp 6 family).

Scenarios (BASE: sigma .05, stuck 1%, drift spread .02, unless stated; t = array height):
  MAINSTREAM (r <= 8e-5): ideal; r 2e-6 t512 (IBM PCM); r 2e-5 t256 (NeuRRAM-like);
      r 8e-5 t256 (Rossetti-like); stuck 5% @ r 2e-5 t256; sigma .10 @ r 2e-5 t256;
      PCM 1 day @ r 2e-6 t512 *; PCM 1 day @ r 2e-5 t256 *          (* measured-PCM model)
  LOW-RESISTANCE: r 2e-4 t256; r 6.5e-4 t256; r 6.5e-4 t512
Read noise eta in {0, .01, .03}; protocols recal / SC+recal / SCmed+recal (Exp 9-10).

PRE-REGISTERED (written before any Exp 12 training or evaluation; no development run because
the pipeline is Exp 10's unchanged; seed means, paired 95% t-intervals, 4 d.o.f.;
'best' = a method's protocol with the highest seed-mean value of the quantity tested):
  H1  no cost on mainstream chips: at eta .01, DR-low mean over the 8 MAINSTREAM scenarios
      (best protocol) >= noise+clip (best protocol) - 0.5
  H2  gain on mainstream chips: at eta .01, DR-low worst MAINSTREAM scenario - noise+clip worst,
      each best protocol, > 0 with CI excluding 0
  H3  low-resistance gain kept: at eta .01, DR-wide worst LOW-RESISTANCE scenario - noise+clip,
      each best protocol, >= +5 with CI excluding 0
  H4  wide family's cost on mainstream: DR-wide MAINSTREAM mean (eta .01, best) >= noise+clip - 1.5
Run:  python -m experiments.exp12 train ; python -m experiments.exp12 eval ; ... judge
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
from experiments.exp10 import CACHE, OUT, SEEDS, FT_EPOCHS, FT_LR, REFRESH, ETAS, PROTOCOLS, ci, log

DAY = 86400.0


def family(r_lo, r_hi):
    def sample(rng):
        if rng.random() < 0.15:
            return NonIdeal()
        return NonIdeal(sigma=rng.uniform(0, 0.10), stuck=rng.uniform(0, 0.05),
                        drift_ratio=1e4, nu_mean=0.05, nu_std=rng.uniform(0, 0.04), drift_comp=True,
                        r_wire=float(np.exp(rng.uniform(np.log(r_lo), np.log(r_hi)))),
                        tile_rows=int(rng.choice([256, 512])))
    return sample


FAMILIES = {"DR-low": (1e-6, 1e-4), "DR-wide": (1e-6, 2e-3)}
BASE = dict(sigma=0.05, stuck=0.01, drift_ratio=1e4, nu_mean=0.05, nu_std=0.02, drift_comp=True)


def B(**kw):
    return NonIdeal(**{**BASE, **kw})


MAINSTREAM = {
    "ideal chip": NonIdeal(),
    "r 2e-6 t512 (IBM PCM)": B(r_wire=2e-6, tile_rows=512),
    "r 2e-5 t256 (NeuRRAM-like)": B(r_wire=2e-5, tile_rows=256),
    "r 8e-5 t256 (Rossetti-like)": B(r_wire=8e-5, tile_rows=256),
    "stuck 5% @ r 2e-5 t256": B(r_wire=2e-5, tile_rows=256, stuck=0.05),
    "sigma .10 @ r 2e-5 t256": B(r_wire=2e-5, tile_rows=256, sigma=0.10),
    "PCM 1 day @ r 2e-6 t512 *": NonIdeal(pcm_t=DAY, stuck=0.01, r_wire=2e-6, tile_rows=512),
    "PCM 1 day @ r 2e-5 t256 *": NonIdeal(pcm_t=DAY, stuck=0.01, r_wire=2e-5, tile_rows=256),
}
LOWRES = {
    "r 2e-4 t256": B(r_wire=2e-4, tile_rows=256),
    "r 6.5e-4 t256": B(r_wire=6.5e-4, tile_rows=256),
    "r 6.5e-4 t512": B(r_wire=6.5e-4, tile_rows=512),
}
SCEN = {**MAINSTREAM, **LOWRES}
METHODS = ("noise+clip", "DR+clip+gain", "DR-low", "DR-wide")


def finetune(job):
    name, seed = job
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
                  clip_k=1.5, family=family(*FAMILIES[name]), refresh=REFRESH, log=log)
    torch.save(model.state_dict(), f)
    return name, seed, time.time() - t


def train():
    with ProcessPoolExecutor(4) as ex:
        for n, s, dt in ex.map(finetune, [(n, s) for n in FAMILIES for s in SEEDS]):
            log(f"  fine-tuned {n} seed {s} in {dt:.0f}s")


def evaluate():
    exp10.scenarios = lambda: SCEN            # workers are forked: they see this binding
    exp10.eval_all(SEEDS, FT_EPOCHS, OUT / "exp12_eval.jsonl", base=30_000,
                   methods={m: None for m in METHODS}, scen=list(SCEN))


def judge():
    R = {}
    for line in (OUT / "exp12_eval.jsonl").read_text().splitlines():
        r = json.loads(line)
        R[(r["method"], r["seed"], r["scenario"])] = r["acc"]
    acc = lambda n, s, sc, p, e=0.01: 100 * R[(n, s, sc)][f"{e}|{p}"]
    mean_ = lambda n, p, S, e=0.01: np.array([np.mean([acc(n, s, sc, p, e) for sc in S]) for s in SEEDS])
    worst = lambda n, p, S, e=0.01: np.array([min(acc(n, s, sc, p, e) for sc in S) for s in SEEDS])
    best = lambda f, n, S: max(PROTOCOLS, key=lambda p: f(n, p, S).mean())
    nc = "noise+clip"
    st = {"table": {sc: {n: {f"{e}|{p}": float(np.mean([acc(n, s, sc, p, e) for s in SEEDS]))
                             for e in ETAS for p in PROTOCOLS} for n in METHODS} for sc in SCEN}}
    st["mainstream_mean"] = {n: float(mean_(n, best(mean_, n, MAINSTREAM), MAINSTREAM).mean()) for n in METHODS}
    st["mainstream_worst"] = {n: float(worst(n, best(worst, n, MAINSTREAM), MAINSTREAM).mean()) for n in METHODS}
    st["lowres_worst"] = {n: float(worst(n, best(worst, n, LOWRES), LOWRES).mean()) for n in METHODS}
    d = lambda f, a, S: ci(f(a, best(f, a, S), S) - f(nc, best(f, nc, S), S))
    st["H1"] = d(mean_, "DR-low", MAINSTREAM)
    st["H2"] = d(worst, "DR-low", MAINSTREAM)
    st["H3"] = d(worst, "DR-wide", LOWRES)
    st["H4"] = d(mean_, "DR-wide", MAINSTREAM)
    st["extra_DR_exp6_family"] = {"mainstream_mean": d(mean_, "DR+clip+gain", MAINSTREAM),
                                  "lowres_worst": d(worst, "DR+clip+gain", LOWRES)}
    st["hypotheses"] = {"H1": st["H1"][0] >= -0.5, "H2": st["H2"][1] > 0,
                        "H3": st["H3"][0] >= 5 and st["H3"][1] > 0, "H4": st["H4"][0] >= -1.5}
    (OUT / "exp12.json").write_text(json.dumps(st, indent=1))
    log(json.dumps({k: v for k, v in st.items() if k != "table"}, indent=1))


if __name__ == "__main__":
    {"train": train, "eval": evaluate, "judge": judge}[sys.argv[1]]()

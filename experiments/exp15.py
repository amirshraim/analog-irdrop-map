"""
Experiment 15 -- can a PCM chip be read for a year WITHOUT online reads?

Background. Today's analog-AI chips (IBM PCM) lose accuracy as conductances drift. The
standard fix is global drift compensation (GDC, Joshi et al. 2020): at read time, read the
array with probe inputs and rescale its outputs. Karfakis & Gupta (arXiv 2611.08693, UCLA,
Nov 2026) change how each layer is represented on the array (input centring + Hadamard
rotations) and write: "we expect them to assist drift compensation without online reads.
We did not test this." This experiment tests exactly that, on our ngspice-validated
simulator with the measured-PCM device model.

Setup.
  Chip       : measured-PCM model (cim/pcm.py: state-dependent programming noise, per-device
               drift exponents, 1/f read noise), 1% stuck devices, IBM operating point
               r = 2e-6, 512-row arrays (k ~ 0.001), exact IR drop.
  Read chain : read noise eta = 1% (Exp 9-14), per-column 8-bit ADC (Exp 14 model).
  Deployment : programmed ONCE, calibrated ONCE right after programming on 256 unlabeled
               images (BatchNorm re-estimation + logit affine + ADC ranges), then frozen.
               No calibration with data at read time.
  Read ages  : 1 hour, 1 day, 1 week, 30 days, 1 year.
  Compensation at read time:
     online  : GDC from the chip's own arrays (mean |G+ - G-| at t=0 over mean at t, per
               layer; equals a probe read), ADC range scaled by the nominal drift
     offline : NO reads: gain and ADC range scaled by the nominal drift of the device model
               at that age, computed beforehand from an independent simulated chip
     none    : no compensation
  Representation: plain, or rot = input centring + randomised Hadamard input rotations per
               array (padded to a power of two) + output Hadamard rotation (cim/rotate.py;
               exact on an ideal chip, tests/test_rotate.py).
  Networks   : clean (digital training only, i.e. no hardware-aware retraining), noise+clip
               (standard hardware-aware training), DR-low (chip-family training, Exp 12);
               seeds 50-54, 3 chips each, 2000 test images.

PRE-REGISTERED (written before any Exp 15 run on seeds 50-54; seed-paired 95% t-intervals,
4 d.o.f.; acc = mean over 3 chips):
  H1  the authors' claim: with rot, offline - online >= -1.0 point (seed mean) at EVERY age
      >= 1 day, for both clean and noise+clip
  H2  rotations are what make it work: for clean, mean over the 5 ages of
      [ (offline - online) with rot  -  (offline - online) plain ] > 0, CI excluding 0
  H3  no retraining comes close to hardware-aware training: at 1 day,
      clean + rot + offline  >=  noise+clip + plain + online - 2.7 (seed means)
  H4  family training adds to rotations under drift: at 1 year, with rot + offline,
      DR-low - noise+clip > 0, CI excluding 0
Run: python -m experiments.exp15 dev ; python -m experiments.exp15 eval ; ... judge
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

from cim.nonideal import NonIdeal
from experiments import exp10
from experiments.exp10 import OUT, SEEDS, FT_EPOCHS, CHIPS, N_TEST, ci, log

AGES = (3600.0, 86400.0, 604800.0, 2592000.0, 31536000.0)
AGE_NAMES = ("1h", "1d", "1w", "30d", "1y")
CFG = NonIdeal(stuck=0.01, r_wire=2e-6, tile_rows=512)
ETA, BITS = 0.01, 8
METHODS = ("clean", "noise+clip", "DR-low")
REPS = ("plain", "rot")
COMPS = ("online", "offline", "none")
FILE = OUT / "exp15_eval.jsonl"


def eval_job(job):
    name, seed, rep, epochs, out = job
    from cim import cnn, rotate
    torch.set_num_threads(1)
    Xtr, Xte, _, yte = exp10.data()
    Xc = torch.from_numpy(Xtr[np.random.default_rng(900 + seed).choice(len(Xtr), 256, replace=False)])
    te = np.random.default_rng(1).choice(len(Xte), N_TEST, replace=False)
    Xt, yt = torch.from_numpy(Xte[te]), torch.from_numpy(yte[te])
    model = exp10.load_model(name, seed, epochs)
    with torch.no_grad():
        z = model(Xc)
    ref = (z.mean(0), z.std(0))
    rng = np.random.default_rng(60_000 + 1000 * seed + zlib.crc32(f"{name}|{rep}".encode()) % 997)
    layers = model.analog()
    stored = rotate.prepare(model, Xc, CFG.tile_rows, rep == "rot", rep == "rot", rng)
    rotate.load_ideal(model, stored)                   # read-noise scale: RMS of ideal reads
    for m in layers:
        m.rot.rms_rec = True
    model.eval()
    with torch.no_grad():
        model(Xc)
    for m in layers:
        m.rot.rms_rec = False
    stds = [[ETA * r for r in m.rot.rms] for m in layers]
    base = copy.deepcopy(model.state_dict())
    shapes = [rotate.conv_shape(m, m.rot.Ho.shape[0]) for m in layers]
    # offline nominal drift of the DEVICE MODEL (independent chip, no wire resistance)
    nom_cfg = NonIdeal(stuck=0.0, r_wire=0.0, tile_rows=CFG.tile_rows)
    nominal = [rotate.pcm_series(Ws, nom_cfg, AGES, np.random.default_rng(7 + i))["gdc"]
               for i, Ws in enumerate(stored)]
    res = {f"{a}|{c}": [] for a in AGE_NAMES for c in COMPS}
    for _ in range(CHIPS):
        ser = [rotate.pcm_series(Ws, CFG, AGES, rng) for Ws in stored]
        model.load_state_dict(base)
        # ---- one-time calibration right after programming (t = 0), then frozen
        for m, s_, sh, sd in zip(layers, ser, shapes, stds):
            m.rot.load(m, s_["A"][0.0], s_["s"], 1.0, sd, sh)
            m.rot.bits, m.rot.fs, m.rot.fs_scale = None, [None] * len(m.rot.tiles), 1.0
        nseed = int(rng.integers(1 << 31))
        torch.manual_seed(nseed)
        with torch.no_grad():
            cnn.recalibrate(model, Xc, ref)
            for m in layers:
                m.rot.record = True
            model.eval()
            model(Xc)
            for m in layers:
                m.rot.record, m.rot.bits = False, BITS
            aff = cnn.recalibrate(model, Xc, ref)
        deployed = copy.deepcopy(model.state_dict())
        # ---- read at each age with each compensation; nothing re-estimated from data
        for t, an in zip(AGES, AGE_NAMES):
            for c in COMPS:
                for i, (m, s_, sh, sd) in enumerate(zip(layers, ser, shapes, stds)):
                    g = {"online": s_["gdc"][t], "offline": nominal[i][t], "none": 1.0}[c]
                    m.rot.load(m, s_["A"][t], s_["s"], g, sd, sh)
                    m.rot.fs_scale = 1.0 if c == "none" else 1.0 / nominal[i][t]
                model.load_state_dict(deployed)
                torch.manual_seed(nseed + 1)
                res[f"{an}|{c}"].append(cnn.accuracy(model, Xt, yt, aff))
    rec = dict(method=name, seed=seed, rep=rep, acc={k: float(np.mean(v)) for k, v in res.items()},
               chips=res, nominal_gain_layer0={an: nominal[0][t] for t, an in zip(AGES, AGE_NAMES)})
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def run(jobs):
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        for k, r in enumerate(ex.map(eval_job, jobs)):
            log(f"  [{k + 1}/{len(jobs)}] {r['method']:>10} s{r['seed']} {r['rep']:<5} "
                + " ".join(f"{v * 100:5.1f}" for v in r["acc"].values()) + f"  ({time.time() - t0:.0f}s)")


def evaluate():
    done = set()
    if FILE.exists():
        for line in FILE.read_text().splitlines():
            r = json.loads(line)
            done.add((r["method"], r["seed"], r["rep"]))
    run([(n, s, rp, FT_EPOCHS, FILE) for n in METHODS for s in SEEDS for rp in REPS
         if (n, s, rp) not in done])


def dev():
    """Development run on seed 100 (3-epoch networks); NOT reported as results."""
    run([(n, 100, rp, 3, OUT / "exp15_dev.jsonl") for n in ("clean", "noise+clip") for rp in REPS])


def judge():
    R = {}
    for line in FILE.read_text().splitlines():
        x = json.loads(line)
        R[(x["method"], x["seed"], x["rep"])] = x["acc"]
    a = lambda n, rp, an, c: np.array([100 * R[(n, s, rp)][f"{an}|{c}"] for s in SEEDS])
    table = {n: {rp: {an: {c: float(a(n, rp, an, c).mean()) for c in COMPS} for an in AGE_NAMES}
                 for rp in REPS} for n in METHODS}
    for n in METHODS:
        for rp in REPS:
            log(f"{n:>10} {rp:<5} " + "  ".join(
                f"{an}: " + "/".join(f"{table[n][rp][an][c]:4.1f}" for c in COMPS) for an in AGE_NAMES))
    gap = lambda n, rp, an: a(n, rp, an, "offline") - a(n, rp, an, "online")
    h1 = {n: {an: ci(gap(n, "rot", an)) for an in AGE_NAMES[1:]} for n in ("clean", "noise+clip")}
    h2 = ci(np.mean([gap("clean", "rot", an) - gap("clean", "plain", an) for an in AGE_NAMES], 0))
    h3 = float(a("clean", "rot", "1d", "offline").mean() - a("noise+clip", "plain", "1d", "online").mean())
    h4 = ci(a("DR-low", "rot", "1y", "offline") - a("noise+clip", "rot", "1y", "offline"))
    H = {"H1": all(v[0] >= -1.0 for d in h1.values() for v in d.values()),
         "H2": h2[1] > 0, "H3": h3 >= -2.7, "H4": h4[1] > 0}
    st = dict(table=table, H1_gaps=h1, H2=h2, H3=h3, H4=h4, hypotheses=H)
    log(json.dumps({k: v for k, v in st.items() if k != "table"}, indent=1))
    (OUT / "exp15.json").write_text(json.dumps(st, indent=1))


if __name__ == "__main__":
    {"eval": evaluate, "dev": dev, "judge": judge}[sys.argv[1]]()

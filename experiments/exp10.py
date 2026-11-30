"""
Experiment 10 -- does the Exp 9 result hold on a larger network and harder data?
ResNet-20 (0.27 M weights, 20 analog crossbar layers, up to 576 rows) on CIFAR-10.

What carries over UNCHANGED from Exp 9: the chip family (experiments.exp6.sample_family), the
scenarios (Exp 6 in-family list + measured-PCM model after 1 day + r 4e-3), the device chain,
the exact IR-drop solver (now with the adjoint trick, cim.irfast, tested equal), the read
chain (Gaussian read noise eta x RMS per column read), and the three calibration protocols
(recal; SC+recal; SCmed+recal), cim.cnn.fold_layer tested equal to Exp 9's ChipLayer.
What is new: the network and data; fine-tuning from one shared digital network
(cim.train_cnn); BatchNorm-in-training as the CNN form of recalibration-in-training; and an
INDEPENDENT second simulator: IBM aihwkit 1.2.0 (its StandardHWATrainingPreset inference
chain, its own PCM model, its own IR-drop model, 8-bit DAC/ADC, output noise), which we did
not write.

Steps:
  python -m experiments.exp10 pretrain   # digital ResNet-20, seed 0, 60 epochs (~1 h)
  python -m experiments.exp10 dev        # development run, seed 100 (NOT reported as results)
  python -m experiments.exp10 train      # confirmatory fine-tunes, seeds 50-54
  python -m experiments.exp10 eval       # our simulator  -> results/exp10_eval.jsonl
  python -m experiments.exp10 aihwkit    # aihwkit       -> results/exp10_aihwkit.jsonl
  python -m experiments.exp10 judge      # statistics + pre-registered hypotheses
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # 4 worker processes x 1 BLAS thread (no oversubscription)
import sys
import zlib
import json
import time
import copy
import dataclasses
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path.home() / ".cache" / "veqic" / "exp10"
SEEDS = [50, 51, 52, 53, 54]
DEV_SEED = 100
PRE_EPOCHS = 60
FT_EPOCHS = 10
FT_LR = 0.01
REFRESH = 50
CHIPS = 3
N_TEST = 2000
ETAS = (0.0, 0.01, 0.03)
PROTOCOLS = ("recal", "SC+recal", "SCmed+recal")
T_CRIT = 2.776   # two-sided 95% t, 4 degrees of freedom (5 seeds)

METHODS = {
    "clean": dict(method="clean"),
    "noise+clip": dict(method="noise+clip", sigma_train=0.15, clip_k=1.5),
    "DR+clip+gain": dict(method="DR+clip+gain", clip_k=1.5),
}


def log(*a):
    print(*a, flush=True)


def scenarios():
    from experiments.exp6 import IN_FAMILY, PCM, var
    return {**IN_FAMILY, **PCM, "r 4e-3 (2x max) *": var(r_wire=4e-3)}


# EXPLORATORY (added after the confirmatory results, NOT pre-registered): aihwkit (part B) and
# our simulator disagree at r 7.5e-4. aihwkit splits layers into tiles of <= 512 rows; ours
# keeps all 576 rows on one bit line unless a scenario tiles. These scenarios separate the
# array height from the IR-drop physics.
def _explore():
    from experiments.exp6 import var
    return {f"EXPL r 7.5e-4, tiles {t}": var(r_wire=7.5e-4, tile_rows=t) for t in (512, 256)}



def data():
    from cim.data import load_cifar10
    return load_cifar10()


# ---------------------------------------------------------------- training
def pretrain():
    from cim import cnn, train_cnn
    torch.set_num_threads(4)
    Xtr, Xte, ytr, yte = data()
    CACHE.mkdir(parents=True, exist_ok=True)
    model = cnn.ResNet20()
    train_cnn.run(model, Xtr, ytr, PRE_EPOCHS, 0.1, seed=0, method="clean", log=log)
    acc = cnn.accuracy(model, torch.from_numpy(Xte), torch.from_numpy(yte))
    torch.save(model.state_dict(), CACHE / "pretrained.pt")
    log(f"pretrained digital test accuracy {100 * acc:.2f}")
    (OUT / "exp10_pretrain.json").write_text(json.dumps({"test_acc": acc, "epochs": PRE_EPOCHS}))


def finetune(job):
    name, seed, epochs, kw = job
    f = CACHE / f"{name}_{seed}_{epochs}.pt"
    if f.exists():
        return name, seed, 0.0
    from cim import cnn, train_cnn
    from experiments.exp6 import sample_family
    torch.set_num_threads(1)
    Xtr, _, ytr, _ = data()
    model = cnn.ResNet20()
    model.load_state_dict(torch.load(CACHE / "pretrained.pt"))
    t = time.time()
    train_cnn.run(model, Xtr, ytr, epochs, FT_LR, seed=seed, family=sample_family,
                  refresh=REFRESH, log=log, **kw)
    torch.save(model.state_dict(), f)
    return name, seed, time.time() - t


def train_all(seeds, epochs, methods=METHODS):
    jobs = [(n, s, epochs, kw) for s in seeds for n, kw in methods.items()]
    jobs.sort(key=lambda j: j[0] != "DR+clip+gain")       # slowest first
    with ProcessPoolExecutor(4) as ex:
        for n, s, dt in ex.map(finetune, jobs):
            log(f"  fine-tuned {n} seed {s} in {dt:.0f}s")


# ---------------------------------------------------------------- our simulator
def load_model(name, seed, epochs):
    from cim import cnn
    m = cnn.ResNet20()
    m.load_state_dict(torch.load(CACHE / f"{name}_{seed}_{epochs}.pt"))
    m.eval()
    return m


def eval_job(job):
    """One (method, seed, scenario): CHIPS chips x ETAS x PROTOCOLS accuracies."""
    name, seed, epochs, sc, base, out = job
    from cim import cnn
    torch.set_num_threads(1)
    cfg = {**scenarios(), **_explore()}[sc]
    Xtr, Xte, _, yte = data()
    Xc = torch.from_numpy(Xtr[np.random.default_rng(900 + seed).choice(len(Xtr), 256, replace=False)])
    te = np.random.default_rng(1).choice(len(Xte), N_TEST, replace=False)   # same for all
    Xt, yt = torch.from_numpy(Xte[te]), torch.from_numpy(yte[te])
    model = load_model(name, seed, epochs)
    saved = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        z = model(Xc)
    ref = (z.mean(0), z.std(0))
    rms = cnn.tile_rms(model, Xc, cfg.tile_rows)
    layers = model.analog()
    rng = np.random.default_rng(base + 1000 * seed + zlib.crc32(sc.encode()) % 997)
    res = {f"{e}|{p}": [] for e in ETAS for p in PROTOCOLS}
    for _ in range(CHIPS):
        raws = [cnn.raw_layer(m.matrix(), cfg, rng) for m in layers]
        for e in ETAS:
            for p in PROTOCOLS:
                nrng = np.random.default_rng(rng.integers(1 << 62))
                torch.manual_seed(int(rng.integers(1 << 31)))
                for m, raw, r in zip(layers, raws, rms):
                    Wf, std = cnn.fold_layer(raw, cnn.tiles_of(raw["A"][0].shape[0], cfg.tile_rows),
                                             r, e, p, nrng)
                    m.w_chip = m.from_matrix(Wf)
                    m.n_std = torch.as_tensor(std, dtype=torch.float32)
                    m.mode = "chip"
                aff = cnn.recalibrate(model, Xc, ref)
                res[f"{e}|{p}"].append(cnn.accuracy(model, Xt, yt, aff))
                model.load_state_dict(saved)
    rec = dict(method=name, seed=seed, scenario=sc, acc={k: float(np.mean(v)) for k, v in res.items()},
               chips={k: v for k, v in res.items()})
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def eval_all(seeds, epochs, out, base=10_000, methods=METHODS, scen=None):
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["method"], r["seed"], r["scenario"]))
    jobs = [(n, s, epochs, sc, base, out) for sc in (scen or scenarios()) for n in methods for s in seeds
            if (n, s, sc) not in done]
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        for k, r in enumerate(ex.map(eval_job, jobs)):
            log(f"  [{k + 1}/{len(jobs)}] {r['method']:>13} s{r['seed']} {r['scenario']:<26} "
                + " ".join(f"{v * 100:5.1f}" for v in r["acc"].values()) + f"  ({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------- pre-registered hypotheses
# Written after the development run (seed 100, 3 fine-tuning epochs; results/exp10_dev.jsonl,
# NOT reported as results) and BEFORE any confirmatory evaluation (seeds 50-54, 10 epochs).
# 'worst' = worst in-family accuracy (min over the 7 Exp 6 in-family scenarios), per seed;
# nc = noise+clip (the strongest baseline in Exp 9), DR = DR+clip+gain (ours);
# 'best protocol' of a method = its protocol with the highest seed-mean worst accuracy.
# All differences are paired by seed; 95% CI = t-interval, 4 d.o.f.
HYPOTHESES = {
    "H1": "main replication of Exp 9: at eta .01, DR (recal only) worst - nc (its best protocol)"
          " worst >= +5 points, 95% CI excluding 0",
    "H2": "noise-free read (eta 0), each with its best protocol: DR worst - nc worst > 0,"
          " 95% CI excluding 0 (in Exp 8, on the small net, this was NEGATIVE: -2.7)",
    "H3": "cost on a perfect chip: DR ideal-chip accuracy (eta 0, recal) >= clean - 4 and >= nc - 3",
    "H4": "unseen measured-PCM model (mean of the 4 PCM 1-day scenarios), eta .01: DR (recal)"
          " - nc (best protocol for that mean) >= +5, 95% CI excluding 0",
    "H5": "replication of Exp 9 H4: DR recal-only advantage over nc recal-only (worst) shrinks"
          " with read noise: adv(0) > adv(.01) > adv(.03)",
    "H6a": "independent simulator (IBM aihwkit, part B), its r 7.5e-4 setting: DR - nc > 0,"
           " 95% CI excluding 0 (the development run points the OTHER way: -4.2; at aihwkit's"
           " r 2e-3 both collapsed to ~10% and clean kept 76%, so r 2e-3 is reported, not tested)",
    "H6b": "aihwkit, no IR drop: DR >= nc - 3",
}


def ci(d):
    d = np.asarray(d, float)
    h = T_CRIT * d.std(ddof=1) / np.sqrt(len(d))
    return [float(d.mean()), float(d.mean() - h), float(d.mean() + h)]


def judge(path=None, path_b=None, seeds=SEEDS, dev=False):
    from experiments.exp6 import IN_FAMILY, PCM
    path = path or OUT / "exp10_eval.jsonl"
    path_b = path_b or OUT / "exp10_aihwkit.jsonl"
    R = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        R[(r["method"], r["seed"], r["scenario"])] = r["acc"]
    acc = lambda n, s, sc, e, p: 100 * R[(n, s, sc)][f"{e}|{p}"]
    worst = lambda n, e, p: np.array([min(acc(n, s, sc, e, p) for sc in IN_FAMILY) for s in seeds])
    pcm = lambda n, e, p: np.array([np.mean([acc(n, s, sc, e, p) for sc in PCM]) for s in seeds])
    best = lambda f, n, e: max(PROTOCOLS, key=lambda p: f(n, e, p).mean())
    nc, dr = "noise+clip", "DR+clip+gain"
    st = {}
    st["table"] = {sc: {n: {f"{e}|{p}": float(np.mean([acc(n, s, sc, e, p) for s in seeds]))
                            for e in ETAS for p in PROTOCOLS} for n in METHODS} for sc in scenarios()}
    st["worst"] = {n: {f"{e}|{p}": float(worst(n, e, p).mean()) for e in ETAS for p in PROTOCOLS}
                   for n in METHODS}
    st["best_protocol"] = {n: {str(e): best(worst, n, e) for e in ETAS} for n in METHODS}
    b01 = best(worst, nc, 0.01)
    st["H1"] = ci(worst(dr, 0.01, "recal") - worst(nc, 0.01, b01))
    st["H2"] = ci(worst(dr, 0.0, best(worst, dr, 0.0)) - worst(nc, 0.0, best(worst, nc, 0.0)))
    ideal = {n: float(np.mean([acc(n, s, "ideal chip", 0.0, "recal") for s in seeds])) for n in METHODS}
    st["ideal"] = ideal
    st["H4"] = ci(pcm(dr, 0.01, "recal") - pcm(nc, 0.01, best(pcm, nc, 0.01)))
    st["H5"] = {str(e): ci(worst(dr, e, "recal") - worst(nc, e, "recal")) for e in ETAS}
    H = {"H1": st["H1"][0] >= 5 and st["H1"][1] > 0,
         "H2": st["H2"][1] > 0,
         "H3": ideal[dr] >= ideal["clean"] - 4 and ideal[dr] >= ideal[nc] - 3,
         "H4": st["H4"][0] >= 5 and st["H4"][1] > 0,
         "H5": st["H5"]["0.0"][0] > st["H5"]["0.01"][0] > st["H5"]["0.03"][0]}
    if path_b.exists():
        from experiments.exp10_aihwkit import SETTINGS
        B = {}
        for line in path_b.read_text().splitlines():
            r = json.loads(line)
            B[(r["method"], r["seed"], r["setting"])] = 100 * r["acc"]
        if all((n, s, k) in B for n in METHODS for s in seeds for k in SETTINGS):
            st["aihwkit"] = {k: {n: float(np.mean([B[(n, s, k)] for s in seeds])) for n in METHODS}
                             for k in SETTINGS}
            d = lambda k: np.array([B[(dr, s, k)] - B[(nc, s, k)] for s in seeds])
            st["H6"] = {k: ci(d(k)) for k in SETTINGS}
            mid, lo = "aihwkit PCM 1 day, r 7.5e-4", "aihwkit PCM 1 day, no IR drop"
            H["H6a"] = st["H6"][mid][1] > 0
            H["H6b"] = st["H6"][lo][0] >= -3
    st["hypotheses"] = H
    if not dev:
        (OUT / "exp10.json").write_text(json.dumps(st, indent=1))
    log(json.dumps({k: v for k, v in st.items() if k not in ("table",)}, indent=1))
    return st


# ---------------------------------------------------------------- entry
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "pretrain":
        pretrain()
    elif cmd == "dev":
        train_all([DEV_SEED], 3)
        eval_all([DEV_SEED], 3, OUT / "exp10_dev.jsonl", base=20_000)
    elif cmd == "dev_eval":
        eval_all([DEV_SEED], 3, OUT / "exp10_dev.jsonl", base=20_000)
    elif cmd == "train":
        train_all(SEEDS, FT_EPOCHS)
    elif cmd == "judge":
        judge()
    elif cmd == "judge_dev":
        judge(OUT / "exp10_dev.jsonl", OUT / "exp10_aihwkit_dev.jsonl", [DEV_SEED], dev=True)
    elif cmd == "explore":
        eval_all(SEEDS, FT_EPOCHS, OUT / "exp10_explore.jsonl", scen=list(_explore()),
                 methods={k: METHODS[k] for k in ("noise+clip", "DR+clip+gain")})
    elif cmd == "eval":
        eval_all(SEEDS, FT_EPOCHS, OUT / "exp10_eval.jsonl")
    else:
        print(__doc__)

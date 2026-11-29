"""
Experiment 10, part B -- the same trained networks, scored in an INDEPENDENT simulator that we
did not write: IBM aihwkit 1.2.0, StandardHWATrainingPreset (the "standard AIMC evaluation
setting for comparable benchmarking of hardware-aware training methods" of Rasch et al.,
Nat. Commun. 2023). Its chain differs from ours everywhere:
  * weights mapped per column (weight_scaling_columnwise), tiles of max 512 rows;
  * aihwkit's PCMLikeNoiseModel (programming noise, drift, 1/f read noise), read after 1 day,
    with GlobalDriftCompensation;
  * 8-bit DACs and ADCs (inp_res = out_res = 254), learned/calibrated input ranges,
    output noise 0.04, PCM read noise on the weights at every MVM (w_noise 0.0175);
  * aihwkit's own IR-drop model (ir_drop, "steady-state voltage distribution along the rows",
    input-dependent), with the wire-to-device conductance ratio set to 1/r.
What is the same as part A: the networks, the 256 unlabeled calibration images, the label-free
recalibration (AdaBN + classifier affine), the 2000 test images.

Input ranges of the DACs are calibrated with aihwkit's own calibrate_input_ranges
(CACHE_QUANTILE) on the calibration images, identically for every network (none of the
networks was trained in aihwkit: its CPU training measured 12-17 s per step here, ~70 h per
fine-tune, which this study cannot afford -- stated as a limitation).

Settings: r in {0 (no IR drop), 7.5e-4, 2e-3}, CHIPS_B chips each.
Run:  python -m experiments.exp10_aihwkit          (after exp10 train)
      python -m experiments.exp10_aihwkit --dev    (development models)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.nn as nn

from experiments.exp10 import (CACHE, OUT, SEEDS, DEV_SEED, FT_EPOCHS, METHODS, N_TEST, data,
                               load_model, log)

DAY = 86400.0
SETTINGS = {"aihwkit PCM 1 day, no IR drop": 0.0,
            "aihwkit PCM 1 day, r 7.5e-4": 7.5e-4,
            "aihwkit PCM 1 day, r 2e-3": 2e-3}
CHIPS_B = 2


def plain_copy(model):
    """Our ResNet20 with ordinary nn.Conv2d / nn.Linear layers (aihwkit converts those)."""
    from cim import cnn
    m = copy.deepcopy(model)

    def rec(mod):
        for n, ch in mod.named_children():
            if isinstance(ch, cnn.AConv):
                c = nn.Conv2d(ch.in_channels, ch.out_channels, ch.kernel_size, ch.stride,
                              ch.padding, bias=False)
                c.weight.data = ch.weight.data.clone()
                setattr(mod, n, c)
            elif isinstance(ch, cnn.ALinear):
                c = nn.Linear(ch.in_features, ch.out_features)
                c.weight.data, c.bias.data = ch.weight.data.clone(), ch.bias.data.clone()
                setattr(mod, n, c)
            else:
                rec(ch)
    rec(m)
    return m


def rpu(r):
    from aihwkit.simulator.presets import StandardHWATrainingPreset
    c = StandardHWATrainingPreset()
    if r > 0:
        c.forward.ir_drop = 1.0
        c.forward.ir_drop_g_ratio = 1.0 / r
    else:
        c.forward.ir_drop = 0.0
    return c


def job(j):
    name, seed, epochs, setting, out = j
    from aihwkit.nn.conversion import convert_to_analog
    from aihwkit.inference.calibration import calibrate_input_ranges, InputRangeCalibrationType
    from cim import cnn
    torch.set_num_threads(1)
    Xtr, Xte, _, yte = data()
    Xc = torch.from_numpy(Xtr[np.random.default_rng(900 + seed).choice(len(Xtr), 256, replace=False)])
    te = np.random.default_rng(1).choice(len(Xte), N_TEST, replace=False)
    Xt, yt = torch.from_numpy(Xte[te]), torch.from_numpy(yte[te])
    model = load_model(name, seed, epochs)
    with torch.no_grad():
        z = model(Xc)
    ref = (z.mean(0), z.std(0))
    accs = []
    for chip in range(CHIPS_B):
        torch.manual_seed(70_000 + 100 * seed + chip)
        am = convert_to_analog(plain_copy(model), rpu(SETTINGS[setting]))
        am.eval()
        calibrate_input_ranges(am, InputRangeCalibrationType.CACHE_QUANTILE,
                               iter([((Xc[:128],), {}), ((Xc[128:],), {})]))
        am.eval()
        am.program_analog_weights()
        am.drift_analog_weights(DAY)
        aff = cnn.recalibrate(am, Xc, ref)
        accs.append(cnn.accuracy(am, Xt, yt, aff, bs=500))
    rec = dict(method=name, seed=seed, setting=setting, acc=float(np.mean(accs)), chips=accs)
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def main(dev=False):
    seeds, epochs = ([DEV_SEED], 3) if dev else (SEEDS, FT_EPOCHS)
    out = OUT / ("exp10_aihwkit_dev.jsonl" if dev else "exp10_aihwkit.jsonl")
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["method"], r["seed"], r["setting"]))
    jobs = [(n, s, epochs, st, out) for st in SETTINGS for n in METHODS for s in seeds
            if (n, s, st) not in done]
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        for k, r in enumerate(ex.map(job, jobs)):
            log(f"  [{k + 1}/{len(jobs)}] {r['method']:>13} s{r['seed']} {r['setting']:<32} "
                f"{100 * r['acc']:5.1f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main(dev="--dev" in sys.argv)

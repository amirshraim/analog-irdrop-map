"""M3 mapping regret (pre-registered): all projections analog except a digital set D (top-k by Delta at a given time).
usage: python mapping.py MODEL RES.jsonl K REPS NWIN T_REF T1,T2,... OUT.json"""
import sys, json, math, os, torch, numpy as np
sys.argv, args = sys.argv[:1] + [sys.argv[1], "pcm", "1", sys.argv[5], "/dev/null", "__none__"], sys.argv
import sens   # reuses model, data, rpu_config, ppl(), to_linear, get_parent (runs base ppl once)
from sens import model, AnalogLinear, rpu_config, to_linear, get_parent, Wrap, ppl, projections
MODEL, RES, K, REPS, NWIN, TREF, TS, OUT = args[1], args[2], int(args[3]), int(args[4]), args[5], args[6], args[7].split(","), args[8]
R = [json.loads(l) for l in open(RES)]
names = [r["layer"] for r in R]; base = sens.base; assert abs(base - R[0]["ppl_digital"]) < 1e-6 * base, "eval set differs from RES"
d = lambda t: np.array([np.mean(r["ppl"][t]) - base for r in R])
topk = lambda t: set(np.array(names)[np.argsort(-d(t))[:K]])
D_ref = topk(TREF); res = {"K": K, "ref": TREF, "D_ref": sorted(D_ref)}
mods = dict(projections())
for t in TS:
    D_t = topk(t); res[t] = {"D_t": sorted(D_t), "same": D_t == D_ref}
    if D_t == D_ref: continue
    for lab, D in (("ref", D_ref), ("oracle", D_t)):
        vals = []
        for r in range(REPS):
            orig = {}
            for li, n in enumerate(names):
                if n in D: continue
                m = mods[n]; W, b = to_linear(m); W = W.clamp(-2.5 * W.std(), 2.5 * W.std())
                torch.manual_seed(10_000 * r + 17 + 1000 * li)
                al = AnalogLinear(W.shape[1], W.shape[0], bias=b is not None, rpu_config=rpu_config())
                al.set_weights(W, b); al.eval(); al.program_analog_weights(); al.drift_analog_weights(float(t))
                p, a = get_parent(n); orig[n] = (p, a, m); setattr(p, a, Wrap(al))
            vals.append(ppl()); del al; import gc; gc.collect()
            for p, a, m in orig.values(): setattr(p, a, m)
            print(t, lab, r, vals[-1], flush=True)
        res[t][lab] = vals
    ref, orc = np.array(res[t]["ref"]), np.array(res[t]["oracle"])
    reg = (ref - orc) / (orc - base)                       # paired per realization
    bs = [np.mean(np.random.default_rng(i).choice(reg, len(reg))) for i in range(1000)]
    res[t]["regret_mean"] = float(reg.mean()); res[t]["regret_ci"] = [float(x) for x in np.percentile(bs, [2.5, 97.5])]
    print(t, "regret", res[t]["regret_mean"], res[t]["regret_ci"], flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
json.dump(res, open(OUT, "w"), indent=1)

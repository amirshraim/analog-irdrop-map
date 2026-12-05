"""Rank-stability metrics vs t0 (pre-registered M1, M2). usage: python analyze.py res.jsonl [t0]"""
import sys, json, numpy as np
from scipy.stats import spearmanr
R = [json.loads(l) for l in open(sys.argv[1])]
times = list(R[0]["ppl"].keys()); t0 = sys.argv[2] if len(sys.argv) > 2 else times[0]
base = R[0]["ppl_digital"]; names = [r["layer"] for r in R]
P = {t: np.array([r["ppl"][t] for r in R]) - base for t in times}   # (layers, reps) deltas
reps = P[t0].shape[1]; rng = np.random.default_rng(0)
def top(d, k): return set(np.argsort(-d)[:k])
short = lambda n: n.replace("transformer.", "").replace("model.layers.", "L").replace(".self_attn", "").replace(".mlp", "")
out = {}
print(f"{len(R)} projections, {reps} realizations, t0={t0}s")
m0 = P[t0].mean(1)
print("t0 top-9:", [(short(names[i]), round(m0[i], 2)) for i in np.argsort(-m0)[:9]])
for t in times:
    if t == t0: continue
    mt = P[t].mean(1); rho = spearmanr(m0, mt)[0]
    bs = []
    for _ in range(1000):   # bootstrap realizations; same resample index for both times (paired)
        idx = rng.integers(0, reps, reps); bs.append(spearmanr(P[t0][:, idx].mean(1), P[t][:, idx].mean(1))[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    t4 = len(top(m0, 4) & top(mt, 4)); j9 = len(top(m0, 9) & top(mt, 9)) / len(top(m0, 9) | top(mt, 9))
    out[t] = dict(rho=rho, lo=lo, hi=hi, top4_same=t4, jacc9=j9, sum_delta=float(mt.sum()))
    print(f"t={float(t):>10.0f}s rho={rho:.3f} [{lo:.3f},{hi:.3f}] top4 shared={t4}/4 top9 Jaccard={j9:.2f} sumDelta={mt.sum():.1f} "
          f"top-9: {[short(names[i]) for i in np.argsort(-mt)[:9]]}")
json.dump(out, open(sys.argv[1].replace(".jsonl", "_metrics.json"), "w"), indent=1)

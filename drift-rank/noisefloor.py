"""Split-half noise floor vs drift: rho(t0 half A, t0 half B) vs rho(t0 half A, t half B); top-k overlap. Many random splits."""
import sys, json, numpy as np
from scipy.stats import spearmanr
f = sys.argv[1]; R = [json.loads(l) for l in open(f) if "lm_head" not in l[:200]]; b = R[0]["ppl_digital"]
P = {t: np.array([r["ppl"][t] for r in R]) - b for t in R[0]["ppl"]}; n = P["20.0"].shape[1]
rng = np.random.default_rng(0); out = {}
def topk(v, k): return set(np.argsort(-v)[:k])
for t in P:
    if t == "20.0": continue
    res = {"rho_floor": [], "rho_drift": []}; res.update({f"top{k}_{w}": [] for k in (3, 5, 10) for w in ("floor", "drift")})
    for _ in range(500):
        p = rng.permutation(n); A, B = p[: n // 2], p[n // 2:]
        a0 = P["20.0"][:, A].mean(1); b0 = P["20.0"][:, B].mean(1); bt = P[t][:, B].mean(1)
        res["rho_floor"].append(spearmanr(a0, b0)[0]); res["rho_drift"].append(spearmanr(a0, bt)[0])
        for k in (3, 5, 10):
            res[f"top{k}_floor"].append(len(topk(a0, k) & topk(b0, k)) / k); res[f"top{k}_drift"].append(len(topk(a0, k) & topk(bt, k)) / k)
    out[t] = {k: [round(float(np.mean(v)), 3), [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]] for k, v in res.items()}
    print(f, t, json.dumps(out[t]))
json.dump(out, open(f.replace(".jsonl", "_noisefloor.json"), "w"), indent=1)

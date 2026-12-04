"""Rankings, Spearman t0 vs drift, top-4, split-half reliability, figure."""
import json, sys, numpy as np
from collections import defaultdict
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
T = ["ppl_0", "ppl_86400", "ppl_2592000"]; TL = ["t=0", "1 day", "1 month"]
def load(f):
    d = defaultdict(lambda: defaultdict(list)); base = None
    for l in open(f):
        r = json.loads(l); base = r["base"]
        for t in T: d[r["proj"]][t].append(r[t] - r["base"])
    return d, base
def short(p):
    p = p.replace("transformer.h.", "h").replace("model.layers.", "L").replace(".self_attn", "").replace(".mlp", "")
    return p.replace(".attn.c_proj", ".attn_out").replace(".attn.c_attn", ".qkv").replace(".c_fc", ".ffn_up").replace(".c_proj", ".ffn_down")
def report(f, name, ax=None):
    d, base = load(f); projs = [p for p in d if len(d[p][T[0]]) == len(d[p][T[-1]])]
    n = min(len(d[p][T[0]]) for p in projs)
    M = {t: np.array([np.mean(d[p][t][:n]) for p in projs]) for t in T}
    out = {"model": name, "base_ppl": base, "n_proj": len(projs), "n_seeds": n}
    top = {t: [projs[i] for i in np.argsort(-M[t])[:4]] for t in T}
    for t in T: out["top4_" + t] = [short(p) for p in top[t]]; out["n_gt3_" + t] = int((M[t] > 3).sum())
    if n >= 4:
        h = n // 2
        a = [np.mean(d[p][T[0]][:h]) for p in projs]; b = [np.mean(d[p][T[0]][h:n]) for p in projs]
        out["splithalf_rho_t0"] = spearmanr(a, b).statistic
    for t in T[1:]:
        out["rho_" + t] = spearmanr(M[T[0]], M[t]).statistic
        out["top4_kept_" + t] = len(set(top[T[0]]) & set(top[t]))
        out["cross3_" + t] = int(((M[T[0]] > 3) != (M[t] > 3)).sum())
    out["delta_table"] = {short(p): [round(float(M[t][i]), 3) for t in T] for i, p in enumerate(projs)}
    if ax is not None:
        x = np.arange(len(projs))
        for t, lab, c in zip(T, TL, ["#2b6cb0", "#dd8b2c", "#c53030"]):
            ax.semilogy(x, np.maximum(M[t], 1e-3), "o-", ms=3, lw=1, label=lab, color=c)
        ax.set_title(f"{name}: per-projection ΔPPL (one layer analog, n={n} seeds)")
        step = max(1, len(projs) // 25); ax.set_xticks(x[::step]); ax.set_xticklabels([short(p) for p in projs][::step], rotation=90, fontsize=6)
        ax.set_ylabel("ΔPPL (log)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
        ax.text(0.01, 0.02, "  ".join(f"ρ(t0,{l})={out['rho_'+t]:.2f}" for t, l in zip(T[1:], TL[1:])), transform=ax.transAxes, fontsize=8)
    return out
if __name__ == "__main__":
    files = sys.argv[1:]; fig, axs = plt.subplots(len(files), 1, figsize=(11, 4 * len(files)), squeeze=False)
    res = [report(f, f.split("res_")[1].split(".")[0], axs[i, 0]) for i, f in enumerate(files)]
    fig.tight_layout(); fig.savefig("ranking_drift.png", dpi=160)
    json.dump(res, open("summary.json", "w"), indent=1)
    for r in res: print({k: v for k, v in r.items() if k != "delta_table"})

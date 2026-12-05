import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, (f, title, skip) in zip(axs, [("res_gpt2_pcm.jsonl", "GPT-2 small (48 projections, LM head excluded)", "lm_head"),
                                      ("res_qwen_pcm.jsonl", "Qwen2.5-0.5B (168 projections)", "lm_head")]):
    R = [json.loads(l) for l in open(f) if skip not in l.split('"layer"')[1][:40]]
    b = R[0]["ppl_digital"]
    d0 = np.array([np.mean(r["ppl"]["20.0"]) - b for r in R]); d1 = np.array([np.mean(r["ppl"]["2592000.0"]) - b for r in R])
    d0c, d1c = np.clip(d0, 1e-3, None), np.clip(d1, 1e-3, None)
    top = set(np.argsort(-d0)[:4])
    ax.scatter(d0c, d1c, s=14, c=["#c0392b" if i in top else "#34495e" for i in range(len(R))])
    lo, hi = 1e-3, max(d0c.max(), d1c.max()) * 2
    ax.plot([lo, hi], [lo, hi], "--", color="grey", lw=1); ax.set_xscale("log"); ax.set_yscale("log")
    for k, i in enumerate(sorted(top, key=lambda i: -d0[i])):
        n = R[i]["layer"].replace("transformer.", "").replace("model.layers.", "L").replace("self_attn.", "").replace("mlp.", "")
        ax.annotate(n, (d0c[i], d1c[i]), fontsize=7, xytext=(-95, 14 - 12 * k) if k else (4, -10), textcoords="offset points", arrowprops=dict(arrowstyle="-", lw=0.4, color="grey") if k else None)
    from scipy.stats import spearmanr
    ax.set_title(f"{title}\nSpearman rho = {spearmanr(d0, d1)[0]:.3f}", fontsize=9)
    ax.set_xlabel("Delta PPL at 20 s after programming"); ax.set_ylabel("Delta PPL at 1 month (with GDC)")
fig.suptitle("Per-projection AIMC sensitivity: 20 s vs 1 month of PCM drift (aihwkit PCMLikeNoiseModel + GDC)", fontsize=10)
fig.tight_layout(); fig.savefig("fig_drift_rank.png", dpi=200)

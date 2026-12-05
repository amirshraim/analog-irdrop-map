"""Characterization toolkit for raw measured analog-memory data (Mutlu-style, measure first).
Input: arrays target[R,C] (programmed targets, any unit), reads[T,R,C] (read-backs at times t[T] seconds
after programming; repeated reads at the same time allowed). Optional repeated reads reads_rep[K,R,C].
Reports, each with a number:
 1. programming error vs target (bias + std per target bin)  -> is aihwkit's sigma(g) shape right?
 2. drift: per-device nu from log-log fit over t; nu mean/sd vs target; is nu persistent (split-half corr)?
 3. read noise: std over repeated reads vs conductance (1/f exponent proxy)
 4. spatial structure: row/column mean variance ratio vs iid shuffle; error autocorrelation lag-1 along rows/cols
 5. tails: kurtosis and fraction of |error| > 4 sigma (outlier devices)
 6. low-rank structure: top-1/top-5 singular value energy of the error matrix vs shuffled
Usage: python tools/characterize.py data.npz  (keys: target, reads, t, [reads_rep])   or  --selftest"""
import sys, json, numpy as np
def report(target, reads, t, reads_rep=None):
    r = {}; err0 = reads[0] - target
    bins = np.quantile(target, np.linspace(0, 1, 6))
    r["prog_err_by_target_bin"] = [dict(lo=float(bins[i]), hi=float(bins[i + 1]),
        bias=float(err0[(target >= bins[i]) & (target <= bins[i + 1])].mean()),
        std=float(err0[(target >= bins[i]) & (target <= bins[i + 1])].std())) for i in range(5)]
    if len(t) >= 3:
        lt = np.log(t); G = np.log(np.clip(reads, 1e-12, None))
        A = np.vstack([lt, np.ones_like(lt)]).T
        coef = np.linalg.lstsq(A, G.reshape(len(t), -1), rcond=None)[0]
        nu = -coef[0].reshape(target.shape)
        h = len(t) // 2
        nu1 = -np.polyfit(lt[:h + 1], G[:h + 1].reshape(h + 1, -1), 1)[0]; nu2 = -np.polyfit(lt[h:], G[h:].reshape(len(t) - h, -1), 1)[0]
        r["drift"] = dict(nu_mean=float(nu.mean()), nu_sd=float(nu.std()),
                          nu_split_half_corr=float(np.corrcoef(nu1, nu2)[0, 1]),
                          nu_vs_target_corr=float(np.corrcoef(nu.ravel(), target.ravel())[0, 1]))
    if reads_rep is not None:
        sd = reads_rep.std(0); m = reads_rep.mean(0)
        r["read_noise"] = dict(rel_sd_median=float(np.median(sd / np.clip(np.abs(m), 1e-12, None))),
                               slope_logsd_vs_logg=float(np.polyfit(np.log(np.clip(m.ravel(), 1e-12, None)), np.log(np.clip(sd.ravel(), 1e-12, None)), 1)[0]))
    E = reads[-1] - target; E = E - E.mean(); rng = np.random.default_rng(0); Es = rng.permutation(E.ravel()).reshape(E.shape)
    rv = lambda X: float(X.mean(1).var() + X.mean(0).var())
    r["spatial"] = dict(rowcol_mean_var_ratio=rv(E) / max(rv(Es), 1e-30),
                        lag1_row=float(np.corrcoef(E[:, :-1].ravel(), E[:, 1:].ravel())[0, 1]),
                        lag1_col=float(np.corrcoef(E[:-1].ravel(), E[1:].ravel())[0, 1]))
    z = (E - E.mean()) / E.std()
    r["tails"] = dict(kurtosis=float((z ** 4).mean()), frac_gt4sigma=float((np.abs(z) > 4).mean()))
    s = np.linalg.svd(E, compute_uv=False) ** 2; ss = np.linalg.svd(Es, compute_uv=False) ** 2
    r["low_rank"] = dict(top1=float(s[0] / s.sum()), top1_shuffled=float(ss[0] / ss.sum()), top5=float(s[:5].sum() / s.sum()), top5_shuffled=float(ss[:5].sum() / ss.sum()))
    return r
if __name__ == "__main__":
    if sys.argv[1] == "--selftest":   # aihwkit-like synthetic chip: must show no spatial / low-rank structure, nu persistent
        g = np.random.default_rng(1); R, C = 256, 256; target = g.uniform(0, 1, (R, C))
        prog = target + (0.26348 + 1.965 * target - 1.1731 * target ** 2) / 25 * g.standard_normal((R, C))
        nu = np.clip(-0.0155 * np.log(np.clip(prog, 1e-3, None)) + 0.0244, 0.049, 0.1) + 0.02 * g.standard_normal((R, C))
        t = np.array([20, 60, 300, 3600, 86400.]); reads = np.clip(prog, 1e-3, None)[None] * (t[:, None, None] / 20) ** (-nu)[None]
        rep = reads[-1][None] * (1 + 0.01 * g.standard_normal((10, R, C)))
        print(json.dumps(report(target, reads, t, rep), indent=1))
    else:
        d = np.load(sys.argv[1]); print(json.dumps(report(d["target"], d["reads"], d["t"], d.get("reads_rep")), indent=1))

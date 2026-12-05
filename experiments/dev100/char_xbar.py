# Idea 100: Mutlu-style characterization of MEASURED in-situ training updates on a 1T1R HfOx array
# (Wang et al., Nat. Mach. Intell. 2019, Zenodo 3273475; 124x56 cells x 240 update cycles).
# Pre-registered "overlooked" criteria (any one): (a) reset+set outcome residual has a persistent
# per-cell component (split-half corr of per-cell mean residual > 0.3); (b) residual depends on the
# pre-update state (|corr(resid, G_before)| > 0.3); (c) kurtosis of residual > 6; (d) untouched
# cells show systematic post-programming relaxation (mean dG of just-programmed-then-idle cells
# differs from never-programmed idle cells by > 1 read-noise sd/3).
import sys, json, numpy as np
d = np.load(sys.argv[1]); G, Vg, Vr = d['G'], d['Vg'], d['Vr']; T = Vg.shape[0]
Gb, Ga = G[:-1], G[1:]; res = {}
used = (Vg > 0).any(0)
both = (Vg > 0) & (Vr > 0); seto = (Vg > 0) & (Vr == 0); idle = (Vg == 0) & (Vr == 0) & used[None]
# (1) reset+set: target set by Vg; lookup f(Vg) = median Ga at that Vg
vq = np.round(Vg * 100).astype(int)
def resid(mask):
    r = np.full(Ga.shape, np.nan)
    for v in np.unique(vq[mask]):
        k = mask & (vq == v); r[k] = Ga[k] - np.median(Ga[k])
    return r
r = resid(both); rb = r[both]
res['rs_n'] = int(both.sum()); res['rs_resid_sd'] = float(np.nanstd(rb)); res['rs_signal_sd'] = float(Ga[both].std())
res['rs_kurt'] = float(np.nanmean(((rb - np.nanmean(rb)) / np.nanstd(rb)) ** 4))
res['rs_corr_Gbefore'] = float(np.corrcoef(rb, Gb[both])[0, 1])
h1, h2 = np.nanmean(r[:T // 2], 0), np.nanmean(r[T // 2:], 0); k = ~np.isnan(h1) & ~np.isnan(h2)
res['rs_cell_persist'] = float(np.corrcoef(h1[k], h2[k])[0, 1])
# odd/even split too (removes slow drift confound)
h1, h2 = np.nanmean(r[0::2], 0), np.nanmean(r[1::2], 0); k = ~np.isnan(h1) & ~np.isnan(h2)
res['rs_cell_persist_oddeven'] = float(np.corrcoef(h1[k], h2[k])[0, 1])
cm = np.nanmean(r, 0); cn = (~np.isnan(r)).sum(0); kk = cn >= 20
res['rs_frac_var_cell'] = float(max(0, np.nanvar(cm[kk]) - np.nanmean(np.nanvar(r, 0)[kk] / cn[kk])) / np.nanvar(rb))
# row/col structure of per-cell mean residual
C = np.where(kk, cm, np.nan)
res['rs_row_share'] = float(np.nanvar(np.nanmean(C, 0)) / np.nanvar(C)); res['rs_col_share'] = float(np.nanvar(np.nanmean(C, 1)) / np.nanvar(C))
# (2) set-only response
ds = (Ga - Gb)[seto]
res['set_n'] = int(seto.sum()); res['set_dG_mean'] = float(ds.mean()); res['set_dG_sd'] = float(ds.std())
res['set_corr_dG_Gbefore'] = float(np.corrcoef(ds, Gb[seto])[0, 1]); res['set_corr_dG_Vg'] = float(np.corrcoef(ds, Vg[seto])[0, 1])
# (3) idle cells: read-to-read fluctuation, relaxation after programming
di = (Ga - Gb)[idle]; res['idle_sd'] = float(di.std()); res['idle_kurt'] = float(np.mean(((di - di.mean()) / di.std()) ** 4))
prog_prev = np.zeros_like(idle); prog_prev[1:] = (Vg[:-1] > 0)
a = (Ga - Gb)[idle & prog_prev]; b = (Ga - Gb)[idle & ~prog_prev]
res['idle_after_prog_mean'] = float(a.mean()) if a.size else None; res['idle_after_prog_n'] = int(a.size)
res['idle_not_after_prog_mean'] = float(b.mean()) if b.size else None
# lag-1 autocorrelation of idle increments (random walk vs telegraph)
x = (Ga - Gb); m2 = idle[1:] & idle[:-1]
res['idle_incr_lag1_corr'] = float(np.corrcoef(x[1:][m2], x[:-1][m2])[0, 1]) if m2.sum() > 100 else None
# per-cell noisiness persistence (are some cells chronically noisy, i.e. RTN-like?)
xi = np.where(idle, x, np.nan); s1 = np.nanstd(xi[0::2], 0); s2 = np.nanstd(xi[1::2], 0); k = used & ~np.isnan(s1) & ~np.isnan(s2)
res['idle_noise_cell_persist'] = float(np.corrcoef(s1[k], s2[k])[0, 1]) if k.sum() > 50 else None
print(json.dumps(res, indent=1)); json.dump(res, open(sys.argv[2], 'w'), indent=1)

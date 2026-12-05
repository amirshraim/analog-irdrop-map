# Idea 98: rebuild NeuRRAM programming targets from the released checkpoint (loaded with
# torch weights_only=True + a 4-entry allowlist; never full pickle) and measure real
# post-write-verify programming error G_program - G_target on 32 cores (~600k cells).
import sys, json, argparse, codecs, numpy as np, torch
sys.path.insert(0, '/home/user/veqic-analog-lab/tools'); import safe_npz
from numpy._core.multiarray import scalar
torch.serialization.add_safe_globals([argparse.Namespace, (scalar, 'numpy.core.multiarray.scalar'), np.dtype, codecs.encode]
                                     + [type(np.dtype(t)) for t in ['float64', 'float32', 'int64']])
ROOT = sys.argv[1]; CK = sys.argv[2]
md = torch.load(f'{ROOT}/lstm/checkpoints/{CK}', weights_only=True, map_location='cpu')['model_dict']
P = safe_npz.load(f'{ROOT}/lstm/outputs/program_2.npz')
max_w, rows_bias, hidden, g_max, g_tol = 0.2, 0.4, 112, 3e-5, 1e-6
n = lambda k: md[k].numpy()
wih, whh = np.clip(n('lstmBlocks.cell.weight_ih'), -max_w, max_w), np.clip(n('lstmBlocks.cell.weight_hh'), -max_w, max_w)
bih, bhh = np.clip(n('lstmBlocks.cell.bias_ih'), -rows_bias, rows_bias), np.clip(n('lstmBlocks.cell.bias_hh'), -rows_bias, rows_bias)
a1, a11 = n('lstmBlocks.cell.a1'), n('lstmBlocks.cell.a11')
def c2m(W, b, relux, num_bias=2, seg_length=120):
    seg = int(np.ceil(W.shape[0] / seg_length)); sl = int(np.ceil(W.shape[0] / seg))
    return np.vstack([W[:sl], np.tile(b / relux / seg / num_bias, [num_bias, 1])])
def wmap(W):
    s = g_max / np.abs(W).max(); G = np.zeros([2 * W.shape[0], W.shape[1]])
    G[0::2] = (W > 0) * W * s; G[1::2] = -((W < 0) * W) * s; return G
T, M, S = [], [], []
for ih in (0, 1):
    for block in range(4):
        for gate in range(4):
            sl = slice(gate * hidden, (gate + 1) * hidden)
            if ih == 0: W, b, r = wih[block][:, sl], bih[block, 0, sl], a1[block]
            else: W, b, r = whh[block][:, sl], bhh[block, 0, sl], a11[block]
            G = wmap(c2m(W, b * 8 / 7, r)); c = 16 * ih + 4 * block + gate
            Gp = np.asarray(P['G_program'][c], float); ok = np.asarray(P['program_sucess'][c], bool)
            assert G.shape == Gp.shape, (G.shape, Gp.shape)
            T.append(G); M.append(Gp); S.append(ok)
res = {}
t = np.concatenate([x.ravel() for x in T]); m = np.concatenate([x.ravel() for x in M]); ok = np.concatenate([x.ravel() for x in S])
e = m - t
res['n_cells'] = int(t.size); res['corr_target_meas'] = float(np.corrcoef(t, m)[0, 1])
res['frac_within_tol'] = float(np.mean(np.abs(e) <= g_tol * 1.0001)); res['fail_frac'] = float(1 - ok.mean())
# error vs target bins (successful cells only)
bins = np.linspace(0, g_max, 11); bs = []
for lo, hi in zip(bins[:-1], bins[1:]):
    k = ok & (t >= lo) & (t < hi + (hi == g_max) * 1e-12)
    if k.sum() > 50: bs.append(dict(lo=lo, hi=hi, n=int(k.sum()), mean=float(e[k].mean()), std=float(e[k].std())))
res['err_by_target'] = bs
z = e[ok] / e[ok].std(); res['kurtosis_ok'] = float(np.mean(z ** 4)); res['frac_gt4sd_ok'] = float(np.mean(np.abs(z) > 4))
zz = e / e.std(); res['kurtosis_all'] = float(np.mean(zz ** 4))
# spatial: per-core row/col dispersion of error (succ cells), vs shuffled
disp = []
rng = np.random.default_rng(0)
for G, Gp, k in zip(T, M, S):
    E = np.where(k, Gp - G, np.nan)
    def d(E):
        v = np.nanvar(E); return float(np.nanvar(np.nanmean(E, 1)) * E.shape[1] / v), float(np.nanvar(np.nanmean(E, 0)) * E.shape[0] / v)
    Es = E.ravel().copy(); rng.shuffle(Es); disp.append(d(E) + d(Es.reshape(E.shape)))
disp = np.array(disp); res['row_disp_med'], res['col_disp_med'] = float(np.median(disp[:, 0])), float(np.median(disp[:, 1]))
res['row_disp_shuf'], res['col_disp_shuf'] = float(np.median(disp[:, 2])), float(np.median(disp[:, 3]))
# differential-pair correlation: error of + and - device of the same weight
ep = np.concatenate([(Gp - G)[0::2].ravel() for G, Gp in zip(T, M)]); en = np.concatenate([(Gp - G)[1::2].ravel() for G, Gp in zip(T, M)])
res['pair_err_corr'] = float(np.corrcoef(ep, en)[0, 1])
# zero-target cells (one side of each pair should be ~0): what do they read?
z0 = t == 0; res['zero_target_frac'] = float(z0.mean()); res['zero_target_meas_mean'] = float(m[z0].mean()); res['zero_target_meas_p99'] = float(np.quantile(m[z0], .99))
# effective weight error relative to weight scale
we = ep - en; res['weight_err_rel_std'] = float(we.std() / g_max)
print(json.dumps(res, indent=1)); json.dump(res, open(sys.argv[3], 'w'), indent=1)
# extra (appended): shape of error for nonzero targets, pair corr on successful pairs, failure magnitude
nz = ok & (t > 0); en_ = e[nz]
h, _ = np.histogram(en_, bins=np.linspace(-1.2e-6, 1.2e-6, 13)); ex = dict(hist_nonzero=h.tolist(), kurt_nonzero=float(np.mean((en_ / en_.std()) ** 4)),
      std_over_uniform=float(en_.std() / (g_tol / np.sqrt(3))))
okp = np.concatenate([(k[0::2] & k[1::2]).ravel() for k in S]); ex['pair_err_corr_ok'] = float(np.corrcoef(ep[okp], en[okp])[0, 1])
ex['fail_abs_err_median_over_gmax'] = float(np.median(np.abs(e[~ok])) / g_max)
ex['weight_err_rel_std_ok'] = float((ep - en)[okp].std() / g_max); ex['weight_err_rel_std_all'] = res['weight_err_rel_std']
ex['share_of_weight_err_var_from_fail'] = float(1 - (ep - en)[okp].var() * okp.mean() / (ep - en).var())
print(json.dumps(ex)); json.dump({**res, **ex}, open(sys.argv[3], 'w'), indent=1)

# Extract G_history / V_gate_history / V_reset_history from Wang et al. NMI 2019 exp_mnistsequence.mat (HDF5, no pickle)
import sys, h5py, numpy as np
f = h5py.File(sys.argv[1], 'r'); refs = f['#subsystem#/MCOS'][()].ravel()
def cell(i): return [f[r][()] for r in f[refs[i]][()].ravel()]
G = cell(43); Vg = cell(44); Vr = cell(45)
print(len(G), len(Vg), len(Vr), set(g.shape for g in G), set(v.shape for v in Vg))
G = np.stack([g for g in G if g.shape == (56, 124)]); Vg = np.stack(Vg); Vr = np.stack(Vr)
print(G.shape, Vg.shape, Vr.shape)
np.savez(sys.argv[2], G=G, Vg=Vg, Vr=Vr, good_row=f['good_row'][()].ravel(), good_col=f['good_col'][()].ravel())

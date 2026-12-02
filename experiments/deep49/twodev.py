import torch, json
from gdp_real import *
P = {"sig_w": 0.02, "sig_rd": 0.02, "q_rd": 0.03125}
r = c = 256
W = (torch.randn(r, c, dtype=DT, generator=torch.Generator().manual_seed(0)) * 0.05).clamp(-0.15, 0.15)
Xt = 2 * torch.rand(2048, r, generator=torch.Generator().manual_seed(123), dtype=DT) - 1
it = iterative(Core(W, 2, P, seed=1)); print('2dev iter', errors(it, Xt), flush=True)
core = iterative(Core(W, 2, P, seed=1), iters=3)
for k in range(5):
    core = gdp(core, iters=100, eta=100.0, delta=0.01); print('2dev gdp its', (k + 1) * 100, errors(core, Xt), flush=True)

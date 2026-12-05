import torch, json, sys
from gdp_real import *
r = c = 256
W = (torch.randn(r, c, dtype=DT, generator=torch.Generator().manual_seed(0)) * 0.05).clamp(-0.15, 0.15)
Xt = 2 * torch.rand(2048, r, generator=torch.Generator().manual_seed(123), dtype=DT) - 1
it = iterative(Core(W, 1, seed=1)); print('iter', errors(it, Xt), it.writes / r / c, flush=True)
for eta in [float(x) for x in sys.argv[1].split(',')]:
    for delta in [0.005, 0.02]:
        gd = gdp(iterative(Core(W, 1, seed=1), iters=5), iters=300, eta=eta, delta=delta)
        print('eta', eta, 'delta', delta, errors(gd, Xt), round(gd.writes / r / c, 1), flush=True)

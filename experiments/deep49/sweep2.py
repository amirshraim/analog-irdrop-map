import torch, json, sys
from gdp_real import *
r = c = 256
W = (torch.randn(r, c, dtype=DT, generator=torch.Generator().manual_seed(0)) * 0.05).clamp(-0.15, 0.15)
Xt = 2 * torch.rand(2048, r, generator=torch.Generator().manual_seed(123), dtype=DT) - 1
P = json.loads(sys.argv[1]); its = int(sys.argv[3])
it = iterative(Core(W, 1, P, seed=1)); ei = errors(it, Xt); print('iter', {k: round(v, 4) for k, v in ei.items()}, round(it.writes / r / c, 1), flush=True)
for eta in [float(x) for x in sys.argv[2].split(',')]:
    gd = gdp(iterative(Core(W, 1, P, seed=1), iters=3), iters=its, eta=eta, delta=0.01)
    eg = errors(gd, Xt); print('eta', eta, {k: round(v, 4) for k, v in eg.items()}, round(gd.writes / r / c, 1), 'ratio it/gdp total %.2f' % (ei['total'] / eg['total']), flush=True)

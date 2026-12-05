import torch, json, sys, copy
from gdp_real import *
torch.manual_seed(0)
r = c = 256
W = torch.randn(r, c, dtype=DT) * 0.05; W = W.clamp(-3 * 0.05, 3 * 0.05)
g = torch.Generator().manual_seed(123); Xt = 2 * torch.rand(2048, r, generator=g, dtype=DT) - 1
out = {}
for ndev in (1, 2):
    it = iterative(Core(W, ndev, seed=1)); e_it = errors(it, Xt)
    gd = gdp(iterative(Core(W, ndev, seed=1), iters=5), iters=int(sys.argv[1]) if len(sys.argv) > 1 else 200)
    e_gd = errors(gd, Xt)
    out[ndev] = dict(iterative=e_it, gdp=e_gd, gdp_writes_per_cell=gd.writes / (r * c), it_writes_per_cell=it.writes / (r * c))
    print(ndev, json.dumps(out[ndev]))

import torch, json, sys
sys.path.insert(0, '.')
from gdp_sim import *
from transformers import GPT2LMHeadModel
from transformers.pytorch_utils import Conv1D
torch.set_num_threads(2)
HW, HS = torch.load('/home/user/exp18_cache_gpt2.pt')
m = GPT2LMHeadModel.from_pretrained('gpt2')
names = [(n, mod) for n, mod in m.named_modules() if isinstance(mod, Conv1D)]
for ln in ['transformer.h.5.attn.c_proj', 'transformer.h.5.mlp.c_fc']:
    W = dict(names)[ln].weight.data.double(); Hm = HW[ln]; n = W.shape[0]
    # real-activation sampler: Gaussian with the calibration covariance (held-out stand-in)
    C = Hm / Hm.diag().sum() * n; L = torch.linalg.cholesky(C + 1e-6 * torch.eye(n, dtype=torch.double) * C.diag().mean())
    g = torch.Generator().manual_seed(0)
    real = lambda B: torch.randn(B, n, generator=g, dtype=torch.double) @ L.T
    rnd = lambda B: torch.randn(B, n, generator=g, dtype=torch.double)
    Xe = real(4096)
    for fb, rb in ((False, 0), (True, 0), (True, 0.005)):
        GP, GM, wmax = init_program(W, Hm, 1, rb, fb, torch.Generator().manual_seed(1))
        print(json.dumps(dict(layer=ln, method=f"init fb={fb} rb={rb}", iters=0, err=round(rel_err(GP, GM, wmax, W, Xe), 5))), flush=True)
    GP0, GM0, wmax = init_program(W, Hm, 1, 0, False, torch.Generator().manual_seed(1))
    for src, smp in (("GDP-random", rnd), ("GDP-real", real)):
        for lr in (0.3, 1.0):
            GP, GM = GP0, GM0; done = 0
            for target in (1, 5, 20, 100, 300):
                GP, GM = gdp(GP, GM, wmax, W / 1, target - done, 256, smp, 0.01, lr / 1, g); done = target
                print(json.dumps(dict(layer=ln, method=f"{src} lr={lr}", iters=target, err=round(rel_err(GP, GM, wmax, W, Xe), 5))), flush=True)

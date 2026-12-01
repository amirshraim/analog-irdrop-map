"""Cheapest decisive test (kill gate for idea 49): how many GDP iterations (IBM, 2305.16647)
does it take to reach the layer-output error that one feedback-programming pass reaches?
Real GPT-2 activations: calibration 8192 tokens, evaluation 4096 disjoint tokens."""
import torch, json, sys, urllib.request
sys.path.insert(0, '.')
from gdp_sim import *
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from transformers.pytorch_utils import Conv1D
torch.set_num_threads(4)
tok = GPT2TokenizerFast.from_pretrained('gpt2'); m = GPT2LMHeadModel.from_pretrained('gpt2').eval()
txt = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt").read().decode()
ids = tok(txt[:300000], return_tensors='pt').input_ids[0]
cal = ids[:8192].reshape(16, 512); ev = ids[20000:24096].reshape(8, 512)
LAYERS = ['transformer.h.5.attn.c_proj', 'transformer.h.5.mlp.c_fc', 'transformer.h.11.mlp.c_proj']
mods = dict(m.named_modules()); acts = {}
def grab(batch):
    out = {l: [] for l in LAYERS}
    hs = [mods[l].register_forward_hook(lambda mod, i, o, l=l: out[l].append(i[0].reshape(-1, i[0].shape[-1]).double())) for l in LAYERS]
    with torch.no_grad():
        for b in range(batch.shape[0]): m(batch[b:b + 1])
    for h in hs: h.remove()
    return {l: torch.cat(v) for l, v in out.items()}
Xc, Xe = grab(cal), grab(ev)
g = torch.Generator().manual_seed(0)
for ln in LAYERS:
    W = mods[ln].weight.data.double(); X = Xc[ln]; n = W.shape[0]; Hm = X.T @ X
    sc = X.std()                                                        # random inputs at the same scale
    rnd = lambda B: sc * torch.randn(B, n, generator=g, dtype=torch.double)
    real = lambda B: X[torch.randint(0, X.shape[0], (B,), generator=g)]
    res = {}
    for name, fb, rb in (("naive", False, 0), ("feedback_exact", True, 0), ("feedback_rb0.5%", True, 0.005), ("feedback_rb1%", True, 0.01)):
        e = []
        for s in range(2):
            GP, GM, wmax = init_program(W, Hm, 1, rb, fb, torch.Generator().manual_seed(s))
            e.append(rel_err(GP, GM, wmax, W, Xe[ln]))
        res[name] = sum(e) / 2
        print(json.dumps(dict(layer=ln, method=name, err=round(res[name], 6))), flush=True)
    GP0, GM0, wmax = init_program(W, Hm, 1, 0, False, torch.Generator().manual_seed(0))
    for src, smp in (("GDP-random", rnd), ("GDP-real", real)):
        for lr in (0.1, 0.5, 2.0):
            GP, GM = GP0, GM0; done = 0
            for target in (1, 3, 10, 30, 100, 300):
                GP, GM = gdp(GP, GM, wmax, W, target - done, 256, smp, 0.01, lr, g); done = target
                print(json.dumps(dict(layer=ln, method=f"{src} lr={lr}", iters=target, err=round(rel_err(GP, GM, wmax, W, Xe[ln]), 6))), flush=True)

"""Idea 70 diagnosis: why does simulated GDP stall/diverge on outlier layers? Track error, saturation, common mode."""
import torch, sys, urllib.request
sys.path.insert(0, '.')
from gdp_sim import *
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
torch.set_num_threads(4)
tok = GPT2TokenizerFast.from_pretrained('gpt2'); m = GPT2LMHeadModel.from_pretrained('gpt2').eval()
txt = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt").read().decode()
ids = tok(txt[:300000], return_tensors='pt').input_ids[0]
cal = ids[:8192].reshape(16, 512); ev = ids[20000:24096].reshape(8, 512)
ln = 'transformer.h.11.mlp.c_proj'; mods = dict(m.named_modules()); out = {'c': [], 'e': []}
for key, batch in (('c', cal), ('e', ev)):
    h = mods[ln].register_forward_hook(lambda mod, i, o, key=key: out[key].append(i[0].reshape(-1, i[0].shape[-1]).double()))
    with torch.no_grad():
        for b in range(batch.shape[0]): m(batch[b:b + 1])
    h.remove()
Xc, Xe = torch.cat(out['c']), torch.cat(out['e'])
W = mods[ln].weight.data.double(); n = W.shape[0]; Hm = Xc.T @ Xc; sc = Xc.std()
for lr, rn in ((2.0, 0.01), (0.5, 0.01), (2.0, 0.0)):
    g = torch.Generator().manual_seed(0)
    GP, GM, wmax = init_program(W, Hm, 1, 0, False, g)
    rnd = lambda B: sc * torch.randn(B, n, generator=g, dtype=torch.double); done = 0
    for t in (10, 30, 100, 300):
        GP, GM = gdp(GP, GM, wmax, W, t - done, 256, rnd, rn, lr, g); done = t
        sat = ((GP >= 1.2) | (GM >= 1.2)).double().mean().item()
        print(f"lr={lr} readnoise={rn} it={t} err={rel_err(GP, GM, wmax, W, Xe):.5f} Ferr={(((GP-GM)*wmax-W).pow(2).mean()/W.pow(2).mean()).item():.5f} sat={sat:.4f} cm={(torch.minimum(GP,GM)).mean().item():.3f}", flush=True)

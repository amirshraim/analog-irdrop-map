"""Idea 82 cheapest test: analog errors in K make score errors with variance ~ ||x_j||^2 per key, which biases
softmax toward high-norm keys (E[exp(s+n)] = exp(s + var/2)). Closed-form digital fix: subtract c*||x_j||^2
from score j (c fitted per layer). Measure attention-probability error (mean L1 over queries) digital vs
analog (GPT-2, persistent PCM prog + 1 day drift + 1/f + GDC), before/after the best c per layer.
Pre-registered gate: median over layers of L1(before)/L1(after, best c) >= 2.0."""
import json, math, io, urllib.request, torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.pytorch_utils import Conv1D
torch.set_num_threads(4); torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
SIG = lambda x: (0.26348 + 1.9650 * x - 1.1731 * x * x) / 25.0
T0, TREAD, t = 20.0, 250e-9, 86400
def chip(W, g):
    wmax = W.abs().amax(1, keepdim=True).clamp(min=1e-8); gs = []
    for G in ((W.clamp(min=0) / wmax), ((-W).clamp(min=0) / wmax)):
        G = (G + SIG(G) * torch.randn(G.shape, generator=g)).clamp(min=0); gl = G.clamp(min=1e-3)
        nu = ((-0.0155 * gl.log() + 0.0244).clamp(0.049, 0.1) + (-0.0125 * gl.log() - 0.0059).clamp(0.008, 0.045) * torch.randn(G.shape, generator=g)).clamp(min=0)
        Gd = G * ((t + TREAD) / T0) ** (-nu)
        Gd = Gd + Gd * (0.0088 / gl.pow(0.65)).clamp(max=0.2) * math.sqrt(math.log((t + TREAD) / (2 * TREAD))) * torch.randn(G.shape, generator=g)
        gs.append(Gd.clamp(min=0))
    Wa = (gs[0] - gs[1]) * wmax; x = torch.randn(W.shape[1], 64, generator=g)
    return Wa * (W @ x).abs().sum() / (Wa @ x).abs().sum()
wt = pd.read_parquet(io.BytesIO(urllib.request.urlopen(
    "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/test/0.parquet").read()))["text"]
ids = tok("\n".join(p for p in wt if len(p) > 300)[:60000], return_tensors="pt").input_ids[0]
B = torch.stack([ids[i * 256:(i + 1) * 256] for i in range(4)])
attn = [blk.attn.c_attn for blk in model.transformer.h]
cap = {}
def grab(tag):
    hs = [m.register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__((tag, l), (i[0].detach(), o.detach()))) for l, m in enumerate(attn)]
    with torch.no_grad(): model(B)
    for h in hs: h.remove()
grab("d")
W0 = [m.weight.data.clone() for m in attn]
res = []
for seed in (1, 2):
    g = torch.Generator().manual_seed(seed)
    for m in model.modules():
        if isinstance(m, Conv1D): m.W0 = getattr(m, "W0", m.weight.data.clone()); m.weight.data = chip(m.W0.t(), g).t().contiguous()
    grab("a")
    for l in range(12):
        def probs(o, corr=None):
            q, k, _ = o.split(768, -1); H = 12
            q = q.view(4, 256, H, 64).transpose(1, 2); k = k.view(4, 256, H, 64).transpose(1, 2)
            s = q @ k.transpose(-1, -2) / 8.0
            if corr is not None: s = s - corr[:, None, None, :]
            mask = torch.triu(torch.ones(256, 256, dtype=torch.bool), 1)
            return s.masked_fill(mask, -1e9).softmax(-1)
        xd, od = cap[("d", l)]; xa, oa = cap[("a", l)]
        Pd = probs(od); n2 = (xa ** 2).sum(-1)
        n2 = n2 / n2.mean()
        l1 = lambda P: (P - Pd).abs().sum(-1).mean().item()
        before = l1(probs(oa)); best = (before, 0.0)
        for c in [x * 0.02 for x in range(-25, 26)]:
            v = l1(probs(oa, c * n2)); best = min(best, (v, c))
        res.append({"seed": seed, "layer": l, "before": before, "after": best[0], "c": best[1], "ratio": before / best[0]})
        print(res[-1], flush=True)
r = sorted(x["ratio"] for x in res); print("MEDIAN ratio:", r[len(r) // 2], "MAX:", r[-1])
json.dump(res, open("experiments/dev82/res82.json", "w"), indent=1)

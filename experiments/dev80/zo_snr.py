"""Idea 80 cheapest decisive test: can an analog inference chip (no backward path) fine-tune its own
digital parameters (LayerNorm gains/biases) by zeroth-order (MeZO, forward passes only)?
Decisive risk: fresh per-MVM analog read noise swamps the tiny loss difference L(th+eps z)-L(th-eps z).
Measure: correlation (over 32 random directions z) of the ZO projected gradient with fresh read noise sr
vs the noise-free-read value, and vs the exact directional derivative (autograd). Same PCM model as dev56
(programming + 1 day drift + 1/f + GDC). Pre-registered gate: corr(noisy ZO, exact) >= 0.7 at sr=0.5%."""
import sys, json, math, io, urllib.request, torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
from transformers.pytorch_utils import Conv1D
lin = [m for m in model.modules() if isinstance(m, Conv1D)]
SIG = lambda x: (0.26348 + 1.9650 * x - 1.1731 * x * x) / 25.0
T0, TREAD = 20.0, 250e-9
g = torch.Generator().manual_seed(1)
for m in lin:   # program once: persistent chip error (prog + 1 day drift + 1/f + GDC)
    W = m.weight.data.t(); m.W0 = W.clone(); wmax = W.abs().amax(1, keepdim=True)
    gs = []
    for G in ((W.clamp(min=0) / wmax), ((-W).clamp(min=0) / wmax)):
        G = (G + SIG(G) * torch.randn(G.shape, generator=g)).clamp(min=0); gl = G.clamp(min=1e-3); t = 86400
        nu = ((-0.0155 * gl.log() + 0.0244).clamp(0.049, 0.1) + (-0.0125 * gl.log() - 0.0059).clamp(0.008, 0.045) * torch.randn(G.shape, generator=g)).clamp(min=0)
        Gd = G * ((t + TREAD) / T0) ** (-nu)
        Gd = Gd + Gd * (0.0088 / gl.pow(0.65)).clamp(max=0.2) * math.sqrt(math.log((t + TREAD) / (2 * TREAD))) * torch.randn(G.shape, generator=g)
        gs.append(Gd.clamp(min=0))
    Wa = (gs[0] - gs[1]) * wmax; x = torch.randn(W.shape[1], 64, generator=g)
    Wa = Wa * (W @ x).abs().sum() / (Wa @ x).abs().sum()
    m.weight.data = Wa.t().contiguous(); m.wmax = wmax.squeeze(1)
ST = {"sr": 0.0, "gen": torch.Generator().manual_seed(7)}
def hook(m, inp, o):
    if ST["sr"] == 0: return o
    return o + ST["sr"] * m.wmax * inp[0].norm(dim=-1, keepdim=True) * torch.randn(o.shape, generator=ST["gen"])
for m in lin: m.register_forward_hook(hook)
P = [p for n, p in model.named_parameters() if ".ln_" in n or "ln_f" in n]
for p in model.parameters(): p.requires_grad_(False)
for p in P: p.requires_grad_(True)
wt = pd.read_parquet(io.BytesIO(urllib.request.urlopen(
    "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/train/0.parquet").read()))["text"]
ids = tok("\n".join(p for p in wt if len(p) > 300)[:200000], return_tensors="pt").input_ids[0]
B = torch.stack([ids[i * 128:(i + 1) * 128] for i in range(16)])
def loss():
    with torch.no_grad(): return model(B, labels=B).loss.item()
ST["sr"] = 0; L = model(B, labels=B).loss; grads = torch.autograd.grad(L, P)
EPS = 1e-3; res = {}
for sr in (0.0, 0.0025, 0.005, 0.01):
    zo, ex = [], []
    for k in range(32):
        zg = torch.Generator().manual_seed(1000 + k); Z = [torch.randn(p.shape, generator=zg) for p in P]
        ex.append(sum((gr * z).sum() for gr, z in zip(grads, Z)).item())
        ST["sr"] = sr
        with torch.no_grad():
            for p, z in zip(P, Z): p.add_(EPS * z)
            lp = loss()
            for p, z in zip(P, Z): p.sub_(2 * EPS * z)
            lm = loss()
            for p, z in zip(P, Z): p.add_(EPS * z)
        zo.append((lp - lm) / (2 * EPS))
    zt, et = torch.tensor(zo), torch.tensor(ex)
    c = torch.corrcoef(torch.stack([zt, et]))[0, 1].item()
    res[sr] = {"corr_exact": c, "zo_std": zt.std().item(), "exact_std": et.std().item()}
    print(sr, res[sr], flush=True)
json.dump(res, open("experiments/dev80/res80.json", "w"), indent=1)

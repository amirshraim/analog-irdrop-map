"""Idea 81 cheapest decisive test: analog output error from persistent weight error E scales with the input
energy sum_j x_j^2. LLM activations put much of that energy in a few outlier channels. Compute the top-k%
highest-energy input channels DIGITALLY (exact), the rest on the analog array; also digital mean-centering
(Karfakis & Gupta-style). Metric: relative layer-output error ||(Wa-W)x||/||Wx|| on real activations
(held-out half), PCM prog + 1 day drift + 1/f + per-layer GDC (aihwkit formulas).
Pre-registered gate: median over layers of err(centering) / err(centering + top-1% channels digital) >= 2.0
on Qwen2.5-0.5B (massive activations). Report GPT-2 too."""
import sys, json, math, io, urllib.request, torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); torch.manual_seed(0)
name = sys.argv[1]; tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
from transformers.pytorch_utils import Conv1D
mods = [(n, m) for n, m in model.named_modules() if (isinstance(m, torch.nn.Linear) and "lm_head" not in n) or isinstance(m, Conv1D)]
import os
flt = os.environ.get("FILT", "")
mods = [(n, m) for n, m in mods if flt in n]
mods = mods[::max(1, len(mods) // 24)]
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
ids = tok("\n".join(p for p in wt if len(p) > 300)[:100000], return_tensors="pt").input_ids[0]
B = torch.stack([ids[i * 256:(i + 1) * 256] for i in range(8)])
acts = {}
hs = [m.register_forward_hook(lambda mod, i, o, n=n: acts.__setitem__(n, i[0].reshape(-1, i[0].shape[-1]).detach())) for n, m in mods]
with torch.no_grad(): model(B)
for h in hs: h.remove()
out = []
for li, (n, m) in enumerate(mods):
    W = m.weight.data if isinstance(m, torch.nn.Linear) else m.weight.data.t()
    X = acts[n]; Xc, Xe = X[0::2], X[1::2]        # calibration / held-out tokens
    mu = Xc.mean(0); energy = ((Xc - mu) ** 2).sum(0)
    r = {"layer": n, "d_in": W.shape[1]}
    for seed in (1, 2):
        E = chip(W, torch.Generator().manual_seed(seed)) - W
        ref = (Xe @ W.t()).norm()
        r.setdefault("plain", []).append(((Xe @ E.t()).norm() / ref).item())
        Xr = Xe - mu
        r.setdefault("center", []).append(((Xr @ E.t()).norm() / ref).item())
        for frac in (0.005, 0.01, 0.02, 0.05):
            k = max(1, int(frac * W.shape[1])); idx = energy.topk(k).indices
            Xm = Xr.clone(); Xm[:, idx] = 0
            r.setdefault(f"center+top{frac}", []).append(((Xm @ E.t()).norm() / ref).item())
    r = {k: (sum(v) / len(v) if isinstance(v, list) else v) for k, v in r.items()}
    r["energy_share_top1pct"] = (energy.topk(max(1, int(0.01 * W.shape[1]))).values.sum() / energy.sum()).item()
    r["ratio_top1pct"] = r["center"] / r["center+top0.01"]
    out.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
rs = sorted(o["ratio_top1pct"] for o in out); print("MEDIAN ratio top1%:", rs[len(rs) // 2])
json.dump(out, open(sys.argv[2], "w"), indent=1)

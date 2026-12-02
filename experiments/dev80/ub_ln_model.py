"""Idea 80 importance test, model given as argv[1] (run 2: HWA-distilled GPT-2, /home/user/gpt2_hwa).
Pre-registered for run 2 (ratio metric, controls domain adaptation multiplicatively): rel. gap after colcal
G0 = colcal/digital - 1; after LN tuning G1 = (colcal+ln_tuned)/digital_ln_tuned - 1; PASS if G1 <= 0.5*G0 and G0 >= 3%.
Original note: (upper bound): if a chip tunes its digital LayerNorm params against the task loss
(exact gradient = best case for zeroth-order), how much of the ppl gap REMAINING after IBM-style per-column
affine calibration does it close? Pre-registered gate (fair, set before any run finished): (colcal - colcal+ln_tuned) >= 50% of (colcal - digital_ln_tuned), where digital_ln_tuned is the same LN tuning on the digital model (controls for domain adaptation), and the remaining gap
after per-column calibration must be >= 2% ppl. Same chip model as zo_snr.py (prog + 1 day drift + 1/f + GDC)."""
import sys, json, math, io, urllib.request, torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.pytorch_utils import Conv1D
torch.set_num_threads(4); torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained(sys.argv[1]).eval()
lin = [m for m in model.modules() if isinstance(m, Conv1D)]
SIG = lambda x: (0.26348 + 1.9650 * x - 1.1731 * x * x) / 25.0
T0, TREAD = 20.0, 250e-9
def data(split):
    wt = pd.read_parquet(io.BytesIO(urllib.request.urlopen(
        f"https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/{split}/0.parquet").read()))["text"]
    ids = tok("\n".join(wt)[:600000], return_tensors="pt").input_ids[0]
    return torch.stack([ids[i * 256:(i + 1) * 256] for i in range(len(ids) // 256)])
TR, TE = data("train")[:96], data("test")[:48]
@torch.no_grad()
def ppl(X=TE):
    return math.exp(sum(model(X[i:i + 8], labels=X[i:i + 8]).loss.item() for i in range(0, len(X), 8)) / (len(X) // 8))
p_dig = ppl(); print("digital", p_dig, flush=True)
LN0 = {n: p.data.clone() for n, p in model.named_parameters() if ".ln_" in n or "ln_f" in n}
for m in lin: m.W0 = m.weight.data.clone(); m.b0 = m.bias.data.clone()
def program(seed):
    g = torch.Generator().manual_seed(seed)
    for n, p in model.named_parameters():
        if n in LN0: p.data = LN0[n].clone()
    for m in lin:
        W = m.W0.t(); wmax = W.abs().amax(1, keepdim=True); gs = []
        for G in ((W.clamp(min=0) / wmax), ((-W).clamp(min=0) / wmax)):
            G = (G + SIG(G) * torch.randn(G.shape, generator=g)).clamp(min=0); gl = G.clamp(min=1e-3); t = 86400
            nu = ((-0.0155 * gl.log() + 0.0244).clamp(0.049, 0.1) + (-0.0125 * gl.log() - 0.0059).clamp(0.008, 0.045) * torch.randn(G.shape, generator=g)).clamp(min=0)
            Gd = G * ((t + TREAD) / T0) ** (-nu)
            Gd = Gd + Gd * (0.0088 / gl.pow(0.65)).clamp(max=0.2) * math.sqrt(math.log((t + TREAD) / (2 * TREAD))) * torch.randn(G.shape, generator=g)
            gs.append(Gd.clamp(min=0))
        Wa = (gs[0] - gs[1]) * wmax; x = torch.randn(W.shape[1], 64, generator=g)
        Wa = Wa * (W @ x).abs().sum() / (Wa @ x).abs().sum()
        m.weight.data = Wa.t().contiguous(); m.bias.data = m.b0.clone()
@torch.no_grad()
def colcal():
    """IBM-style per-output-column affine calibration fitted on real calibration activations, sequentially."""
    for m in lin:
        buf = []
        h = m.register_forward_hook(lambda mod, i, o: buf.append(i[0].reshape(-1, i[0].shape[-1])))
        model(TR[:16]); h.remove()
        X = torch.cat(buf)[::4]
        ya = X @ m.weight.data; yd = X @ m.W0
        ma, md = ya.mean(0), yd.mean(0)
        a = ((ya - ma) * (yd - md)).sum(0) / ((ya - ma) ** 2).sum(0).clamp(min=1e-12)
        m.weight.data *= a; m.bias.data = m.b0 + md - a * ma
def tune_ln(steps=150, lr=1e-3):
    P = [p for n, p in model.named_parameters() if n in LN0]
    for p in model.parameters(): p.requires_grad_(False)
    for p in P: p.requires_grad_(True)
    opt = torch.optim.Adam(P, lr=lr); g = torch.Generator().manual_seed(3)
    for s in range(steps):
        idx = torch.randint(0, len(TR), (8,), generator=g)
        loss = model(TR[idx], labels=TR[idx]).loss; opt.zero_grad(); loss.backward(); opt.step()
    for p in P: p.requires_grad_(False)
res = {"digital": p_dig}
for m in lin: m.W0 = m.weight.data.clone()
tune_ln(); p_dtun = ppl(); res["digital_ln_tuned"] = p_dtun; print("digital ln-tuned (domain-adaptation control)", p_dtun, flush=True)
for n, p in model.named_parameters():
    if n in LN0: p.data = LN0[n].clone()
for seed in (1, 2):
    program(seed); r = {"gdc": ppl()}
    colcal(); r["colcal"] = ppl()
    tune_ln(); r["colcal+ln_tuned"] = ppl()
    program(seed); tune_ln(); r["ln_tuned_only"] = ppl()
    r["gap_closed_vs_colcal"] = (r["colcal"] - r["colcal+ln_tuned"]) / (r["colcal"] - p_dig)
    r["fair_remaining_gap_after_tuning"] = r["colcal+ln_tuned"] / p_dtun - 1; r["G0"] = r["colcal"] / p_dig - 1; r["G1"] = r["colcal+ln_tuned"] / p_dtun - 1; r["fair_gap_closed"] = (r["colcal"] - r["colcal+ln_tuned"]) / (r["colcal"] - p_dtun)
    res[seed] = r; print(seed, r, flush=True)
json.dump(res, open("sys.argv[2]", "w"), indent=1)

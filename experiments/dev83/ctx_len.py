"""Idea 83 (Mutlu-style characterization): does the analog-vs-digital gap grow with context length?
Per-position KL(digital || analog) for Qwen2.5-0.5B with all Linear layers (not lm_head) on PCM
(prog + 1 day drift + 1/f + GDC, aihwkit formulas), 4 x 2048-token WikiText-103-style sequences, 2 chips.
Pre-registered 'problem exists' gate: mean KL over positions 1024-2047 >= 2.0 x mean KL over positions 64-255."""
import sys, json, math, io, urllib.request, torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); torch.manual_seed(0)
name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
lin = [m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "lm_head" not in n]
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
# long contiguous articles: WikiText-103 test articles are long; use wikitext-2 test concatenated by article
wt = pd.read_parquet(io.BytesIO(urllib.request.urlopen(
    "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/test/0.parquet").read()))["text"].tolist()
arts, cur = [], []
for line in wt:
    if line.startswith(" = ") and not line.startswith(" = = ") and cur: arts.append("".join(cur)); cur = []
    cur.append(line)
arts.append("".join(cur))
seqs = [tok(a, return_tensors="pt").input_ids[0] for a in arts]
seqs = [s[:2048] for s in seqs if len(s) >= 2048][:4]
print("n long articles:", len(seqs), flush=True)
B = torch.stack(seqs)
W0 = [m.weight.data.clone() for m in lin]
with torch.no_grad():
    Ld = [model(B[i:i + 1]).logits[0].log_softmax(-1).to(torch.bfloat16) for i in range(len(B))]
kl = torch.zeros(2048); n = 0
for seed in (1, 2):
    g = torch.Generator().manual_seed(seed)
    for m, w in zip(lin, W0): m.weight.data = chip(w, g)
    with torch.no_grad():
        for i in range(len(B)):
            La = model(B[i:i + 1]).logits[0].log_softmax(-1)
            ld = Ld[i].float(); kl += (ld.exp() * (ld - La)).sum(-1); n += 1; del La, ld
    for m, w in zip(lin, W0): m.weight.data = w.clone()
kl /= n
bins = [(0, 64), (64, 256), (256, 512), (512, 1024), (1024, 2048)]
res = {f"{a}-{b}": kl[a:b].mean().item() for a, b in bins}
res["ratio_long_vs_short"] = res["1024-2048"] / res["64-256"]
print(json.dumps(res), flush=True)
json.dump({"bins": res, "kl": kl.tolist()}, open("experiments/dev83/res83.json", "w"))

"""Idea 93 root cause of idea 92: is the training-length fragility caused by weight outliers (row range)?
Adds per-row clipping at the 99.5th |w| percentile before mapping (range fix used by quantization/HWA).
Pre-registered: R = KL(143k)/KL(36k) under clipping. R <= 1.5 -> outlier cause (known fix, close); R >= 3 -> analog-specific cause.
Also logs weight crest factor (row max / row rms, median over rows and layers).
Base: does heavier training (more tokens, same model) make an LLM more fragile on analog PCM?
Pythia-410m checkpoints (same data order) at steps 13k/36k/72k/143k (~27B/75B/150B/300B tokens).
Pre-registered: finding confirmed if KL(step143000) >= 1.5 x KL(step36000) on both chips averaged; refuted if <= 1.1x.
Reuses idea 91 script:
(idea 91: consensus test, Mutlu-style characterization): are larger LLMs more robust to the measured
PCM non-idealities (aihwkit statistics fitted to IBM measurements)? Same chip model as dev56/dev83
(prog + 1 day drift + 1/f + per-layer GDC), all Linear/Conv1D layers except lm_head, 8 x 256 WikiText-2
test tokens, 2 chips. Metric: mean per-token KL(digital || analog) and ppl ratio.
Pre-registered reading: consensus holds if KL(gpt2) / KL(gpt2-large) >= 1.5; 'overlooked' if <= 1.2."""
import sys, json, math, io, urllib.request, torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.pytorch_utils import Conv1D
torch.set_num_threads(4); torch.manual_seed(0)
SIG = lambda x: (0.26348 + 1.9650 * x - 1.1731 * x * x) / 25.0
T0, TREAD, t = 20.0, 250e-9, 86400
CLIP = float(__import__("os").environ.get("CLIP", "0"))
RTN = int(__import__("os").environ.get("RTN", "0"))
def chip(W, g):
    if RTN:
        s_ = W.abs().amax(1, keepdim=True).clamp(min=1e-8) / (2 ** (RTN - 1) - 1)
        return (W / s_).round().clamp(-(2 ** (RTN - 1) - 1), 2 ** (RTN - 1) - 1) * s_
    if CLIP > 0:
        q = torch.quantile(W.abs().float()[:, ::max(1, W.shape[1] // 2048)], CLIP, dim=1, keepdim=True)
        W = torch.maximum(torch.minimum(W, q), -q)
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
text = "\n".join(p for p in wt if len(p) > 300)[:80000]
out = open(sys.argv[2], "a")
for spec in sys.argv[1].split(","):
    name, rev = (spec.split("@") + ["main"])[:2]
    tok = AutoTokenizer.from_pretrained(name, revision=rev); model = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.float32).eval()
    ids = tok(text, return_tensors="pt").input_ids[0]; B = torch.stack([ids[i * 256:(i + 1) * 256] for i in range(8)])
    mods = [m for n, m in model.named_modules() if (isinstance(m, torch.nn.Linear) and "lm_head" not in n) or isinstance(m, Conv1D)]
    W0 = [m.weight.data.clone() for m in mods]
    with torch.no_grad():
        Ld = [model(B[i:i + 1]).logits[0].log_softmax(-1) for i in range(8)]
        nll_d = sum(-Ld[i][:-1].gather(-1, B[i, 1:, None]).mean().item() for i in range(8)) / 8
    kls, nlls = [], []
    for seed in (1, 2):
        g = torch.Generator().manual_seed(seed)
        for m, w in zip(mods, W0):
            m.weight.data = chip(w.t() if isinstance(m, Conv1D) else w, g).t().contiguous() if isinstance(m, Conv1D) else chip(w, g)
        with torch.no_grad():
            for i in range(8):
                La = model(B[i:i + 1]).logits[0].log_softmax(-1)
                kls.append((Ld[i].exp() * (Ld[i] - La)).sum(-1).mean().item())
                nlls.append(-La[:-1].gather(-1, B[i, 1:, None]).mean().item())
        for m, w in zip(mods, W0): m.weight.data = w.clone()
    cf = torch.tensor([(w.abs().amax(1) / w.pow(2).mean(1).sqrt()).median().item() for w in W0]).median().item()
    r = {"model": spec, "clip": CLIP, "rtn": RTN, "crest": cf, "params_M": sum(p.numel() for p in model.parameters()) / 1e6, "kl": sum(kls) / len(kls),
         "ppl_dig": math.exp(nll_d), "ppl_ana": math.exp(sum(nlls) / len(nlls))}
    r["ppl_ratio"] = r["ppl_ana"] / r["ppl_dig"]
    print(json.dumps(r), flush=True); out.write(json.dumps(r) + "\n"); out.flush()
    del model, Ld

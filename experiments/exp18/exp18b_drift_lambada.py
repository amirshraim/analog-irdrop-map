"""Exp 18b (part): downstream accuracy (LAMBADA) and erosion by PCM drift + 1/f read noise with
global drift compensation (aihwkit PCMLikeNoiseModel formulas). Pre-registered H8, H9 in
research/premortem_49_activation_aware_programming.md. Usage: python exp18b_drift_lambada.py gpt2|qwen out.jsonl"""
import sys, os, json, math, io, time, urllib.request
import torch, torch.nn.functional as F, pandas as pd
src = open(os.path.join(os.path.dirname(__file__) or ".", "exp18.py")).read().split("# name: (scale")[0]
exec(src)                                   # model, layers, W0, HW, TEST, REF, metrics, SIG ...
LAMB = pd.read_parquet(io.BytesIO(urllib.request.urlopen(
    "https://huggingface.co/api/datasets/EleutherAI/lambada_openai/parquet/en/test/0.parquet").read()))["text"].tolist()[:500]
@torch.no_grad()
def lambada():
    ok = 0
    for t in LAMB:
        ctx, last = t.rsplit(" ", 1)
        c = tok(ctx, return_tensors="pt").input_ids; tgt = tok(" " + last, return_tensors="pt").input_ids[0]
        ids = torch.cat([c[0], tgt])[None]
        pred = model(ids).logits[0, c.shape[1] - 1: -1].argmax(-1)
        ok += bool((pred == tgt).all())
    return ok / len(LAMB)
def program_pairs(W, Hm, sc, rb, fb, g):
    """as exp18.program, but returns the device conductances (units of gmax) and wmax"""
    W = W.clone(); n = W.shape[0]; wmax = W.abs().amax(0)
    GP = torch.empty_like(W); GM = torch.empty_like(W)
    if fb:
        Hm = Hm.clone(); Hm += 1e-2 * Hm.diag().mean() * torch.eye(n, dtype=torch.double)
        Hi = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hm)), upper=True)
    for j in range(n):
        t = W[j].clamp(-wmax, wmax)
        gp = t.clamp(min=0) / wmax; gm = (-t).clamp(min=0) / wmax
        gp = (gp + SIG(gp, sc) * torch.randn(gp.shape, generator=g, dtype=torch.double)).clamp(min=0)
        gm = (gm + SIG(gm, sc) * torch.randn(gm.shape, generator=g, dtype=torch.double)).clamp(min=0)
        GP[j], GM[j] = gp, gm
        if fb:
            est = (gp - gm) * wmax + rb * wmax * torch.randn(W.shape[1], generator=g, dtype=torch.double)
            e = (est - W[j]) / Hi[j, j]
            W[j + 1:] += Hi[j, j + 1:, None] * e[None, :]
    return GP, GM, wmax
T0, TREAD = 20.0, 250e-9
def drift(G, t, g):
    """aihwkit PCMLikeNoiseModel: drift nu(g) + accumulated 1/f noise; G in units of gmax"""
    gr = G.abs().clamp(min=1e-9)
    mu = (-0.0155 * torch.log(gr) + 0.0244).clamp(0.049, 0.1); sd = (-0.0125 * torch.log(gr) - 0.0059).clamp(0.008, 0.045)
    nu = (mu + sd * torch.randn(G.shape, generator=g, dtype=torch.double)).abs()
    tt = t + T0
    Gd = G * (tt / T0) ** (-nu)
    qs = (0.0088 / (G.abs() ** 0.65).clamp(min=1e-3)).clamp(max=0.2)
    sig = qs * math.sqrt(math.log((tt + TREAD) / (2 * TREAD)))
    return (Gd + Gd.abs() * sig * torch.randn(G.shape, generator=g, dtype=torch.double)).clamp(min=0)
with torch.no_grad():
    for n, m in layers: set_w(m, W0[n])
open(OUT, "a").write(json.dumps(dict(model=MODEL, cfg="digital", lambada=lambada())) + "\n")
CFG = {"naive_1x": (1, 0, False), "fb_exact_1x": (1, 0, True), "fb_rb1_k4_1x": (1, .005, True)}
TIMES = {"t0": None, "1h": 3600., "1d": 86400., "1mo": 2.6e6}
for name, (sc, rb, fb) in CFG.items():
    for seed in range(3):
        g = torch.Generator().manual_seed(seed); P = {}
        for n, m in layers: P[n] = program_pairs(W0[n], HW[n], sc, rb, fb, g)
        for tn, t in TIMES.items():
            gd = torch.Generator().manual_seed(500 + seed)
            for n, m in layers:
                GP, GM, wmax = P[n]; Wp = (GP - GM) * wmax
                if t is None: set_w(m, Wp); continue
                Wd = (drift(GP, t, gd) - drift(GM, t, gd)) * wmax
                probe = torch.randn(64, Wp.shape[0], generator=gd, dtype=torch.double)   # GDC: one scalar per layer
                alpha = (probe @ Wp).abs().sum() / (probe @ Wd).abs().sum()
                set_w(m, alpha * Wd)
            r = dict(model=MODEL, cfg=name, seed=seed, time=tn, **metrics(), lambada=lambada())
            open(OUT, "a").write(json.dumps(r) + "\n"); print(json.dumps(r), flush=True)

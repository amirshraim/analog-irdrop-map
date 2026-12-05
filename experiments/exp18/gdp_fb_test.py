"""Idea 49 re-test under the recalibrated bar (2026-12-01 20:10 UTC).
Kill gate (set before running): block-sequential GDP + activation-aware error feedback must reach
>=3x lower layer-output error than plain GDP's best (min over lr in {0.5,2.0}, iters <=300, same
per-device pulse budget), with 0.5% read-back noise, on >=2 of 3 GPT-2 layers.
Method: rows (inputs) split into K blocks. For each block in order: naive initial programming,
GDP refinement on that block only (inputs driven on its rows only), read back the block's weights
(with read-back noise), then push the block's error onto the not-yet-programmed rows via the
GPTQ/OBS update with the activation Hessian."""
import torch, json, sys, urllib.request
sys.path.insert(0, '.')
from gdp_sim import *
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
torch.set_num_threads(4)
tok = GPT2TokenizerFast.from_pretrained('gpt2'); m = GPT2LMHeadModel.from_pretrained('gpt2').eval()
txt = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt").read().decode()
ids = tok(txt[:300000], return_tensors='pt').input_ids[0]
cal = ids[:8192].reshape(16, 512); ev = ids[20000:24096].reshape(8, 512)
LAYERS = ['transformer.h.5.attn.c_proj', 'transformer.h.5.mlp.c_fc', 'transformer.h.11.mlp.c_proj']
mods = dict(m.named_modules())
def grab(batch):
    out = {l: [] for l in LAYERS}
    hs = [mods[l].register_forward_hook(lambda mod, i, o, l=l: out[l].append(i[0].reshape(-1, i[0].shape[-1]).double())) for l in LAYERS]
    with torch.no_grad():
        for b in range(batch.shape[0]): m(batch[b:b + 1])
    for h in hs: h.remove()
    return {l: torch.cat(v) for l, v in out.items()}
Xc, Xe = grab(cal), grab(ev)
def block_gdp_fb(W, Hm, K, iters, lr, rb, sc, g):
    n = W.shape[0]; wmax = W.abs().amax(0); Wt = W.clone()
    H = Hm.clone(); H += 1e-2 * H.diag().mean() * torch.eye(n, dtype=torch.double)
    Hi = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    GP = torch.zeros_like(W); GM = torch.zeros_like(W)
    bs = [list(range(i * n // K, (i + 1) * n // K)) for i in range(K)]
    for blk in bs:
        a, b = blk[0], blk[-1] + 1
        tgt = Wt[a:b].clamp(-wmax, wmax)
        gp = tgt.clamp(min=0) / wmax; gm = (-tgt).clamp(min=0) / wmax
        gp = (gp + SIG(gp, 1) * torch.randn(gp.shape, generator=g, dtype=torch.double)).clamp(min=0)
        gm = (gm + SIG(gm, 1) * torch.randn(gm.shape, generator=g, dtype=torch.double)).clamp(min=0)
        rnd = lambda B, k=b - a: sc * torch.randn(B, k, generator=g, dtype=torch.double)
        if iters: gp, gm = gdp(gp, gm, wmax, tgt, iters, 256, rnd, 0.01, lr, g)
        GP[a:b], GM[a:b] = gp, gm
        if b < n:
            est = (gp - gm) * wmax + rb * wmax * torch.randn(gp.shape, generator=g, dtype=torch.double)
            # block OBS update (GPTQ lazy batch form): W[b:] += Hi[a:b,b:]^T @ Hi[a:b,a:b]^-T ... use exact per-row sequential
            E = est - Wt[a:b]                                     # (k, out)
            Hb = Hi[a:b, a:b]                                      # upper triangular
            # sequential within block: error of row j propagates to later rows (in-block rows already fixed -> only to rows >= b)
            Z = torch.linalg.solve_triangular(Hb.T, E, upper=False) # Hb^T Z = E (OBS for a fixed block)
            Wt[b:] += Hi[a:b, b:].T @ Z
    return GP, GM, wmax
res = []
for ln in LAYERS:
    W = mods[ln].weight.data.double(); X = Xc[ln]; Hm = X.T @ X; sc = X.std(); n = W.shape[0]
    out = {}
    # plain GDP best
    best = 1e9
    for lr in (0.5, 2.0):
        g = torch.Generator().manual_seed(0)
        GP, GM, wmax = init_program(W, Hm, 1, 0, False, g)
        rnd = lambda B: sc * torch.randn(B, n, generator=g, dtype=torch.double); done = 0
        for t in (30, 100, 300):
            GP, GM = gdp(GP, GM, wmax, W, t - done, 256, rnd, 0.01, lr, g); done = t
            e = rel_err(GP, GM, wmax, W, Xe[ln]); best = min(best, e)
            print(json.dumps(dict(layer=ln, method=f"GDP lr={lr}", iters=t, err=round(e, 6))), flush=True)
    out["GDP_best"] = best
    for K in (32, 128):
        for it in (0, 30, 100):
            for lr in ((2.0,) if it else (0,)):
                g = torch.Generator().manual_seed(1)
                GP, GM, wmax = block_gdp_fb(W, Hm, K, it, lr, 0.005, sc, g)
                e = rel_err(GP, GM, wmax, W, Xe[ln])
                print(json.dumps(dict(layer=ln, method=f"blockGDP+fb K={K} lr={lr}", iters=it, err=round(e, 6), ratio_vs_GDPbest=round(best / e, 2))), flush=True)

"""Exp 18: activation-aware error-feedback programming (pre-registered in
research/premortem_49_activation_aware_programming.md). Usage: python exp18.py gpt2|qwen out.jsonl"""
import torch, json, math, sys, io, time, urllib.request
import torch.nn.functional as F, pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.pytorch_utils import Conv1D
torch.set_num_threads(4)
MODEL = {"gpt2": "gpt2", "qwen": "Qwen/Qwen2.5-0.5B"}[sys.argv[1]]; OUT = sys.argv[2]
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
def wt(split):
    u = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
    return "".join(pd.read_parquet(io.BytesIO(urllib.request.urlopen(u).read()))["text"])
def chunks(text, n, L, off=0):
    ids = tok(text, return_tensors="pt").input_ids[0]
    return ids[off:off + n * L].reshape(n, L)
CAL_W = chunks(wt("train")[:2_000_000], 128, 512)
TEST = chunks(wt("test"), 32, 512)
shak = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt").read().decode()
CAL_S = chunks(shak, 128, 512)
# linear layers inside the transformer blocks (embeddings / lm_head stay digital)
layers = [(n, m) for n, m in model.named_modules() if (isinstance(m, Conv1D) or isinstance(m, torch.nn.Linear)) and "lm_head" not in n]
def get_w(m):  # (in, out) layout
    return m.weight.data.clone() if isinstance(m, Conv1D) else m.weight.data.t().clone()
def set_w(m, W):
    if isinstance(m, Conv1D): m.weight.data = W.float()
    else: m.weight.data = W.t().contiguous().float()
W0 = {n: get_w(m).double() for n, m in layers}
def hessians(cal):
    H = {}
    def hk(n):
        def f(m, i, o):
            x = i[0].reshape(-1, i[0].shape[-1]).double(); H[n] = H.get(n, 0) + x.T @ x
        return f
    hs = [m.register_forward_hook(hk(n)) for n, m in layers]
    with torch.no_grad():
        for b in range(cal.shape[0]): model(cal[b:b + 1])
    for h in hs: h.remove()
    return H
import os
CACHE = f"/home/user/exp18_cache_{sys.argv[1]}.pt"
if os.path.exists(CACHE): HW, HS = torch.load(CACHE)
else:
    t0 = time.time(); HW = hessians(CAL_W); HS = hessians(CAL_S); print("hessians", time.time() - t0, flush=True)
    torch.save((HW, HS), CACHE)
def block_hadamard(n, g, B=128):
    Hb = torch.tensor([[1.]], dtype=torch.double)
    while Hb.shape[0] < B: Hb = torch.cat([torch.cat([Hb, Hb], 1), torch.cat([Hb, -Hb], 1)], 0)
    Hb /= math.sqrt(B); assert n % B == 0
    Q = torch.block_diag(*[Hb] * (n // B))
    s = torch.randint(0, 2, (n,), generator=g).double() * 2 - 1
    return Q * s[None, :]          # orthogonal; x' = x Q
SIG = lambda x, sc: sc * (0.26348 + 1.9650 * x - 1.1731 * x * x) / 25.0   # IBM PCM (aihwkit), units of gmax
def program(W, Hm, sc, rb, fb, rowscale, g):
    """W (in,out) target. Rows (input dims) programmed in order; PCM single differential pair."""
    W = W.clone(); n = W.shape[0]; wmax = W.abs().amax(0); Wr = torch.empty_like(W)
    if fb:
        Hm = Hm.clone(); Hm += 1e-2 * Hm.diag().mean() * torch.eye(n, dtype=torch.double)
        Hi = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hm)), upper=True)
    for j in range(n):
        t = W[j].clamp(-wmax, wmax)
        gp = t.clamp(min=0) / wmax; gm = (-t).clamp(min=0) / wmax
        s = sc * rowscale[j]
        gp = (gp + SIG(gp, s) * torch.randn(gp.shape, generator=g, dtype=torch.double)).clamp(min=0)
        gm = (gm + SIG(gm, s) * torch.randn(gm.shape, generator=g, dtype=torch.double)).clamp(min=0)
        Wr[j] = (gp - gm) * wmax
        if fb:
            est = Wr[j] + rb * wmax * torch.randn(W.shape[1], generator=g, dtype=torch.double)
            e = (est - W[j]) / Hi[j, j]
            W[j + 1:] += Hi[j, j + 1:, None] * e[None, :]
    return Wr
with torch.no_grad():
    for n, m in layers: set_w(m, W0[n])
    REF = [F.log_softmax(model(TEST[b:b + 1]).logits[0].double(), -1) for b in range(TEST.shape[0])]
@torch.no_grad()
def metrics():
    kl = nll = agree = cnt = 0
    for b in range(TEST.shape[0]):
        lp = F.log_softmax(model(TEST[b:b + 1]).logits[0].double(), -1)
        kl += (REF[b].exp() * (REF[b] - lp)).sum().item()
        nll += -lp[:-1].gather(1, TEST[b, 1:, None]).sum().item()
        agree += (lp.argmax(-1) == REF[b].argmax(-1)).sum().item(); cnt += lp.shape[0]
    return dict(KL=kl / cnt, ppl=math.exp(nll / (cnt - TEST.shape[0])), top1=agree / cnt)
dig = None
with torch.no_grad():
    nll = sum(-REF[b][:-1].gather(1, TEST[b, 1:, None]).sum().item() for b in range(TEST.shape[0]))
    dig = math.exp(nll / (TEST.numel() - TEST.shape[0]))
if not os.path.exists(OUT): open(OUT, "a").write(json.dumps(dict(model=MODEL, cfg="digital", ppl=dig)) + "\n")
# name: (scale, readback_noise, k_reads, feedback, rotation, diag_importance, calib)
CFG = {
    "naive_1x": (1, 0, 1, False, False, False, "W"), "fb_exact_1x": (1, 0, 1, True, False, False, "W"),
    "fb_rb1_k1_1x": (1, .01, 1, True, False, False, "W"), "fb_rb1_k4_1x": (1, .01, 4, True, False, False, "W"),
    "rot_naive_1x": (1, 0, 1, False, True, False, "W"), "rot_fb_exact_1x": (1, 0, 1, True, True, False, "W"),
    "fb_exact_1x_calibShak": (1, 0, 1, True, False, False, "S"),
    "fb_exact_1.5x": (1.5, 0, 1, True, False, False, "W"), "fb_rb1_k4_1.5x": (1.5, .01, 4, True, False, False, "W"),
    "naive_1.5x": (1.5, 0, 1, False, False, False, "W"),
    "diag_1x": (1, 0, 1, False, False, True, "W"), "diag_fb_exact_1x": (1, 0, 1, True, False, True, "W"),
}
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l)
        if "seed" in r: done.add((r["cfg"], r["seed"]))
for name, (sc, rb, k, fb, rot, diag, cal) in CFG.items():
    for seed in range(3):
        if (name, seed) in done: continue
        t0 = time.time(); g = torch.Generator().manual_seed(seed)
        for n, m in layers:
            W = W0[n]; Hm = (HW if cal == "W" else HS)[n]; nin = W.shape[0]
            if rot:
                Q = block_hadamard(nin, torch.Generator().manual_seed(1000 + seed))
                Wt = Q.T @ W; Hm = Q.T @ Hm @ Q
            else: Wt = W
            if diag:   # IDPEA-style proxy: per-row noise std ∝ H_jj^(-1/4), mean variance kept equal
                v = Hm.diag().clamp(min=1e-12) ** -0.5; v = v / v.mean(); rs = v.sqrt()
            else: rs = torch.ones(nin, dtype=torch.double)
            Wr = program(Wt, Hm, sc, rb / math.sqrt(k), fb, rs, g)
            set_w(m, Q @ Wr if rot else Wr)
        r = dict(model=MODEL, cfg=name, seed=seed, **metrics(), secs=round(time.time() - t0))
        open(OUT, "a").write(json.dumps(r) + "\n"); print(json.dumps(r), flush=True)

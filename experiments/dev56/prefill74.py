"""(base from) Idea 56 decisive test: an analog (PCM) copy of the SAME LLM as speculative-decoding drafter,
verified digitally (lossless output). Measures per-position greedy match of the analog model on the
digital greedy continuation (teacher-forced = exactly the draft condition after each verification),
then mean accepted tokens per verification tau(k). Noise: aihwkit PCMLikeNoiseModel formulas
(programming noise, drift nu(g), 1/f read noise accumulated to t), global drift compensation,
plus per-MVM output read noise sr (fraction of wmax*|x|). Usage: python accept.py MODEL out.jsonl"""
import sys, json, math, torch, io, urllib.request
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); torch.manual_seed(0)
name = sys.argv[1]; out = open(sys.argv[2], "a")
tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
lin = [m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "lm_head" not in n]
try:
    from transformers.pytorch_utils import Conv1D
    lin += [m for m in model.modules() if isinstance(m, Conv1D)]
except Exception: pass
for m in lin:
    m.W0 = m.weight.data.clone(); m.isconv = not isinstance(m, torch.nn.Linear)
SIG = lambda x: (0.26348 + 1.9650 * x - 1.1731 * x * x) / 25.0
T0, TREAD = 20.0, 250e-9
STATE = {"sr": 0.0, "gen": None}
def program(t, seed, prog_scale=1.0):
    g = torch.Generator().manual_seed(seed)
    for m in lin:
        W = m.W0 if not m.isconv else m.W0.t()          # (out,in)
        wmax = W.abs().amax(1, keepdim=True).clamp(min=1e-8)
        gs = []
        for G in ((W.clamp(min=0) / wmax), ((-W).clamp(min=0) / wmax)):
            G = (G + prog_scale * SIG(G) * torch.randn(G.shape, generator=g)).clamp(min=0)
            if t > 0:
                gl = G.clamp(min=1e-3)
                mu = (-0.0155 * gl.log() + 0.0244).clamp(0.049, 0.1)
                sd = (-0.0125 * gl.log() - 0.0059).clamp(0.008, 0.045)
                nu = (mu + sd * torch.randn(G.shape, generator=g)).clamp(min=0)
                Gd = G * ((t + TREAD) / T0) ** (-nu)
                qs = (0.0088 / gl.pow(0.65)).clamp(max=0.2)
                Gd = Gd + Gd * qs * math.sqrt(math.log((t + TREAD) / (2 * TREAD))) * torch.randn(G.shape, generator=g)
                G = Gd.clamp(min=0)
            gs.append(G)
        Wa = (gs[0] - gs[1]) * wmax
        if t > 0:   # global drift compensation: one scalar per layer from a random probe
            x = torch.randn(W.shape[1], 64, generator=g)
            Wa = Wa * (W @ x).abs().sum() / (Wa @ x).abs().sum()
        m.weight.data = Wa if not m.isconv else Wa.t().contiguous()
def hook(m, inp, o):
    if STATE["sr"] == 0: return o
    W = m.W0 if not m.isconv else m.W0.t()
    s = STATE["sr"] * W.abs().amax(1) * inp[0].norm(dim=-1, keepdim=True)
    return o + s * torch.randn(o.shape, generator=STATE["gen"])
for m in lin: m.register_forward_hook(hook)
def restore():
    for m in lin: m.weight.data = m.W0.clone()
# prompts: WikiText-2 test paragraphs (natural text) as contexts
import pandas as pd
wt = pd.read_parquet(io.BytesIO(urllib.request.urlopen(
    "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/test/0.parquet").read()))["text"]
paras = [p.strip() for p in wt if len(p.strip()) > 400][:24]
P, T = 64, 64
prompts = [tok(p, return_tensors="pt").input_ids[:, :P] for p in paras]
@torch.no_grad()
def greedy_ref(ids):
    return model.generate(ids, max_new_tokens=T, do_sample=False, pad_token_id=tok.eos_token_id)
restore(); STATE["sr"] = 0
refs = [greedy_ref(p) for p in prompts]
def tau(match, k):
    """greedy SD with block k: each verification accepts the matched prefix + 1 corrected/bonus token"""
    i, steps, n = 0, 0, len(match)
    while i < n:
        a = 0
        while a < k and i + a < n and match[i + a]: a += 1
        i += a + 1; steps += 1
    return n / steps

# ---- Idea 74 pre-registered test (2026-12-02 02:00 UTC) ----
# Hypothesis: digital prefill + analog decode (KV of the prompt computed digitally) gives >=2x lower
# KL(digital || analog) on the decode positions than all-analog, PCM 1 day + GDC, sr 0.5%. Gate: >=2x on both models.
import torch.nn.functional as F
def kl_decode(r, dig_prefill):
    with torch.no_grad():
        restore(); STATE["sr"] = 0
        ref = model(r).logits[0, P - 1:-1].log_softmax(-1)
        program(86400, SEED); STATE["sr"] = 0.005
        if dig_prefill:
            for mm in lin: mm.Wa = mm.weight.data.clone()
            restore(); s0 = STATE["sr"]; STATE["sr"] = 0
            pk = model(r[:, :P], use_cache=True).past_key_values
            for mm in lin: mm.weight.data = mm.Wa
            STATE["sr"] = s0
            lg = model(r[:, P:-1], past_key_values=pk, use_cache=True).logits[0]
            # first decode position uses the digital prefill's last logit -> analog must predict from P-1 too: recompute that token analog
            lg0 = None
            out = torch.cat([ref[:1].exp().log(), lg.log_softmax(-1)], 0)  # position P-1 is the prefill's own output (digital)
        else:
            out = model(r).logits[0, P - 1:-1].log_softmax(-1)
        return F.kl_div(out, ref, log_target=True, reduction="none").sum(-1).mean().item(), (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
for SEED in (1, 2):
    for dp in (False, True):
        STATE["gen"] = torch.Generator().manual_seed(SEED + 100)
        ks, ms = zip(*[kl_decode(r, dp) for r in refs])
        rec = dict(model=name, seed=SEED, digital_prefill=dp, kl=sum(ks) / len(ks), top1=sum(ms) / len(ms))
        print(rec, flush=True); out.write(json.dumps(rec) + "\n"); out.flush()

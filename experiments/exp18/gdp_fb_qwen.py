"""49c: pre-registered in research/premortem_49_activation_aware_programming.md (section 49c)."""
import torch, json, sys, io, urllib.request, pandas as pd
sys.path.insert(0, '.')
from gdp_sim import *
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4)
NAME = "Qwen/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(NAME); m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).eval()
wt = pd.read_parquet(io.BytesIO(urllib.request.urlopen(
    "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/test/0.parquet").read()))["text"]
ids = tok("\n".join(wt.tolist()), return_tensors='pt').input_ids[0]
cal = ids[:8192].reshape(16, 512); ev = ids[100000:104096].reshape(8, 512)
LAYERS = [f"model.layers.{b}.{p}" for b in (0, 6, 12, 18, 23) for p in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj")]
mods = dict(m.named_modules())
def grab(batch):
    out = {l: [] for l in LAYERS}
    hs = [mods[l].register_forward_hook(lambda mod, i, o, l=l: out[l].append(i[0].reshape(-1, i[0].shape[-1]).double())) for l in LAYERS]
    with torch.no_grad():
        for b in range(batch.shape[0]): m(batch[b:b + 1])
    for h in hs: h.remove()
    return {l: torch.cat(v) for l, v in out.items()}
Xc, Xe = grab(cal), grab(ev)
from gdp_fb_test_fn import block_gdp_fb
f = open("gdp_fb_qwen_out.jsonl", "a")
for ln in LAYERS:
    W = mods[ln].weight.data.double().t().contiguous()      # (in, out) like GPT-2 Conv1D
    X = Xc[ln]; Hm = X.T @ X; sc = X.std(); n = W.shape[0]
    rms = X.pow(2).mean(0).sqrt(); aniso = (rms.max() / rms.median()).item()
    base = {}
    for src in ("random", "real"):
        best = 1e9
        for lr in ((0.5, 2.0) if src == "random" else (0.05, 0.1, 0.5)):
            g = torch.Generator().manual_seed(0)
            GP, GM, wmax = init_program(W, Hm, 1, 0, False, g)
            smp = (lambda B: sc * torch.randn(B, n, generator=g, dtype=torch.double)) if src == "random" else \
                  (lambda B: X[torch.randint(0, X.shape[0], (B,), generator=g)])
            done = 0
            for t in (30, 100, 300):
                GP, GM = gdp(GP, GM, wmax, W, t - done, 256, smp, 0.01, lr, g); done = t
                best = min(best, rel_err(GP, GM, wmax, W, Xe[ln]))
        base[src] = best
    g = torch.Generator().manual_seed(1)
    GP, GM, wmax = block_gdp_fb(W, Hm, 32, 30, 2.0, 0.005, sc, g)
    ours = rel_err(GP, GM, wmax, W, Xe[ln])
    rec = dict(layer=ln, aniso=round(aniso, 1), gdp_random=base["random"], gdp_real=base["real"], ours=ours,
               ratio=min(base.values()) / ours)
    print(rec, flush=True); f.write(json.dumps(rec) + "\n"); f.flush()

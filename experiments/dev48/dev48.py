# Dev check for candidate 48 (Q1 only): run-to-run reproducibility of greedy LLM decoding
# under an analog noise model. GPT-2 small, all linear layers + lm_head "analog".
import torch, sys, json, time
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from transformers.pytorch_utils import Conv1D
torch.set_num_threads(4); torch.manual_seed(0)
tok = GPT2TokenizerFast.from_pretrained("gpt2"); model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
STATE = {"sp":0.0, "sr":0.0, "gen":None}
mods = [m for m in model.modules() if isinstance(m, Conv1D)]
for m in mods: m.W0 = m.weight.data.clone()          # (in,out)
model.lm_head.W0 = model.lm_head.weight.data.clone()  # (out,in)
def program_chip(sp, seed):
    g = torch.Generator().manual_seed(seed)
    for m in mods:
        wmax = m.W0.abs().amax(0, keepdim=True)
        m.weight.data = m.W0 + sp*wmax*torch.randn(m.W0.shape, generator=g)
    W = model.lm_head.W0; wmax = W.abs().amax(1, keepdim=True)
    model.lm_head.weight = torch.nn.Parameter(W + sp*wmax*torch.randn(W.shape, generator=g))
def read_noise_conv(m, inp, out):
    if STATE["sr"]==0: return out
    x = inp[0]; wmax = m.W0.abs().amax(0)                         # (out,)
    s = STATE["sr"]*wmax*x.norm(dim=-1, keepdim=True)
    return out + s*torch.randn(out.shape, generator=STATE["gen"])
def read_noise_head(m, inp, out):
    if STATE["sr"]==0: return out
    x = inp[0]; wmax = m.W0.abs().amax(1)
    return out + STATE["sr"]*wmax*x.norm(dim=-1, keepdim=True)*torch.randn(out.shape, generator=STATE["gen"])
for m in mods: m.register_forward_hook(read_noise_conv)
model.lm_head.register_forward_hook(read_noise_head)
@torch.no_grad()
def greedy(ids, T):
    out, margins = [], []
    past=None; x=ids
    for _ in range(T):
        o = model(x, past_key_values=past, use_cache=True); past=o.past_key_values
        l = o.logits[0,-1]; top2 = l.topk(2).values
        nt = int(l.argmax()); out.append(nt); margins.append(float(top2[0]-top2[1]))
        x = torch.tensor([[nt]])
    return out, margins
prompts = ["The capital of France is", "In 1905, Albert Einstein published", "The best way to learn programming is",
 "def fibonacci(n):", "Patient presents with chest pain and", "The bank approved the loan because",
 "Water boils at a temperature of", "The theory of evolution states that", "Once upon a time, in a small village,",
 "The stock market fell sharply today after", "To install the package, run", "The main cause of climate change is",
 "Shakespeare wrote", "The derivative of x squared is", "Neural networks are trained by", "The court ruled that the contract was"]
T = int(sys.argv[1]) if len(sys.argv)>1 else 40
configs = [(0.0,0.0),(0.0,0.005),(0.0,0.01),(0.02,0.0),(0.02,0.005),(0.02,0.01)]
# digital reference
STATE.update(sp=0,sr=0); program_chip(0.0,0)
ref = {}; refm={}
for p in prompts: ref[p], refm[p] = greedy(tok(p,return_tensors="pt").input_ids, T)
res=[]
for sp,sr in configs:
    program_chip(sp, seed=1); STATE["sr"]=sr
    same_run=0; same_ref=0; firstdiv=[]; flipmargins=[]; tok_agree=0; ntok=0
    for i,p in enumerate(prompts):
        ids = tok(p,return_tensors="pt").input_ids
        STATE["gen"]=torch.Generator().manual_seed(100+i); a,am = greedy(ids,T)
        STATE["gen"]=torch.Generator().manual_seed(900+i); b,bm = greedy(ids,T)
        same_run += a==b; same_ref += a==ref[p]
        d = next((k for k in range(T) if a[k]!=ref[p][k]), None)
        if d is not None: firstdiv.append(d); flipmargins.append(refm[p][d])
        # token agreement before divergence
    allm = [m for p in prompts for m in refm[p]]
    r = dict(sp=sp, sr=sr, seq_identical_run_to_run=same_run/len(prompts), seq_identical_to_digital=same_ref/len(prompts),
             median_first_divergence=(sorted(firstdiv)[len(firstdiv)//2] if firstdiv else None),
             digital_margin_at_divergence=[round(x,2) for x in flipmargins])
    res.append(r); print(json.dumps(r), flush=True)
allm = sorted(m for p in prompts for m in refm[p])
for th in [0.1,0.25,0.5,1.0,2.0]:
    print("frac digital tokens with top-2 margin <",th,":",round(sum(m<th for m in allm)/len(allm),3))

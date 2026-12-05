"""Idea 75 (re-test of 56 with a hardware-aware model). Pre-registered (2026-12-02 02:50 UTC):
Real analog deployments use HWA-trained models (IBM AFM). Our idea-56 test used a plain GPT-2.
Step 1: HWA-distil GPT-2 small (teacher = original GPT-2, student sees additive weight noise ~ PCM programming
noise, std 4% of per-column wmax, re-sampled each step), 400 steps, WikiText-2 train, seq 256, batch 8.
Step 2: rerun experiments/dev56/accept.py logic on the HWA model (digital verifier = same HWA weights).
Gate: at 1 day PCM + GDC, sr 0.5%: greedy agreement >= 0.95 AND tau(k=16) >= 10 on both chip seeds,
with the HWA model's digital WikiText-2 perplexity within 5% of original GPT-2. Otherwise 56/75 closed."""
import torch, io, urllib.request, pandas as pd, math, time, torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from transformers.pytorch_utils import Conv1D
torch.set_num_threads(4); torch.manual_seed(0)
tok = GPT2TokenizerFast.from_pretrained("gpt2")
teacher = GPT2LMHeadModel.from_pretrained("gpt2").eval(); student = GPT2LMHeadModel.from_pretrained("gpt2").train()
for p in teacher.parameters(): p.requires_grad_(False)
def pq(split): return pd.read_parquet(io.BytesIO(urllib.request.urlopen(
    f"https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/{split}/0.parquet").read()))["text"]
tr = tok("\n".join(pq("train").tolist()), return_tensors="pt").input_ids[0]
te = tok("\n".join(pq("test").tolist()), return_tensors="pt").input_ids[0][:40960]
convs = [m for m in student.modules() if isinstance(m, Conv1D)]
noise = {}
def add_noise():
    for m in convs:
        wmax = m.weight.data.abs().amax(0, keepdim=True)
        n = 0.04 * wmax * torch.randn_like(m.weight); m.weight.data += n; noise[m] = n
def remove_noise():
    for m in convs: m.weight.data -= noise[m]
opt = torch.optim.AdamW(student.parameters(), lr=2e-5, weight_decay=0.0)
S, B, STEPS = 256, 8, 400; t0 = time.time()
for step in range(STEPS):
    ix = torch.randint(0, tr.numel() - S - 1, (B,)); x = torch.stack([tr[i:i + S] for i in ix])
    with torch.no_grad(): tl = teacher(x).logits
    add_noise(); sl = student(x).logits
    loss = F.kl_div(sl.log_softmax(-1), tl.log_softmax(-1), log_target=True, reduction="batchmean") / S
    opt.zero_grad(); loss.backward(); remove_noise(); opt.step()
    if step % 50 == 0: print(step, round(loss.item(), 4), round(time.time() - t0), flush=True)
@torch.no_grad()
def ppl(m):
    m.eval(); nll = 0; n = 0
    for i in range(0, te.numel() - 1024, 1024):
        x = te[i:i + 1024][None]; nll += m(x, labels=x).loss.item() * 1023; n += 1023
    return math.exp(nll / n)
pt, ps = ppl(teacher), ppl(student); print("ppl teacher", pt, "student", ps, "ratio", ps / pt, flush=True)
student.save_pretrained("/home/user/gpt2_hwa"); tok.save_pretrained("/home/user/gpt2_hwa")

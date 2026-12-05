"""Mechanism check for uncompensated drift: pure digital gain error. Scale each projection's matmul output (bias kept,
like digital_bias) by s, one projection at a time, FP32, no noise. Compare ranking with the no-GDC PCM ranking.
usage: python gain.py S NWIN OUT.json"""
import sys, json, torch, numpy as np
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from transformers.pytorch_utils import Conv1D
S, NWIN, OUT = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; CTX = 1024
torch.manual_seed(0); torch.set_grad_enabled(False)
tok = GPT2TokenizerFast.from_pretrained("gpt2"); model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
ids = tok(open("wt103_test.txt").read(), return_tensors="pt").input_ids[0]
step = (len(ids) - CTX) // NWIN; wins = torch.stack([ids[i * step:i * step + CTX] for i in range(NWIN)])
def ppl():
    nll = 0.0
    for w in wins: nll += model(w[None], labels=w[None]).loss.item()
    return float(np.exp(nll / NWIN))
base = ppl(); out = {"base": base, "s": S, "nwin": NWIN, "delta": {}}
for name, m in model.named_modules():
    if not (isinstance(m, Conv1D) and name.startswith("transformer.h.")): continue
    W0 = m.weight.data.clone(); m.weight.data.mul_(S)   # y = x W s + b
    out["delta"][name] = ppl() - base; m.weight.data.copy_(W0)
    print(name, round(out["delta"][name], 3), flush=True)
json.dump(out, open(OUT, "w"), indent=1)

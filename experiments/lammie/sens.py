"""Per-projection AIMC sensitivity (Lammie et al. CAL 2026 protocol) at t=0 and under PCM drift."""
import os, sys, json, math, time, torch, torch.nn as nn, pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.pytorch_utils import Conv1D
from aihwkit.simulator.configs import InferenceRPUConfig
from aihwkit.inference.noise.pcm import PCMLikeNoiseModel
from aihwkit.inference.compensation.drift import GlobalDriftCompensation
from aihwkit.nn import AnalogLinear

MODEL = os.environ.get("MODEL", "gpt2"); NWIN = int(os.environ.get("NWIN", 16)); L = 1024
SEEDS = int(os.environ.get("SEEDS", 10)); OUT = os.environ["OUT"]; ONLY = os.environ.get("ONLY")
TIMES = [0.0, 86400.0, 2.592e6]
torch.set_num_threads(int(os.environ.get("THR", 4)))

class LammiePCM(PCMLikeNoiseModel):
    """t=0: additive Gaussian programming noise 0.023*g_max. Drift/read noise: IBM PCM model."""
    def apply_programming_noise_to_conductance(self, g):
        return (g + 0.023 * self.g_max * torch.randn_like(g)).clamp(min=0.0)

def rpu():
    c = InferenceRPUConfig()
    c.forward.inp_res = 1 / 254; c.forward.out_res = 1 / 254; c.forward.out_noise = 0.0
    c.mapping.max_input_size = 512; c.mapping.max_output_size = 512
    c.noise_model = LammiePCM(g_max=25.0); c.drift_compensation = GlobalDriftCompensation()
    return c

tok = AutoTokenizer.from_pretrained({"gpt2": "gpt2", "qwen": "Qwen/Qwen2.5-0.5B"}[MODEL])
model = AutoModelForCausalLM.from_pretrained({"gpt2": "gpt2", "qwen": "Qwen/Qwen2.5-0.5B"}[MODEL],
                                             torch_dtype=torch.float32).eval()
text = "\n\n".join(pd.read_parquet(sys.argv[1])["text"].tolist())
ids = tok(text, return_tensors="pt").input_ids[0][:NWIN * L].view(NWIN, L)

@torch.no_grad()
def ppl():
    nll = 0.0
    for i in range(NWIN):
        nll += model(ids[i:i+1], labels=ids[i:i+1]).loss.item()
    return math.exp(nll / NWIN)

def projections():
    out = []
    for n, m in model.named_modules():
        if isinstance(m, (Conv1D, nn.Linear)) and (n.startswith("transformer.h") or n.startswith("model.layers") or n == "lm_head"):
            out.append(n)
    return out

def parent(n):
    p, _, c = n.rpartition("."); return (model.get_submodule(p) if p else model), c

def to_linear(m):
    if isinstance(m, Conv1D):  # GPT-2 Conv1D: y = x W + b, W [in,out]
        lin = nn.Linear(m.weight.shape[0], m.weight.shape[1], bias=True)
        lin.weight.data = m.weight.data.t().clone(); lin.bias.data = m.bias.data.clone()
    else:
        lin = nn.Linear(m.in_features, m.out_features, bias=m.bias is not None)
        lin.weight.data = m.weight.data.clone()
        if m.bias is not None: lin.bias.data = m.bias.data.clone()
    w = lin.weight.data; s = 2.5 * w.std(); w.clamp_(-s, s)  # layer-Gaussian 2.5 sigma clip
    return lin

done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l); done.add((r["proj"], r["seed"]))
base = ppl(); print(json.dumps({"base": base, "model": MODEL, "tokens": NWIN * L}), flush=True)
projs = projections()
if ONLY: projs = [p for p in projs if p in ONLY.split(",")]
if os.environ.get("SKIP"): projs = [p for p in projs if p not in os.environ["SKIP"].split(",")]
for k, name in enumerate(projs):
    par, child = parent(name); orig = getattr(par, child)
    lin = to_linear(orig)
    for s in range(SEEDS):
        if (name, s) in done: continue
        t0 = time.time()
        torch.manual_seed(1000 * s + k)
        a = AnalogLinear.from_digital(lin, rpu()).eval()
        a.program_analog_weights()
        setattr(par, child, a)
        res = {"proj": name, "seed": s, "base": base}
        for t in TIMES:
            if t > 0: a.drift_analog_weights(t)
            res[f"ppl_{int(t)}"] = ppl()
        setattr(par, child, orig)
        res["sec"] = round(time.time() - t0, 1)
        with open(OUT, "a") as f: f.write(json.dumps(res) + "\n")
        print(json.dumps(res), flush=True)

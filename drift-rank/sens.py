"""Per-projection AIMC sensitivity profile vs PCM drift time (one projection analog at a time).

Reproduces the protocol of Lammie, IEEE CAL 2026 (arXiv 2606.02672, Sec. IV) and extends it in time:
  * clip 2.5 sigma (layer Gaussian), 512x512 tiles, ~8-bit DAC/ADC (inp_res = out_res = 1/254), no extra output noise
  * scenario 'lammie': additive Gaussian programming noise, sigma_w = 0.023 of the tile weight range, t = 0, no drift
  * scenario 'pcm'   : aihwkit PCMLikeNoiseModel (programming noise + conductance drift + 1/f read noise, Nandakumar 2019
                       / Joshi 2020 statistics) with GlobalDriftCompensation, evaluated at several times after programming.
                       Each realization is programmed ONCE and then read at all times (paired across time).
Metric: perplexity on WikiText-103 test, Delta = PPL_analog - PPL_digital.

usage: python sens.py MODEL SCENARIO REPS NWIN OUT.jsonl [layer-filter]
"""
import sys, json, math, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.pytorch_utils import Conv1D
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import TorchInferenceRPUConfig as InferenceRPUConfig, WeightClipType, WeightClipParameter
from aihwkit.inference import PCMLikeNoiseModel, GlobalDriftCompensation, BaseNoiseModel
from aihwkit.inference.converter.conductance import SinglePairConductanceConverter

torch.set_num_threads(4)
MODEL, SCEN, REPS, NWIN, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
FILT = sys.argv[6] if len(sys.argv) > 6 else ""
import os
CLIP = os.environ.get("CLIP", "1") == "1"
CTX = 1024
TIMES = {"lammie": [0.0], "pcm": [20.0, 3600.0, 86400.0, 30 * 86400.0, 365 * 86400.0]}[SCEN]
if os.environ.get("TIMES"): TIMES = [float(x) for x in os.environ["TIMES"].split(",")]


class AdditiveProgNoise(BaseNoiseModel):
    """Additive Gaussian programming noise; weight-level sigma = 0.023 * w_max (two devices per weight)."""
    def __init__(self, sigma_w=0.023, g_max=25.0):
        super().__init__(SinglePairConductanceConverter(g_max=g_max))
        self.sig_g = sigma_w * g_max / math.sqrt(2.0)
    def apply_programming_noise_to_conductance(self, g_target):
        return g_target + self.sig_g * torch.randn_like(g_target)
    def generate_drift_coefficients(self, g_target):
        return torch.zeros_like(g_target)
    def apply_drift_noise_to_conductance(self, g_prog, drift_noise_param, t_inference):
        return g_prog


def rpu_config():
    r = InferenceRPUConfig()
    r.clip = WeightClipParameter(type=WeightClipType.LAYER_GAUSSIAN, sigma=2.5)
    r.mapping.max_input_size = 512
    r.mapping.max_output_size = 512
    r.mapping.digital_bias = True
    r.mapping.weight_scaling_omega = float(os.environ.get("OMEGA", "1.0"))   # map max |w| of each tile to full range (fix 2026-12-05)
    r.forward.inp_res = 1 / 254.0
    r.forward.out_res = 1 / 254.0
    r.forward.out_noise = float(os.environ.get("OUTNOISE", "0.0"))   # aihwkit default IOParameters: 0.06
    r.forward.w_noise = 0.0
    for k, v in json.loads(os.environ.get("FWD", "{}")).items():   # ablation overrides of IOParameters
        if k in ("noise_management", "bound_management"):
            from aihwkit.simulator.configs import NoiseManagementType, BoundManagementType
            v = (NoiseManagementType if k == "noise_management" else BoundManagementType)[v]
        setattr(r.forward, k, v)
    if SCEN == "lammie":
        r.noise_model = AdditiveProgNoise()
        r.drift_compensation = None
    else:
        r.noise_model = PCMLikeNoiseModel(g_max=25.0)
        r.drift_compensation = None if os.environ.get("NOGDC") else GlobalDriftCompensation()   # NOGDC=1: no drift compensation (ablation)
    return r


class Wrap(torch.nn.Module):
    def __init__(self, lin): super().__init__(); self.lin = lin
    def forward(self, x): return self.lin(x)


tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
ids = tok(open("wt103_test.txt").read(), return_tensors="pt").input_ids[0]
# NWIN non-overlapping CTX-token windows spread evenly over the test set (deterministic)
step = (len(ids) - CTX) // NWIN
wins = torch.stack([ids[i * step:i * step + CTX] for i in range(NWIN)])


LAYERS = model.transformer.h if hasattr(model, "transformer") else model.model.layers
NB = len(LAYERS)
CACHE = {}   # (block k, batch i) -> digital output of block k (prefix caching: blocks before the analog one are digital)


class Stub(torch.nn.Module):
    """Replaces a digital block that precedes the analog projection; returns the cached digital output."""
    def __init__(self, k): super().__init__(); self.k = k; self.i = None
    def forward(self, hidden_states, *a, **kw):
        return CACHE[(self.k, self.i)] if self.k in LAST else hidden_states


LAST = set()


@torch.no_grad()
def ppl(upto=0, fill=False):
    """upto = index of the first block that must be computed; blocks < upto are replaced by cached outputs."""
    orig = list(LAYERS)
    stubs = [Stub(k) for k in range(upto)]
    LAST.clear()
    if upto > 0: LAST.add(upto - 1)
    for k in range(upto): LAYERS[k] = stubs[k]
    hooks = []
    if fill:
        for k in range(NB):
            hooks.append(LAYERS[k].register_forward_hook(lambda mod, i, o, k=k: CACHE.__setitem__((k, CUR[0]), o.detach().clone())))
    nll, n = 0.0, 0
    for i in range(0, NWIN, 4):
        b = wins[i:i + 4]
        CUR[0] = i
        for s in stubs: s.i = i
        out = model(b, labels=b)
        k = b.numel() - b.shape[0]
        nll += out.loss.item() * k; n += k
    for h in hooks: h.remove()
    for k in range(upto): LAYERS[k] = orig[k]
    return math.exp(nll / n)


CUR = [0]


def projections():
    L = []
    for name, m in model.named_modules():
        if isinstance(m, Conv1D) or (isinstance(m, torch.nn.Linear)):
            L.append((name, m))
    return L


def get_parent(name):
    p = model
    for a in name.split(".")[:-1]: p = getattr(p, a)
    return p, name.split(".")[-1]


def to_linear(m):
    if isinstance(m, Conv1D):   # GPT-2: y = x W + b, W is (in, out)
        W, b = m.weight.data.t().contiguous(), m.bias.data
    else:
        W, b = m.weight.data, (m.bias.data if m.bias is not None else None)
    return W, b


base = ppl(fill=True)
assert abs(ppl(upto=NB) - base) < 1e-4 * base and abs(ppl(upto=NB // 2) - base) < 1e-4 * base, 'prefix cache mismatch'
print(json.dumps({"model": MODEL, "scen": SCEN, "ppl_digital": base, "nwin": NWIN, "ctx": CTX, "times": TIMES, "clip": CLIP, "out_noise": os.environ.get("OUTNOISE", "0.0"), "fwd": os.environ.get("FWD", "{}"), "omega": os.environ.get("OMEGA", "1.0"), "nogdc": bool(os.environ.get("NOGDC"))}), flush=True)
DONE = {json.loads(l)["layer"] for l in open(OUT)} if os.path.exists(OUT) else set()   # resume after a crash
fo = open(OUT, "a")
for li, (name, m) in enumerate(projections()):
    if FILT and FILT not in name: continue
    if name in DONE: continue
    W, b = to_linear(m)
    blk = NB if "lm_head" in name else int([p for p in name.split(".") if p.isdigit()][0])
    if CLIP: W = W.clamp(-2.5 * W.std(), 2.5 * W.std())   # Gaussian 2.5-sigma clip (aihwkit clip acts only in training)
    parent, attr = get_parent(name)
    t0 = time.time(); rec = {"layer": name, "idx": li, "shape": list(W.shape), "ppl": {str(t): [] for t in TIMES}}
    for r in range(REPS):
        torch.manual_seed(10_000 * r + 17)
        al = AnalogLinear(W.shape[1], W.shape[0], bias=b is not None, rpu_config=rpu_config())
        al.set_weights(W, b)
        al.eval()
        al.program_analog_weights()
        setattr(parent, attr, Wrap(al))
        for t in TIMES:
            al.drift_analog_weights(t)
            rec["ppl"][str(t)].append(ppl(upto=blk))
        setattr(parent, attr, m)
    rec["ppl_digital"] = base; rec["sec"] = round(time.time() - t0, 1)
    rec["delta_mean"] = {t: sum(v) / len(v) - base for t, v in rec["ppl"].items()}
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(name, rec["sec"], {t: round(d, 3) for t, d in rec["delta_mean"].items()}, flush=True)

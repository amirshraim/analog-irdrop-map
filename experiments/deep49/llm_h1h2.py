"""H1/H2 of PREREG.md on real LLM layers. Layer = stack of 256-row cores (HERMES-like), outputs summed
digitally. Standard GDP = uniform random inputs (IBM). Idea-49 GDP = calibration activations as the
GDP inputs (activation-aware). Optional OBS error feedback across row tiles (FB=1).
Metrics on HELD-OUT real activations: total rel. error, nonlinear floor (ideal-weight MVM through
the same periphery), programming component = sqrt(total^2 - floor^2)."""
import torch, json, sys, os, urllib.request, math
sys.path.insert(0, os.path.dirname(__file__)); from gdp_real import *
torch.set_num_threads(8)
MODEL = sys.argv[1]; OUT = sys.argv[2]; P = {"sig_w": 0.02, "sig_rd": 0.02, "q_rd": 0.03125}
ITS = [0, 5, 10, 20, 35, 50, 100, 167, 300, 500]; ETA = 100.0  # validated value for uniform inputs; input-energy normalised inside gdp()
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL); m = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
txt = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt").read().decode()
ids = tok(txt[:200000], return_tensors='pt').input_ids[0]
cal = ids[:4096].reshape(8, 512); ev = ids[40000:42048].reshape(4, 512)
mods = dict(m.named_modules())
if 'gpt2' in MODEL:
    LAYERS = [f'transformer.h.{i}.{n}' for i in (0, 5, 11) for n in ('attn.c_attn', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj')]
    getW = lambda l: mods[l].weight.data.double()             # Conv1D: (in, out)
else:
    LAYERS = [f'model.layers.{i}.{n}' for i in (0, 11, 23) for n in ('self_attn.q_proj', 'self_attn.o_proj', 'mlp.up_proj', 'mlp.down_proj')]
    getW = lambda l: mods[l].weight.data.double().T          # Linear: (out, in) -> (in, out)
def grab(batch, l):
    out = []
    h = mods[l].register_forward_hook(lambda mod, i, o: out.append(i[0].reshape(-1, i[0].shape[-1]).double()))
    with torch.no_grad():
        for b in range(batch.shape[0]): m(batch[b:b + 1])
    h.remove(); return torch.cat(out)
class Layer:
    def __init__(s, W, ndev, seed):
        s.cores = [Core(W[a:a + 256], ndev, P, seed=seed + k) for k, a in enumerate(range(0, W.shape[0], 256))]
        s.sl = [slice(a, a + 256) for a in range(0, W.shape[0], 256)]; s.W = W
    def mvm(s, X): return sum(c.mvm(X[:, sl]) * c.wmax / c.ndev for c, sl in zip(s.cores, s.sl))
    def floor_mvm(s, X):   # ideal weights through the same periphery: periphery-only error
        tot = 0
        for c, sl in zip(s.cores, s.sl):
            G0, f0, s0 = c.G, c.fixed, c.sign
            c.G = (c.T.abs() - c.fixed); tot = tot + c.mvm(X[:, sl]) * c.wmax / c.ndev; c.G = G0
        return tot
def run(W, Xc, Xe, mode, ndev=2, seed=1):
    sc = Xc.abs().quantile(0.999).item()
    Xc_, Xe_ = (Xc / sc).clamp(-1, 1), (Xe / sc).clamp(-1, 1)
    L = Layer(W, ndev, seed); Y = Xe_ @ W
    for c, sl in zip(L.cores, L.sl):
        iterative(c, iters=3)
        c.ymax = 1.05 * (Xc_[:, sl] @ c.T).abs().quantile(0.9999).item()   # ADC range calibrated on real activations (deployment)
    fl = ((L.floor_mvm(Xe_) - Y).norm() / Y.norm()).item()
    res = []; done = 0; g = torch.Generator().manual_seed(seed + 99)
    for t in ITS:
        for c, sl in zip(L.cores, L.sl):
            if mode == 'std': inp = None
            else: inp = (lambda B, sl=sl: Xc_[torch.randint(0, Xc_.shape[0], (B,), generator=g)][:, sl])
            gdp(c, iters=t - done, B=512, eta=ETA, delta=float(os.environ.get('DS', '0.01')) if mode == 'std' else float(os.environ.get('DA', '0.01')), inputs=inp, ymax=(c.ymax if os.environ.get('STD_DEPLOY_RANGE') else None) if mode == 'std' else c.ymax, precond=None if mode == 'std' else float(os.environ.get('PC', '0.2')))
        done = t
        tot = ((L.mvm(Xe_) - Y).norm() / Y.norm()).item()
        res.append(dict(its=t, total=tot, floor=fl, prog=math.sqrt(max(tot ** 2 - fl ** 2, 0)),
                        writes_per_cell=sum(c.writes for c in L.cores) / W.numel()))
    return res
for l in LAYERS[:int(os.environ.get("NL", len(LAYERS)))] if not os.environ.get("ONLY") else [LAYERS[int(os.environ["ONLY"])]]:
    # DONE_SKIP: resume after container restarts
    done_modes = set(json.loads(x)['mode'] for x in open(OUT) if json.loads(x)['layer'] == l and json.loads(x)['its'] == ITS[-1]) if os.path.exists(OUT) else set()
    if done_modes >= set(os.environ.get('MODES', 'std,act').split(',')): continue
    W = getW(l); Xc = grab(cal, l); Xe = grab(ev, l)
    for mode in [md for md in os.environ.get('MODES', 'std,act').split(',') if md not in done_modes]:
        for r in run(W, Xc, Xe, mode):
            r.update(layer=l, mode=mode, shape=list(W.shape)); print(json.dumps(r), flush=True)
            open(OUT, 'a').write(json.dumps(r) + '\n')

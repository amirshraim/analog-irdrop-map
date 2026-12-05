"""Idea 78 cheap decisive test: does drift pre-distortion (programming targets chosen so that, under the
MEAN conductance-dependent drift nu(g), the weights are linear in w at deployment time t) remove a large
share of the post-drift error, versus per-column drift compensation? GPT-2 layers, aihwkit PCM formulas.
Metric: relative layer-output error ||(Wa-W)x||/||Wx|| on random x, averaged over seeds."""
import torch, math, json
from transformers import AutoModelForCausalLM
torch.manual_seed(0)
m = AutoModelForCausalLM.from_pretrained("gpt2")
Ws = [mod.weight.data.t().contiguous() for n, mod in m.named_modules() if type(mod).__name__ == "Conv1D"][:12]
SIG = lambda x: (0.26348 + 1.9650 * x - 1.1731 * x * x) / 25.0
T0, TREAD = 20.0, 250e-9
mu_f = lambda G: (-0.0155 * G.clamp(min=1e-3).log() + 0.0244).clamp(0.049, 0.1)
def drift(G, t, g, mean_only=False):
    gl = G.clamp(min=1e-3)
    mu = mu_f(G); sd = (-0.0125 * gl.log() - 0.0059).clamp(0.008, 0.045)
    nu = mu if mean_only else (mu + sd * torch.randn(G.shape, generator=g)).clamp(min=0)
    Gd = G * ((t + TREAD) / T0) ** (-nu)
    if not mean_only:
        qs = (0.0088 / gl.pow(0.65)).clamp(max=0.2)
        Gd = Gd + Gd * qs * math.sqrt(math.log((t + TREAD) / (2 * TREAD))) * torch.randn(G.shape, generator=g)
    return Gd.clamp(min=0)
def predistort(Gt, t):
    """find G0 with G0*(t/T0)^-mu(G0) = c*Gt, c chosen so max maps to 1 (bisection per element)."""
    f = lambda G0: G0 * ((t + TREAD) / T0) ** (-mu_f(G0))
    c = f(torch.tensor(1.0)).item()
    tgt = c * Gt; lo = torch.zeros_like(Gt); hi = torch.ones_like(Gt)
    for _ in range(40):
        mid = (lo + hi) / 2; go = f(mid) < tgt
        lo = torch.where(go, mid, lo); hi = torch.where(go, hi, mid)
    return (lo + hi) / 2
def deploy(W, t, seed, pre=False, t_pre=None, prog=True):
    g = torch.Generator().manual_seed(seed)
    wmax = W.abs().amax(1, keepdim=True)
    gs = []
    for G in ((W.clamp(min=0) / wmax), ((-W).clamp(min=0) / wmax)):
        if pre: G = predistort(G, t_pre)
        if prog: G = (G + SIG(G) * torch.randn(G.shape, generator=g)).clamp(min=0)
        gs.append(drift(G, t, g))
    return (gs[0] - gs[1]) * wmax
def comp(Wa, W, x, mode):
    if mode == "global": return Wa * (W @ x).abs().sum() / (Wa @ x).abs().sum()
    # per-column (per output row) scalar from probe, the stronger industrial baseline
    return Wa * ((W @ x).abs().sum(1, keepdim=True) / (Wa @ x).abs().sum(1, keepdim=True).clamp(min=1e-12))
res = {}
for t, tn in ((3600, "1h"), (86400, "1d"), (86400 * 30, "1mo"), (86400 * 365, "1y")):
    for prog in (False, True):
        acc = {}
        for li, W in enumerate(Ws):
            xp = torch.randn(W.shape[1], 64); xe = torch.randn(W.shape[1], 256)
            for seed in (1, 2):
                for name, kw, cm in (("glob", {}, "global"), ("col", {}, "col"),
                                     ("pre_col", dict(pre=True, t_pre=86400 * 30), "col"),
                                     ("pre_oracle_t_col", dict(pre=True, t_pre=t), "col")):
                    Wa = comp(deploy(W, t, seed, prog=prog, **kw), W, xp, cm)
                    e = ((Wa - W) @ xe).norm() / (W @ xe).norm()
                    acc.setdefault(name, []).append(e.item())
        r = {k: sum(v) / len(v) for k, v in acc.items()}
        res[f"{tn}_prog{int(prog)}"] = r; print(tn, "prog" if prog else "noprog", {k: round(v, 4) for k, v in r.items()}, flush=True)
json.dump(res, open("experiments/dev78/res78.json", "w"), indent=1)

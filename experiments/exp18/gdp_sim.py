"""Cost-matched comparison (Exp 18b, H6/H7), layer level.
Unit cell: PCM differential pair (g+, g-), conductances in units of gmax.
* Initial programming: aihwkit PCMLikeNoiseModel outcome (measured, after iterative programming).
* GDP refinement (IBM, arXiv 2305.16647): per iteration, B input vectors, MVM read with
  output read noise, digital gradient, one stochastic SET pulse per device on g+ or g-.
  Pulse step: aihwkit PCMPresetDevice (Nandakumar et al. 2020, measured): dw_min = 0.01 of a
  [0,2] range, i.e. 0.5% of gmax, cycle-to-cycle std 60% of the step.
* Cost: pulse passes (each = one pulse opportunity for every device) and MVM reads."""
import torch, math
SIG = lambda x, sc: sc * (0.26348 + 1.9650 * x - 1.1731 * x * x) / 25.0
STEP, STEP_STD = 0.005, 0.6
def init_program(W, Hm, sc, rb, fb, g):
    W = W.clone(); n = W.shape[0]; wmax = W.abs().amax(0)
    GP = torch.empty_like(W); GM = torch.empty_like(W)
    if fb:
        Hm = Hm.clone(); Hm += 1e-2 * Hm.diag().mean() * torch.eye(n, dtype=torch.double)
        Hi = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hm)), upper=True)
    for j in range(n):
        t = W[j].clamp(-wmax, wmax)
        gp = t.clamp(min=0) / wmax; gm = (-t).clamp(min=0) / wmax
        gp = (gp + SIG(gp, sc) * torch.randn(gp.shape, generator=g, dtype=torch.double)).clamp(min=0)
        gm = (gm + SIG(gm, sc) * torch.randn(gm.shape, generator=g, dtype=torch.double)).clamp(min=0)
        GP[j], GM[j] = gp, gm
        if fb:
            est = (gp - gm) * wmax + rb * wmax * torch.randn(W.shape[1], generator=g, dtype=torch.double)
            e = (est - W[j]) / Hi[j, j]
            W[j + 1:] += Hi[j, j + 1:, None] * e[None, :]
    return GP, GM, wmax
def gdp(GP, GM, wmax, Wt, iters, B, inputs, read_noise, lr, g):
    """inputs(B) -> (B, n) input batch; read_noise relative to max|output| per column"""
    GP, GM = GP.clone(), GM.clone(); Gt = Wt / wmax
    for it in range(iters):
        X = inputs(B)
        Y = X @ (GP - GM); Yt = X @ Gt
        Y = Y + read_noise * Yt.abs().amax(0) * torch.randn(Y.shape, generator=g, dtype=torch.double)
        grad = X.T @ (Y - Yt) / B                       # d/dG of 0.5||Y-Yt||^2/B
        d = -lr * grad / STEP                           # desired number of steps
        p = d.abs().clamp(max=1.0)
        fire = torch.rand(d.shape, generator=g, dtype=torch.double) < p
        step = STEP * (1 + STEP_STD * torch.randn(d.shape, generator=g, dtype=torch.double)).clamp(min=0)
        GP = torch.where(fire & (d > 0), (GP + step).clamp(max=1.2), GP)   # SET on g+ raises w
        GM = torch.where(fire & (d < 0), (GM + step).clamp(max=1.2), GM)   # SET on g- lowers w
    return GP, GM
def rel_err(GP, GM, wmax, Wt, X):
    return ((X @ ((GP - GM) * wmax - Wt)).pow(2).mean() / (X @ Wt).pow(2).mean()).item()

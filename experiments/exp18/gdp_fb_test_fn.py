import torch
from gdp_sim import *
def block_gdp_fb(W, Hm, K, iters, lr, rb, sc, g):
    n = W.shape[0]; wmax = W.abs().amax(0); Wt = W.clone()
    H = Hm.clone(); H += 1e-2 * H.diag().mean() * torch.eye(n, dtype=torch.double)
    Hi = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    GP = torch.zeros_like(W); GM = torch.zeros_like(W)
    bs = [list(range(i * n // K, (i + 1) * n // K)) for i in range(K)]
    for blk in bs:
        a, b = blk[0], blk[-1] + 1
        tgt = Wt[a:b].clamp(-wmax, wmax)
        gp = tgt.clamp(min=0) / wmax; gm = (-tgt).clamp(min=0) / wmax
        gp = (gp + SIG(gp, 1) * torch.randn(gp.shape, generator=g, dtype=torch.double)).clamp(min=0)
        gm = (gm + SIG(gm, 1) * torch.randn(gm.shape, generator=g, dtype=torch.double)).clamp(min=0)
        rnd = lambda B, k=b - a: sc * torch.randn(B, k, generator=g, dtype=torch.double)
        if iters: gp, gm = gdp(gp, gm, wmax, tgt, iters, 256, rnd, 0.01, lr, g)
        GP[a:b], GM[a:b] = gp, gm
        if b < n:
            est = (gp - gm) * wmax + rb * wmax * torch.randn(gp.shape, generator=g, dtype=torch.double)
            # block OBS update (GPTQ lazy batch form): W[b:] += Hi[a:b,b:]^T @ Hi[a:b,a:b]^-T ... use exact per-row sequential
            E = est - Wt[a:b]                                     # (k, out)
            Hb = Hi[a:b, a:b]                                      # upper triangular
            # sequential within block: error of row j propagates to later rows (in-block rows already fixed -> only to rows >= b)
            Z = torch.linalg.solve_triangular(Hb.T, E, upper=False) # Hb^T Z = E (OBS for a fixed block)
            Wt[b:] += Hi[a:b, b:].T @ Z
    return GP, GM, wmax

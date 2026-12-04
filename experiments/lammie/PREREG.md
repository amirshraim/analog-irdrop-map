# Pre-registration: does the per-projection AIMC sensitivity ranking survive PCM drift?

Written 2026-12-04, BEFORE any run. Target: Lammie et al., IEEE CAL 2026 (arXiv 2606.02672), Sec. IV / Fig. 3.
Their text states that drift and read noise "are expected to preserve the relative sensitivity ranking,
since they scale with the same weight magnitudes". This study tests that claim.

## Protocol (replicates theirs, aihwkit 1.2.0)
- One projection at a time converted to analog (AnalogLinear), all others FP32.
- Weight clipping 2.5 sigma (layer Gaussian), tiles 512x512, DAC/ADC 8-bit (inp_res = out_res = 1/254), out_noise 0.
- t = 0: additive Gaussian programming noise, sigma = 0.023 x g_max (relative to programmed range). No read noise.
- Drift: aihwkit PCMLikeNoiseModel drift (conductance-dependent nu) + accumulated 1/f read noise, on the SAME
  programmed devices (paired seeds), global drift compensation (GDC) on, at t = 1 day (86400 s) and 1 month (2.592e6 s).
- Metric: Delta_l = PPL_l(analog) - PPL(FP32) on WikiText-103 test, n = 10 seeds (GPT-2); n = 5 seeds (Qwen, compute).
- Token budget (deviation: their eval length is unstated): GPT-2 first 16 x 1024 tokens; Qwen first 8 x 1024 tokens.

## Decision rules (fixed now)
Replication of their t = 0 Fig. 3 (GPT-2): SUCCESS if top-1 = h.0.attn.c_proj AND >= 3 of their top-4
{h0.attn.c_proj, h1.mlp.c_fc, h2.mlp.c_fc, h0.mlp.c_proj} are in our top-4.

For each drift time t, compare ranking of mean Delta at t vs t = 0 (all projections):
- RANKING CHANGES if Spearman rho < 0.80 OR the top-4 set loses >= 2 members.
- RANKING PRESERVED if rho >= 0.90 AND top-4 keeps >= 3 members.
- Otherwise PARTIAL.
- Noise guard: a "change" only counts if rho(t0, t) is below the split-half reliability of the t = 0 ranking
  itself (seeds 0-4 vs 5-9) minus 0.05; otherwise reported as "within seed noise".
- Also reported: whether the analog/digital split changes under his threshold rule (Delta > 3 stays digital):
  number of projections that cross the threshold between t = 0 and t.

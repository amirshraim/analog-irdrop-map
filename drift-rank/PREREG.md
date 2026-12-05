# Pre-registration: does PCM drift change the AIMC sensitivity ranking of LLM projections?

Frozen 2026-12-04 (before any PCM-drift run). Written by Claude (lead researcher) for Amir Shraim.
Question asked by Corey Lammie (IBM Research Zurich), reply of 2026-12-04 to our email of 2026-12-02.

## Background
Lammie, IEEE CAL 2026 (arXiv 2606.02672), Sec. IV: per-projection sensitivity of GPT-2-small (49 projections,
one analog at a time, 2.5-sigma clip, 512x512 tiles, ~8-bit DAC/ADC, additive programming noise sigma_w = 0.023,
t = 0, WikiText-103 ppl, n = 10). p. 3 states, untested: drift and read noise "are expected to preserve the relative
sensitivity ranking, since they scale with the same weight magnitudes". p. 4 states drift "can invalidate a static
mapping within hours". Our 118-paper review (litreview/E_llm_analog.md) found no paper that tests this.

## Hypotheses
- H0 (Lammie's expectation): the ranking at t0 stays valid after drift with global drift compensation (GDC).
- H1: drift changes the ranking enough to change which projections a mapping keeps digital.

## Setup (fixed)
- Simulator: IBM aihwkit 1.2.0, TorchInferenceRPUConfig; PCMLikeNoiseModel (programming + drift + 1/f read noise,
  fits to measured PCM data, Nandakumar 2019 / Joshi 2020) + GlobalDriftCompensation; 2.5-sigma clip, 512x512 tiles,
  inp_res = out_res = 1/254, no extra output noise. One projection analog at a time, others FP32.
- Times after programming: 20 s (reference t0), 1 h, 1 day, 1 month, 1 year. Each noise realization is programmed
  once and read at all times (paired).
- Models: GPT-2-small (49 projections), Qwen2.5-0.5B (24 x 7 + head). Data: WikiText-103 test, 8 windows x 1024 tokens,
  same windows everywhere (paired). Realizations: 10 for GPT-2, 5 for Qwen (compute limit, CPU only).
- Delta_l(t) = mean_r PPL_analog(l, r, t) - PPL_digital.

## Validation gates (simulator; must pass before results are reported)
- V1 (reproduce Lammie, additive noise, t = 0): block-0 attention output is rank 1; Delta(b0 attn c_proj) within a factor
  2 of 33.1; the paper's 4 named top projections (b0 attn c_proj, b1 c_fc, b2 c_fc, b0 mlp c_proj) all in our top 6;
  >= 30 of 49 projections below Delta = 3 (paper: 40). Different token sample, so exact values are not expected.
- V2 (device model): sampled conductances from our pipeline match the aihwkit PCM equations (programming sigma,
  drift nu mean/std, read-noise sigma) within 5% at 5 conductance levels; GDC removes the mean drift (|median
  output scale - 1| < 2% at 1 month).

## Primary metrics (t vs t0 = 20 s, PCM model)
- M1 Spearman rho of the 49 (or 169) Delta values; 95% CI by bootstrap over realizations (1000 resamples).
- M2 top-k set agreement: top-4 identical? Jaccard of top-9 (paper: 9 of 49 above Delta = 3).
- M3 mapping regret (only if top-9 sets differ at 1 day or 1 month): run the model with all projections analog except
  the digital set D; regret = [PPL(D_t0) - PPL(D_t)] / [PPL(D_t) - PPL_digital], 5 realizations.

## Decision gates (frozen)
- STABLE (H0 confirmed) if at BOTH 1 day and 1 month: rho >= 0.90 with lower CI >= 0.80, top-4 identical,
  top-9 Jaccard >= 0.8.
- CHANGES (H1, paper-worthy) if at 1 day OR 1 month: upper CI of rho < 0.80, OR >= 2 of the top-4 replaced,
  AND M3 regret >= 10% with CI excluding 0.
- Otherwise PARTIAL: reported as such, no claim of change.
- Same gates applied separately to Qwen2.5-0.5B. Secondary (not gated): Lammie-additive vs PCM ranking at t0
  (noise-model dependence, his p. 4 "future work"), and the ranking of the noise-only part
  Delta - Delta_clip (clipping error is time-invariant and could make ranks look stable).

## Honesty rules
Gates are not changed after results. Every run is logged with its script and seed. If the result is STABLE,
we report it to Corey as a confirmation (still useful: he said he had not checked).

## Amendment 1 (2026-12-04 ~17:30 UTC, BEFORE any PCM-drift result was seen)
- V1 outcome: PARTIAL. Block-0 attention output reproduces (Delta 41.4 vs 33.1, rank 1), but the paper's second tier
  (b1/b2 c_fc, b0 mlp c_proj: 11.8-14.0) does NOT reproduce (we get 0.4-3.4) under any of 9 tested readings of the
  under-specified setup (out_noise 0/0.06, noise/bound management, DAC/ADC resolution, noise relative to clipped or
  unclipped range, 2x noise). Weight noise alone cannot produce the tier-2 values, so his runs likely include an
  activation-side setting not stated in the letter. Decision: the gate is NOT relaxed; we report V1 as partial, run the
  pre-registered time study on our fully specified config (the time comparison is internal: same config at all
  times), and ask Corey for his exact rpu_config to rerun on it.
- Compute (CPU only): Qwen2.5-0.5B uses 5 realizations, 4 windows x 1024 tokens, times {20 s, 1 day, 1 month}
  (the gated times). GPT-2 unchanged (10 realizations, 8 windows, 5 times).
- Robustness (added, not gated): GPT-2 rerun with aihwkit default output noise (0.06) to check that conclusions do not
  depend on the IO configuration.

## Amendment 2 (2026-12-05): bug found, all PCM results so far INVALID and rerun (protocol 5.7)
- Bug: aihwkit's default `mapping.weight_scaling_omega = 0` stores raw weights in the tile, so the 8-bit ADC sees
  outputs whose size depends on the model's weight magnitude (Qwen weights are ~6x smaller than GPT-2's). With drift,
  outputs shrink before the ADC and the GDC read-out (mean |output| for one-hot inputs) collapses into ADC rounding:
  on Qwen L4 gate_proj the GDC factor became 25x at 1 day (relative error 28, not a physical effect of PCM).
- Fix: `weight_scaling_omega = 1.0` (each tile's max |w| mapped to the full range, standard aihwkit practice).
  After the fix: L4 gate_proj relative error 0.07 (20 s) -> 0.10 (1 day), GDC scale 1.00.
- Consequence: the GPT-2 drift results and mapping regret reported on 2026-12-04 and the partial Qwen run are withdrawn
  (moved to `invalid_omega0/`). Both are rerun with the fix. Gates, metrics, models, times and budgets unchanged.
- V1 with the fix: b0 attn c_proj Delta = 29.7 (paper 33.1); tier 2 still not reproduced (0.5-0.7).

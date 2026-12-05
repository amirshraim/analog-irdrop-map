# Does PCM drift change the AIMC sensitivity ranking of LLM projections?

Answer to Corey Lammie (IBM Research Zurich, email 2026-12-04) on arXiv 2606.02672 (IEEE CAL 2026), p. 3: drift and read
noise "are expected to preserve the relative sensitivity ranking". Pre-registration `PREREG.md` (frozen commit 95d611d;
amendment 1 b3024c0; amendment 2 5c64d8b = bug fix, before the valid runs). Code: analog-irdrop-map, branch
`claude/project-thread-acp9yd`, folder `drift-rank/` (draft PR #18).

## Verdict
**STABLE for both models (pre-registered gate met).** Corey's expectation holds for GPT-2 and Qwen2.5-0.5B under
IBM's PCM statistical model with global drift compensation, from 20 s to 1 month (GPT-2 also to 1 year).
One new effect: **sensitivity concentrates over time**. The most sensitive projection degrades fastest, so the static
mapping stays correct but the price of putting that projection on analog grows.

## Setup
aihwkit 1.2.0 (TorchInferenceRPUConfig); PCMLikeNoiseModel (programming noise, conductance drift, 1/f read noise;
fits to measured PCM) + GlobalDriftCompensation; per-tile weight scaling (omega = 1); 2.5-sigma clip; 512x512 tiles;
8-bit DAC/ADC; no extra output noise. One projection analog at a time, the rest FP32. WikiText-103 test, 1024-token
windows (GPT-2: 8 windows, 10 realizations; Qwen: 4 windows, 5 realizations). Each realization programmed once and
read at all times (paired). Device model matches its equations within 1%; GDC restores the output scale (1.0004 at 1 month).

## Results (vs 20 s after programming)
| model | time | Spearman rho [95% CI] | top-4 same | top-9 Jaccard |
|---|---|---|---|---|
| GPT-2 (49 proj.) | 1 day | 0.967 [0.935, 0.976] | 4/4 | 0.80 |
| GPT-2 | 1 month | 0.936 [0.904, 0.957] | 4/4 | 0.80 |
| GPT-2 | 1 year | 0.916 [0.892, 0.929] | 4/4 | 0.80 |
| GPT-2 without LM head (48) | 1 month | 0.932 [0.898, 0.955] | 3/4 | 0.64 |
| Qwen2.5-0.5B (168 proj.) | 1 day | 0.982 [0.959, 0.982] | 4/4 | 0.80 |
| Qwen2.5-0.5B | 1 month | 0.976 [0.951, 0.976] | 4/4 | 0.80 |

- Mapping regret (GPT-2; top 9 digital, 40 analog): choosing the digital set from the 20 s ranking instead of the
  ranking at deployment time costs +3.2% [-0.3%, 7.5%] at 1 day and +1.8% [-5.7%, 10.3%] at 1 month: not significant.
- Concentration (in our simulation; one-at-a-time Delta is not additive, so "share of the summed Delta" is a descriptive
  index, not a budget): Qwen layer-2 down_proj Delta 13.9 -> 50.9 at 1 month, share 42% [32, 49] -> 71% [59, 77]
  (bootstrap 95% CI over realizations; median-based share 43% -> 70%, so not one outlier realization; per-realization
  Delta at 1 month ranges 25-86). GPT-2 block-0 attention output 26.5 -> 47.2, share 64% [61, 66] -> 71% [65, 75]:
  a weaker effect, CIs overlap.
- Qwen's profile has the same shape as GPT-2's: one early-block outlier (L2 down_proj, the layer that creates the
  known massive activations), then output-facing projections (L23 down_proj, L23 o_proj) and L3 down_proj.
- Noise model matters more than time. Under the PCM model the analog GPT-2 LM head is catastrophic at all times
  (Delta ~1e6; letter: 6.4). The final-LN output has an outlier channel (|x| ~ 200-290), so per-token abs-max DAC
  scaling crushes the other channels. The letter's second tier (b1/b2 FFN up, b0 FFN down, 11.8-14.0) does not
  reproduce from the stated setup (we get 0.5-0.7; 9 IO/noise readings tried); block-0 attention output does (29.7 vs 33.1).

## Errors found and fixed (logged, protocol 5.7)
1. aihwkit default `weight_scaling_omega = 0` left raw weights in the tile; after drift the GDC read-out collapsed into
   ADC rounding (Qwen L4 gate_proj GDC factor 25x at 1 day). Our first GPT-2 result ("ranking changes, regret 52%")
   came from this and was withdrawn (archived in `invalid_omega0/`).
2. A mapping-script argument bug (5 instead of 8 windows) was caught before use; rerun.

## Limitations (hostile self-review)
1. One device model (aihwkit PCM statistics, IBM fits to measured devices). Not tested: ReRAM, temperature, RTN or
   correlated 1/f read noise, refresh. The protocol asks for two device models; this is not met.
2. Small evaluation budget (CPU): 4k-8k tokens, 5-10 realizations; Qwen not run at 1 h / 1 year.
3. Qwen LM head (151936 x 896, tied) not evaluated (out of memory); Qwen mapping regret not run (memory). The only
   top-9 difference is in slot 9 (Delta < 0.5), so a large regret is unlikely but not measured.
4. Mapping regret is measured in a regime where the model is unusable (40 projections analog, PPL ~300-500).
5. Only partial reproduction of the letter's t = 0 profile; our verdict is for our fully specified configuration.
6. Value: this confirms an author's hypothesis. It is useful for him and a good first contact, but by our protocol's
   Stage 0 it is not paper-level on its own. The concentration effect is the only new, reportable observation.

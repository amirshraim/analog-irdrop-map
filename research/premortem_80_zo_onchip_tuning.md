# Idea 80: an analog chip tunes its own digital parameters with forward passes only (zeroth-order)

**Idea.** Inference-only analog chips have no backward path. MeZO-style zeroth-order (ZO) tuning of the
digital parameters (LayerNorm gains/biases) needs only forward passes, so the chip could compensate its own
persistent errors (programming + drift) against the task loss, with no host-side replica and no read-back.

**Prior art (checked 2026-12-02).** MeZO (Malladi 2023), on-device ZO (2511.11362: digital H100, no analog
noise), ZO as inference workload (2605.28760: GPUs). Perturbative hardware training: MGD (NIST, McCaughan et al.,
2501.15403, 2025) is a general hardware-compatible perturbative method. Chip-in-the-loop tuning of
norm/last-layer params: AdaBS (Joshi 2020), Yao 2020 (Nature) hybrid training. Novelty would be the
combination (ZO + digital-only params + analog LLM chip errors) -> at risk of "incremental".

**Gate 1 (SNR, pre-registered):** corr(ZO projected gradient with fresh read noise sr=0.5%, exact) >= 0.7.
Result (experiments/dev80/zo_snr.py, res80.json; GPT-2, 16x128 tokens, eps 1e-3): sr 0 -> 1.00,
0.25% -> 0.89, **0.5% -> 0.73 (PASS, narrowly)**, 1% -> 0.14.

**Gate 2 (importance upper bound, exact gradient, plain GPT-2, 1 day PCM):** pre-registered metric
fair_gap_closed = (colcal - tuned)/(colcal - digital_ln_tuned) >= 50%.
Result (ub_ln.py, res80_ub.json, 2 seeds): digital 49.8, digital LN-tuned 39.5 (domain adaptation),
GDC 68.9/70.0, per-column affine cal 61.2/61.9, cal + LN tuning 44.9/45.1 -> fair_gap_closed **0.75 (PASS)**.
Honest caveat: in ratio terms the gap goes from 22.8% (61.2/49.8) to 13.8% (44.9/39.5), only a 39%
reduction; much of the absolute gain is domain adaptation, which is multiplicative in ppl. So for run 2 the
gate uses the ratio metric.

**Gate 3 (pre-registered before run):** same test on the HWA-distilled GPT-2 (what real deployments use):
G0 = colcal/digital - 1, G1 = tuned/digital_tuned - 1; PASS if G1 <= 0.5 G0 and G0 >= 3%.

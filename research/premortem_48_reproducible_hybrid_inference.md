# Pre-mortem, candidate 48: reproducible (deterministic) LLM inference on analog+digital hybrids (2026-12-01)

**Idea.** Industry now treats LLM output reproducibility as a requirement (finance, medicine,
law, RL training-inference mismatch): batch-invariant kernels, LLM-42 (arXiv 2601.17768,
verify-rollback), HEAL (2606.21023), exact-integer inference (2611.13730). Analog hardware is
non-deterministic by physics (fresh read noise on every MVM). Can an algorithm make a hybrid
analog+digital system give the same answer every time?

**Prior art (last 12 months first).** Nothing on reproducibility for analog/hybrid hardware.
Closest: RACE-AIMC (2609.03149) defers low-margin inputs to a fallback for *accuracy* (CIFAR-10);
LLM-42 does fast-path + verify for *digital* determinism. Replicability theory (Impagliazzo et
al., STOC 2022: randomized rounding with shared randomness) has not been applied to hardware.

## Q1, dev check (allowed: quantifies Q1 only). `experiments/dev48/`
GPT-2 small, all linear layers + LM head "analog": static programming noise sp (relative to
column max |w|) and fresh per-MVM read noise sr (relative to max|w| x ||x||), greedy decoding,
16 prompts x 40 tokens, two runs per chip.

| sp | sr | sequences identical, run to run (same chip) | identical to digital |
|---|---|---|---|
| 0 | 0.5% | 0/16 (median first divergence: token 1) | 0/16 |
| 0 | 1% | 0/16 | 0/16 |
| 2% | 0 | 16/16 | 0/16 |
| 2% | 0.5% | 1/16 | 0/16 |

Run-to-run noise of the top-2 logit gap (same context, 6 reads): 0.19 / 0.39 / 1.02 at
sr = 0.1% / 0.2% / 0.5%. Digital top-2 gaps: 6% of tokens < 0.1, 42% < 1.0.

**Q1 verdict: real and large in simulation.** At realistic read noise, essentially no
sequence is reproducible.

## Q2 / feasibility of an algorithmic fix (first principles)
* Any deterministic decision taken from a noisy estimate flips when the estimate sits near a
  decision boundary, so exact determinism is impossible without a noise-free recompute.
* **Noise-free recompute** means a full digital forward pass (hidden states are noisy too).
  That needs digital weights in memory, which removes the reason to use analog.
* **Averaging n reads** cuts the noise by √n. That costs n x energy, which is the trivial
  baseline.
* **Replicable rounding with a shared random offset** (the cross-field transfer). It makes the
  per-token flip probability about σ/w, whatever the margin. With σ_gap ≈ 1 at sr = 0.5%, a
  99%-identical 40-token sequence needs w ≈ 4000σ: a grid far coarser than the logits
  themselves. **Fails numerically.**
* Doing the rounding at every ADC instead: thousands of values per layer each flip with
  probability σ/LSB, and the flips propagate. No margin left at realistic noise.

## Q4 / importance
* No analog LLM product yet serves the regulated domains that demand reproducibility.
* The adopter is therefore speculative today.
* The only robust outcome is a negative characterisation ("analog LLM decoding is not
  reproducible; the cost floor is n x reads"). That is useful, but a short note, not an
  algorithm.

**Decision: FAIL (Q2 feasibility, Q4).**
**Seed kept (F4):** run-to-run non-reproducibility of analog LLM decoding at 0.1-0.5% read
noise, with numbers above. It may serve as a discussion point or a short measurement note later.

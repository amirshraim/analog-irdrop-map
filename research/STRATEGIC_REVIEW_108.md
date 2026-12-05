# Strategic review after 108 ideas (2026-12-03, 04:00 UTC, advisor mode)

## What we now know (each point backed by a ledger row)
1. **The analog-digital gap on PCM/RRAM inference is a static, zero-mean, per-chip weight error** (META_review_73_83). Only four levers act on it: reprogramming (write-verify / GDP), digital compute, hardware-aware training, and redundancy. Industry already uses all four.
2. **Industry programming is already close to the physical floor.**
   - Write-verify leaves an error uniform inside the verify band, with no structure (NeuRRAM, 559k measured cells, row 98).
   - IBM GDP gets within about 1.1x of the periphery floor: ADC, output noise and IR-drop (row 108, faithful re-implementation).
   - So no programming algorithm can give a large error win. The only remaining room is speed, about 5-10x on half the layers, which is not enough.
3. **Public measured data shows no overlooked behavior** (rows 97-103, 8 sources).
4. **Every obvious workload port is published**: RAG, SSMs, LoRA, ViT, MoE, speculative decoding and diffusion (rows 56, 86-89, 104-107).
5. **What we do NOT know** is long-time-scale behavior on large arrays: drift, relaxation, read noise across thousands of reads, and temperature. That is exactly what the three lab data requests ask for.

## Where a genuinely open, important gap could still be
- **(A) The periphery floor itself.** After GDP, the remaining error is set by the ADC, output noise and IR-drop, not by device programming.
  - The real-activation floor depends strongly on how the ADC/input ranges match LLM activation statistics: 21.6% vs 5.8% on the same layer in our harness, depending only on range calibration.
  - However, range learning is heavily covered (IBM HWA input/output range learning, AFM), and IR-drop is our paper 1 (line 2 must differ). Low novelty.
- **(B) Interaction between GDP and the deployment periphery.** In row 108, random-input GDP degraded real-activation error on outlier-heavy layers (GPT-2 h0.mlp.c_proj 62% -> 92%). If real, the industry's flagship programming method silently hurts LLM layers with outlier activations. That would be a finding IBM would act on.
  - Most likely explanation: GDP ran with the random-input ADC range but was deployed with the real-data range, so it compensated the wrong nonlinear regime. That is an artifact of our setup.
- **(C) Time-domain behavior from lab data.** This is the highest expected value, but it is blocked until a reply arrives.

## Decision
Run the cheapest decisive test of (B) first (check_std_deployrange_*.jsonl): rerun standard GDP on the two degrading layers with the deployment ADC range during programming.
- If the degradation disappears, (B) is an artifact. Close it and log it.
- If it persists, at least 1.5x worse than GDP's start on real activations at 500 iterations, pre-register a full study:
  - how often this happens across LLM layers (GPT-2, Qwen, Llama-class);
  - its cause;
  - the fix (activation-aware GDP was stable in row 108).

Gate for (B) to become paper 2: the degradation occurs on at least 20% of layers of at least 2 modern LLMs with the deployment-range setup, and the fix restores at least 2x lower real-activation error on those layers at equal programming cost.

Meanwhile (C) stays first priority the moment any lab data arrives.

# Pre-mortem, candidate 49: activation-aware error-feedback programming (2026-12-01)

**Idea (cross-field transfer + first principles).** Programming an analog weight leaves a
*static* error that the digital controller can read back. Today each device is programmed
independently: write-verify until it sits within a tolerance.

But the layer's output error depends on the *correlations* of the inputs it will see. Once
device j is programmed and its error is known, the targets of the not-yet-programmed devices in
the same column can be shifted to cancel that error in the directions the real inputs occupy.
This uses the optimal-brain-surgeon / GPTQ update, with programming error in place of rounding
error. It is a pure algorithm on the digital side of an analog+digital system: no new hardware,
and no inference-time cost.

## Prior art (last 12 months first; searched 2026-12-01)
* **IDPEA** (Wang et al., Adv. Intell. Syst., 24 Nov 2026, 10.1002/aisy.70630). It uses
  second-order (WoodFisher) *importance* to give each weight its own write-verify tolerance,
  for 4.7-5x faster deployment. That is **diagonal** importance allocation, with no
  compensation between weights. Closest work; complementary.
* **HARP / HD-PV** (arXiv 2604.12420, Apr 2026): Hadamard-encoded verify reads. A better
  measurement, not compensation.
* **Fast and accurate weight loading for analog crossbars** (engrXiv 10.31224/8879, 23 Nov
  2026): disturbance compensation and Kalman repair at the *cell* level. No network or input
  statistics.
* **IBM gradient-descent programming** (2305.16647): minimises the MVM error with *synthetic
  random* inputs, i.e. isotropic. With isotropic inputs, error feedback can gain nothing, so
  GDP cannot exploit activation correlations by construction.
* **Mackin et al. 2022** (split a weight across devices); **Karfakis & Gupta 2611.08693**
  (rotations); **Science 2024** (residual programming across arrays): different mechanisms.
* GPTQ / OBS for *quantization*: well known (2022+); not applied to analog programming error
  in anything found.

**Risk.** Weight deployment is very active (three papers in Nov 2026), and IDPEA's group is one
step away. Speed matters.

## Q1, dev check (`experiments/dev48/dev49.py`)
* Setup: GPT-2 small, layers 0/5/11, programming noise σ = 2% of column max |w|.
  Calibration on 2048 tokens; error measured on 2048 *held-out* tokens; 3 seeds.
* Result: feedback cuts relative layer-output MSE by **1.5x to 6.7x** (median about 2.8x).
* With a random rotation of the inputs (rotation-style methods): **1.7x to 9.1x**. It
  composes with rotations instead of being replaced by them.
* A first run had a sign error and showed feedback 3x *worse*. It was found and fixed (GPTQ:
  W -= (w-q)/d · Hinv). The fixed numbers are the ones above.

## Q2, simpler fix?
Tighter write-verify also reduces the error, but it costs deployment time (IDPEA's whole
motivation). Feedback is a free substitute or complement: for the same output error, each
device can use a looser tolerance, so fewer verify cycles.

## Q3, novel?
Not found in analog programming, including the Nov 2026 papers. Partly a transfer of a famous
method, so the contribution must be more than "GPTQ on analog":
* read-back noise in the error estimate;
* conductance range limits;
* ordering under the array's programming constraints;
* the deployment-time trade-off;
* validation against measured programming statistics.

## Q4, a result worth a main-track paper
On LLMs, at measured PCM/RRAM programming statistics, error-feedback programming either
1. reaches the accuracy of strict write-verify with ≥3x fewer verify cycles, or
2. cuts the perplexity gap to digital by ≥2x at equal deployment time,

and composes with rotations and with IDPEA.

## Decision: CONDITIONAL PASS (first candidate to pass since the new bar)
Remaining dev checks before pre-registering Exp 18:
1. Realised values known only through noisy read-back.
2. Conductance range clipping of the shifted targets.
3. End-to-end GPT-2 perplexity: all layers programmed naive vs feedback.
4. A measured programming-error statistic as the noise model (IBM GDP Zenodo 12621438;
   aihwkit PCM).

## Dev checks 1-4 (2026-12-01, `experiments/dev48/dev49b-e.py`)
Setup: GPT-2 small, all 48 linear layers programmed. Calibration: 4096 tokens; evaluation: 8192
disjoint tokens.

**Checks 1-3, simplified noise (uniform σ = 2% of column max).**
| programming | perplexity (digital 43.4) |
|---|---|
| naive | 60.6 / 97.0 |
| feedback, exact read-back | 45.3 / 46.1 |
| feedback, 1% read-back noise | 46.5 / 49.5 |

Clipping the shifted targets to ±wmax changes nothing.

**Check 4, measured IBM PCM programming-noise model** (aihwkit PCMLikeNoiseModel polynomial,
single differential pair, gmax 25 µS; verified from the aihwkit source). Perplexity alone is
too noisy here: on this text the naive model is sometimes *below* digital. The primary metric
is therefore KL(digital ‖ analog) per token, plus top-1 agreement with digital. Three seeds,
16 x 512 tokens.
| noise scale | programming | KL | top-1 agreement |
|---|---|---|---|
| 1x (measured) | naive | 0.115 / 0.094 / 0.099 | 0.806 / 0.811 / 0.801 |
| 1x | feedback, exact read-back | 0.039 / 0.044 / 0.038 | 0.885 / 0.881 / 0.878 |
| 1x | feedback, 1% gmax read-back noise | 0.070 / 0.066 / 0.066 | 0.840 / 0.854 / 0.847 |
| 2x (looser verify) | naive | 0.520 / 0.495 / 0.501 | 0.606 / 0.609 / 0.601 |
| 2x | feedback, exact | 0.218 / 0.231 / 0.224 | 0.745 / 0.737 / 0.743 |
| 2x | feedback, 1% read-back | 0.387 / 0.282 / 0.291 | 0.678 / 0.704 / 0.704 |

**Reading.**
* At measured PCM noise, feedback cuts KL **2.5x** with exact read-back and **1.5x** with 1%
  read-back noise. The gain is consistent across all seeds.
* Read-back precision is the main limiter. This makes the read-back budget (averaging,
  Hadamard verify as in HARP) a central part of the method.
* The deployment-time claim is NOT yet supported: feedback at 2x looser noise (KL 0.22) does
  not reach naive at 1x (0.10).

## Decision after dev checks: PASS → Exp 18 (pre-registration below)

# Exp 18 pre-registration (written before any confirmatory run)
**Models.**
* GPT-2 small (124 M).
* Qwen2.5-0.5B (a modern LLM; feasible on 4 CPUs).

**Data.**
* Calibration: WikiText-2 train, 128 x 512 tokens.
* Evaluation: WikiText-2 test, 32 x 512 tokens.
* Cross-domain check: calibrate on Shakespeare, evaluate on WikiText.

**Noise.**
* Programming: aihwkit PCM programming model (measured), scales 1x and 2x.
* Read-back noise: 0, 0.5% and 1% of gmax, with k-read averaging (k = 1, 4).
* Read noise and drift at evaluation are exploratory only.

**Methods.**
* Naive independent programming.
* Feedback (ours).
* Random-Hadamard rotation alone, and rotation + feedback.
* Diagonal-importance allocation in the style of IDPEA (equal mean tolerance), alone and
  combined with feedback.

**Seeds.** 3 per configuration.

**Primary metric:** KL(digital ‖ analog) per token. Secondary: top-1 agreement, perplexity.

**Hypotheses (each must hold on both models, in every seed, unless stated).**
* **H1.** 1x noise, exact read-back: feedback reduces KL by ≥ 2x vs naive.
* **H2.** 1x noise, 1% read-back noise with k = 4 averaging: KL reduced by ≥ 1.5x.
* **H3.** Rotation + feedback beats rotation alone by ≥ 1.5x in KL (composability with
  2611.08693-style rotations).
* **H4.** Cross-domain calibration keeps ≥ 70% of the in-domain KL reduction.
* **H5 (deployment time).** Feedback at 1.5x noise reaches KL ≤ naive at 1x, i.e. a looser
  write-verify tolerance at equal quality. Dev data suggest this may fail at 2x; 1.5x is the
  pre-registered test.

Failed hypotheses stay in the report.

# Exp 18b pre-registration (addendum, 2026-12-01 18:50 UTC, before any 18b run)
These are reviewer concerns raised after Exp 18 started. Exp 18 continues unchanged.

**Prior-art re-check, including patents.**
* IBM's gradient-descent programming (GDP, arXiv 2305.16647) is patented: US 12,254,222 B2
  (2025).
* Read in full, the GDP paper says that with 500 iterations "the programming error
  eventually vanishes" and only the nonlinearity floor remains.
* IBM *deliberately* uses random inputs, because "using specific data for programming would
  incur additional memory requirements".
* **Consequence.** Given enough iterations, the programming error can already be driven to the
  floor. Our method can only win on **cost**: fewer programming / verify operations for the
  same output quality. That becomes the headline, as the reviewer asked.
* Unchanged: no paper or patent found that compensates known programming errors through the
  input-correlation (Hessian) structure. The scanned patent PDF could not be text-searched,
  and its claims are still to be read by eye.

**Exp 18b design.**
1. **Cost model.** Count row-write operations and read operations. Use a PCM partial-pulse
   update model: each update applies Δg with multiplicative and additive noise (aihwkit
   PCM-like) and iterative write-verify per device.
2. **Baselines, at equal cost:**
   * iterative write-verify with k cycles;
   * GDP with random inputs;
   * GDP with real calibration inputs (the strongest baseline);
   * our feedback, with 1 pass or with k-cycle write-verify per device, plus read-backs.
3. **Downstream accuracy:** LAMBADA last-word accuracy (GPT-2, Qwen2.5-0.5B), alongside KL.
4. **Erosion over time:** PCM read noise and drift with global drift compensation at t = 1 h,
   1 day and 1 month (aihwkit PCM drift and read-noise formulas).
5. **Larger model:** Qwen2.5-1.5B, KL on 16 x 512 tokens, best and naive configurations only.

**Hypotheses.**
* **H6 (headline).** At an equal budget of ≤ 1 programming pass + 1 read per device, feedback
  has ≥ 2x lower KL than both GDP variants at the same budget.
* **H7.** GDP-random needs ≥ 5x the feedback budget to match feedback's KL.
* **H8.** After 1 day of drift with GDC, feedback keeps ≥ 50% of its t = 0 KL reduction.
* **H9.** LAMBADA accuracy loss vs digital is ≥ 2x smaller with feedback (1x noise, exact
  read-back), on both models.

**If H6 or H7 fails, the candidate fails Q2** (IBM's GDP already solves the problem at
acceptable cost), and the loop moves to idea 50.

# Kill-gate result (2026-12-01 ~19:20 UTC): FAIL, idea dropped
Amir's bar: only great work. Kill gate, set before the test: if IBM's GDP matches our one-pass
quality for less than 5x our programming cost, drop the idea.

**Test.** `experiments/exp18/gdp_test.py` (output in `gdp_test_out.jsonl`).
* Three GPT-2 layers. Real activations: 8192 calibration tokens, 4096 disjoint evaluation
  tokens.
* Initial state: measured PCM programming noise.
* GDP: one stochastic SET pulse per device per iteration, with the measured PCM pulse model
  (aihwkit PCMPresetDevice), batch 256, 1% output read noise.

| layer | naive | feedback (exact / 0.5% read-back) | GDP-random, best lr: 10 / 30 / 100 iterations |
|---|---|---|---|
| h5.attn.c_proj | 0.0170 | 0.0043 / 0.0048 | 0.0057 / 0.0017 / 0.0014 |
| h5.mlp.c_fc | 0.0034 | 0.0010 / 0.0011 | 0.0012 / 0.0003 / 0.0003 |
| h11.mlp.c_proj | 0.0111 | 0.0011 / 0.0017 | 0.0060 / 0.0042 / 0.0037 |

**Reading.**
* GDP with *random* inputs matches our one-pass result after about 10-30 extra pulse passes in
  two of three layers, and then goes *below* it (its floor is lower).
* In the third layer our result stays better than GDP's floor.
* The saving is about 10-30 pulse passes on top of the initial iterative programming. That is
  at best about a 2x faster deployment, not ≥ 5x, and the final quality is not better.
* My GDP with *real* inputs was unstable (outlier activations, untuned step size). This does
  not change the verdict, because GDP-random is already enough.

**Decision.** Useful but not great. FAIL under Amir's bar; the idea is dropped. Exp 18 was
stopped before any confirmatory result; no H1-H9 outcome is claimed.

## 49c pre-registration (2026-12-01 21:15 UTC, written BEFORE running)

New hypothesis from 49b (not a re-tune of 49b): the win of block GDP + error feedback over IBM GDP grows with
activation anisotropy (outlier channels). In 49b the gain was 4.9x on the outlier-heavy last GPT-2 MLP, 2.5-2.8x elsewhere.
Modern LLMs (Qwen2.5) have stronger outliers than GPT-2, so the win should be larger there.
Test (experiments/exp18/gdp_fb_qwen.py): Qwen2.5-0.5B, 15 layers (blocks 0, 6, 12, 18, 23 x q_proj, o_proj, down_proj),
real WikiText-2 activations (calibration 8192 tokens, disjoint evaluation 4096 tokens), PCM programming noise, 0.5% read-back noise.
Baselines (best over lr and iterations <= 300): GDP with random inputs (IBM), and GDP with REAL activations (obvious activation-aware GDP).
Ours: block GDP + error feedback, K=32 blocks, 30 iterations per block, lr 2.0.
Kill gate: median error ratio (best baseline / ours) >= 3x over the 15 layers, AND >= 2x on at least 12 of 15.
Report Spearman correlation of the ratio with anisotropy (max/median channel RMS of the inputs). If the gate fails, 49 is closed for good.

### 49c result (2026-12-01 21:46 UTC): FAIL, idea 49 closed
Qwen2.5-0.5B, 15 layers (experiments/exp18/gdp_fb_qwen_out.jsonl). Ratio best-GDP / ours: median 2.42 (gate 3), >= 2x on 11 of 15 (gate 12).
Range 0.59x (layer 0 q_proj, ours worse) to 12.6x (layer 23 down_proj, anisotropy 98). Spearman(ratio, anisotropy) = 0.20: the anisotropy
hypothesis is not supported except for the single extreme layer. GDP with real activations was worse than GDP with random inputs on 14 of 15 layers.

### Caveat found later (idea 70 diagnosis, 2026-12-02 00:45 UTC, experiments/exp18/diag_gdp.py)
Our simulated GDP stalls/diverges because it applies SET pulses only: the common mode min(g+, g-) grows from 0.02 to 0.4-0.7 of gmax
over 300 iterations and 0.2-1.7% of devices saturate (GPT-2 h11.mlp.c_proj). Real IBM GDP deployments handle this with RESET/refresh,
so our GDP baseline is weaker than IBM's real method at high iteration counts. The 49b/49c ratios used the best over iterations 30/100/300,
which limits but does not remove this bias. This makes the closed verdict on 49 safer, not weaker.

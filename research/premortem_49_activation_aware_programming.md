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

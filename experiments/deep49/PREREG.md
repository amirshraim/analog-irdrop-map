# Deep study of idea 49 vs faithful IBM GDP: validation and pre-registration (2026-12-02, 22:15 UTC)

## 1. Faithful GDP re-implementation (gdp_real.py)
The implementation follows Buechel et al. (IEDM 2022, arXiv 2305.16647, Fig. 1c pseudo-code):
- amplitude-based PCM writes: every write gives a fresh cycle-to-cycle draw, and each device has its own persistent transfer curve;
- an accumulator A with rewrite threshold delta;
- batched random-input on-chip MVMs, B = 512;
- 1 or 2 devices per polarity (Fig. 7);
- MVM non-idealities that set a nonlinear-error floor: 8-bit PWM inputs, IR-drop-like compression, output noise, and a finite-bit ADC.

The baseline is the iterative read-and-verify algorithm (Papandreou 2011).

### Validation against published numbers
The sim uses 256x256 cores and the HERMES-like setting `sig_w=0.02, sig_rd=0.02, q_rd=1/32` (validate.py, sweep2.py, twodev.py).

| Quantity | Paper | Our sim |
|---|---|---|
| 1 device/polarity, total MVM error, iterative | 7.56% | 7.63% |
| 1 device/polarity, total MVM error, GDP | 6.14% | 5.72-5.94% |
| Ratio iterative/GDP | 1.23 | 1.29-1.33 |
| 2 devices/polarity, GDP at 500 iterations | "reaches the noise floor given by the nonlinear error" | total 4.72% vs nonlinear floor 4.18% |

GDP beats iterative only in the regime the paper describes: single-device reads are imprecise. With precise reads and large write noise (first parameter set), iterative wins. That regime is not the paper's.

These two quantitative points were used to set two noise parameters, so this is a calibration that agrees with the paper's qualitative claims. It is not an independent validation.

## 2. Consequence for the gate (decided BEFORE any idea-49 run on this sim)
Real 2-device GDP at 500 iterations is within 1.13x of the irreducible nonlinear floor (ADC, output noise, IR drop). No programming method can make the total MVM error 3x lower than real GDP's best. The old gate ("3x lower layer error than GDP") was only reachable because our old GDP simulation was weak.

The 3x bar is kept, but applied where a 3x win is physically possible.

**H1 (primary, programming speed).** On REAL LLM activations, activation-aware GDP (idea 49: calibration-activation inputs plus the error-feedback initialisation) reaches the real-activation MVM error of standard GDP at 500 iterations in at most 1/3 of the iterations (at least 3x faster deployment).
- Required on at least 2/3 of the tested layers.
- Models: GPT-2 and Qwen2.5-0.5B, 12 layers each, 2 devices per polarity.

**H2 (primary, quality at equal budget).** At an equal, realistic budget of 100 iterations, the programming-induced error component on real activations (total minus nonlinear, in quadrature) is at least 3x lower than standard GDP's.
- Required on at least 2/3 of the layers.

**H3 (end-to-end, reported either way).** WikiText-2 perplexity gap to digital for GPT-2 and Qwen after programming every linear layer with:
- standard GDP at 100 iterations and at 500 iterations;
- idea-49 GDP at 100 iterations.

Programming cost is reported as writes per cell and MVM batches.

**Decision rule.** Pass if H1 or H2 holds and H3 shows a perplexity-gap reduction of at least 1.5x at equal budget. Otherwise idea 49 stays closed. The gate will not be re-tuned after seeing results.

# First-principles ideation log (line 2), started 2026-12-01

Each idea goes through `LESSONS_finding_first_and_important.md` in order. A row is closed at the
first "no".

## Seeds: our own verified results that nobody else has
* **F1.** aihwkit's IR-drop model is invalid (output sign flips) at r >= 7.5e-4 (Exp 11). 7 nm
  wires put real arrays at r ~ 7.5e-4. So the field's standard simulator is wrong in exactly the
  regime that scaled nodes are moving into.
* **F2.** Per-chip calibration and chip-family training are substitutes, and read noise decides
  which wins (Exp 9-14). Calibration amplifies read noise.
* **F3.** Exact IR-drop de-embedding is infeasible at strong IR drop because of conductance
  saturation. The governing quantity is about r N² Ḡ / 2, not k = r N.

F1 and F3 are on the IR-drop topic, so they go to paper 1 or a follow-up, not to line 2.

## Ideas checked (all closed)
| idea | closed at step | reason |
|---|---|---|
| skip ADC conversions for negative outputs | 3 first | ReLU-aware ADC macros and patents |
| dithered low-bit ADCs | 3 first | StoX-Net, RAELLA |
| family training for photonic meshes | 3 first | Transferable Learning on Analog Hardware (2022) |
| analog base + digital updates (no reprogramming on model updates) | 3 first | LoRA for analog (2411.17367), Analog Foundation Models |
| power side-channel weight leakage from analog crossbars | 3 first | several ReRAM side-channel papers (2019-23) |
| memristor BCI decoders | 3 first | memristor neuromorphic BCI decoder work (2025) |
| random unprogrammed arrays + digital training | 3 first | HKU random-RRAM deep ELM (Nat. Commun. 2025) |
| predict a chip's DNN accuracy from a few production-test measurements (binning) | 3 first | "alternative test" of analog crossbars for DNNs (Georgia Tech, NSF par 10358563) |
| state-space models (Mamba/S4) on analog CIM | 3 first | HPD (2508.11935), IMSSA (2412.20215), QS4D (2507.06079) |
| heavy-tailed (non-Gaussian) programming errors break Gaussian HWA training | 3 first | HWA studies with measured distributions (Rasch et al. 2302.08469; TiO2 ex-situ transfer 2305.18495; 2603.03491) |
| blind / decision-directed recalibration from inference traffic (comms channel-tracking transfer) | 2-3 | drift-without-reads was already shown to be a small cost (candidate 1); test-time adaptation on CIM is benchmarked (Georgia Tech) |
| theory: hardware-distribution training vs test-time calibration | 3 first | "Domain Randomization is Sample Efficient" (2502.12310, linear systems); "Incorruptible Neural Networks" (2602.07320) |
| use chips with dead tiles / stuck cells via robust training + remapping (yield) | 3 first | CRAFT (2302.03862), Drop-Connect fault tolerance (2404.15498), 2512.18459 and many more |
| Exp 17 (7 nm full-wordline arrays) | run | H3 failed: 256 rows lose 5.5 points; closed (report/EXP17.md) |

## Next
* Wait for Exp 17's outcome, which decides whether F1/F3 become a scaled-node paper.
* Keep generating ideas from bottlenecks the industry treats as fixed. Check each against the
  last 12 months before spending any compute.

## Deep pass on one bottleneck: ADC energy (60-90% of analog CIM energy), 2026-12-01
Mechanisms considered:
* **Fewer ADC bits through training** (ADC-aware training): done (row 10 of the inventory).
* **Compressing the column outputs before the ADC** (analog random mixing, then digitising
  k < M values): the decompression cannot be folded into the next layer because a nonlinearity
  sits between the layers. Without that fold, it collapses into a narrower layer, which is
  nothing new. Frequency-domain compression across CIM nodes already exists (2309.11048).
* **Skipping conversions for negative outputs:** done (ReLU-aware ADCs).
* **Analog chaining of layers with no ADC:** studied (fully analogue pipelines). Noise
  accumulation is the known limit.

Verdict: no non-obvious mechanism found that survives step 3. The ADC bottleneck is heavily
worked.

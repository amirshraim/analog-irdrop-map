# Next research line: literature check (started 2026-11-30)

Goal: a problem that today's analog-AI chips actually have (unlike strong IR drop, Exp 11-13),
where our validated simulator gives an edge, and that is not already solved.

## Coverage found so far (search results, abstracts read where noted)
| problem | existing work | status |
|---|---|---|
| PCM conductance drift | Joshi et al. Nat Commun 2020 (global drift compensation, GDC); IBM patents "Compensation for conductance drift in analog memory in crossbar array" (US 12272422), "Neural network accelerators resilient to conductance drift" (US 12229680), "Drift regularization to counteract variation in drift coefficients" (US 11514326); Drift-aware regularization (TU Dresden); Rasch 2023 (AdaBS) | heavily covered, much of it patented by IBM |
| temperature | IBM "Temperature sensitivity of analog in-memory computing using PCM"; TRIM thermal auto-compensation (Aalto/VTT); Seoultech temperature-resilient RRAM; arXiv 2609.15527 (Sep 2026, abstract read): degradation is mainly SYSTEMATIC; hardware-in-the-loop training and temperature-aware calibration retain accuracy best | active, very recent |
| on-chip training | Tiki-Taka (Gokmen 2020), c-TTv2, Rasch 2024 "Fast and robust analog in-memory DNN training", all-in-one CMO/HfOx ReRAM on-chip training (arXiv 2502.04524) | IBM-dominated |
| low-rank adapters for analog | arXiv 2411.17367 | covered |
| label-free BN recalibration for PIM | arXiv 2007.03230 "noise-aware normalization" | covered |
| retraining-free deployment | arXiv 2611.08693 (Nov 2026, abstract read): input centring + analog-aware Hadamard rotations, shared calibration, PCM and ReRAM, up to 14B LLMs, 6-bit ADC; arXiv 2401.09859 post-training column-conductance and DAC-range optimisation | very active, very recent |
| ADC non-idealities in training | arXiv 2408.06390 "Approximate ADCs for IMC" (ADC nonlinearity/variation in training) | covered |
| cellular neural networks on memristors | U. Michigan, Mar 2026: "first memristor-based cellular neural network" (news, could not open page) | no longer forgotten |

Interim reading: every mainstream non-ideality of today's chips has active, often IBM, work.
Our distinctive asset is an exact, ngspice-validated network-scale circuit model plus
pre-registered multi-seed evaluation, which already overturned one widely used approximation
(aihwkit ir_drop at strong IR drop). Candidates are ranked in the next section after reading
full texts.

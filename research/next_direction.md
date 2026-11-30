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

## Full texts read (2026-11-30)
* **Temperature: arXiv 2609.15527.** The platform is BrainScaleS-2, a CMOS analog chip, not an
  NVM crossbar. Degradation is mostly systematic. Hardware-in-the-loop training and
  calibration at the operating temperature work best. NVM temperature-aware training already
  exists: ThRIve (arXiv 2607.17091, LoRA), HR3AM (ISLPED 2019), a 2022 review (arXiv
  2212.13707), and a patent (US 2024/0095528). Crowded.
* **Rossetti et al. 2026 (open-access copy from iris.polito.it).** The 64x64 hardware DFT
  NRMSE of 17.51% includes device variability, programming error and read noise. Their data
  are "available from the corresponding author on request", so measured array data would
  need a request to the authors. That is outward contact and is not done here.
* **Karfakis & Gupta (UCLA), arXiv 2611.08693.**
  * Method: retraining-free deployment via input centring plus analog-aware Hadamard
    rotations.
  * Hardware model: 512x512 arrays, aihwkit simulator, PCM and CMO-ReRAM, 1 day, 4/6/8-bit
    ADC.
  * IR drop: judged negligible with *aihwkit's* IR model (25 µS, default wire).
  * Explicitly untested (their Appendix, "Calibration and refresh"): "Because the rotations
    make this [drift] gain nearly uniform across the arrays of a layer ... and make the
    computation on the arrays itself more robust to drift, we expect them to assist drift
    compensation without online reads. We did not test this."

## Decision: next line = drift compensation WITHOUT online reads, on today's PCM chips
* **Why this one.**
  * It is a problem today's chips have: PCM drift, at today's k.
  * It is the agreed end goal: one programmed network, no per-chip or per-time calibration.
  * The idea's own authors state it as an open, untested question, so it is not a duplicate
    of their work.
  * Our simulator already has the measured-PCM drift model and GDC.
* **Exp 15 (pre-registered before running).**
  * Network: ResNet-20 / CIFAR-10.
  * Deployment variants: digital network without retraining, noise+clip HWA, and DR, each
    with and without centring + Hadamard rotations.
  * Drift compensation: online GDC (probe reads), offline nominal-drift scaling (no reads),
    and none.
  * Read ages: 1 h, 1 day, 1 week, 1 month, 1 year.
  * Read chain: 8-bit ADC (Exp 14 model).
  * Chip: today's parameters (k ≈ 0.005).
* **Main question.** Does "rotations + offline compensation" match "online GDC" across read
  ages?

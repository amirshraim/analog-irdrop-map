# Pre-mortem: calibration-aware crossbar design rules (line-2 candidate 17)

2026-11-30. Same four questions. Sources were read in full text: Ricci et al. 2026 (open-access
copy from re.public.polimi.it), NeuRRAM (arXiv 2108.07879), and the memristor opinion paper
arXiv 2501.12644.

**Observation.** Published design rules for crossbar size and conductance are set by an
MVM-level error target, not by network accuracy.
* Ricci et al. 2026 (Ielmini group, measured 32x32 passive Pt/HfO2/Ti arrays): "Under a target
  effective conductance error of 3%, the analysis suggests LRS conductances of approximately
  15 µS, 5 µS, and 1 µS for 32x32, 64x64, and 128x128 arrays ... for r ≈ 4 Ω", with
  "predicted maximal crossbar sizes in the order of 64x64 to 128x128".
* NeuRRAM splits wide matrices across spare cores to limit driver IR drop.
* The opinion paper 2501.12644 lists "the optimal size of the crossbar in a tile" as an open
  question.

**Our own data already contradict the MVM-level rule at network level.** In Exp 13 the
standard recipe (noise+clip) with row x column calibration, at 1% read noise, keeps ResNet-20
within about 0.4 points of its small-k accuracy (89.3 → 88.9-89.1) up to k = r x rows ≈ 0.05.
* Ricci's guideline points sit at about 4 Ω x 15 µS x 32 = 0.002 and 4 Ω x 1 µS x 128 = 0.0005.
* That is 25-100x below the k where network accuracy starts to fall.

## Q1: does the problem exist at real parameters?
**Yes.** Array size and conductance are limited by IR-drop rules today. Ricci caps passive
arrays at 64-128, and NeuRRAM spends spare cores on matrix splitting. Both are quantified in
the sources.

## Q2: is there a simpler fix?
**The fix is not the point.**
* The contribution is the rule itself: the size and conductance a designer may use for a given
  *network* accuracy, given calibration and training that already exist.
* Wider or shorted lines (Ricci) and lower LRS are the designer's alternatives, and they cost
  area, speed or signal.

## Q3: is it novel?
**Partly.**
* MVM-error rules: Ricci, Chen 2013 and others.
* Network-level IR studies usually use approximate models, and our Exp 11 shows aihwkit's model
  fails at strong IR.
* Nobody, as far as found, has turned exact network-level tolerance with calibration into a
  design rule, compared it with the MVM rule, and costed it in ADCs and area.
* To check before Exp 16: Lepri et al. TED 2022 and Chen 2013 for any network-level guideline.

## Q4: what result would make it worth a paper?
A network-level rule that allows ≥4x larger arrays or ≥10x higher LRS than the MVM rule at
≤0.5-point accuracy loss, validated with ngspice and measured device data. This must hold for
square arrays, where row wires count as much as column wires (Exp 13 had at most 64 columns).

It must also turn into a concrete benefit from published numbers:
* fewer partial-sum ADC conversions per MVM, using the published energy breakdowns of
  NeuRRAM and HERMES;
* fewer arrays per layer.

If square arrays or measured passive-device nonlinearity remove the headroom, the candidate
fails.

## Decision
**Conditional pass.** Before any confirmatory run:
1. Novelty check (Lepri 2022, Chen 2013).
2. A development check of square N x N arrays with Ricci's parameters (4 Ω, LRS 1-25 µS,
   programming error σ = 97 nS), to measure MVM error and the row-wire contribution.

Then, with pre-registered hypotheses, Exp 16: ResNet-20 accuracy against N and LRS, compared
with Ricci's 3% rule.

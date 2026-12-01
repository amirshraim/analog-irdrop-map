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

## Update, same day: scaled nodes put real crossbars inside our method's region
Source: "Comparative Evaluation of Memory Technologies for Synaptic Crossbar Arrays", Part 1
(arXiv 2307.04261) and Part 2 (arXiv 2408.05857), full texts read. These are 7 nm
design-space studies with physics-based device models and COMSOL interconnect models.

**7 nm parameters** (Part 1, Table I and text):
* Cu M1-M3 wire with scaled liner: **182 Ω/µm at 7 nm, against 3.3 Ω/µm at 45 nm** (over 50x),
  citing Chen et al. DRC 2021.
* Via 56 Ω, driver 500 Ω.
* ReRAM (Al:HfOx compact model) with R_on,min = 20 kΩ, i.e. G_max = 50 µS. The I-V is a sinh
  with V0 = 0.35 V, read at 0.25 V.
* The ReRAM 1T1R cell height is 1.5 gate pitches.

**What this means for k.** I assume a gate pitch of 54-57 nm; this is my assumption, the paper
gives no value. A cell then spans about 81-86 nm, i.e. about 15 Ω of wire per cell, so
**r ≈ 15 Ω × 50 µS ≈ 7.5e-4**. That gives **k ≈ 0.05, 0.10, 0.19, 0.38 for 64-, 128-, 256- and
512-row arrays.**
* This is exactly the region where our Exp 13 map shows effects.
* With per-column recalibration only, family training wins from k ≈ 0.05.
* Row x column calibration holds the baseline only up to about k ≈ 0.1.
* Family training wins at k ≥ 0.4.

**Network-level evidence in Part 2.** It reports, without any calibration or HWA training,
that ReRAM ResNet-20 on CIFAR-10 at 7 nm loses 10.5 and 27.5 points against FeFET at 128x128
and 256x256. It uses partial wordline activation (PWA: only a few rows on per cycle) to
recover. PWA multiplies the number of ADC cycles.

## Revised pre-mortem
* **Q1, real at published parameters: yes, strongly.** At the 7 nm node, k = 0.05-0.4 and
  ResNet-20 loses 10-27 points (Part 2).
* **Q2, simpler fix:** PWA works but costs (rows / PWA)x more ADC conversions and cycles.
  Calibration and training are cheaper at inference time.
* **Q3, novel:** Part 2 evaluates array size at 7 nm *without* calibration or HWA/family
  training. Our map is exact and ngspice-validated and includes both.
* **Q4, a result worth a paper:** at 7 nm parameters, full-wordline 128-256-row arrays with
  calibration + (family) training reach within ~1 point of small arrays. That removes PWA, a
  measurable cut in ADC conversions and latency.

**Decision: PASS, conditionally on one development check** (allowed under the rule to
quantify Q1). Build the 7 nm array model (15 Ω/cell, 500 Ω driver, 56 Ω via, G_max 50 µS, 1T1R)
with our exact solver and check MVM error against ngspice, including the sinh I-V at 0.25 V.
Then pre-register Exp 16.

## Development check, 2026-12-01 (`experiments/dev17_7nm.py`; not a confirmatory run)
Square N x N arrays at the 7 nm parameters above (15 Ω per cell, 500 Ω row driver, G_max 50 µS,
0.25 V read, sinh I-V with V0 = 0.35 V), G uniform in [0, G_max], random binary inputs, all rows on.

| N | k | our solver vs ngspice (linear) | raw IR error vs ideal | sinh device vs linear model | ... after one gain per column | ... vs best linear map |
|---|---|---|---|---|---|---|
| 16 | 0.012 | 8e-8 | 22.6% | 2.3% | 0.07% | 0.04% |
| 32 | 0.024 | 4e-8 | 40.5% | 2.8% | 0.06% | 0.03% |
| 64 | 0.048 | 5e-8 | 64.3% | 2.5% | 0.10% | 0.02% |

(Relative RMS errors on held-out inputs. The 128 x 128 nonlinear ngspice run was stopped as too
slow; the trend is flat in N.)

* **The solver is exact with driver resistance** (ngspice agreement to 1e-7).
* **Device nonlinearity does not matter here.** The sinh I-V changes outputs by 2-3%, but one
  gain per column removes 96-97% of that, and no linear per-chip matrix leaves more than 0.04%.
  So at 7 nm the array is still, to within 0.1%, a linear per-chip matrix A, the case paper 1
  already covers.
* **The large raw error is mostly a gain.** It is dominated by the 500 Ω driver (row current x
  driver resistance), which scales each row by about 1/(1 + R_drv Σ_j G_ij). This is a per-row
  attenuation: row x column calibration removes it, and a single per-column gain already brought
  a 64 x 64 array from 50% to 1.6% error in a side check (half-normal weights).
* **What remains is signal loss, not distortion.** Undoing a 40-60% attenuation digitally raises
  read noise and ADC noise relative to the signal. That is a physical SNR cost, which no training
  method removes.

**Prior work found in the novelty check.** Gao, Yang, Lu, Zhao, "Fast Algorithms for Exact IR
Drop De-Embedding in Analog Multiply-Accumulate Computing", IEEE TED 69(11), 2022: a linear
network model is "proven to be sufficient" for IR-drop calibration, with an exact de-embedding
and an on-chip MNIST demo at 0.45 points below software. Lepri et al. TED 2022 gives compensation
schemes and an array-size study (59% → 96.6%). My own quick de-embedding solver did not converge
at strong IR drop (k 0.82), so I report no number for it.

## Decision (2026-12-01): FAIL as a separate research line (Q2, Q4)
* Q2: the 7 nm losses reported without calibration (Part 2) come from a linear, mostly
  gain-like distortion. Per-column or row x column calibration and exact de-embedding (Gao 2022)
  already fix it.
* Q4: "calibrate, and you do not need partial wordline activation" is a useful remark, not a
  paper. The remaining limit is SNR, which is a circuit question, not an algorithm one.
* What is kept: these numbers support paper 1's motivation (7 nm puts arrays at k 0.05-0.4, and
  the effect there is linear) and were sent to the paper-1 thread, together with Gao 2022 as a
  missing citation.

## Reopened, 2026-12-01: exact de-embedding is not a fix at strong IR drop
The FAIL above relied on two things: calibration as the simpler fix, and Gao et al. 2022's
exact de-embedding. Neither covers 256-512-row arrays.
* Exp 13 already showed that row x column calibration does not hold the baseline beyond k ~ 0.2.
  The distortion there is linear but not separable.
* **De-embedding test** (512 x 64, r 8e-4, k 0.41; half-normal weights; multiplicative
  fixed-point solve of A(G) = c W with 0 <= G <= G_max):

  | target scale c | residual |
  |---|---|
  | 0.3, 0.15, 0.05 | 0.82, 0.72, 0.41 (infeasible: far rows saturate at G_max) |
  | 0.02 | 2e-4 |
  | 0.005 | 9e-7 |

  Feasible only at c <= 0.02, i.e. conductances shrunk to 2% of their range. Programming noise
  is absolute (fraction of G_max), so this amplifies it about 50x. MVM error after
  de-embedding, against one gain per column:

  | programming noise σ | de-embedding | column gain |
  |---|---|---|
  | 0 | 0.0% | 10.5% |
  | 1% | 12.9% | 10.5% |
  | 5% | 87% | 10.5% |

  So de-embedding is exact only for a noiseless chip.
* **Physical reason.** For a column, the relevant quantity is r x rows x (total column current),
  about r N^2 Ḡ / 2 ≈ 30 here, not k = r N. The far rows cannot be compensated within the
  conductance range.

**Revised decision: conditional PASS, run as Exp 17** (pre-registered H1-H4 in
`experiments/exp17.py`). The test is ResNet-20 at 7 nm parameters (wire + driver), tiles of
64-512 rows with all rows on, comparing noise+clip and chip-family training (DR-wide) under
three calibrations against a small-IR reference.
* The paper-worthy outcome is H3: 256-row full-wordline arrays within 1.5 points of the
  reference, which makes PWA unnecessary.
* If H3 fails, the candidate fails.

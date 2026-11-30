# Pre-mortem: "PCM drift compensation without online reads" (candidate Exp 15)

2026-11-30. Written under Amir's new rule: a harsh, reviewer-style check before the first
experiment of any new direction. No confirmatory run was made.

* **Dev run stopped.** A development run on seed 100 had started before this rule. I stopped it
  before any job finished, and no number from it is used.
* **Code kept.** The tested code stays in the repository: centring + Hadamard rotations in
  `cim/rotate.py`, `tests/test_rotate.py`, and `experiments/exp15.py`.

## 1. Does the problem exist at real chip parameters?
**Partly.**
* PCM drift is real on today's chips: IBM PCM, measured-device model in `cim/pcm.py`.
* But the specific problem here is *needing online reads to compensate drift*. That only
  matters if those reads are costly.
* Global drift compensation (Joshi et al. 2020) uses one probe read per array (or per layer)
  at read time. Karfakis & Gupta list it as the only quantity measured at read time (their
  Table 6, "probe readout at read time").
* No source I read reports this probe read as a meaningful energy, latency or area cost.
* **Verdict:** the problem exists only as a small overhead, and I cannot quantify a real cost
  from published data.

## 2. Is there a simpler existing fix?
**Yes.**
* The probe-read GDC itself is the simple fix. It is one extra matrix-vector product per array
  per compensation interval, and it is already standard (aihwkit, IBM's chips).
* With rotations, Karfakis & Gupta already need only one gain per layer (their Appendix G:
  per-array gains differ by a median below 1% with rotations, against up to 22% without).
  That shrinks the probe cost further.

## 3. Is it novel?
**Only narrowly.**
* It tests one sentence the authors flagged as untested in an appendix.
* A positive answer would be a footnote to their paper, not a new method.
* A negative answer would tell chip builders to keep doing what they already do.

## 4. What result would make it worth a paper?
* Only this: offline compensation (no reads) matches online GDC for a year **and** online GDC
  is shown to be a real cost or failure point on some chip.
* The second half is not supported by anything I found.
* At best the outcome is a short workshop note.

## Decision
**Fail (questions 2 and 4).** This is not pursued as the next research line.

## What replaces it
* **Source of the next candidates.** Problems that the chip builders themselves report as open
  and costly, drawn from the papers on real chips:
  * Le Gallo et al. 2023 (IBM HERMES)
  * Wan et al. 2022 (NeuRRAM)
  * Büchel et al. 2025
  * Karfakis & Gupta 2026 "future work"
* **Same test for each.** Every candidate gets this four-question pre-mortem before any
  experiment, with Question 1 answered by a number taken from those papers.

## Second candidate, checked the same day: PCM 1-phase read mode (from IBM HERMES)

**The problem, in the chip builders' words.** Le Gallo et al. (arXiv 2212.02872, IBM HERMES
chip) ran every experiment in the 4-phase read mode and wrote: "Compensation schemes to
mitigate the impact of the current-voltage polarity dependence of PCM to enable high precision
in the 1-phase mode will be the subject of future investigations."

**Q1, real and quantified: yes.** On the measured chip, the 1-phase mode reaches 63.1 TOPS
and 9.76 TOPS/W, against 16.1 TOPS and 2.48 TOPS/W for 4-phase. That is about 4x throughput
and 4x efficiency.

**Q2 and Q3, already solved: yes.** IBM published the fix in 2024: "Demonstration of 4-quadrant
analog in-memory matrix multiplication in a single modulation" (npj Unconventional Computing,
PMC11449787). Its abstract says it develops analog and digital calibration procedures that
mitigate the polarity dependence on the chip, at 4x higher throughput and efficiency.

**Decision: fail (Q2, Q3).** Not pursued.

## Third candidate: the IR drop that real chips actually report (time-resolved and driver IR drop)

**New evidence, read in full text on 2026-11-30.** It shows that our Exp 5-14 model left out the
form of IR drop that matters on real chips.
* **NeuRRAM (Wan et al., arXiv 2108.07879): measured on the chip.**
  * ResNet-20 on CIFAR-10 measured 83.67%, against 87.03% for 4-bit software: a 3.36-point
    gap.
  * The authors attribute it to non-idealities that are "both difficult to model accurately in
    software during neural network training and cannot be compensated through hardware
    calibration. For instance, during multi-core parallel operations, large currents flowing
    through input wires and RRAM array drivers leads to large IR drops."
  * They needed per-chip, chip-in-the-loop progressive fine-tuning, which recovered 1.99 points.
  * Driver IR drop also forces them to split wide matrices (more than 128 outputs) across spare
    cores, which costs density.
  * Their simulation with only relaxation and ADC effects was 2.32 points too optimistic
    against measurement.
* **IBM Almaden (Luquin, Mackin, Burr, Narayanan et al., arXiv 2506.00004).**
  * Setting: post-layout circuit simulation of a 512x512 PCM tile with PWM inputs.
  * Finding: "instantaneous-current IR-drop (the most significant circuit non-ideality)". It is
    nonlinear, changes during the PWM integration window, and depends on all inputs at once.
  * Gaussian-noise HWA training "is less effective against IR-drop". Per-column calibration
    helps.
  * Their stated future work: expose the network during HWA training to "some sort of
    approximate yet computationally-tractable algorithm that adequately mimics the effects of
    IR-drop. This was not implemented here".
* **Closest prior work: Jan 2026, arXiv 2601.19905.** Physics-informed HWA training with
  time-slot discretisation and bit-line voltage drop, calibrated on a measured 16x16
  floating-gate (flash) array. It covers a different device class and a small array. It does
  not cover NVM 512-row tiles, PWM, or a family of chips.

**Pre-mortem.**
* **Q1, real and quantified: yes, on a measured chip.** NeuRRAM loses 3.36 points on
  ResNet-20, and IBM's tile simulations show the same at the design level. Open: the size at
  IBM's own parameters, since post-layout wire values are not published.
* **Q2, simpler fix: partial.**
  * Per-column calibration helps (IBM).
  * Chip-in-the-loop fine-tuning works but is per chip and costly (NeuRRAM).
  * Splitting matrices costs cores.
  * The open question is the gap that remains *after* per-column calibration. If it is near
    zero at real parameters, the candidate fails as our earlier line did.
* **Q3, novelty: probably yes.** Exact time-resolved IR drop inside training, for NVM tiles,
  generalised over a family of chips, is IBM's explicitly unimplemented future work. The
  nearest work (2601.19905) uses another device class at 16x16.
* **Q4, a result worth a paper.** On realistic tile parameters, IR-drop-aware (family)
  training must recover a meaningful part of the gap left after HWA training plus per-column
  calibration, without per-chip chip-in-the-loop fine-tuning. Roughly, at least NeuRRAM's
  1.99 points on ResNet-20. That would also let wide matrices stay on one core.

**Decision: conditional.** No experiment yet. The next step answers only the open part of Q1
and Q2:
1. Add PWM time-resolved inputs and driver resistance to the exact solver. Each time slot is a
   DC resistive network, so it stays exact, and it is checked against ngspice.
2. Measure the MVM error left after per-column calibration, over published or plausible
   parameter ranges.

If that residual is negligible at realistic parameters, this candidate fails too.

### Third candidate: outcome of the Q1/Q2 check (same day)

**The check settles it by theory, not by a number.** A crossbar of resistors is a linear
network, so its nodal equations K u = B v give outputs that are linear in the drive vector v,
by superposition.
* **PWM inputs.** In each time slot of a PWM input the network is the same. The integrated
  charge is therefore x A: the same effective matrix A as amplitude-encoded inputs. Time
  slicing adds nothing.
* **Driver and input-wire resistance.** These add resistors to the same network, so they also
  fold into A.
* **What this means.** Every resistive IR-drop effect that NeuRRAM and IBM describe is a
  per-chip effective matrix. Our Exp 8-14 already handle it, with row x column calibration
  (SC) or chip-family training, and the design map in k already tells when that matters.

The "nonlinear" part reported by IBM comes from transistors and amplifiers, not resistors:
* the select transistor's V_DS ("apparent weight G − βG²"),
* the OTA offset that depends on current,
* driver transistors.

Modelling those needs foundry transistor models (IBM used 14 nm foundry models in Spectre).
We do not have them and cannot check against them. That breaks our "everything verifiable"
rule.

**Decision: fail.**
* The resistive part fails Q2: the fix already exists, including in our own work.
* The transistor part cannot be verified with public data.

The NeuRRAM measured gap remains a fact worth citing in the paper's discussion. It is a real
chip where IR drop on drivers and input wires dominates the residual error, at the ~40 µS,
256-row, multi-core operating point.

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

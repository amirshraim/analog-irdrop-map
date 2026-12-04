# Veqic research protocol (binding, adopted 2026-12-04)

Requested by Amir on 2026-12-04. Every research line follows this protocol from idea to
submission. A step that fails **kills** the candidate. Logging the kill is the correct
outcome, not a failure of the protocol. The protocol may be tightened, never loosened, and
only by a dated entry in the change log at the bottom.

What this protocol can and cannot promise: it cannot make results "100% correct". No lab can
promise that. It makes every claim **checkable**: every number traces to code, data and a
pre-registered test, and every known weakness is stated before a reviewer finds it. That is
the standard billion-dollar labs are held to.

Related files: `LESSONS_finding_first_and_important.md` (idea selection checklist),
`inventory_open_problems.md` (ledger of all candidates), `litreview/` (literature notes).

---

## Stage 0. Quality bar (applies to everything)
- Target: IEEE journal (e.g. TCAD, TED, TNNLS, JETCAS) or main-track top venue. If a positive
  result could only reach a workshop or a short letter, kill the line before experiments.
- No more draft-quality outputs. Nothing goes public (arXiv, journal, email to a researcher)
  until it passes Stage 7.

## Stage 1. Prior art (kill if done)
1. Search the last 24 months, newest first, in arXiv **and** journals and conferences
   (Nature family, Science, IEDM, VLSI, ISSCC, IEEE TED/JSSC/TCAD, DAC, DATE, ICCAD, NeurIPS,
   ICML, ICLR).
2. Read the newest papers, reviews and Perspectives of the 3-5 groups that own the area
   (IBM Zurich/Almaden, Tsinghua, Peking, HKU, Politecnico di Milano, UMass, KAIST, Purdue,
   Georgia Tech, TUM, Jülich).
3. Record in the candidate file: the 5 closest papers, what each does, and the exact
   difference from ours in one sentence.
4. Kill if the core idea is published, or if an owning group names it as their next step.

## Stage 2. Importance (kill if not a current industry problem)
1. Quantify the problem with numbers from **published measured chip data**, not from
   simulation alone (e.g. accuracy loss, energy, latency, programming time on a named chip).
2. Name the adopter (company, chip or lab) and what the fix saves them.
3. Kill if the problem appears only at parameters real chips do not have.

## Stage 3. Hostile pre-mortem (kill if it does not survive)
Written as a senior reviewer trying to reject the paper. It must answer:
1. **Simplest existing fix:** calibration, write-verify, retraining (HWA/AFM), redundancy,
   digital fallback. Tested, not assumed. If it already closes the gap, kill.
2. **Why the owning lab has not done it.** "They did not think of it" is not an answer.
3. **Distribution shift:** does the method still work when deployment inputs differ from
   calibration or training inputs (other domain, other prompts, other context length)?
4. **Chip-to-chip and time variation:** does it hold on other chips of the same design, after
   drift, at other temperatures?
5. **Model monoculture:** does the conclusion hold under at least two independent device or
   noise models (e.g. aihwkit PCM statistics and a measured RRAM model), not only one?
6. **Cost:** extra energy, area, latency, programming time and memory, counted honestly.
7. **Scale:** does it hold on modern models (LLM-class), not only small CNNs?
Saved as `research/premortem_<id>_<name>.md` before any confirmatory experiment.

## Stage 4. Pre-registration (frozen before the decisive run)
1. Hypotheses, metric, baseline, numeric success gate and kill gate are written and committed
   **before** the run. The commit hash is recorded in the result file.
2. The gate is never changed after seeing results. A changed idea is a new candidate with a
   new pre-registration.
3. Run the cheapest decisive test first. Development runs may only size the effect for the
   pre-mortem; they never count as evidence.

## Stage 5. Experiments (rigor rules)
1. **Simulator validated first** against published measured chip numbers (and ngspice for
   circuits). The validation error is reported in the paper.
2. **Strongest baseline:** compare against the best published or patented method (e.g. IBM GDP,
   AFM/HWA, Karfakis & Gupta rotations), re-implemented faithfully and validated against the
   numbers in its own paper. Baselines get the same tuning budget as our method.
3. **Equal budgets:** same energy, area, programming pulses or compute where relevant.
4. **Statistics:** at least 5 chip instances (noise seeds) and 3 training seeds where training
   is involved. Report mean, 95% confidence intervals and the worst case. Use paired tests
   where the same chip is shared.
5. **Breadth:** at least 2 model families and 2 tasks; at least 2 device models (Stage 3.5).
6. **Ablations:** every component of the method is removed once to show it is needed.
7. **No silent fixes:** a bug found after a result invalidates that result; rerun and log it.
8. Every number in a report or paper is produced by a committed script with a fixed seed.

## Stage 6. Honest reporting
1. Never describe a result as stronger than it is. Report effect size and its interval, not
   only "outperforms".
2. Every failed hypothesis and killed candidate is logged in `inventory_open_problems.md`.
3. A limitations section names every assumption the result depends on.
4. Corrections of earlier claims are made immediately and visibly.

## Stage 7. Independent review before anything leaves the lab
1. Self-critique pass by the author (Claude): attack every claim, figure and citation.
2. Independent hostile review by a separate fresh reviewer session that did not write the
   work, given only the paper, code and data, with instructions to reject.
3. Reproduction: a clean checkout reproduces every table and figure from scripts.
4. Citations verified against the actual source (fetched, not from memory).
5. Only after 1-4 pass does Amir see it for approval; Amir approves every submission or email.

## Stage 8. Release
Code, configuration, seeds and (where allowed) data are released with the paper so others can
reproduce it.

---

## Change log
- 2026-12-04: protocol adopted (Amir's request; coordinator stages 1-8 + IEEE/top-venue bar;
  model-monoculture and distribution-shift checks added from the literature review).

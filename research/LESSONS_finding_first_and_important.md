# Lessons: how to find work that is FIRST and IMPORTANT (standing checklist)

Written 2026-12-01 after 29 rejected candidates (see `inventory_open_problems.md`). Amir's goal
is not a venue. It is to be **first** on a **real, important** problem whose solution people would
**adopt**. Follow this checklist before proposing or starting any research line.

## The traps I fell into
1. **Gap-mining.** I read the "future work" sentences in other people's papers and treated them
   as open problems.
   * Such gaps are small by construction, so they produce workshop-level results.
   * The authors who wrote the sentence usually close it themselves within a year:
     * Karfakis & Gupta's remark about drift without online reads;
     * IBM's 1-phase read mode, closed by IBM in 2024;
     * HKU's analog CAM learning, closed in Nov 2026.
2. **Staying on the same topic while calling it new.** Candidate 17 (7 nm) and Exp 17 were
   still IR drop, after Amir asked for a different topic.
3. **A literature check that was too old or too narrow.** Several candidates died on work from
   the last 12 months: ACTIVAR Nov 2026, Karfakis & Gupta Nov 2026, CN101 Aug 2026,
   2605.10474. The decisive prior art is usually the newest.
4. **Ignoring who already owns the area.** Big labs with silicon (IBM Zurich/Almaden, Politecnico
   di Milano, HKU, Peking University, KIT, SNU, Normal Computing, Extropic) fill gaps in their own
   area quickly. Competing head-on in their core area means being second.
5. **Judging a fix by an untested assumption.** I first failed candidate 17 by assuming exact
   de-embedding works. It does not at strong IR drop (it amplifies programming noise about 50x).
   Test the claimed fix before declaring a candidate dead or alive.
6. **Premature decisions from a broken quick script.** My first de-embedding and row x column
   fits were wrong. Never report or decide on a number from a script that did not converge or
   was not checked.

## The checklist (apply in this order; stop at the first "no")
1. **Different topic?** If the topic is IR drop / paper 1's topic, it belongs to the paper-1
   thread, not line 2.
2. **Important?** Name who would adopt the solution (chip company, lab, product) and what it
   would save them (energy, area, time, money, accuracy), with a number from a primary source.
   No adopter means no.
3. **First? Check the last 12 months first.**
   * Search arXiv for the last 12 months.
   * Read the newest papers of the 3-5 groups that own the area.
   * Read their latest Perspective or review papers.
   * If one of those groups lists the problem as its own next step, assume they will be first:
     no.
4. **Ours to win?** Name the asset that lets us win where big labs would not:
   * the exact ngspice-validated simulator;
   * chip-family training;
   * the aihwkit IR-model finding;
   * speed and independence.
   If there is none, no.
5. **Verifiable?** Name the referee: ngspice, measured published data, or an independent
   simulator. If there is none, no.
6. **Feasible on our compute** (4 CPUs, no GPU)? If not, no.
7. **Main-track outcome?** Write the one-sentence result that would make the paper. If a positive
   result would only be a workshop note, no.
8. **Pre-register** the hypotheses, run a dev check only to quantify Q1, then run.

## Where first-and-important ideas come from (instead of gap-mining)
* **First principles.** Pick a physical or economic bottleneck the field accepts as fixed and ask
  whether it really is. For example, ADC/DAC take 60-90% of analog CIM energy, and partial
  wordline activation exists only because of IR drop.
* **Our own unique results.** A finding only we have (e.g. aihwkit's IR model is wrong at large
  r; family training beats calibration at strong IR) is a head start nobody else has.
* **Transfers across fields.** A method mature in one field and absent in another. Check the
  absence with the 12-month rule.
* **Questioning a consensus.** A claim everyone repeats but nobody tested at realistic
  parameters.

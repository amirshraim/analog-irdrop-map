# Novelty check: "train over a family of chips" (2026-11-29)

Question: has anyone already trained an analog-AI network by drawing a NEW RANDOM CHIP during
training, where the chip's hardware PARAMETERS themselves vary (wire resistance / IR drop,
fault rate, noise level, drift spread, tile size), so one network works across chips
without per-chip calibration?

Method: read the full text (or as much as could be fetched) of the closest papers found in
`literature.md`, asking three questions: (1) IR drop modelled? (2) hardware PARAMETERS
randomised during training, or one fixed noise model? (3) tested on parameters not trained on?
"Not found" means not found in the text we could read; partial reads are marked.

| paper | (1) IR drop | (2) random hardware parameters in training | (3) held-out hardware | read |
|---|---|---|---|---|
| Rasch et al., Nat. Commun. 2023 (HW-aware training, IBM) | yes, an approximation: per-column, time-averaged, "we further approximate the solution with a quadratic equation" (Methods, Eqs. 15-18), γ = 0.35 Ω x g_max 5 µS; they note it underestimates IR drop "by roughly a factor of 5" for some inputs. Training uses "the general form of the expected analog MVM nonidealities as described in Eq. 6" | no: one fixed hardware model; "HWA training is only performed once - no specific device or chip characteristics ... are taken into account"; noise strength is a tuned hyper-parameter | yes: each nonideality boosted alone ("IR-drop needs to be scaled 11.7x" to reach 20% MVM error) | full PDF (arXiv 2302.08469) read directly |
| Lee, Fouda, Lee, Eltawil, Kurdahi, "Offline training-based mitigation of IR drop for ReRAM-based DNN accelerators", IEEE TCAD 42(2), 2023 | yes, SPICE-trained surrogate | no: "we train the IR drop prediction models again for each device parameter combination"; surrogate "specific to a certain Rw value" | not found | to Sec. VI-C verbatim |
| aihwkit IR-drop tile (`analog_mvm_irdrop_t`, v1.2.0 docs) | approximation: "synthetic (non-physical) segments", Thevenin per column | `ir_drop = io_pars.ir_drop if is_test else 0.0` - IR drop is OFF during training | n/a (tool) | full source |
| Drolet et al. 2023 (passive TiO2 crossbars) | no (sneak paths via V/3 scheme) | partly: noise DRAWS per batch, but "the percentages x and y are fixed throughout the training" | not found | to Methods verbatim |
| Büchel et al., "Analog foundation models" 2025 | listed as a nonideality, not modelled | no: fixed γ_weight noise | **yes**: App. F.1 scales the PCM noise x1.5 / x2 and tests a ReRAM noise model "without requiring retraining for each specific device" | full PDF (arXiv 2505.09663) read directly |
| Büchel, Faber, Muir, ICLR 2022 (adversarial parameter noise) | no | no: fixed η_train = 0.3 | evaluates several mismatch levels, not framed as held-out | most of text |
| Zhang & Hu 2019 | yes (1 Ω per segment, R_on 15 kΩ) | no | no | Secs. 1-4.1 |
| Victor et al., WAGONN 2024 | yes; "45nm to 65 nm, with wire resistance ranging from 2 Ω to 10 Ω per bitcell ... in deeply-scaled nodes such as 7 nm ... up to 20 Ω per bitcell" | no (training-free remapping) | no | full PDF read directly |
| Rossetti, ..., J. J. Yang, R. S. Williams, Corinto, "Predictable and scalable analog MVM in memristor crossbars via closed-form wire-resistance compensation", Adv. Electron. Mater. 2026, doi 10.1002/aelm.70580 | yes, closed form; "each matrix element experiences a distinct distortion determined jointly by its row and column position" | no (compensation by adjusting programmed conductances + 4-configuration averaging, 4 MVMs overhead) | n/a | abstract + related work read directly |
| Wang et al. 2022, Adv. Intell. Syst. (device variation) | - | - | - | could not be fetched |

## Update after iteration 3 (row x column calibration)
Experiment 7 adds a calibration: measure the array with one-hot reads, fit row x column
gains, correct them DIGITALLY (input scale per row, output scale per column), no re-writing.
Closest prior work found: Rossetti et al. 2026 describe the same row-and-column structure of
the distortion analytically, but correct it by re-programming conductances and averaging
four array configurations; Rossetti's related-work list also names "circuit-level
compensation, parasitic-resistance-aware programming, numerical de-embedding, weight
remapping". We then read Lepri, Baldo, Mannocci, Glukhov, Milo, Ielmini, "Modeling and compensation of
IR drop in crosspoint accelerators of neural networks", IEEE TED 69(3), 2022 (open-access
post-print, polimi.it): it corrects each OUTPUT column by a compensation vector
"α = I/Iideal", computed offline from the known conductance pattern ("Scheme B"), as
"digital post-processing of the sensed current", raising accuracy "from 59% up to 96.6%".
It also cites earlier scaling-factor methods (CxDNN [Jain & Raghunathan], "empirical
calibration"), which we did not read.
=> Per-column output correction of IR drop is PRIOR ART (Lepri 2022, and our Exp 6 col_comp is
a version of it). Our only addition is a per-ROW input factor fitted jointly from one-hot
reads; we did not find it in the papers we read, but CxDNN and others were not read, so it is
NOT claimed as new. The calibration is reported as engineering that makes the comparison
realistic, not as our contribution.

## Conclusion (as strong as the evidence allows)
* In everything we could read, training uses ONE hardware model (fixed noise strength, fixed
  wire resistance), with random draws from that one model. Nobody we read draws the hardware
  PARAMETERS themselves at random during training, and the two most relevant IR-drop works
  explicitly re-train per wire resistance (Lee et al.) or switch IR drop off in training (aihwkit).
* So "domain randomisation over a chip family, including an exact IR-drop solve" appears NOT to
  be published in the closest literature. This is still a literature search, not a proof:
  Wang 2022 could not be fetched, the search is keyword-based, and
  domain randomisation is a well-known idea in robotics (Tobin et al. 2017, arXiv 1703.06907),
  so the novelty is the APPLICATION and the measured analog-specific findings, not the idea.
* Generalisation of ONE trained model across device technologies without retraining has been
  shown before (Analog Foundation Models, App. F.1, PCM -> ReRAM noise models), but with a
  fixed-noise training recipe and without wire resistance.

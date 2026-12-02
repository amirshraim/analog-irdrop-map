# Inventory: open problems named by the builders of real analog-AI chips (2026-11-30)

Each problem is quoted or paraphrased from a full text read for this inventory and gets the
four-question pre-mortem: Q1 real at chip parameters, Q2 simpler fix exists, Q3 novel,
Q4 a result worth a paper. Details for rows 1-3 are in premortem_drift_no_online_reads.md.

| # | open problem (source) | Q1 real | Q2 simpler fix | Q3 novel | verdict |
|---|---|---|---|---|---|
| 1 | PCM drift compensation without online reads (Karfakis & Gupta 2611.08693, untested remark) | small: the probe read is cheap | yes, probe GDC | narrow | FAIL |
| 2 | 1-phase PCM read, polarity dependence (IBM HERMES 2212.02872) | yes: 4x throughput and efficiency | solved by IBM 2024 (npj Unconv. Comput.) | no | FAIL |
| 3 | time-resolved / driver IR drop (NeuRRAM 2108.07879; IBM 2506.00004) | yes: NeuRRAM measured −3.36 pts | resistive part is linear, so it folds into the effective matrix and calibration fixes it; transistor part needs foundry models | — | FAIL (unverifiable remainder) |
| 4 | avoid LLM retraining, post-training robustness (Büchel et al. NeurIPS 2025, 2505.09663 limitations) | yes | done Nov 2026 (Karfakis & Gupta, rotations) | no | FAIL |
| 5 | low-rank / cheaper HWA training for LLMs (same source) | yes | done (arXiv 2411.17367, LoRA for analog) | no | FAIL |
| 6 | close the reasoning-task gap of analog LLMs (same source) | yes | none known | yes | needs LLM-scale training compute we do not have: FAIL on feasibility |
| 7 | optimal crossbar tile size and inter-tile connection (memristor opinion paper 2501.12644) | yes | Ricci 2026 guidelines; our own Exp 13 map | partly | our map already answers the accuracy side; taller tiles only pay off at k ≥ 0.4, i.e. 10^4+ rows at real r: FAIL Q1 |
| 8 | on-chip / in-situ training (2501.12644; NeuRRAM) | yes | Tiki-Taka family (IBM), CMO/HfOx on-chip training 2502.04524 | crowded | FAIL Q3 |
| 9 | temperature (2609.15527; IBM; TRIM; ThRIve 2607.17091) | yes | temperature-aware calibration, HIL training, LoRA | crowded | FAIL Q3 |
| 10 | ADC non-idealities in training (2408.06390) | yes | done | no | FAIL |

## Conclusion
* **No candidate passes.** Every open problem of today's chips that I found is solved,
  crowded, or not verifiable without proprietary circuit models or LLM-scale compute.
* **The agreed end goal is already met on today's chips.** That goal is "one network for
  every chip of a family, without per-chip calibration". Our Exp 12-14 show the standard
  recipe meets it there: noise injection + clipping, with cheap label-free per-column
  recalibration.
* **Where our method is needed.** Only for chips with strong relative wire resistance
  (k ≥ 0.4), which no current chip has.
* **This is a result, not a failure.** It is what the paper reports.
* **What follows.** The goal itself needs a decision, which is Amir's to make.

## Widened search (2026-11-30, after Amir asked to keep line 2 going)

| # | open problem (source) | Q1 real | Q2 simpler fix | Q3 novel | verdict |
|---|---|---|---|---|---|
| 11 | wire resistance limiting precise analog matrix-equation solvers (closed-loop INV; Nature Electronics 2025, s41928-025-01477-0) | they simulated 1.73 Ω × 35 µS up to 128×128: convergence "highly consistent with the ideal case" | iterative refinement already tolerates it; Luo et al. TCAS-I 2022 "Modeling and mitigating the interconnect resistance issue in analog RRAM matrix computing circuits" | no (same group) | FAIL Q1-Q3 |
| 12 | IR drop during fully parallel outer-product weight updates, with devices whose switching is strongly nonlinear in voltage (IBM CMO/HfOx, arXiv 2608.25781) | prior estimate small: k ~ 0.003, i.e. ~0.3% voltage error; public data give no slope of update vs. amplitude to convert this into an update error | position-dependent step size acts like device-to-device step variation, which Tiki-Taka-class training already tolerates | not found in the literature | FAIL Q1: cannot be quantified from public data |

Still to check: analog differential-equation solvers (review npj 2026, s44335-026-00108-x);
analog combinatorial-optimisation solvers (device-precision study, npj 2026); memristive reservoir
computing; cellular neural networks after the U. Michigan 2026 demonstration.

## Widened search, 2026-12-01
| # | candidate | Q1 real, quantified | Q2 simpler fix | Q3 novel | decision |
|---|---|---|---|---|---|
| 17 | calibration-aware crossbar design rules at 7 nm (arXiv 2307.04261/2408.05857) | yes, k 0.05-0.4 | yes: the effect is linear and mostly a driver gain; calibration / exact de-embedding (Gao TED 2022) fix it | narrow | FAIL Q2/Q4 (dev check, `experiments/dev17_7nm.py`) |
| 18 | analog MIMO beamforming at "gigantic" scale (Nerini & Clerckx, arXiv 2504.07477, MiLAC: 4096-port microwave networks, ideal model, no non-idealities) | no real chip; microwave network, not a resistive crossbar | — | yes, but it is a microwave physics problem we cannot validate (no measured data, no circuit referee like ngspice for distributed RF parasitics at that scale) | FAIL Q1 / verifiability |
| 19 | slow / imprecise weight programming of large models | yes (program-and-verify time) | done: gradient-descent programming (Büchel et al., arXiv 2305.16647), optimised weight programming (Mackin et al., Nat. Commun. 2022, PMC9247051) | no | FAIL Q2/Q3 |
| 20 | printed / flexible analog neural networks (KIT, Beigl & Tahoori groups) | variation is real; wire IR drop likely small (printed resistors are 100 kΩ-MΩ, so r is about 1e-5; not quantified in sources) | variation-aware training already published by the same groups (10+ KIT papers) | no | FAIL Q3 |
| 21 | 3D NAND compute-in-memory: back-pattern dependency (string series resistance depends on the states of the other cells) | real (NAND CIM chips: JSSC 2021 UMN; 128-stack MLC NAND CIM, TechRxiv 2025) | partly: string-current compensation (VNAND BNN), BPD-free string architecture (Nano Energy 2026), STCO study (IEEE 9468674) | possibly for training-based tolerance; not checked | OPEN: needs a public, measured NAND cell I-V model to be verifiable; check before any work |
| 21 (decided) | 3D NAND CIM back-pattern dependency | real | string-current compensation, BPD-free string architecture (2026), STCO with NeuroSim-style models (Shim & Yu 2021); Seoul National University (Lee group) has many synaptic-string papers, e.g. Front. Neurosci. 2020, 10.3389/fnins.2020.571292 | crowded within the niche | FAIL Q3; also only a behavioural compact model is public (arXiv 1812.00290), no measured CIM-mode string data, so it is weak on verifiability |
| 22 | systematic study of combined precision techniques (bit slicing + RNS + ECC + iterative refinement), named as future work by Mannocci, Larelli, Bonomi & Ielmini, npj Unconv. Comput. 3:1 (2026) | yes (all techniques demonstrated on prototypes) | — | weak: a benchmark, in a hot 2025-26 area (Nature Electronics 2025 solver; Sci. Adv. 2025; npj 2026 review on analog equation solvers; Feinberg IEEE Micro 2026), and the group that named it can do it | FAIL Q3/Q4 |
| 23 | audit of popular CIM simulators (NeuroSim, CrossSim, aihwkit) against ngspice at scaled-node IR drop | real at 7 nm (r ~ 7.5e-4, where Exp 11 found aihwkit invalid) | — | partly: NeuroSim validated against silicon (2021), V1.5 (2025) | not line 2: it extends paper 1's aihwkit finding; offered to the paper-1 thread as a follow-up |

**Correction to row 17 (2026-12-01).** The FAIL was premature. The dev check showed the 7 nm
distortion is linear, but linear and *non-separable* is exactly what row x column calibration
cannot remove (Exp 13: family training +28 points at k 0.41). At 7 nm, 256-512-row arrays sit at
k 0.19-0.38 plus the driver. The Q2 question therefore reduces to one test: does exact IR-drop
de-embedding (Gao et al., TED 2022) work at k >= 0.4 under programming noise? My first quick
implementation did not converge (residual 0.5-0.8 at k 0.41/0.82). Status: OPEN, pending a
proper de-embedding test. This test also matters for paper 1.

## New bar (Amir, 2026-12-01): first AND important; workshop-level results are rejected; the topic must differ from IR drop
| # | candidate | verdict |
|---|---|---|
| 24 | analog CAM for tree models, variation-aware training | FAIL first: HKU (Can Li) ACTIVAR, arXiv 2611.26567 (Nov 2026), already trains with a fuzzy-boundary variation-enhanced method; the Jülich/HKU Perspective 2610.09980 names hardware-aware learning as their own direction |
| 25 | Kolmogorov-Arnold networks on analog hardware | FAIL first: several 2025-26 implementations (MAKAN; TU Dresden CIM accelerator; van der Wiel group 2602.07518; 2510.23638) |
| 26 | certified / formally verified robustness of analog NNs to device mismatch | FAIL first: TUM / Frankfurt, polynomial zonotopes (arXiv 2605.10474, 2025-26) |
| 27 | hardware-aware learning on discrete p-bit hardware | FAIL first: in-situ hardware-aware learning chips (2504.14070), sMTJ Boltzmann learning, p-bit variation compensation (Micromachines 2025) |
| 28 | continuous-variable thermodynamic computers (Normal Computing SPU: 8 coupled RLC cells on a measured PCB, arXiv 2312.04836 / Nat. Commun. 2025) under unknown component mismatch | OPEN, being checked. Measured mismatch is large (fitted L 0.9-2.2 µH across cells, coupling up to 2x below nominal), and their error mitigation ("Thermies", 2401.16231) treats known precision rounding, not unknown mismatch. Stated future work: non-Gaussian sampling, diffusion models. Still to read: 2607.00170 (rate-limited), and any later calibration work |
| 28 (decided) | continuous-variable thermodynamic computers under mismatch | FAIL important: Normal Computing itself moved to a *digital* thermodynamic computer (CN101, arXiv 2608.00754), so analog-SPU mismatch has no adopter |
| 29 | random (unprogrammed) analog arrays + trained digital parameters, to avoid weight programming | FAIL first: HKU (Zhongrui Wang) random-RRAM deep extreme-point learning machine (Nat. Commun. 2025) and echo-state graph networks (2023) |
| 30 | skip ADC conversions for outputs a ReLU will zero (sign detect first) | FAIL first: ReLU-aware / early-termination ADC macros and patents exist (e.g. US 12705474; arXiv 2307.05944) |
| 31 | dithered / stochastic low-bit ADCs for CIM | FAIL first: StoX-Net (2407.12378), column-wise partial-sum quantisation (2502.07842), RAELLA (ISCA 2023) |
| 32 | chip-family (transferable) training for photonic meshes | FAIL first: "Transferable Learning on Analog Hardware" (2210.06632); imperfection-agnostic local learning on MZI meshes (2401.03564) |

## Round of 2026-12-01 (afternoon): first-principles ideas, last-12-months check first
| # | candidate (origin) | verdict |
|---|---|---|
| 38 | looped / weight-tied models to beat the analog capacity limit (first principles: on an analog chip, parameters cost area and programming, while re-using a tile costs only time) | FAIL first: IBM already ran weight-shared ALBERT on its 14 nm PCM chip (7.1 M weights shared across 12 layers, Nat. Commun. 2025, 10.1038/s41467-025-63794-4); TIDAL-Net, time-multiplexed layer reuse for physical NNs (arXiv 2511.00044). The remaining sub-question (the same static programming error repeats in every loop) is a workshop-sized note inside IBM's own area |
| 39 | train for the worst chips (yield / tail accuracy) instead of the average chip (uses our chip-family asset) | FAIL first: Notre Dame group, worst-case CiM accuracy and protections (arXiv 2207.07626, 2312.06137, 2603.03491) |
| 40 | re-read or recompute only the inputs whose output margin is small (spend energy only where noise matters) | FAIL first: RACE-AIMC selective inference with certified error bounds (arXiv 2609.03149, Sep 2026); NOVA-CIM stochastic readout (2609.07059) |
| 41 | errors cascade through autoregressive LLM decoding on analog chips | FAIL first: "Beyond Autoregression: Diffusion LM is all AIMC need" (arXiv 2611.32223, Nov 2026), measured on a 16-chip 28 nm eFlash cluster |
| 43 | algorithmic increase of on-chip weight capacity (deep pass, `deep_pass_capacity.md`) | FAIL Q2-Q4: capacity gap ~1000x for 8 B LLMs (IBM: ~9 M weights per chip, 3-4 PCM per weight); algorithms can win at most ~4x (devices per weight); fixes owned by IBM (3D AIMC + MoE, Nat. Comput. Sci. 2025; ALBERT 2025), LRMP, Mackin 2022 |
| 42 | test-time scaling (best-of-N / self-consistency) using analog read noise as free sample diversity | no prior art found, but FAIL feasibility and importance: needs LLM-scale reasoning evaluation (as row 6), impossible on 4 CPUs; the closest knob (denoising-step budget) is already in 2611.32223 |

**Result of this round: none passes.** Every idea was either published in the last 15 months
(three of five in Sep-Nov 2026) or needs LLM-scale compute.

**What this tells us about the method.** 42 candidates, 0 survivors. Desk search for unclaimed
problems in a field where IBM, HKU, Milan, Notre Dame and others publish monthly has a very low
yield; the decisive prior art is almost always under 12 months old.

**Next step (decided).** One deep first-principles pass on a single bottleneck, as was done for
the ADC: on-chip *capacity* (devices per weight and tiles per model), which is the binding limit
for analog LLMs (IBM's ALBERT needed 28.3 M devices for 7.1 M weights, i.e. 4 per weight). No
experiment until a candidate passes the checklist in `LESSONS_finding_first_and_important.md`.

## Amir's bar (2026-12-01 evening): first + industry-relevant + solves a current industry problem; judge like a senior professor
| # | candidate | verdict |
|---|---|---|
| 44 | read-disturb "hammer" attack: crafted inputs that corrupt weights of an analog AI chip through repeated reads (RowHammer analogue) | FAIL first: NeuroHammer (DATE 2022), Corrosion Hammer (2025, 10.1145/3719276.3725191) |
| 45 | production-test cost of analog AI chips (fewer test inputs to pass/fail a chip) | FAIL first: Georgia Tech, adaptive testing of CiM CNNs (IOLTS 2025, 10.1109/IOLTS65288.2025.11117076) and earlier alternative-test work |
| 46 | lifetime: when to reprogram analog weights in the field (read endurance, drift) | FAIL first: read-endurance-aware synapse mapping (arXiv 2106.09104); drift recalibration standard at IBM (ALBERT 2025: 5% loss over 30 days cut below 1%); retraining-free calibration 2611.08693 |
| 47 | deployment-time calibration without retraining | FAIL first: Karfakis & Gupta 2611.08693 (Nov 2026); our own label-free per-column recalibration (paper 1) |

**Method change (decided).** 47 candidates from desk search, 0 survivors. Next: the
"characterise real chips" method (as in RowHammer-style work), using openly released *measured*
data from analog chips and devices (Zenodo source data of Nature-family chip papers; the memristor
fabrication-to-modeling database, arXiv 2609.01500). Goal: find an overlooked, measurable
behaviour that today's training or calibration methods assume away, then check it with the
same checklist.
| 48 | reproducible / deterministic LLM inference on analog+digital hybrids | FAIL Q2-feasibility/Q4 after dev check: 0/16 sequences reproducible at 0.5% read noise (real problem), but no algorithmic lever beats n x read averaging; shared-offset replicable rounding needs grid ≈ 4000σ (`premortem_48_reproducible_hybrid_inference.md`) |
| 49 | activation-aware error-feedback programming | FAIL (kill gate): one pass cuts layer error 3-10x, but IBM GDP (patented) matches it with ~10-30 extra pulse passes and reaches a lower floor; at best ~2x faster deployment, not great |
| 50 | temporal delta inference on analog CIM (compute W·Δx between frames to shrink the ADC range) | FAIL first: Δ∑CIM SRAM macro (ISSCC 2024, 7.8, near-zero-mean outputs + LSB-first ADC); DeltaCNN (2203.03996); temporal-sparsity training (2107.07305) |
| 51 | analog approximate attention scores for top-k key selection + exact digital attention | FAIL Q2/first: KV caches need per-token writes, unsuited to NVM; gain-cell analog attention owned by Jülich (Leroux et al., Nat. Comput. Sci. 2025); many digital top-k methods |
| 52 | ternary (BitNet b1.58) LLMs on analog CIM for robustness and density | FAIL first: ReTern (2506.01140), FeFET ternary CIM, TOM ternary ROM (2602.20662) |
| 53 | multi-tile layers: reorder rows across tiles / per-tile gains to cut tile-to-tile summation error (IBM ALBERT chip, Nat. Commun. 2025, measured: FC2 split over 6 tiles has the largest MAC variation from circuit noise + 7-bit quantization per tile) | FAIL first: Karfakis & Gupta 2611.08693 (Nov 2026) array-aware Hadamard rotations "confine input mixing to each array" and spread shared errors; column-wise partial-sum quantization 2502.07842; StoX-Net |

Gate from idea 50 on (Amir, 2026-12-01): "would IBM/industry change what they do because of this?", with a quantified win over their best published or patented method.
| 54 | measurement-anchored audit of public analog-AI simulators (aihwkit, NeuroSim, CrossSim) against published measured chip results (NeuRRAM: its own sim was 2.32 pts too optimistic; IBM ALBERT: circuit noise dominates MAC variation) | no cross-tool audit found (NeuroSim self-validation 2021, V1.5 2025), but FAIL verifiability/Q4: chip setups are only partly published, so a gap cannot be pinned on the simulator rather than on missing details; the only clearly actionable outcome is a concrete bug (our aihwkit IR-drop finding, already in paper 1) |
| 55 | IBM deployment-pipeline cost pass, angle 1: low-bit (4-bit) input DAC/PWM to cut input latency ~16x (PWM time grows with 2^bits) | FAIL first: Karfakis & Gupta 2611.08693 Sec. 6.5 / Fig. 14 already run 4-bit DACs + 4-bit ADCs with rotations (ViT-B/16 74.1%, Qwen3-1.7B ppl ~31, unmodified models collapse); rotation explicitly "lowers the range each DAC must cover" |
| 56 | analog (PCM) copy of the SAME LLM as speculative-decoding drafter, digital verify (lossless output, digital weight reads cut by tau); closest prior art: self-speculative (Draft&Verify 2309.08168), QSpec low-precision self-draft, FOREST 2611.27701 (RRAM drafter, separate small model) | Kill gate set first: mean accepted tokens tau >= 12 (about 2x EAGLE-3) under PCM noise at 1 day + GDC. Decisive test experiments/dev56/accept.py (GPT-2, 24 WikiText-2 prompts, 64 tokens, 2 chips): greedy match 0.89 at t=0, 0.82/0.79 at 1 h/1 day, 0.78 at 30 days; tau(k=8) 5.6 -> 4.3 at 1 day, tau(k=32) 5.3 at 1 day. FAIL: no better than a cheap EAGLE head; tau>=12 needs >97% per-token agreement |
| 57 | per-chip digital low-rank correction of the measured programming error, weighted by activation covariance (closed form, like LQER/QERA for quantization) | FAIL first: "Low-Rank Compensation in Hybrid 3D-RRAM/SRAM CIM" (MDPI Eng. 6(12):332, 2025) does hybrid analog + digital low-rank compensation; Song et al. Science 2024 (residual programming to arbitrary precision); Noise-Adaptive Analog-Digital Preconditioning 2611.17251 (Nov 2026) |
| 49b | re-test of 49 under the recalibrated bar (Amir 2026-12-01 20:09 UTC: very strong + clear win vs IBM's best is enough): block-sequential IBM GDP + activation-aware error feedback (OBS block update, 0.5% read-back noise) | Kill gate set first: >=3x lower layer-output error than plain GDP's best (lr 0.5/2.0, <=300 iters) on >=2 of 3 GPT-2 layers. Result (experiments/exp18/gdp_fb_test.py, gdp_fb_out.jsonl): 2.5x (h5.attn.c_proj), 2.8x (h5.mlp.c_fc), 4.9x (h11.mlp.c_proj), with 30-100 GDP iterations per block vs up to 300 for GDP. FAIL by the pre-set gate (1 of 3 layers); near miss, not re-tuned to pass |
| 58 | pipeline step "map to tiles": automated analog vs digital split per projection/expert (which ops run digital) | FAIL first: Chowdhury, Tsai, Burr et al. 2603.02633 (IBM, Mar 2026: noise-sensitive MoE experts + attention digital, retraining-free); Lammie 2606.02672 (IEEE CAL, Jun 2026: unified heterogeneous-mapping workflow, GPT-2 sensitivity profile, 4 of 49 projections). IBM IMW 2026 (Vasilopoulos et al.) frames the LLM bottleneck as memory capacity + data movement |
| 59 | cut analog<->digital data movement / ADC cost for LLMs (fewer or lower-bit conversions: sensitivity-based ADC bits, skip conversions of predicted-inactive MLP outputs) | FAIL first: Smart-AIMC 2611.01707 (Princeton/EnCharge, 1 Nov 2026: per-channel mixed ADC resolution by Fisher sensitivity, LLaMA-2-7B); conversion-skippable ADC (Adv. Intell. Syst. 2026, 10.1002/aisy.202501336); sign-first SAR early termination for ReLU outputs is long-standing; Feinberg et al. IEEE Micro 2026 (MACs per ADC op). Predicted-sparsity skipping only helps ReLU-fied LLMs, and sign-first ADCs already get most of it |
| 60 | Mutlu-style look at our own data: is analog-vs-digital disagreement concentrated on attention-sink / first tokens (massive activations, KV reused by every later token)? If so, compute those few tokens digitally | Null result (experiments/dev56/accept_sink.py, GPT-2, PCM 1 day + GDC): greedy match 0.817/0.792 all-analog vs 0.818/0.791 with token 0 digital and 0.814/0.796 with tokens 0-3 digital. No concentration; hypothesis dead. Per-layer concentration is already published (Lammie 2606.02672) |
| 49c | pre-registered re-test of 49b on Qwen2.5-0.5B (anisotropy hypothesis) | FAIL: median 2.42x vs gate 3x, >=2x on 11/15 vs gate 12; Spearman with anisotropy 0.20. Idea 49 closed for good |
| 61 | analog noise as a resource (free randomness: random projections / sketching for KV cache or attention, Bayesian sampling, LLM token sampling) | FAIL first + Q2: HKU Zhongrui Wang group's random resistive memory networks (Nat. Commun. 2025 10.1038/s41467-025-56079-3; 2311.07164; 2404.05648), Dalgaty et al. Nat. Electron. 2021 (in-situ Bayesian sampling). LLM token sampling noise is not a cost industry cares about (digital sampling is negligible) |
| 62 | sensitivity-based non-uniform device redundancy (devices per weight) across layers/channels under a fixed device budget (ALBERT uses a uniform 4 devices per weight) | FAIL first: 2603.13725 (Mar 2026: module/shallow-layer redundancy for LLMs on memristors), IBM Mackin et al. Nat. Commun. 2022 (optimised weight programming over multiple conductances), Smart-AIMC 2611.01707 (sensitivity allocation of converter precision), Lammie 2606.02672 (sensitivity profile) |
| 63 | problems of analog chip makers shipping now (EnCharge charge-domain, Sagence/Mythic flash): flash read disturb under constant LLM reads, temperature dependence, weight update latency | FAIL Q4 (verifiability): no published measured cell data for these products (proprietary), so a sim cannot be checked against real chips; temperature compensation and read disturb for NOR-flash CIM already studied in academic flash-CIM work. Company press (IEEE Spectrum on Sagence; SemiEngineering "Is In-Memory Compute Still Alive?") gives no algorithmic gap with data |
| 64 | Mutlu-style look at public measured data: Zenodo 3273475 (UMass/HP 1T1R RRAM in-situ training, Nat. Mach. Intell. 2019), 241 measured 56x124 conductance maps over training: do programming changes have row/column or low-rank structure that iid noise models miss? | Inconclusive -> drop: consecutive maps corr 0.93; dG top-1 SVD energy 0.08 vs 0.046 random, row/col-mean variance 3x iid. But the file stores no programming targets, and in-situ updates are low-rank by design (outer-product gradients), so device structure cannot be separated from intended updates. 2019 HfO2 RRAM also weakly relevant to IBM PCM. Spatial structure in newer crossbars already studied (Zenodo 23050710, 24107456, 2026) |
| 65 | IBM's own Zenodo records with targets (5301190 PCM temperature compensation; 3969866 projected PCM 8-bit): look for unexploited measured behaviour (e.g. structured residual after temperature compensation) | FAIL Q4: both records hold only the paper PDF (AICAS 2020, IEDM 2018), no raw measurements; temperature compensation is a peripheral-circuit fix (hardware scope), and projected PCM is reported as largely immune to temperature/drift |
| 66 | analog+digital vector search for RAG: analog crossbar dot-product shortlist + digital exact rerank | FAIL first: Retro-li (IBM Zurich, 2410.00004: small-scale RAG built to tolerate noisy similarity search on analog in-memory hardware); HKU in-memory search with learning-to-hash on RRAM (npj Unconv. Comput. 2024); Mao et al. memristive memory-augmented NN 2204.07429; ACRONYM in-memory ANN 2606.03151 (Jun 2026); distance-based memory addressing 2609.06270 |
| 67 | state-space models (Mamba) on analog+digital hybrid hardware: which projections go analog, robustness of the recurrent scan | FAIL first: HPD, Hybrid Projection Decomposition for robust SSMs on analog CIM (2508.11935, BUAA, Aug 2025); further SSM/analog work 2602.16723, 2507.06079 |
| 68 | error-budget method on IBM ALBERT (Nat. Commun. 2025): which error term is furthest from its bound, then design for it | FAIL: the measured dominant terms are circuit (readout) noise and per-tile 7-bit quantization of partial sums across tiles. Circuit noise is periphery hardware (out of scope); the algorithmic levers for the tile-summation term are output-range spreading and calibration, already done by Karfakis & Gupta 2611.08693 (array-aware rotations) and by HWA training (AFM 2505.09663); our row reordering (idea 53) was also covered there. Drift term: GDC + recalibration cut 5% -> <1% already |
| 69 | analog+digital outside LLMs: (a) sparse/PDE solvers with analog approximate solve + digital iterative refinement, (b) wireless baseband/MIMO, (c) recommendation embedding tables | FAIL first on all three: (a) IBM mixed-precision IMC 1701.04279 (Nat. Electron. 2018), approximate-inverse preconditioners on analog 2107.06973, 2512.21164, "Achieving high precision in analog IMC systems" (PMC12779548), DATE 2026; (b) HKU 2205.03561 / 2308.10009, IMC deep MIMO detection 2508.17820, 2607.02842, Southampton IEEE JETCAS 2026; (c) ReCross 2509.10627, ProactivePIM 2402.04032 |
| 70 | fix why GDP stalls on outlier-heavy layers | FAIL: the stall is our simulator's missing RESET/refresh (SET-only pulses grow common mode to 0.4-0.7 gmax, up to 1.7% devices saturate; diag_gdp.py), not a weakness of IBM's real method; adding refresh is standard practice. Caveat recorded in premortem_49: our GDP baseline was weaker than IBM's real one at high iteration counts |
| 71 | training-free, closed-form reparametrization (channel scaling between layers, norm folding) to minimise expected output error under PCM noise, instead of HWA/AFM retraining | FAIL first: Karfakis & Gupta 2611.08693 Sec. 2 analyse rescaling explicitly (SmoothQuant-style scaling moves activation outliers into weights and amplifies device error on analog arrays) and beat it with centering + array-aware rotations; NORA (Hou et al. 2025) is analog rescaling; ROMER 2605.11800 and 2610.05318 cover training-free/PEFT robustness for LLMs on analog CIM |
| 72 | attack Karfakis & Gupta's own open problem ("closing the remaining gap for small LLMs", 2611.08693 conclusion) | FAIL Q2: the residual is small. Llama-3.2-1B: unmodified 36.4, K&G 42.8, AFM (HWA-trained) 45.5 mean accuracy; Phi-3-mini 72.9 / 78.4 / 79.7. Closing even half of a ~3-point gap is incremental, not "very strong". Only route would be stacking idea 49 (programming error feedback) on rotations, whose own margin over IBM GDP failed its gate |
| 73 | fleet-level analog serving (from META_review_55_72.md): route requests across chips of different drift age, fleet re-programming schedules, ensembling different chips' errors | No direct prior art found (closest: RACE-AIMC 2609.03149 per-device selective inference; distributed analog on-chip training, Adv. Intell. Syst. 2026), but FAIL Q2: measured drift loss is already <1% over 30 days with GDC + recalibration (IBM ALBERT), so fleet scheduling has little to win; ensembling K chips costs Kx energy and is equivalent to the K-devices-per-weight redundancy chips already use; no datacenter analog fleets exist yet to make it a current problem (row 46 similar) |

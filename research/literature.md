# Prior work map (checked 2026-11-29)

Rule for this file: a paper is listed only if its title and identifier were seen on a live
page (arXiv, DOI, publisher, PubMed Central). "Abstract read" means its abstract was read;
claims about what a paper does come ONLY from the abstract unless stated. Full texts were not
read, so "does not do X" below means "the abstract does not say X", not "the paper never does X".

## 1. Real analog-AI chips (measured hardware)

| work | what it shows | id | checked |
|---|---|---|---|
| Le Gallo et al., "A 64-core mixed-signal in-memory compute chip based on phase-change memory for deep neural network inference", Nature Electronics 6, 680–693 (2023) | 14 nm, 64 cores of 256x256 PCM; ResNet and LSTM near software accuracy; 63.1 TOPS peak, 9.76 TOPS/W | arXiv 2212.02872, doi 10.1038/s41928-023-01010-1 | abstract read |
| NeuRRAM, Wan, Kubendran et al., Nature 2022 (exact title not seen) | RRAM compute-in-memory chip for "efficient, versatile, and accurate AI inference" (IEEE Brain newsletter title) | PMC9385482 | existence only |
| Zhou et al., "AnalogNets: ML-HW co-design of noise-robust TinyML models and always-on analog CiM accelerator" (2021) | 14 nm PCM always-on accelerator; training for drift / read noise / ADC gain; validated on real hardware | arXiv 2111.06503 | abstract read |
| Intel ETANN 80170 (1989): "An electrically trainable artificial neural network (ETANN) with 10240 'floating gate' synapses" | early commercial analog neural chip | Computer History Museum blog; scilit record | existence only |
| Mythic M1076 analog matrix processor (flash-based, edge AI) | commercial analog inference product | mythic.ai product brief (2022) | existence only; company status not checked |

## 2. Training methods for imperfect analog hardware

| work | what it does | wire resistance (IR drop)? | trains over a random family of chips? | id |
|---|---|---|---|---|
| Joshi et al., "Accurate deep neural network inference using computational phase-change memory", Nat. Commun. 2020 | noise-injection training + clipping on PCM | not checked | not checked | arXiv 1906.03138, PMC7235046 |
| Rasch et al., "Hardware-aware training for large-scale and diverse deep learning inference workloads using in-memory computing-based accelerators", Nat. Commun. 2023 | HW-aware training for CNN/RNN/transformers, iso-accuracy on many | not in abstract | not in abstract | arXiv 2302.08469, doi 10.1038/s41467-023-40770-4 |
| Joksas et al., "Nonideality-aware training for accurate and robust low-power memristive neural networks", Adv. Sci. 2022 | nonideality-aware training using measured device data | not in abstract | not in abstract | arXiv 2112.06887, doi 10.1002/advs.202105784 |
| Drolet et al., "Hardware-aware training techniques for improving robustness of ex-situ neural network transfer onto passive TiO2 ReRAM crossbars" (2023) | dropout / reparametrisation / regularisation for passive crossbars; toy data (half-moons), simulation from device data | sneak paths, not IR drop | no explicit distribution | arXiv 2305.18495 |
| Zhang & Hu, "Mitigate parasitic resistance in resistive crossbar-based convolutional neural networks" (2019) | mapping + mitigation algorithm for wire resistance; MNIST / CIFAR-10 | **yes** | no | arXiv 1912.08716 |
| Victor et al., "WAGONN: weight bit agglomeration in crossbar arrays for reduced impact of interconnect resistance on DNN inference accuracy" (2024) | training-free remapping; ResNet-20/CIFAR-10 47.8 -> 83.5% | **yes** | no (variation only as a test) | arXiv 2406.14706 |
| "Offline training-based mitigation of IR drop for ReRAM-based deep neural network accelerators" (UNIST) | offline training against IR drop | **yes** (title) | not checked | aigs.unist.ac.kr PDF; existence only |
| Karfakis & Gupta, "Enabling retraining-free accurate inference in analog compute in memory accelerators" (Nov 2026) | no retraining: input centering + Hadamard rotations; up to 14B-parameter LLMs | not in abstract | no ("without training any weights") | arXiv 2611.08693 |

**Consequence for us:** "train the network with the IR-drop physics inside" (our Exp 2) is
NOT new: at least three groups attack IR drop by training or mapping. What we have not yet
found in any abstract is our Exp 3 idea: training over a randomised FAMILY of chips
(wire resistance + faults + noise + tiling drawn fresh during training). This is a lead, not a
novelty claim: full texts of the closest papers must be read before we say it.

## 3. Training ON the analog chip (not only inference)

| work | id |
|---|---|
| Gokmen & Vlasov, "Acceleration of deep neural network training with resistive cross-point devices: design considerations", Front. Neurosci. 2016 (the "RPU") | arXiv 1603.07341, doi 10.3389/fnins.2016.00333 |
| "Algorithm for training neural networks on resistive device arrays" (Tiki-Taka; Gokmen et al., authors not checked), Front. Neurosci. 2020 | arXiv 1909.07908, doi 10.3389/fnins.2020.00103 |
| Equilibrium propagation in analog resistive networks (Kendall, Scellier et al. 2020; exact title not seen) | arXiv 2006.01981 |
| Wright et al., "Deep physical neural networks trained with backpropagation", Nature 601 (2022) | arXiv 2104.13386, doi 10.1038/s41586-021-04223-6 |

## 4. Simulators and tools (what we should compare our simulator against)

| tool | note | id |
|---|---|---|
| IBM aihwkit (Rasch et al., IEEE AICAS 2021) | PyTorch analog simulator; noise/drift models calibrated on PCM. Its docs contain an IR-drop tile module (`analog_mvm_irdrop_t`) - so IR drop is simulated there too | arXiv 2104.02184; aihwkit.readthedocs.io |
| NeuroSim ("NeuroSim simulator for compute-in-memory hardware accelerator: validation and benchmark", Front. AI 2021) | circuit-level CIM simulator, validated against silicon | doi 10.3389/frai.2021.659060 |
| IMAC-Sim (2023) | circuit-level in-memory analog simulator | arXiv 2304.09252 |

## 5. Surveys / perspectives

* Ulmann, ..., Böttcher, "Analog and hybrid computing in the 21st century" (Nov 2026, 21 authors). arXiv 2611.00446. Abstract read.
* "Hardware implementation of memristor-based artificial neural networks", Nat. Commun. 2024, doi 10.1038/s41467-024-45670-9 (review; existence only).

## Not verified / dropped
* A news item claims the "first memristor-based cellular neural network" (R&D World). The
  paper behind it was not identified, so it is not used anywhere.

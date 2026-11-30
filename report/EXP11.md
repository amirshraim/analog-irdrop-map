# Experiment 11: which IR-drop model is right, and where do real chips sit?

Veqic Analog Lab, 2026-11-30. Follows [EXP10.md](EXP10.md). Script: `experiments/exp11.py`
(hypotheses committed in f70f6b0 before the first run); data: `results/exp11.json`, `exp11.log`.

## A. ngspice as referee at network scale

ngspice (standard circuit simulator, independent of both codes) solved full matrix-vector
products, all rows driven at once, on 256x64, 512x64 and 576x64 arrays (uniform random
conductances in [0, 0.5] G_max, and the G+ array of a trained ResNet-20 layer), 3 random
inputs each, r in {7.5e-5, 7.5e-4, 2e-3}. Relative error vs ngspice (median over inputs):

| array | r | ours (exact KCL) | aihwkit ir_drop | no IR model (ideal) | ngspice output / ideal |
|---|---|---|---|---|---|
| 256x64 | 7.5e-5 | 1.3e-7 | 0.19 | 0.42 | 0.71 |
| 512x64 | 7.5e-5 | 1.2e-7 | 0.13 | 1.3 | 0.43 |
| 576x64 | 7.5e-5 | 1.1e-7 | 0.29 | 1.6 | 0.39 |
| 576x64 trained | 7.5e-5 | 1.0e-7 | 1.37 | 1.76 | 0.36 |
| 256x64 | 7.5e-4 | 3.8e-8 | 18 | 3.1 | 0.25 |
| 512x64 | 7.5e-4 | 5.2e-8 | 3,250 | 6.9 | 0.13 |
| 576x64 | 7.5e-4 | 3.8e-8 | 7,630 | 7.9 | 0.11 |
| 576x64 trained | 7.5e-4 | 1.9e-7 | 14,200 | 8.4 | 0.11 |
| 256x64 | 2e-3 | 7.3e-8 | 932 | 6.7 | 0.13 |
| 512x64 | 2e-3 | 7.6e-8 | 127,000 | 14 | 0.07 |
| 576x64 | 2e-3 | 7.5e-8 | 235,000 | 15.7 | 0.06 |
| 576x64 trained | 2e-3 | 6.6e-8 | 209,000 | 16.8 | 0.06 |

Pre-registered: **H1 pass** (ours within 2e-7 of ngspice everywhere; max 1.9e-7 < 1e-5).
**H2 pass** (aihwkit error > 10% on every >= 512-row array at r >= 7.5e-4; it is 3,000x-235,000x
and the outputs change sign). **H3 pass** (at r 7.5e-5 aihwkit is closer to ngspice than the
ideal product). So: our solver is exact at network scale; aihwkit's ir_drop is a usable
approximation at small r and invalid at large r. Setting aihwkit's input resolution to 8 bits
instead of ideal does not change this (checked, same numbers). Exp 10's aihwkit numbers at
r 7.5e-4 and 2e-3 therefore do not test the physics; the failed pre-registered H6a stays
recorded as failed, with this explanation.

## B. Correction of a label used since Exp 6, and where real chips sit

Exp 6 named the scenario r = 7.5e-4 "aihwkit", from aihwkit's docstring ("5mS maximal
conductance ... 0.15/0.35 Ohm"). aihwkit's **code** uses `ir_drop_g_ratio = 1/0.35/5e-6`, i.e.
5 µS, and Rasch et al. 2023 (read in full, research/novelty.md) state 0.35 Ω x 5 µS. With 5 µS
the ratio is r = 1.75e-6, about 400x smaller. **The "aihwkit" label on r 7.5e-4 was wrong**;
the value itself is still a legitimate point for low-resistance devices (see table), but it is
not IBM's operating point.

r = wire resistance per cell x maximum device conductance, from sources read for this work:

| source | device / chip | G_max | wire per cell | r |
|---|---|---|---|---|
| Rasch et al. 2023 / aihwkit code | IBM PCM (model) | 5 µS | 0.35 Ω | 1.8e-6 |
| aihwkit PCMLikeNoiseModel | PCM, measured-device fit | 25 µS | 0.15-0.35 Ω | 3.8e-6 - 8.8e-6 |
| Wan et al. Nature 2022 (NeuRRAM, 256x256 cores) | RRAM chip, 130 nm | 40 µS (CNNs) | not given; 0.15-1 Ω assumed | 6e-6 - 4e-5 |
| Zhang & Hu 2019 | RRAM (sim) | R_on 15 kΩ | 1 Ω | 6.7e-5 |
| Rossetti et al. 2026 (sim params; 64x64 hardware) | memristor | 224.8 µS | 0.35 Ω | 7.9e-5 |
| Lee et al. TCAD 2023 | RRAM (sim) | LRS 1 kΩ | 0.1-2 Ω | 1e-4 - 2e-3 |
| Morsali, Choori, Ahn, Stan, "Fixed-Bias Stream Computing in Filamentary RRAM Crossbars: A Measurement-Calibrated Device-Circuit Study", Micromachines 17(11):1269 (2026), doi:10.3390/mi17111269, PMC13805600 — measured devices (Table 2) | HfO2 / TiO2 RRAM | LRS 2.0 / 0.54 kΩ | not given; 0.35 Ω assumed | 1.8e-4 / 6.5e-4 |

Measured array-level IR data found (Crafton et al. ISCAS 2022, 40 nm RRAM 256x256: ~30 µV per
word line, 8 rows active; Rossetti 2026: 64x64 hardware DFT NRMSE 17.5% uncompensated) do not
report the wire resistance and conductances together, so they cannot calibrate r directly.

**Consequence.** Chips built for analog AI (PCM, NeuRRAM-class RRAM, µS conductances) sit at
r ~ 1e-6 to 1e-4. In Exp 10 at r 1e-5 and 6.7e-5, the noise-injection baseline with
calibration is as good as or better than chip-family training (89.3 vs 87.7; 89.1 vs 87.5 at
eta 0). The large Exp 10 gains (+31 points) are at r >= 7.5e-4, which needs kΩ-class devices
with ~1 Ω wires. Those exist as devices (Morsali et al. 2026, Micromachines, doi:10.3390/mi17111269; Lee 2023), but the chips we found
avoid them, presumably for energy. **On mainstream analog-AI chips the method, as trained in
Exp 10, does not beat the baseline.**

## C. What I do next (decided)

Experiment 12: re-anchor the chip family to the sourced range above (r log-uniform over
1e-6 to 2e-3, array heights 256/512 like NeuRRAM and aihwkit), keep everything else, and test
two things with pre-registered criteria: (1) does family training stop costing accuracy on
realistic chips (r <= 1e-4), and (2) does it keep its advantage on the low-resistance end.
If it still costs accuracy on realistic chips, the paper's claim is narrowed to
low-resistance / large-array hardware, stated as such.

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

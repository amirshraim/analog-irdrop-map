# Deep pass: on-chip weight capacity for analog LLM inference (2026-12-01)

Question: how many weights fit on an analog chip, can an *algorithm* raise that, and is anything
there first and important?

## Real chip numbers (primary sources)
| chip | devices | weights | devices per weight |
|---|---|---|---|
| IBM 14 nm PCM speech chip (Ambrogio et al., Nature 2023, 10.1038/s41586-023-06337-5) | 35 M PCM on 34 tiles per chip; RNNT: >140 M devices on 5 chips | RNNT: >45 M weights on 5 chips (~9 M per chip) | ~3.1 |
| IBM 14 nm ALBERT demo (Nat. Commun. 2025, 10.1038/s41467-025-63794-4) | 28.3 M | 7.1 M (shared over 12 layers) | 4 |
| NeuRRAM (Wan et al., arXiv 2108.07879) | differential RRAM pair | | 2 |

**Size of the gap.** At ~9 M weights per chip, an 8 B-parameter LLM needs roughly 900 chips.
The gap is about three orders of magnitude.

## What an algorithm can do about it
* The only algorithmic lever on density is devices per weight, from 4 down to 1, so at most ~4x.
  That cannot close a ~1000x gap.
* Removing redundancy also costs precision. The 4-device scheme exists to cut programming error.

## Existing fixes and owners (last 12-24 months first)
* **3D stacking + MoE:** IBM, "Efficient scaling of LLMs with mixture of experts and 3D analog
  in-memory computing", Nat. Comput. Sci., Jan 2025 (10.1038/s43588-024-00753-x). This is
  the real fix (hardware), owned by IBM.
* **Heterogeneous analog/digital MoE:** arXiv 2603.02633 (Mar 2026), noise-sensitive experts
  and attention kept digital.
* **Weight sharing across layers:** IBM ALBERT demo (2025); TIDAL-Net (2511.00044). See
  candidate 38.
* **Splitting a weight across devices:** Mackin et al., optimized weight programming (Nat.
  Commun. 2022); IBM patent on conductance pairs of varying significance.
* **Mixed precision per layer under area limits:** LRMP (arXiv 2312.03146; Frontiers AI 2024).
* **Denser devices / multi-level cells:** many device papers, e.g. 2606.22621. Device work,
  not algorithm.

## Pre-mortem (candidate 43: algorithmic increase of weight capacity)
* **Q1, real:** yes, very large. The gap is about 1000x for 8 B models.
* **Q2, simpler fix:** yes. 3D stacking, MoE, and digital offload attack the problem
  directly. The algorithmic lever is at most ~4x.
* **Q3, first:** no. Per-layer precision/area allocation (LRMP) and the device split (Mackin)
  already exist, and IBM owns weight sharing and 3D MoE.
* **Q4, main-track result:** no. The best case, a few x density at the same accuracy, is an
  incremental mapping result inside IBM's area.

**Decision: FAIL (Q2, Q3, Q4).** No experiment.

## What this deep pass teaches
The capacity problem is real and important, but it is a *hardware* problem (memory density and
3D integration). Algorithms move it by a small constant factor. This adds to the lesson:
*important* bottlenecks in analog AI today are mostly owned by device and integration groups
with silicon.

# Gap map: crowded, niche, forgotten (2026-11-29)

Data: `counts_2026-11-29.json` (OpenAlex papers per year, title/abstract keyword match),
reproduce with `python -m research.crowding --from research/counts_2026-11-29.json`, or fetch
live with `python -m research.crowding`. Labels come from a simple rule in `crowding.py`
that was written AFTER seeing the counts (description, not a test).

**How much to trust this:** keyword counts are a rough thermometer. They undercount (papers that
use other words are missed; e.g. "hardware-aware training" finds only 115 papers, clearly far
fewer than exist under names like "noise-aware training") and overcount (off-topic matches).
2026 is a partial year. Use them to compare directions, not as absolute sizes.

| direction | papers/yr 2016-20 | papers/yr 2021-25 | peak year (count) | label |
|---|---|---|---|---|
| in-memory computing (whole field) | 169 | 604 | 2026 (976) | crowded |
| RRAM + neural network | 66 | 120 | 2021 (130) | crowded |
| phase-change memory + neural network | 23 | 34 | 2026 (41) | active |
| conductance drift | 5 | 18 | 2026 (60) | active |
| in-memory computing + transformer | 0 | 13 | 2026 (53) | niche, growing fast |
| IR drop + crossbar | 5 | 8 | 2026 (20) | niche |
| stuck-at faults + crossbar | 8 | 9 | 2026 (16) | niche |
| domain randomisation + in-memory | 0 | 0.2 | 2024 (1) | almost empty |
| **cellular neural networks (Chua)** | 106 | 83 | **2002 (556)** | **forgotten** (-85% from peak) |
| **analog VLSI + neural network** | 3 | 3 | **2002 (69)** | **forgotten** (-95%) |
| **on-chip learning + analog** | 6 | 7 | **2002 (30)** | **forgotten** |
| resistive processing unit (on-chip training) | 2 | 2 | 2024 (5) | niche |
| analog computer + differential equations | 4 | 5 | 2019 (7) | niche, steady |
| Hopfield + analog circuit | 2 | 6 | 2025 (16) | niche |
| passive crossbar | 8 | 6 | 2026 (16) | niche |
| floating gate + neural network | 10 | 21 | 2026 (39) | active |
| charge-domain in-memory | 2 | 29 | 2026 (50) | active, growing |
| equilibrium propagation | 5 | 19 | 2026 (77) | active, growing |
| physical neural network | 2 | 22 | 2026 (88) | active, growing fast |
| ECRAM | 1 | 20 | 2025 (39) | active, growing fast |

## Candidate directions for Step 3 (not chosen yet)

Each candidate states what is known, what we already have, and what would make it ours.

**A. Training for a whole FAMILY of unknown chips (continuation of our Exp 3).**
Niche: IR-drop work is ~8 papers/yr and only one paper matches "domain randomization" +
"in-memory". The closest IR-drop papers we read (Zhang & Hu 2019, WAGONN 2024) fix one hardware
model; none of the abstracts we read trains over a random family. We already have a working
result (DR+clip passed a pre-registered test). Risk: the full texts of Rasch 2023, the UNIST
IR-drop paper and aihwkit's IR-drop tile have not been read; one of them may already do it.
Needed before claiming anything: read those full texts; reproduce on a second simulator.

**B. Analog ON-CHIP learning (the chip trains itself, not only runs).** Forgotten: peaked
2002, ~7 papers/yr now. Almost all modern analog AI is inference-only (both measured chips in
literature.md are inference). Modern devices (ECRAM, growing fast) were built for this.
Our simulator would need write/update physics (asymmetric, noisy conductance steps) - new work.

**C. Cellular neural networks on modern analog devices.** Biggest "forgotten" field by volume
(556 papers in 2002, ~80 now). A grid of locally connected analog cells - local wires only, so
by construction much less IR drop than a big crossbar, which is exactly the weakness we
measured. Nobody in our reading list connects the two. Risk: we have not surveyed CNN
literature at all; the "memristor CNN" revival is reported in news but not verified by us.

**D. Analog ODE solvers / analog computers.** Tiny and steady (~5/yr); a 2026 perspective
(Ulmann et al.) surveys modern analog and hybrid computing. Further from "AI", so lower priority for our goal.

Recommendation (to be confirmed by Amir): A first, because it is cheapest to verify (we already
have the code and results) and the novelty check is a few days of reading; C as the "forgotten"
bet that connects directly to our own measured weakness.

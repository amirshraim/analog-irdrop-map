# Why ideas 55-72 failed (2026-12-01/02) and what direction avoids it

All rows are in research/inventory_open_problems.md. Four failure types:

1. **Prior art within 3-12 months** (55, 57, 58, 59, 61, 62, 66, 67, 69, 71): low-bit DACs, low-rank correction,
   analog/digital mapping, ADC precision/skipping, noise as a resource, device redundancy, vector search, SSMs,
   solvers/baseband/recommendation, training-free reparametrization. The field (IBM Zurich, Princeton/EnCharge,
   HKU, PKU, BUAA, Jülich) covers every component-level topic, often within weeks of each other.
2. **Hardware or proprietary scope** (63, 65, 68): the dominant measured errors (readout circuit noise, per-tile
   quantization, temperature) are periphery hardware; company chip data is not public.
3. **Measured gain below the gate** (49b/49c, 56, 60, 72): our own tests produced real but modest effects
   (2.4x vs IBM GDP with a baseline caveat; tau 4.3 for analog self-drafting; no sink-token effect; ~3-point gap left).
4. **Unverifiable** (64, 70): public data lacks targets; a "weakness" of IBM GDP was our simulator's missing refresh.

## Direction that avoids all four
Component-level problems inside one chip are saturated. What no group has a public result on is **system scale**:
many analog chips, each with its own programming error and drift age, serving one model to many users.
Questions that only exist there: chip-to-chip output disagreement, routing requests across chips of different
drift age, when to re-program which chip in a fleet, and whether a fleet can use chip diversity (ensembling
different chips' errors). These are algorithmic (scheduling/routing/aggregation), testable in simulation with the
measured PCM model, and need no new hardware. Next: prior-art check for fleet-level analog serving, then a gate.

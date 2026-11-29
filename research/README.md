# research/ — what others have done, and where the open ground is

Step 1 of the lab plan: map prior work before doing more experiments, so we do not repeat it.

| file | what |
|---|---|
| `literature.md` | prior work, each entry checked against a live page; what was and was not read |
| `gaps.md` | crowded vs niche vs forgotten directions, with candidate directions for the next step |
| `crowding.py` | reproducible paper counts per year (OpenAlex) for 21 fixed queries |
| `counts_2026-11-29.json` | the counts fetched on 2026-11-29 |
| `energy_check.md` | check of the digital energy constants used in Experiment 4 |
| `SUMMARY_ar.md` | plain-language summary in Arabic |

    python -m research.crowding --from research/counts_2026-11-29.json   # offline
    python -m research.crowding                                          # live refetch

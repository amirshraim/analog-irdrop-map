# Check of the digital energy constants in `cim/energy.py` (2026-11-29)

Source: M. Horowitz, "1.1 Computing's energy problem (and what we can do about it)", ISSCC 2014.
The table is Fig. 1.1.9, "Rough energy costs for various operations in 45nm 0.9V". In both PDF
copies read (pages.cs.wisc.edu, gwern.net) the figure is an image and its numbers are not
machine-readable, so the figure itself was NOT read.

| constant | value in code | status |
|---|---|---|
| 8-bit add | 0.03 pJ | matches a third-party transcription (gist "on_chip_energy.py", attributed to Horowitz). Secondhand. |
| 8-bit multiply | 0.2 pJ | same as above. Secondhand. |
| SRAM, 5 pJ per 32-bit read (8 KB) | 1.25 pJ/byte | NOT verified. Paper text says "a cache fetch is 20pJ" (size not stated). |
| DRAM, 640 pJ per 32-bit access | 160 pJ/byte | NOT verified. Paper text: "The energy cost of a DRAM access (1 to 2nJ)" and DRAM I/O "over 20pJ/bit"; "10pJ/bit, 0.6nJ/8B" with better I/O. |

**What this means for Experiment 4:** the compute-only comparison (1.09 nJ) rests on
secondhand-but-consistent numbers. The SRAM and DRAM comparisons ("11x", "0.09%") rest on
unverified numbers; the paper's own text suggests SRAM fetches may cost more than 5 pJ
(which would favour analog more), but widths are not stated. Do not quote the SRAM / DRAM
ratios until someone reads Fig. 1.1.9 directly (a human looking at the PDF image is enough).

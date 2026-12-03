# Where does IR drop matter for analog in-memory computing?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24711651.svg)](https://doi.org/10.5281/zenodo.24711651)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)

Code, raw data and paper for:

> **Amir Shraim.** *Where Does IR Drop Matter for Analog In-Memory Computing? A Circuit-Validated
> Design Map, and the Limits of an Approximate IR-Drop Model.* Preprint, 2026.
> Zenodo, 2026. DOI: [10.5281/zenodo.24711651](https://doi.org/10.5281/zenodo.24711651) ·
> PDF: [`paper/arxiv/main.pdf`](paper/arxiv/main.pdf)
> DOI: [10.5281/zenodo.24711651](https://doi.org/10.5281/zenodo.24711651) (Zenodo preprint, CC BY 4.0)

**Status and limits.** This is a preprint and has not been peer-reviewed yet. All results come
from simulation: the IR-drop solver is checked against the ngspice circuit simulator, and the
device parameters come from published measured chips, but nothing here was measured on a
physical chip.

Contact: amirjshraim@gmail.com · [LinkedIn](https://www.linkedin.com/in/amirshraim/)

## What is in the paper, in four lines

1. An exact IR-drop (wire-resistance) solver for network-scale crossbars, validated against the
   ngspice circuit simulator to 2e-7, and a check showing that aihwkit 1.2.0's approximate IR-drop
   model is fine for weak IR drop but diverges for strong IR drop.
2. A pre-registered design map (ResNet-20 / CIFAR-10, 5 seeds, 95% CIs) over the IR-drop strength
   k = (wire resistance per cell x max device conductance) x (rows per bit line): where IR drop
   hurts, and whether noise-injection training, calibration, shorter arrays or training over a
   random chip family fixes it.
3. Chips built for analog AI today sit at k ~ 0.0005-0.01, where wire IR drop is too weak to
   change how the network should be trained (a negative result).
4. Shorter arrays are the strongest single remedy; on top of them, at equal hardware cost,
   family training still adds +4 and +37 points at k 0.41 and 0.82 (Exp 16).

## Install

```bash
git clone https://github.com/amirshraim/analog-irdrop-map
cd analog-irdrop-map
pip install -r requirements.txt
python -m pytest -q tests          # unit and physics tests (test_spice needs ngspice)
```

CIFAR-10 is downloaded on first use to `~/.cache/veqic` (set `VEQIC_DATA` to change this).
Trained networks are cached in `~/.cache/veqic/exp10`. To skip the 1-hour digital pretraining,
use the shipped checkpoint:

```bash
mkdir -p ~/.cache/veqic/exp10 && cp results/exp10_pretrained.pt ~/.cache/veqic/exp10/pretrained.pt
```

## Reproducing the paper

Every experiment script starts with its pre-registered hypotheses (committed before the run).
Times are for 4 CPU cores. Raw per-chip results are already in `results/`, so the `judge` steps
and the figures can be rerun in seconds without any training.

| paper item | command(s) | output in `results/` | time |
|---|---|---|---|
| Table 1, Exp 5-9 (MLP / Fashion-MNIST) | `python -m experiments.exp5` ... `python -m experiments.exp9` | `exp5.json` ... `exp9.json` | 30-60 min each |
| §5.3 scale-up, Exp 10 | `python -m experiments.exp10 train`, `eval`, `judge` | `exp10_eval.jsonl`, `exp10.json` | several hours |
| Fig. 1, Table 2 (IR model vs ngspice), Exp 11 | `python -m experiments.exp11` (needs ngspice, aihwkit) | `exp11.json` | minutes |
| §5.4 real-chip family, Exp 12 | `python -m experiments.exp12 train`, `eval`, `judge` | `exp12_eval.jsonl`, `exp12.json` | several hours |
| Fig. 2, Table 3 (design map), Exp 13 | `python -m experiments.exp13 eval`, `judge` (after Exp 10 + 12 train) | `exp13_eval.jsonl`, `exp13.json` | ~1-1.5 h |
| §5.5 8-bit ADC, Exp 14 | `python -m experiments.exp14 eval`, `judge` | `exp14_eval.jsonl`, `exp14.json` | ~1-1.5 h |
| Table 4, shorter arrays (counts) | computed in the paper from the ResNet-20 layer shapes | | |
| Table 5, family training on 128-row arrays, Exp 16 | `python -m experiments.exp16 train`, `eval`, `judge` | `exp16_eval.jsonl`, `exp16.json` | ~3-4 h |
| §5.7 7 nm arrays, Exp 17 | `python -m experiments.exp17 eval`, `judge` (after Exp 10 + 12 train) | `exp17_eval.jsonl`, `exp17.json` | ~1 h |
| Figures | `python paper/arxiv/make_figs.py` | `paper/arxiv/figs/` | seconds |
| PDF | `cd paper/arxiv && latexmk -pdf main.tex` | `main.pdf` | seconds |

## Layout

```
cim/            simulator: crossbar mapping, exact IR-drop solver (nonideal.py, irfast.py),
                ngspice netlists (spice.py), PCM model (pcm.py), ResNet-20 on crossbars (cnn.py)
experiments/    one script per experiment (exp0 ... exp16); docstring = pre-registration
results/        raw results (*.jsonl per chip, *.json summaries, logs, figures)
tests/          physics and unit tests, including the ngspice comparison
paper/arxiv/    LaTeX source, figures, compiled PDF, arXiv upload package
report/         detailed lab reports per experiment (EXP10-16.md, REPORT.md for Exp 5-9),
                chronological lab notebook, Arabic summaries
research/       literature map, novelty check, notes for the next research line
```

`experiments/exp15.py`, `dev17_7nm.py`, `cim/rotate.py` and `research/premortem_*.md` belong to the next research
line and are not used by the paper.

## Citing

If you use this code or data, please cite the preprint (GitHub's "Cite this repository" button
reads [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{shraim2026irdrop,
  author    = {Shraim, Amir},
  title     = {Where Does IR Drop Matter for Analog In-Memory Computing? A Circuit-Validated
               Design Map, and the Limits of an Approximate IR-Drop Model},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24711651},
  url       = {https://doi.org/10.5281/zenodo.24711651}
}
```

## License

Code is released under the [MIT License](LICENSE).

<div align="center">

# vr-resilience

**Topological resilience of EEG-based functional networks during virtual reality-induced emotional states**

[Min Jae Lee](https://github.com/leeminjae007), Gang Wang, Won Hee Lee

*Frontiers in Human Neuroscience · Cognitive Neuroscience · 2026*

[![Article](https://img.shields.io/badge/Frontiers-2026-185a82?style=flat-square)](https://doi.org/10.3389/fnhum.2026.1777965)
[![DOI](https://img.shields.io/badge/DOI-10.3389%2Ffnhum.2026.1777965-007d71?style=flat-square)](https://doi.org/10.3389/fnhum.2026.1777965)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![Notebook](https://img.shields.io/badge/Jupyter-Notebook-e16a29?style=flat-square&logo=jupyter&logoColor=white)](Resilience.ipynb)

[Paper](https://doi.org/10.3389/fnhum.2026.1777965) · [Quick start](#quick-start) · [Notebook](Resilience.ipynb) · [VREED data](docs/data.md) · [Analysis guide](docs/analysis.md) · [Citation](#citation)

<img src="assets/figure1.jpg" width="100%" alt="Figure 1. EEG coherence matrices are converted to binary graphs. Nodes are removed in order of betweenness centrality or at random to measure network resilience.">

<sub>Figure 1 from <a href="https://doi.org/10.3389/fnhum.2026.1777965">Lee, Wang and Lee (2026)</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></sub>

</div>

## Overview

How well do EEG networks stay connected when their most central nodes disappear? This project compares **targeted attacks** and **random failures** during positive, neutral and negative experiences in virtual reality.

The study used 2,043 trials from 19 VREED participants. Each trial yields a 59-electrode coherence network for each of six frequency bands. As nodes are removed, the analysis tracks global efficiency and the size of the largest connected component.

| Stage | Implementation |
| --- | --- |
| [EEG connectivity](vreed/coherence.py) | Read preprocessed EEGLAB trials, match valence ratings and estimate magnitude-squared coherence. |
| [Graph construction and attacks](vreed/networks.py) | Build a binary graph, rank nodes by betweenness and compare targeted removal with a seeded random order. |
| [Statistics](vreed/statistics.py) | Compare valences at each removal step and estimate paired effect sizes for areas under the curves. |
| [Figures](vreed/plot.py) | Plot both network measures by band, with participant means and standard deviations. |

## Quick start

Use a fresh Python 3.13 environment. The demo generates synthetic EEG and runs without access to the study recordings.

```bash
git clone https://github.com/leeminjae007/vr-resilience.git
cd vr-resilience
python -m pip install -r requirements.txt
python -m vreed demo --out runs/demo
```

Open `runs/demo/backbone_targeted.png` and `runs/demo/backbone_random.png` to compare the removal orders. The same folder contains the curves, statistical tables and run settings. Choose a new output directory for each run.

For an interactive walkthrough, open [Resilience.ipynb](Resilience.ipynb) in Jupyter with the same environment. The [earlier notebook](archive/Resilience.ipynb) preserves the source cells from the original VR-EEG repository, with stored outputs removed.

## Run the study analysis

Obtain the preprocessed recordings and ratings from the authors of [Yu et al. (2022)](https://doi.org/10.1016/j.bspc.2021.103349) under the applicable data agreement. The [data guide](docs/data.md) shows the directory layout and exact frequency bins. Recordings, individual ratings and trial-level results are excluded from the repository.

```bash
python -m vreed run --data ../VREED --methods backbone topk --out runs/study
```

To compare alternative graph definitions on the same cached matrices, create the cache once and select a band.

```bash
python -m vreed cache --data ../VREED
python -m vreed run --data ../VREED --cached --bands alpha --methods backbone mst topk --out runs/alpha
```

**Reproducibility notes.** The archived analysis added strong connections to the spanning tree. Use `backbone` for that graph, `mst` for the tree alone and `topk` for proportional thresholding. The current pipeline uses participant IDs for paired AUC estimates. The [analysis guide](docs/analysis.md) explains the earlier grouping approximation, the scope of FDR correction and validation against saved results.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Citation

```bibtex
@article{lee2026resilience,
  author  = {Lee, Min Jae and Wang, Gang and Lee, Won Hee},
  title   = {Topological resilience of {EEG}-based functional networks during virtual reality-induced emotional states},
  journal = {Frontiers in Human Neuroscience},
  year    = {2026},
  volume  = {20},
  pages   = {1777965},
  doi     = {10.3389/fnhum.2026.1777965}
}
```

## License

The code retains the [Apache License 2.0](LICENSE) from the original project. The article figure is credited above. VREED data access is governed by the dataset providers.

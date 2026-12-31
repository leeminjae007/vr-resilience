<div align="center">

# vr-resilience

**Topological resilience of EEG-based functional networks during virtual reality-induced emotional states**

[Min Jae Lee](https://github.com/leeminjae007), Gang Wang, Won Hee Lee

*[Frontiers in Human Neuroscience](https://doi.org/10.3389/fnhum.2026.1777965) · Cognitive Neuroscience · 2026*

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3274a0?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-e16a29?style=flat-square&logo=jupyter&logoColor=white)](Resilience.ipynb)

[Overview](#overview) · [Quick start](#quick-start) · [Data access](#data-access) · [Citation](#citation)

<img src="assets/figure1.jpg" width="100%" alt="EEG coherence matrices are converted to binary graphs. Nodes are removed in order of betweenness centrality or at random to measure network resilience.">

<sub>Figure 1 from <a href="https://doi.org/10.3389/fnhum.2026.1777965">Lee, Wang and Lee (2026)</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></sub>

</div>

## Overview

How resilient are EEG networks during positive, neutral and negative experiences in virtual reality? This study compares targeted and random node removal across six frequency bands by tracking global efficiency and the size of the largest connected component.

## Quick start

Run the demo with synthetic EEG in a Python 3.13 environment. No study recordings are required.

```bash
git clone https://github.com/leeminjae007/vr-resilience.git
cd vr-resilience
python -m pip install -r requirements.txt
python -m vreed demo --out runs/demo
```

The demo saves figures and statistical tables in `runs/demo/`. Open [Resilience.ipynb](Resilience.ipynb) for an interactive example and instructions for running the analysis on VREED.

## Data access

Request the preprocessed EEG recordings and trial ratings from the corresponding author of [Yu et al. (2022)](https://doi.org/10.1016/j.bspc.2021.103349). Access is subject to the VREED data use agreement.

## Citation

Min Jae Lee, Gang Wang, and Won Hee Lee (2026). [Topological resilience of EEG-based functional networks during virtual reality-induced emotional states](https://doi.org/10.3389/fnhum.2026.1777965). *Frontiers in Human Neuroscience*, 20, 1777965.

[Citation file](CITATION.cff) · [Apache License 2.0](LICENSE)

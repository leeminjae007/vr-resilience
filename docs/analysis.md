# Analysis and reproducibility

The main entry point is [`python -m vreed`](../vreed/__main__.py). The [example notebook](../Resilience.ipynb) walks through synthetic data. See [data preparation](data.md) for the recording layout, class labels and frequency bins.

## Network construction

The analysis estimates coherence for every trial and band. The binary graph has one node per electrode. Weights are rounded to three decimal places before edge selection. This can introduce ties.

| Option | Edge selection for 59 nodes |
| --- | --- |
| `backbone` (default) | Start with a spanning tree and add strong edges toward a mean degree of 5. Ties at the cutoff can increase the edge count. |
| `mst` | Keep the spanning tree alone, with 58 edges. |
| `topk` | Select the strongest edges without a connectivity constraint. The original fraction of 0.0867 gives 148 edges. Use `--density 0.08` for 137 edges. |

The [article](https://doi.org/10.3389/fnhum.2026.1777965) describes a spanning tree and an approximately 8% threshold. The archived implementation used the **second** return value of `bct.backbone_wu(W, 5)`, which adds edges to the tree. For 59 nodes a tree alone has 58 of 1,711 possible edges (3.39%). The options above keep the two constructions explicit. Both use stronger coherence first. The top-k rule uses NumPy's ordering of the upper triangle to break ties. The pinned dependencies match the environment used to check the refactor.

```bash
python -m vreed run --data ../VREED --bands alpha --methods backbone mst topk --out runs/alpha
```

## Node removal

- **Targeted attack** ranks nodes by betweenness centrality once on the intact binary graph. Ties go to the higher channel index.
- **Random failure** uses one permutation for each valence, frequency band and trial index within valence. The default seed is 42. The same trial receives the same permutation for all graph methods.

Column zero represents the intact graph. Each subsequent column removes one node. With 59 channels the 59 samples span 0 through 58 removed nodes. The horizontal coordinate of the plots is 100 times the number removed divided by the initial node count.

Global efficiency (GE) is the mean reciprocal shortest-path distance over distinct remaining nodes. Disconnected pairs contribute zero. GE is undefined for the final singleton. Largest connected component size (LCC) counts nodes in the largest remaining component and ends at one.

## Statistical units

| Output | Unit | Calculation |
| --- | --- | --- |
| `profiles.csv` and PNGs | Participant | Average trial curves within participant and valence, then calculate the mean and sample SD across participants. |
| `stepwise.csv` | Trial | At each step run Welch's one-way ANOVA. For an omnibus p < .05 run Games–Howell tests and apply Benjamini–Hochberg correction to the three pairwise probabilities at that step. |
| `auc.csv` | Matched participant by default | Integrate each trial curve, average areas within participant and valence, and pair the available participants in each comparison. |

The pointwise tests follow the historical notebook. They treat repeated trials as independent, and the correction family is local to one step, band, graph, attack and metric. Interpret the resulting p values with those limits in mind. Blank fields indicate an undefined statistic or a comparison skipped by the omnibus rule.

The area under the curve (AUC) uses the original normalized 0–100 integration grid with equal spacing between stored steps. The undefined one-node GE endpoint contributes zero in this calculation. The paired effect size divides the mean of first-minus-second AUC differences by their sample standard deviation. The approximate 95% interval uses a t critical value with n − 1 degrees of freedom and a standard error of √((1 + d²/2) / n).

### Historical AUC estimates

The earlier AUC script split the trial rows of each condition into 19 contiguous blocks of nearly equal size. The true trial counts vary across participants. The default calculation therefore pairs on participant ID from the ratings file. Add `--legacy-blocks` to also write the historical approximation with `grouping=legacy_blocks`. Block positions cannot establish participant identity.

## Validation scope

Against the local study archives, all 12,258 coherence matrices matched at the stored precision. With these matrices, the two archived network rules reproduced all 98,064 saved curves across two removal orders and two measures. The legacy AUC option also matched the 72 effect sizes and intervals in the corresponding archived summary. Historical exports differ across analysis versions. These checks cover the specified arrays and calculations and do not establish exact reproduction of every reported statistic.

## Output files

Each run requires a new output directory. `run.json` records the input mode, parameters, trial counts and package versions. Each `curves/*.npz` contains a trial-by-step `values` array, local participant labels and original within-participant trial numbers. Keep these files with the study data. To inspect one result locally, run the following after the alpha example.

```python
import numpy as np

with np.load("runs/alpha/curves/backbone_alpha_targeted_GE_Positive.npz") as curves:
    print(curves["values"].shape)
```

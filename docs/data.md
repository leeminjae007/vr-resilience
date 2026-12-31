# VREED data and connectivity

Request the preprocessed recordings and trial ratings from the corresponding author of [Yu et al. (2022)](https://doi.org/10.1016/j.bspc.2021.103349), subject to the dataset's usage agreement. The [resilience paper](https://doi.org/10.3389/fnhum.2026.1777965) gives the access procedure in its Data availability statement. Keep the recordings, ratings and derived matrices outside the repository.

## Prepare the input folder

The pipeline starts with epoched EEGLAB data after the original dataset's quality control. Put each external `.fdt` beside its matching `.set`. A single `valence.txt` covers the entire cohort.

```text
VREED/
├── EEG/
│   ├── <subject_id>_epoched.set
│   └── <subject_id>_epoched.fdt
└── valence/
    └── valence.txt
```

The ratings file is tab-delimited and must include `subject_id` and `valence`. IDs must match the filename prefixes exactly, including leading zeros. For each participant, row order must match the order of epochs after trial exclusions. The loader checks trial counts. It cannot detect a permutation of the ratings within a participant.

The loader sorts the subject IDs and assigns local labels `S01`, `S02`, and so on. Trial numbers start at 1 for each participant. A rating below 5 gives `Negative`, 5 gives `Neutral`, and above 5 gives `Positive`. The study included 19 participants and 2,043 trials, with 696 negative, 639 neutral and 708 positive ratings.

## Inspect one trial

```python
from pathlib import Path
from vreed.coherence import iter_coherence

root = Path("VREED")
subject, trial, condition, band, matrix = next(iter_coherence(root, bands=["alpha"]))
print(subject, trial, condition, band, matrix.shape)
```

Each matrix contains the pairwise magnitude-squared coherence of 59 electrodes in the original channel order. The loader uses MNE to apply an average reference and subtract the baseline mean from −0.5 through 0 s. The analysis window contains 4,000 samples at 1,000 Hz, from 0 through 3.999 s.

For each trial, six overlapping segments of 1,024 samples are demeaned and multiplied by a symmetric Hann window. Adjacent segments overlap by 512 samples. We reuse the Fourier transforms across electrode pairs to compute Welch coherence, then average over frequency bins. Each matrix is rounded to three decimal places and its diagonal is set to zero before graph construction.

The original analysis used fixed FFT indices. The table gives the actual bins at a spacing of 1,000/1,024 Hz. The upper bound of each Python slice is excluded. In particular, the delta slice includes the DC bin. Filtering by the nominal frequency limits in the article would select different bins.

| Band | FFT slice | First and last bin (Hz) |
| --- | --- | --- |
| `delta` | `0:5` | 0.00–3.91 |
| `theta` | `5:9` | 4.88–7.81 |
| `alpha` | `9:15` | 8.79–13.67 |
| `beta` | `15:32` | 14.65–30.27 |
| `gamma` | `32:52` | 31.25–49.80 |
| `highgamma` | `52:83` | 50.78–80.08 |

## Reuse matrices

To run several graph analyses on the same trials, compute the matrices once.

```python
from vreed.coherence import write_cache

write_cache(root)
matrices = iter_coherence(root, cached=True, bands=["alpha"])
```

`write_cache` creates a new `coherence_matrix/` directory under the dataset root and refuses to overwrite one. The full study cache takes about 326 MiB. Each `{condition}_{band}_EEG.npy` file, such as `positive_alpha_EEG.npy`, has shape `(trials_in_condition, 59, 59)`. Within a condition, matrices follow sorted subject ID and then original epoch order.

Reading a cache requires the matching ratings file. New caches include a checksum for that file. If the EEG changes, build a fresh cache in a separate dataset folder. Original archives without a checksum are accepted after shape checks. Verify their trial order against the source ratings before use.

"""Connect trial data to network simulations, tests and summary plots."""

from collections import Counter, defaultdict
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .coherence import band_coherence, iter_coherence
from .networks import analyze_trial
from .statistics import VALENCES, auc_effects, stepwise_tests


def demo_inputs(seed=42, bands=("alpha", "highgamma")):
    """Small synthetic epochs with overlapping oscillatory sources, no study data."""
    rng = np.random.default_rng(seed)
    t = np.arange(4000) / 1000
    for person in range(1, 7):
        mixing = rng.normal(size=(16, 4))
        for trial, condition in enumerate(VALENCES, 1):
            phase = rng.uniform(0, 2 * np.pi, size=(4, 1))
            freq = np.array([10, 12, 56, 68])[:, None]
            sources = np.sin(2 * np.pi * freq * t + phase)
            x = mixing @ sources + 2 * rng.normal(size=(16, t.size))
            for band, matrix in band_coherence(x, bands).items():
                yield f"S{person:02d}", trial, condition, band, matrix


def simulate(inputs, methods, seed, density):
    """Preserve the original zero-based trial index per valence and band."""
    counters = Counter()
    members = defaultdict(list)
    curves = defaultdict(lambda: defaultdict(list))
    for subject, trial, condition, band, matrix in inputs:
        key = (band, condition)
        index = counters[key]
        counters[key] += 1
        members[key].append((subject, trial))
        for method in methods:
            results = analyze_trial(matrix, condition, band, index, method, seed, density)
            for attack, (ge, lcc) in results.items():
                curves[method, band, attack, "GE"][condition].append(ge)
                curves[method, band, attack, "LCC"][condition].append(lcc)
    if not curves:
        raise ValueError("No trials found")
    return members, curves


def summarize(values, subjects):
    """Average trials within participant, then compute mean and sample SD across IDs."""
    by_id = pd.DataFrame(values, index=subjects).groupby(level=0).mean()
    return pd.DataFrame(
        {
            "step": np.arange(values.shape[1]),
            "n": by_id.count(),
            "mean": by_id.mean(),
            "sd": by_id.std(),
        }
    )


def report(members, curves, folder, *, legacy_blocks=False, plots=True):
    """Save arrays, profile summaries, pointwise tests and paired AUC contrasts."""
    profile_rows, test_rows, effect_rows = [], [], []
    arrays = folder / "curves"
    arrays.mkdir()
    for (method, band, attack, metric), groups in curves.items():
        if set(groups) != set(VALENCES):
            raise ValueError(f"All three valences are needed in {band}")
        tags = dict(method=method, band=band, attack=attack, metric=metric)
        values = {key: np.stack(groups[key]) for key in VALENCES}
        subjects = {}
        n_nodes = values["Positive"].shape[1]
        for condition, matrix in values.items():
            keys = members[band, condition]
            subjects[condition] = [s for s, _ in keys]
            name = f"{method}_{band}_{attack}_{metric}_{condition}.npz"
            np.savez_compressed(
                arrays / name,
                values=matrix,
                participant=subjects[condition],
                trial=[i for _, i in keys],
            )
            profile_rows.append(
                summarize(matrix, subjects[condition]).assign(condition=condition, **tags)
            )
        test_rows.append(stepwise_tests(values).assign(**tags))
        effect_rows.append(auc_effects(values, subjects).assign(**tags))
        if legacy_blocks:
            effect_rows.append(auc_effects(values, legacy_blocks=19).assign(**tags))

    profiles = pd.concat(profile_rows, ignore_index=True)
    tests = pd.concat(test_rows, ignore_index=True)
    for frame in (profiles, tests):
        frame["removed_pct"] = frame.step * 100 / n_nodes
    profiles.to_csv(folder / "profiles.csv", index=False)
    tests.to_csv(folder / "stepwise.csv", index=False)
    pd.concat(effect_rows, ignore_index=True).to_csv(folder / "auc.csv", index=False)
    if plots:
        from .plot import plot_profiles

        for (method, attack), subset in profiles.groupby(["method", "attack"]):
            plot_profiles(subset, folder / f"{method}_{attack}.png")


def run(
    out,
    *,
    data=None,
    cached=False,
    methods=("backbone",),
    bands=("alpha", "highgamma"),
    seed=42,
    density=0.0867,
    legacy_blocks=False,
    plots=True,
):
    """Run the pipeline in a fresh directory. A missing data path selects synthetic inputs."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Choose a new output folder. {out} already exists.")
    if data is None and (cached or legacy_blocks):
        raise ValueError("A saved cache or historical grouping requires real data")
    if seed < 0 or not 0 < density <= 1:
        raise ValueError("Use a nonnegative seed and density in (0, 1]")
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Select distinct graph methods")
    inputs = (
        demo_inputs(seed, bands)
        if data is None
        else iter_coherence(data, cached=cached, bands=bands)
    )
    members, curves = simulate(inputs, methods, seed, density)
    out.mkdir(parents=True)
    report(members, curves, out, legacy_blocks=legacy_blocks, plots=plots)
    manifest = dict(
        version=__version__,
        source="synthetic" if data is None else "cache" if cached else "epochs",
        bands=list(bands),
        methods=list(methods),
        seed=seed,
        topk_density=density if "topk" in methods else None,
        legacy_blocks=legacy_blocks,
        trials={c: len(members[bands[0], c]) for c in VALENCES},
        packages={
            p: version(p) for p in ("numpy", "scipy", "bctpy", "pandas", "mne", "matplotlib")
        },
    )
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest

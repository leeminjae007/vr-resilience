"""VREED valence labels, preprocessed epochs and trial-level EEG connectivity."""

import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import fft, signal

# Original half-open FFT bin indices. See docs/data.md for the frequency grid.
_BINS = {
    "delta": slice(0, 5),
    "theta": slice(5, 9),
    "alpha": slice(9, 15),
    "beta": slice(15, 32),
    "gamma": slice(32, 52),
    "highgamma": slice(52, 83),
}
BANDS = tuple(_BINS)
_CH = 59
_WINDOW = signal.windows.hann(1024)


def _select(bands):
    bands = tuple(bands)
    if not bands or not set(bands).issubset(BANDS) or len(set(bands)) != len(bands):
        raise ValueError(f"Select distinct bands from {BANDS}")
    return bands


def band_coherence(trial, bands=BANDS):
    """Compute band means for one four-second trial sampled at 1,000 Hz."""
    bands = _select(bands)
    x = np.asarray(trial, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] != 4000 or not np.isfinite(x).all():
        raise ValueError("Expected finite data with shape (channels, 4000)")

    # Reuse each channel's six Welch transforms across all channel pairs.
    segments = np.lib.stride_tricks.sliding_window_view(x, 1024, axis=-1)[:, ::512]
    centered = segments - segments.mean(axis=-1, keepdims=True)
    end = max(_BINS[band].stop for band in bands)
    spectrum = fft.rfft(centered * _WINDOW, axis=-1)[..., :end]
    cross = np.einsum("isf,jsf->ijf", spectrum.conj(), spectrum)
    power = np.einsum("iif->if", cross).real
    if np.any(power <= 0):
        raise ValueError("Coherence is undefined for channels with zero spectral power")
    coherence = np.abs(cross) ** 2 / power[:, None, :] / power[None, :, :]
    result = {}
    for band in bands:
        matrix = np.round(coherence[..., _BINS[band]].mean(axis=-1), 3)
        np.fill_diagonal(matrix, 0)
        result[band] = matrix
    return result


def _labels(root):
    """Group ratings by subject without changing their within-subject row order."""
    path = root / "valence" / "valence.txt"
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp, delimiter="\t")
        if not {"subject_id", "valence"}.issubset(reader.fieldnames or []):
            raise ValueError("valence.txt must contain subject_id and valence columns")
        for row in reader:
            subject = (row["subject_id"] or "").strip()
            if not subject:
                raise ValueError(f"Missing subject_id on line {reader.line_num}")
            value = float(row["valence"] or "nan")
            if not 1 <= value <= 9:
                raise ValueError(f"Invalid valence on line {reader.line_num}")
            condition = "Negative" if value < 5 else "Positive" if value > 5 else "Neutral"
            labels.setdefault(subject, []).append(condition)
    if not labels:
        raise ValueError("No trials in valence.txt")
    return dict(sorted(labels.items()))


def _trial_keys(labels):
    for number, ratings in enumerate(labels.values(), 1):
        for trial, condition in enumerate(ratings, 1):
            yield f"S{number:02d}", trial, condition


def iter_trials(root):
    """Yield pseudonym, within-participant trial number, condition and channel data."""
    root = Path(root)
    labels = _labels(root)
    paths = {
        p.name.removesuffix("_epoched.set"): p for p in (root / "EEG").glob("*_epoched.set")
    }
    if paths.keys() != labels.keys():
        raise ValueError("EEG/*_epoched.set IDs must match valence.txt subject IDs exactly")
    import mne

    channels = None
    for number, (subject, ratings) in enumerate(labels.items(), 1):
        epochs = mne.io.read_epochs_eeglab(paths[subject], verbose="ERROR")
        if len(epochs) != len(ratings):
            raise ValueError(f"Trial count does not match valence.txt for S{number:02d}")
        if epochs.info["sfreq"] != 1000 or len(epochs.ch_names) != _CH:
            raise ValueError("The VREED loader requires 59 channels sampled at 1,000 Hz")
        if channels is not None and channels != epochs.ch_names:
            raise ValueError("Inconsistent channel order across participants")
        channels = epochs.ch_names
        epochs.set_eeg_reference("average", verbose="ERROR")
        epochs.apply_baseline((-0.5, 0), verbose="ERROR")
        data = epochs.crop(0, 3.999).get_data(copy=False)
        if data.shape[2] != 4000:
            raise ValueError("Expected 4,000 samples from stimulus onset")
        for trial, (condition, x) in enumerate(zip(ratings, data), 1):
            yield f"S{number:02d}", trial, condition, x


def _cache_paths(folder, labels, bands):
    counts = Counter(c for ratings in labels.values() for c in ratings)
    for condition, count in counts.items():
        for band in bands:
            yield (condition, band), folder / f"{condition.lower()}_{band}_EEG.npy", count


def _label_digest(root):
    return sha256((root / "valence" / "valence.txt").read_bytes()).hexdigest()


def iter_coherence(root, *, cached=False, bands=BANDS):
    """Yield (subject, trial, condition, band, matrix) from EEG or a matrix archive."""
    root = Path(root)
    bands = _select(bands)
    if not cached:
        for subject, trial, condition, x in iter_trials(root):
            for band, matrix in band_coherence(x, bands).items():
                yield subject, trial, condition, band, matrix
        return

    labels = _labels(root)
    folder = root / "coherence_matrix"
    digest = folder / "valence.sha256"
    if digest.exists() and digest.read_text().strip() != _label_digest(root):
        raise ValueError("valence.txt changed since the matrix cache was created")
    arrays = {}
    for key, path, count in _cache_paths(folder, labels, bands):
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != (count, _CH, _CH):
            raise ValueError(f"Unexpected trial count or matrix dimensions in {path.name}")
        arrays[key] = array
    positions = Counter()
    for subject, trial, condition in _trial_keys(labels):
        for band in bands:
            matrix = arrays[condition, band][positions[condition]]
            yield subject, trial, condition, band, matrix
        positions[condition] += 1


def write_cache(root, *, bands=BANDS):
    """Create a new coherence_matrix folder. Keep existing archives untouched."""
    root = Path(root)
    bands = _select(bands)
    folder = root / "coherence_matrix"
    if folder.exists():
        raise FileExistsError(f"Cache already exists at {folder}")
    labels = _labels(root)
    digest = _label_digest(root)
    arrays = {
        key: np.empty((count, _CH, _CH))
        for key, _, count in _cache_paths(folder, labels, bands)
    }
    positions = Counter()
    for _, _, condition, band, matrix in iter_coherence(root, bands=bands):
        key = condition, band
        arrays[key][positions[key]] = matrix
        positions[key] += 1
    if any(positions[k] != len(a) for k, a in arrays.items()) or digest != _label_digest(root):
        raise ValueError("Trial counts or ratings changed while computing coherence")
    with TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / folder.name
        staged.mkdir()
        for key, path, _ in _cache_paths(staged, labels, bands):
            np.save(path, arrays[key], allow_pickle=False)
        (staged / "valence.sha256").write_text(digest + "\n", encoding="ascii")
        staged.rename(folder)
    return folder

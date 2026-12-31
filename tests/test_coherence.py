"""Test spectral estimates and label order without requiring EEG files."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import signal

from vreed.coherence import BANDS, band_coherence, iter_coherence, iter_trials, write_cache


class TestCoherence(unittest.TestCase):
    def test_all_bands_against_scipy(self):
        x = np.random.default_rng(37).normal(size=(3, 4000))
        matrices = band_coherence(x)
        _, coh = signal.coherence(x[0], x[1], fs=1000, window=signal.windows.hann(1024))
        edges = [0, 5, 9, 15, 32, 52, 83]
        self.assertEqual(tuple(matrices), BANDS)
        for i, matrix in enumerate(matrices.values()):
            expected = np.round(coh[edges[i] : edges[i + 1]].mean(), 3)
            self.assertEqual(matrix[0, 1], expected)
            np.testing.assert_array_equal(matrix, matrix.T)
            np.testing.assert_array_equal(matrix.diagonal(), np.zeros(3))

    def test_undefined_coherence(self):
        with self.assertRaisesRegex(ValueError, "zero spectral power"):
            band_coherence(np.zeros((2, 4000)))
        with self.assertRaisesRegex(ValueError, "4000"):
            band_coherence(np.ones((3, 3999)))

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.labels = self.root / "valence" / "valence.txt"
        self.labels.parent.mkdir()
        self.labels.write_text("subject_id\tvalence\nb\t6\na\t4\na\t5\nb\t3\n")

    def test_missing_subject(self):
        with self.assertRaisesRegex(ValueError, "IDs must match"):
            next(iter_trials(self.root))

    def test_cache_and_order(self):
        keys = [
            ("S01", 1, "Negative"),
            ("S01", 2, "Neutral"),
            ("S02", 1, "Positive"),
            ("S02", 2, "Negative"),
        ]
        rng = np.random.default_rng(51)
        data = [(*key, rng.normal(size=(59, 4000))) for key in keys]
        with patch("vreed.coherence.iter_trials", return_value=data):
            folder = write_cache(self.root, bands=["alpha"])
        cached = list(iter_coherence(self.root, cached=True, bands=["alpha"]))
        self.assertEqual([item[:3] for item in cached], keys)
        for raw, item in zip(data, cached):
            np.testing.assert_array_equal(item[4], band_coherence(raw[3], ["alpha"])["alpha"])
        del cached, item
        with self.assertRaises(FileExistsError):
            write_cache(self.root)
        self.labels.write_text(self.labels.read_text().replace("b\t6", "b\t7"))
        with self.assertRaisesRegex(ValueError, "changed"):
            next(iter_coherence(self.root, cached=True, bands=["alpha"]))
        # Legacy archives do not carry a checksum.
        (folder / "valence.sha256").unlink()
        self.assertEqual(len(list(iter_coherence(self.root, cached=True, bands=["alpha"]))), 4)

    def test_invalid_legacy_file(self):
        folder = self.root / "coherence_matrix"
        folder.mkdir()
        np.save(folder / "negative_alpha_EEG.npy", np.zeros((1, 59, 59)))
        with self.assertRaisesRegex(ValueError, "trial count"):
            next(iter_coherence(self.root, cached=True, bands=["alpha"]))

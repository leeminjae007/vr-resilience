"""End-to-end checks on deterministic synthetic data."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from vreed.pipeline import run, summarize


class PipelineTests(unittest.TestCase):
    def test_run(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "analysis"
            settings = dict(bands=["alpha"], methods=["mst", "backbone", "topk"], plots=False)
            info = run(out, **settings)
            self.assertEqual(info, json.loads((out / "run.json").read_text()))
            self.assertEqual(sum(info["trials"].values()), 18)
            auc = pd.read_csv(out / "auc.csv")
            self.assertEqual(len(auc), 3 * 2 * 2 * 3)
            self.assertTrue((auc.n_pairs == 6).all())
            self.assertTrue((auc.grouping == "participant").all())
            steps = pd.read_csv(out / "stepwise.csv")
            self.assertEqual(len(steps), len(auc) * 16)
            self.assertAlmostEqual(steps.removed_pct.max(), 15 / 16 * 100)
            with np.load(out / "curves/mst_alpha_random_LCC_Positive.npz") as stored:
                np.testing.assert_array_equal(stored["values"][:, 0], 16)
                self.assertEqual(stored["values"].shape, (6, 16))
            with self.assertRaises(FileExistsError):
                run(out, **settings)

    def test_unequal_trial_counts(self):
        values = np.array([[1, 1], [1, 3], [5, 4]])
        profile = summarize(values, ["S1", "S1", "S2"])
        np.testing.assert_allclose(profile["mean"], [3, 3])

    def test_legacy_requires_data(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "requires real data"):
                run(Path(tmp) / "demo", legacy_blocks=True)

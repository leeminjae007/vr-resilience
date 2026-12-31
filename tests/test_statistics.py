"""Small synthetic checks of the trial-level and paired summaries."""

import unittest

import numpy as np

from vreed.statistics import VALENCES, auc_effects, stepwise_tests


class StatisticsTests(unittest.TestCase):
    def test_stepwise_against_pingouin_reference(self):
        # Reference values from welch_anova and pairwise_gameshowell for step 0.
        curves = {}
        samples = ([2, 1, 3, 4, 1], [8, 10, 11, 5, 8], [4, 5, 6, 7, 5, 4])
        for name, x in zip(VALENCES, samples):
            curves[name] = np.column_stack((x, np.arange(len(x)), np.zeros(len(x))))
        out = stepwise_tests(curves)
        self.assertEqual(len(out), 9)
        significant = out[out.step == 0]
        np.testing.assert_allclose(significant.welch_f, 14.666063981477644)
        np.testing.assert_allclose(significant.p_anova, 0.00232226418726)
        p = np.array([0.004001764101305, 0.01019159755953, 0.068921299208768])
        np.testing.assert_allclose(significant.p_games_howell, p)
        np.testing.assert_allclose(significant.p_fdr, p * [3, 1.5, 1])
        self.assertTrue((out[out.step == 1].p_anova > 0.05).all())
        self.assertTrue(out[out.step == 2].p_anova.isna().all())
        self.assertTrue(out[out.step > 0].p_fdr.isna().all())

    def test_pair_by_id_with_repeated_trials_and_unequal_samples(self):
        curves = {
            "Positive": [[3, np.nan], [5, np.nan], [8, np.nan]],
            "Neutral": [[4, np.nan], [1, np.nan], [99, np.nan]],
            "Negative": [[2, np.nan], [2, np.nan]],
        }
        ids = {"Positive": ["a", "a", "b"], "Neutral": ["b", "a", "c"], "Negative": ["b", "c"]}
        out = auc_effects(curves, ids)
        self.assertEqual(out.n_pairs.tolist(), [2, 1, 2])
        self.assertAlmostEqual(out.iloc[0].mean_auc_first, 300)
        self.assertAlmostEqual(out.iloc[0].mean_auc_second, 125)
        self.assertAlmostEqual(out.iloc[0].d_z, 3.5 / np.sqrt(0.5))
        self.assertTrue(np.isnan(out.iloc[1].d_z))
        self.assertTrue(np.isnan(curves["Positive"][0][-1]))

    def test_blocks_are_opt_in(self):
        curves = {name: np.arange(10).reshape(5, 2) for name in VALENCES}
        with self.assertRaises(ValueError):
            auc_effects(curves)
        with self.assertWarnsRegex(UserWarning, "blocks"):
            out = auc_effects(curves, legacy_blocks=2)
        self.assertEqual(out.grouping.iloc[0], "legacy_blocks")
        self.assertEqual(out.n_pairs.iloc[0], 2)
        self.assertEqual(out.mean_auc_first.iloc[0], 400)
        self.assertTrue(out.d_z.isna().all())

    def test_validation(self):
        curves = {name: np.ones((3, 4)) for name in VALENCES}
        with self.assertRaises(ValueError):
            auc_effects(curves, {name: ["a", "b"] for name in VALENCES})
        with self.assertRaises(ValueError):
            auc_effects(curves, {name: ["a", "b", np.nan] for name in VALENCES})
        curves["Positive"] = np.ones((3, 5))
        with self.assertRaises(ValueError):
            stepwise_tests(curves)

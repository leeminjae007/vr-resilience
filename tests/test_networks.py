"""Graph and attack checks using only synthetic matrices."""

import unittest

import numpy as np

from vreed.networks import (
    analyze_trial,
    build_adjacency,
    random_order,
    resilience_curves,
    targeted_order,
)


class GraphTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        triangle = np.triu(rng.random((59, 59)), 1)
        self.matrix = triangle + triangle.T + np.eye(59)

    def test_edge_counts_and_input_preservation(self):
        before = self.matrix.copy()
        for method, count in (("mst", 58), ("backbone", 148), ("topk", 148)):
            graph = build_adjacency(self.matrix, method)
            self.assertEqual(np.count_nonzero(graph), count * 2)
            self.assertFalse(np.any(np.diag(graph)))
            np.testing.assert_array_equal(graph, graph.T)
        top_eight = build_adjacency(self.matrix, "topk", density=0.08)
        self.assertEqual(np.count_nonzero(top_eight), 137 * 2)
        np.testing.assert_array_equal(self.matrix, before)

    def test_backbone_keeps_cutoff_ties(self):
        weights = np.ones((8, 8))
        self.assertEqual(build_adjacency(weights).sum(), 56)
        self.assertEqual(build_adjacency(weights, "mst").sum(), 14)

    def test_tree_connects_clusters_while_topk_can_leave_them_disconnected(self):
        weights = (
            np.array([[0, 9, 7, 1], [9, 0, 8, 2], [7, 8, 0, 3], [1, 2, 3, 0]], dtype=float) / 10
        )
        tree = build_adjacency(weights, "mst")
        self.assertTrue(tree[2, 3])
        self.assertFalse(tree[0, 2])
        top = build_adjacency(weights, "topk", density=0.5)
        self.assertFalse(top[3].any())
        self.assertTrue(top[0, 2])

    def test_invalid_weighted_networks(self):
        for bad in (np.zeros((2, 3)), np.eye(4), [[0, 0.5], [0.1, 0]], [[0, -1], [-1, 0]]):
            with self.assertRaises(ValueError):
                build_adjacency(bad)
        with self.assertRaises(ValueError):
            build_adjacency(self.matrix, "topk", density=1.5)


class SimulationTests(unittest.TestCase):
    def test_static_order_and_disconnection(self):
        # Four-node path. The two middle nodes tie and node 2 is removed first.
        path = np.eye(4, k=1) + np.eye(4, k=-1)
        order = targeted_order(path)
        np.testing.assert_array_equal(order, [2, 1, 3, 0])
        ge, lcc = resilience_curves(path, order)
        np.testing.assert_allclose(ge, [13 / 18, 1 / 3, 0, np.nan])
        np.testing.assert_array_equal(lcc, [4, 2, 1, 1])
        np.testing.assert_array_equal(path.sum(axis=0), [1, 2, 2, 1])

    def test_random_order_and_seed(self):
        expected = [0, 3, 7, 2, 5, 4, 1, 6]
        for valence in ("Positive", "positive"):
            np.testing.assert_array_equal(random_order(8, 42, valence, "alpha", 1), expected)
        self.assertFalse(np.array_equal(random_order(8, 42, "Positive", "alpha", 2), expected))

    def test_two_attacks_keep_the_same_initial_network(self):
        graph = np.eye(8, k=1) + np.eye(8, k=-1)
        results = analyze_trial(graph, "neutral", "theta", 0, method="mst")
        for targeted, random in zip(results["targeted"], results["random"]):
            self.assertEqual(targeted[0], random[0])
            self.assertEqual(len(targeted), 8)
        with self.assertRaises(ValueError):
            resilience_curves(graph, np.zeros(8, dtype=int))

"""Binary coherence networks and static node-removal simulations."""

from __future__ import annotations

import zlib

import bct
import numpy as np
from scipy.sparse.csgraph import connected_components, floyd_warshall


def build_adjacency(
    matrix: np.ndarray, method: str = "backbone", density: float = 0.0867
) -> np.ndarray:
    """Build a binary undirected graph without modifying the input.

    The study notebook selected the second output of backbone_wu with a target
    mean degree of five. That output includes strong edges beyond the spanning
    tree and keeps ties at the cutoff. Use "mst" for the tree alone. "topk"
    selects a fixed number of edges without requiring a connected graph.
    """
    weights = np.array(matrix, dtype=float, copy=True)
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1] or len(weights) < 2:
        raise ValueError("Expected a square coherence matrix with at least two nodes")
    np.fill_diagonal(weights, 0)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Coherence weights must be finite and nonnegative")
    if not np.array_equal(weights, weights.T):
        raise ValueError("Coherence matrix must be symmetric")

    n = len(weights)
    if method == "topk":
        if not 0 < density <= 1:
            raise ValueError("The top-k density must be in (0, 1]")
        i, j = np.triu_indices(n, k=1)
        scores = weights[i, j]
        k = round(density * len(scores))
        if k > np.count_nonzero(scores):
            raise ValueError("Too few positive edges to reach the requested density")
        # Keep the original upper-triangle ordering and NumPy tie handling.
        scores[scores == 0] = -np.inf
        chosen = np.argsort(scores)[len(scores) - k :]
        graph = np.zeros((n, n), dtype=bool)
        graph[i[chosen], j[chosen]] = True
        return graph | graph.T

    if method not in ("backbone", "mst"):
        raise ValueError("Expected method 'backbone', 'mst' or 'topk'")
    if connected_components(weights, directed=False, return_labels=False) != 1:
        raise ValueError("A spanning tree requires connected positive edges")
    # Small examples may not have enough edges for mean degree five.
    degree = min(5, np.count_nonzero(weights) / n) if method == "backbone" else 0
    tree, backbone = bct.backbone_wu(weights, degree)
    return (tree if method == "mst" else backbone) > 0


def targeted_order(adjacency: np.ndarray) -> np.ndarray:
    """Rank nodes once by betweenness, breaking ties by descending node index."""
    centrality = bct.betweenness_bin(adjacency)
    return np.lexsort((-np.arange(len(adjacency)), -centrality))


def random_order(n: int, seed: int, valence: str, band: str, trial_index: int) -> np.ndarray:
    """Use the same trial-specific permutation across graph construction methods."""
    sequence = np.random.SeedSequence(
        [
            seed,
            zlib.crc32(valence.capitalize().encode()),
            zlib.crc32(band.lower().encode()),
            trial_index,
        ]
    )
    return np.random.default_rng(sequence).permutation(n)


def resilience_curves(
    adjacency: np.ndarray, order: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return global efficiency and largest component size after 0 to n-1 removals.

    Unreachable pairs contribute zero to efficiency. With one node left there
    are no distinct node pairs, so the final efficiency is undefined.
    """
    n = len(adjacency)
    order = np.asarray(order)
    if not np.issubdtype(order.dtype, np.integer) or not np.array_equal(
        np.sort(order), np.arange(n)
    ):
        raise ValueError("Removal order must be a permutation of all node indices")
    ge = np.full(n, np.nan)
    lcc = np.ones(n, dtype=int)
    active = np.ones(n, dtype=bool)
    for step, node in enumerate(order[:-1]):
        subgraph = adjacency[np.ix_(active, active)]
        distance = floyd_warshall(subgraph, directed=False, unweighted=True)
        # Each row reaches exactly its component, including itself.
        lcc[step] = np.isfinite(distance).sum(axis=1).max()
        np.fill_diagonal(distance, np.inf)
        size = n - step
        ge[step] = (1 / distance).sum() / (size * (size - 1))
        active[node] = False
    return ge, lcc


def analyze_trial(
    matrix: np.ndarray,
    valence: str,
    band: str,
    trial_index: int,
    method: str = "backbone",
    seed: int = 42,
    density: float = 0.0867,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Simulate both attacks for one trial indexed from zero within its valence."""
    graph = build_adjacency(matrix, method, density)
    orders = {
        "targeted": targeted_order(graph),
        "random": random_order(len(graph), seed, valence, band, trial_index),
    }
    return {attack: resilience_curves(graph, order) for attack, order in orders.items()}

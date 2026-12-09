"""Unit tests for metrics.py (NumPy only)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import (  # noqa: E402
    dirichlet_ratio,
    edge_homophily,
    fisher_ratio,
    relative_spread,
    undirected_unique_edges,
)


def test_scaling_and_translation_invariance():
    """R, S, J are scale-invariant; R and J are translation-invariant."""
    rng = np.random.default_rng(42)
    H = rng.normal(loc=1.5, scale=2.0, size=(30, 8))
    y = rng.integers(0, 3, size=30)
    raw = np.stack([rng.integers(0, 30, 80), rng.integers(0, 30, 80)])
    edges = undirected_unique_edges(raw)

    r_base = dirichlet_ratio(H, edges)
    s_base = relative_spread(H)
    j_base = fisher_ratio(H, y)

    for scale in (0.01, 3.7, -2.5):
        assert math.isclose(
            dirichlet_ratio(scale * H, edges), r_base, rel_tol=1e-12
        )
        assert math.isclose(
            relative_spread(scale * H), s_base, rel_tol=1e-12
        )
        assert math.isclose(
            fisher_ratio(scale * H, y), j_base, rel_tol=1e-12
        )

    shift = rng.normal(size=(1, 8)) * 100.0
    assert math.isclose(
        dirichlet_ratio(H + shift, edges), r_base, rel_tol=1e-12
    )
    assert math.isclose(fisher_ratio(H + shift, y), j_base, rel_tol=1e-12)


def test_identical_rows():
    """S == 0 and R is NaN when all rows are equal; S is NaN if empty."""
    H_const = np.tile(np.array([0.3, -1.2, 0.7]), (15, 1))
    edges = undirected_unique_edges(
        np.array([[0, 1, 2], [1, 2, 0]], dtype=np.int64)
    )
    assert relative_spread(H_const) == 0.0
    assert math.isnan(dirichlet_ratio(H_const, edges))

    H_zero = np.zeros((10, 4), dtype=np.float64)
    assert relative_spread(H_zero) == 0.0
    assert math.isnan(dirichlet_ratio(H_zero, edges))

    H_empty = np.zeros((0, 4), dtype=np.float64)
    assert math.isnan(relative_spread(H_empty))


def test_dirichlet_ratio_matches_brute_force():
    """O(N) denominator matches brute-force all-pairs sum on random graph."""
    rng = np.random.default_rng(7)
    n, d = 18, 5
    H = rng.normal(size=(n, d))
    raw = np.stack([rng.integers(0, n, 50), rng.integers(0, n, 50)])
    edges = undirected_unique_edges(raw)

    edge_diffs = [
        np.sum((H[i] - H[j]) ** 2) for i, j in zip(edges[0], edges[1])
    ]
    num = sum(edge_diffs) / edges.shape[1]

    pair_diffs = [
        np.sum((H[i] - H[j]) ** 2)
        for i in range(n)
        for j in range(n)
        if i != j
    ]
    denom = sum(pair_diffs) / (n * (n - 1))
    expected = num / denom

    assert math.isclose(dirichlet_ratio(H, edges), expected, rel_tol=1e-12)


def test_fisher_ratio_toy_example():
    """J matches hand-computed value on a small 2-class 2D dataset."""
    H = np.array(
        [
            [0.0, 0.0],
            [2.0, 0.0],
            [0.0, 4.0],
            [2.0, 4.0],
        ],
        dtype=np.float64,
    )
    y = np.array([0, 0, 1, 1])
    # mu_0 = (1, 0), mu_1 = (1, 4), mu = (1, 2)
    # between = 2 * 4 + 2 * 4 = 16
    # within = (1 + 1) + (1 + 1) = 4
    # J = 16 / 4 = 4.0
    assert math.isclose(fisher_ratio(H, y), 4.0, rel_tol=1e-12)


def test_edge_homophily_toy_graph():
    """Homophily equals the fraction of same-label undirected edges."""
    y = np.array([0, 0, 1, 1])
    # Undirected edges: (0,1) same, (2,3) same, (0,2) diff, (1,3) diff
    raw = np.array([[0, 1, 2, 0, 1], [1, 0, 3, 2, 3]], dtype=np.int64)
    edges = undirected_unique_edges(raw)
    assert math.isclose(edge_homophily(edges, y), 0.5, rel_tol=1e-12)

    same_only = undirected_unique_edges(np.array([[0, 2], [1, 3]]))
    assert math.isclose(edge_homophily(same_only, y), 1.0, rel_tol=1e-12)

    empty = undirected_unique_edges(np.empty((2, 0), dtype=np.int64))
    assert math.isnan(edge_homophily(empty, y))


def test_undirected_unique_edges_dedup_and_self_loops():
    """Removes self-loops, canonicalizes (i < j), and deduplicates."""
    raw = np.array(
        [
            [0, 2, 1, 0, 3, 2, 1],
            [0, 1, 2, 2, 3, 0, 2],
        ],
        dtype=np.int64,
    )
    edges = undirected_unique_edges(raw)
    assert edges.shape == (2, 2)
    assert np.all(edges[0] < edges[1])
    got = set(zip(edges[0].tolist(), edges[1].tolist()))
    assert got == {(0, 2), (1, 2)}

    loops_only = undirected_unique_edges(np.array([[0, 1], [0, 1]]))
    assert loops_only.shape == (2, 0)

    with pytest.raises(ValueError):
        undirected_unique_edges(np.zeros((3, 2), dtype=np.int64))

"""Representation and graph-homophily metrics for the KuramotoGNN study.

All functions operate on NumPy float64 arrays without importing PyTorch.
"""
import numpy as np


def undirected_unique_edges(edge_index: np.ndarray) -> np.ndarray:
    """Return sorted unique undirected edges (i < j) without self-loops."""
    arr = np.asarray(edge_index, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(
            f"Expected edge_index shape (2, E), got {arr.shape}"
        )
    if arr.shape[1] == 0:
        return np.empty((2, 0), dtype=np.int64)
    u, v = arr[0], arr[1]
    mask = u != v
    if not np.any(mask):
        return np.empty((2, 0), dtype=np.int64)
    u, v = u[mask], v[mask]
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    pairs = np.stack([lo, hi], axis=0)
    return np.unique(pairs, axis=1)


def dirichlet_ratio(H: np.ndarray, edges: np.ndarray) -> float:
    """Compute the normalized Dirichlet energy R(H) (PROTOCOL Section 6.2).

    ``edges`` is a ``[2, M]`` integer array of unique undirected edges
    without self-loops (``edges[0] < edges[1]``). Returns ``nan`` when all
    rows are identical, when ``N < 2``, or when ``M == 0``.
    """
    H = np.asarray(H, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64)
    if H.ndim != 2:
        raise ValueError(f"Expected 2D H, got shape {H.shape}")
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError(f"Expected edges shape (2, M), got {edges.shape}")
    n = H.shape[0]
    m = edges.shape[1]
    if n < 2 or m == 0:
        return float("nan")
    if np.all(H == H[0]):
        return float("nan")
    diff_edge = H[edges[0]] - H[edges[1]]
    edge_mean = float(np.sum(diff_edge * diff_edge) / m)
    centered = H - H.mean(axis=0)
    mean_sq_dev = float(np.sum(centered * centered) / n)
    denom = (2.0 * n / (n - 1)) * mean_sq_dev
    if not np.isfinite(denom) or denom <= 0.0:
        return float("nan")
    return float(edge_mean / denom)


def relative_spread(H: np.ndarray) -> float:
    """Compute the relative spread S(H) in [0, 1] (PROTOCOL Section 6.2).

    Returns ``0.0`` whenever all rows are equal (including all-zero ``H``),
    and ``nan`` only when ``H`` is empty (or non-finite).
    """
    H = np.asarray(H, dtype=np.float64)
    if H.ndim != 2:
        raise ValueError(f"Expected 2D H, got shape {H.shape}")
    n = H.shape[0]
    if n == 0:
        return float("nan")
    if np.all(H == H[0]):
        return 0.0
    total_sq = float(np.sum(H * H))
    if not np.isfinite(total_sq) or total_sq <= 0.0:
        return float("nan")
    centered = H - H.mean(axis=0)
    spread_sq = float(np.sum(centered * centered))
    return float(np.clip(spread_sq / total_sq, 0.0, 1.0))


def fisher_ratio(H: np.ndarray, y: np.ndarray) -> float:
    """Compute the Fisher class-separation ratio J(H) (PROTOCOL Section 6.2).

    ``H`` and ``y`` contain the representations and integer labels of the
    evaluated nodes (e.g., the test split). Returns ``nan`` when within-class
    scatter is zero or ``H`` is empty.
    """
    H = np.asarray(H, dtype=np.float64)
    y = np.asarray(y)
    if H.ndim != 2:
        raise ValueError(f"Expected 2D H, got shape {H.shape}")
    if y.ndim != 1 or y.shape[0] != H.shape[0]:
        raise ValueError(
            f"Expected 1D y of length {H.shape[0]}, got {y.shape}"
        )
    if H.shape[0] == 0:
        return float("nan")
    classes = np.unique(y)
    mu = H.mean(axis=0)
    between = 0.0
    within = 0.0
    for c in classes:
        h_c = H[y == c]
        mu_c = h_c.mean(axis=0)
        d_c = mu_c - mu
        between += h_c.shape[0] * float(np.sum(d_c * d_c))
        if not np.all(h_c == h_c[0]):
            dev_c = h_c - mu_c
            within += float(np.sum(dev_c * dev_c))
    if not np.isfinite(within) or within <= 0.0:
        return float("nan")
    return float(between / within)


def edge_homophily(edges: np.ndarray, y: np.ndarray) -> float:
    """Compute the edge homophily fraction on undirected unique ``edges``."""
    edges = np.asarray(edges, dtype=np.int64)
    y = np.asarray(y)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError(f"Expected edges shape (2, M), got {edges.shape}")
    if y.ndim != 1:
        raise ValueError(f"Expected 1D y, got shape {y.shape}")
    if edges.shape[1] == 0:
        return float("nan")
    return float(np.mean(y[edges[0]] == y[edges[1]]))

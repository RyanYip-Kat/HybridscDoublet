"""Approximate / exact k-nearest-neighbour search on the joint PCA embedding.

Default backend is ``pynndescent`` (numba-accelerated, near-linear in the number of
points); for small matrices — or when ``backend='exact'`` is requested — we fall
back to scikit-learn's exact ``NearestNeighbors``. The query point's own index is
always dropped (it is the distance-0 self-neighbour).
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

_VALID_BACKENDS = ("auto", "pynndescent", "exact")

# Exact scikit-learn kNN is used below this point count (see build_knn docstring).
MIN_EXACT_DEFAULT = 200_000


def build_knn(
    Z: np.ndarray,
    k: int,
    *,
    n_jobs: int = 1,
    seed: int = 0,
    backend: str = "auto",
    min_exact: int = MIN_EXACT_DEFAULT,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the ``k`` nearest neighbours of every point in ``Z``.

    Parameters
    ----------
    Z
        Dense embedding, shape ``(n_points, n_dims)`` (real + simulated cells).
    k
        Number of neighbours (capped at ``n_points - 1``).
    n_jobs
        Parallel workers for pynndescent.
    seed
        Random seed (pynndescent is deterministic given this).
    backend
        ``'auto'`` (default): exact scikit-learn nearest neighbours when
        ``n_points < min_exact``, else pynndescent. The exact backend is preferred
        up to a few hundred thousand points: it is deterministic, needs no numba
        JIT warm-up (a ~40 s cold-start cost that would otherwise dominate small
        and mid-sized runs), and is actually faster than pynndescent for
        ``n_points < ~100k``. ``'pynndescent'`` / ``'exact'`` force a backend.
    min_exact
        Point-count threshold below which the exact backend is used by ``'auto'``.

    Returns
    -------
    kn
        Neighbour indices, shape ``(n_points, k_capped)``, self excluded.
    dist
        Matching distances, shape ``(n_points, k_capped)``.
    """
    n_points = Z.shape[0]
    if n_points < 3:
        raise ValueError(
            f"kNN requires at least 3 points, got {n_points}; cannot build a graph"
        )
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"backend must be one of {_VALID_BACKENDS}, got {backend!r}"
        )
    k_capped = min(int(k), n_points - 1)

    use_ann = (backend == "pynndescent") or (
        backend == "auto" and n_points >= min_exact
    )

    if not use_ann:
        nn = NearestNeighbors(n_neighbors=k_capped + 1, metric="euclidean")
        nn.fit(Z)
        dist, ind = nn.kneighbors(Z, n_neighbors=k_capped + 1)
        return ind[:, 1:], dist[:, 1:]

    from pynndescent import NNDescent

    idx = NNDescent(
        Z,
        n_neighbors=k_capped + 1,
        metric="euclidean",
        n_jobs=n_jobs,
        random_state=seed,
        low_memory=True,
    )
    idx.prepare()
    ind, dist = idx.query(Z, k=k_capped + 1)
    return np.asarray(ind[:, 1:]), np.asarray(dist[:, 1:])

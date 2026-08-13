"""Artificial doublet simulation.

Two simulation spaces are supported:

- **PCA space** (the methods.md default): ``Z_sim = 0.5 * (Z_i + Z_j)``. Cheap and
  memory-light; a linear-average of principal-component scores.
- **Counts space** (methods.md §五.2 for small data): sum the two parents' count
  vectors, re-normalize with the same median size factor, subset to the HVGs,
  apply the fitted z-score, and project with the fitted PCA. More exact but slower.

Both modes first filter *homotypic* simulations: parent pairs whose PCA-space
distance falls below the ``homotypic_q`` quantile are dropped, since they would be
same-cell-type doublets that add no training signal and bias the kNN score.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator

MIN_SF = 1e-3


def sample_pairs(
    n: int, n_sim: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``n_sim`` unordered pairs of distinct cell indices in ``[0, n)``.

    The second index is drawn uniformly over the ``n - 1`` indices different from
    the first, so no self-pair is ever produced.

    Parameters
    ----------
    n
        Number of real cells.
    n_sim
        Number of pairs to sample.
    rng
        Seeded numpy generator.

    Returns
    -------
    i, j
        Integer arrays of parent indices, both length ``n_sim``, with ``i != j``.
    """
    if n < 2:
        raise ValueError(f"need at least 2 cells to simulate doublets, got {n}")
    i = rng.integers(0, n, size=n_sim)
    j = rng.integers(0, n - 1, size=n_sim)
    j = np.where(j >= i, j + 1, j)
    return i, j


def _homotypic_mask(
    Z: np.ndarray, i: np.ndarray, j: np.ndarray, q: float
) -> np.ndarray:
    """Boolean mask of pairs whose parent distance exceeds the ``q``-quantile."""
    d = np.linalg.norm(Z[i] - Z[j], axis=1)
    qval = np.quantile(d, q)
    keep = d > qval
    if not keep.any():
        keep = np.ones_like(keep)  # degenerate: fall back to keeping everything
    return keep


def simulate_pca_doublets(
    Z: np.ndarray,
    n_sim: int,
    rng: np.random.Generator,
    *,
    homotypic_q: float = 0.1,
    noise: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate doublets directly in PCA space.

    Parameters
    ----------
    Z
        Real-cell PCA embedding, shape ``(n_cells, n_pcs)``.
    n_sim
        Number of parent pairs to sample.
    rng
        Seeded numpy generator.
    homotypic_q
        Quantile used to drop homotypic (too-close-parent) simulations.
    noise
        Standard deviation of Gaussian noise added to each simulated embedding
        (``0.0`` = deterministic).

    Returns
    -------
    Z_sim
        Simulated doublet embeddings, shape ``(n_kept, n_pcs)``.
    parents
        Parent cell indices, shape ``(n_kept, 2)``.
    """
    i, j = sample_pairs(Z.shape[0], n_sim, rng)
    keep = _homotypic_mask(Z, i, j, homotypic_q)
    i, j = i[keep], j[keep]
    Z_sim = 0.5 * (Z[i] + Z[j])
    if noise > 0:
        Z_sim = Z_sim + noise * rng.normal(size=Z_sim.shape)
    return Z_sim, np.stack([i, j], axis=1)


def _project(X: sp.spmatrix, pca: BaseEstimator, pca_stats: dict) -> np.ndarray:
    """Project an HVG-subset matrix with the same scaling used when fitting PCA."""
    if pca_stats["scaled"]:
        if pca_stats["center"]:
            D = X.toarray()
            D -= pca_stats["mean"]
            D /= pca_stats["std"]
            return pca.transform(D)
        Xs = X.multiply(1.0 / pca_stats["std"]).tocsr()
        return pca.transform(Xs)
    if pca_stats["center"]:
        return pca.transform(X.toarray())
    return pca.transform(X.tocsr())


def simulate_counts_doublets(
    C: sp.spmatrix,
    Z: np.ndarray,
    n_sim: int,
    rng: np.random.Generator,
    *,
    homotypic_q: float = 0.1,
    median_total: float = 1.0,
    hvg: np.ndarray | None = None,
    pca: BaseEstimator | None = None,
    pca_stats: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate doublets in counts space and project them onto the fitted PCA.

    Parameters
    ----------
    C
        Sparse, QC-filtered counts matrix (cells × genes, already gene-filtered).
    Z
        Real-cell PCA embedding, shape ``(n_cells, n_pcs)`` (used for homotypic
        filtering by parent distance).
    n_sim
        Number of parent pairs to sample.
    rng
        Seeded numpy generator.
    homotypic_q
        Quantile for the homotypic filter.
    median_total
        Median total UMI of the real cells (used for the sims' size factors).
    hvg
        HVG indices (columns of ``C`` to keep before projection).
    pca, pca_stats
        Fitted PCA/TruncatedSVD object and its scaling stats from
        :func:`hybridscdoublet._preprocess.fit_pca`.

    Returns
    -------
    Z_sim
        Simulated doublet embeddings, shape ``(n_kept, n_pcs)``.
    parents
        Parent cell indices, shape ``(n_kept, 2)``.
    """
    if pca is None or pca_stats is None:
        raise ValueError("counts-mode simulation requires a fitted PCA and its stats")
    i, j = sample_pairs(Z.shape[0], n_sim, rng)
    keep = _homotypic_mask(Z, i, j, homotypic_q)
    i, j = i[keep], j[keep]

    C_sim = (C[i] + C[j]).tocsr()
    totals_sim = np.asarray(C_sim.sum(axis=1)).ravel()
    sf_sim = np.maximum(totals_sim / median_total, MIN_SF)
    X_sim = (sp.diags(1.0 / sf_sim) @ C_sim).tocsr().log1p()
    if hvg is not None:
        X_sim = X_sim[:, hvg].tocsr()
    Z_sim = _project(X_sim, pca, pca_stats)
    return Z_sim, np.stack([i, j], axis=1)

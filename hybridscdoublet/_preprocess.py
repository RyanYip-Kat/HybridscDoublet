"""Preprocessing: QC filtering, size-factor normalization, HVG selection, PCA.

Everything here is pure NumPy / SciPy / scikit-learn (CPython-friendly). The
matrix passed around is kept sparse until PCA, where we switch between a dense
mean-centered randomized PCA and a sparse ``TruncatedSVD`` based on the memory
budget given by ``max_dense_mem_bytes``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA, TruncatedSVD

_VALID_PCA_BACKENDS = ("auto", "dense", "sparse")


def filter_cells_genes(
    C: sp.spmatrix,
    *,
    min_umi: float = 200,
    min_cells: int = 3,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """Remove low-depth cells and rarely-expressed genes.

    Cells whose total UMI is below ``min_umi`` are dropped first, then genes that
    are non-zero in fewer than ``min_cells`` of the remaining cells are dropped.

    Parameters
    ----------
    C
        Sparse counts/expression matrix (cells × genes).
    min_umi
        Minimum total UMI per cell.
    min_cells
        Minimum number of cells a gene must be expressed in.

    Returns
    -------
    C_ok
        Filtered matrix (CSR).
    cell_mask
        Boolean mask over the input rows selecting kept cells.
    gene_mask
        Boolean mask over the input columns selecting kept genes.
    """
    totals = np.asarray(C.sum(axis=1)).ravel()
    cell_mask = totals >= min_umi
    if not cell_mask.any():
        raise ValueError(
            f"no cells pass the min_umi={min_umi} filter (largest total UMI is "
            f"{totals.max() if totals.size else 0:.0f})"
        )
    expressed = np.asarray((C[cell_mask] != 0).sum(axis=0)).ravel()
    gene_mask = expressed >= min_cells
    if not gene_mask.any():
        raise ValueError(
            f"no genes pass the min_cells={min_cells} filter "
            f"(max cells a gene is expressed in: "
            f"{expressed.max() if expressed.size else 0})"
        )
    C_ok = C[cell_mask][:, gene_mask].tocsr()
    return C_ok, cell_mask, gene_mask


def normalize_counts(
    C: sp.spmatrix,
    *,
    min_sf: float = 1e-3,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Median size-factor normalization followed by ``log1p``.

    ``sf_i = total_umi_i / median(total_umi)`` and ``X = log1p(C / sf)``. Row
    scaling uses ``sp.diags(1 / sf) @ C`` to stay in CSR (``csr.multiply`` with a
    vector returns COO in recent SciPy and breaks downstream indexing).

    Parameters
    ----------
    C
        Sparse counts matrix (cells × genes).
    min_sf
        Floor applied to size factors to avoid division by zero.

    Returns
    -------
    X
        Log-normalized sparse matrix.
    sf
        Per-cell size factors.
    """
    totals = np.asarray(C.sum(axis=1)).ravel()
    median_total = float(np.median(totals))
    if median_total == 0:
        raise ValueError(
            "median total UMI is 0; cannot compute size factors — "
            "is the input matrix all zeros?"
        )
    sf = totals / median_total
    sf = np.maximum(sf, min_sf)
    X = (sp.diags(1.0 / sf) @ C).tocsr().log1p()
    return X, sf


def hvg_indices(X: sp.spmatrix, n_top: int) -> np.ndarray:
    """Indices of the ``n_top`` most variable genes, ranked by variance.

    Variance is computed directly on the sparse matrix via ``E[x²] - E[x]²``.
    Must be called on the log-normalized matrix *before* any z-scoring (z-scoring
    makes per-gene variance meaningless).

    Parameters
    ----------
    X
        Log-normalized sparse matrix (cells × genes).
    n_top
        Number of highly variable genes to select.

    Returns
    -------
    int ndarray
        Gene indices (descending variance), length ``min(n_top, n_genes)``.
    """
    n_genes = X.shape[1]
    k = min(n_top, n_genes)
    if k == n_genes:
        return np.arange(n_genes, dtype=int)
    means = np.asarray(X.mean(axis=0)).ravel()
    mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
    var = mean_sq - means**2
    var = np.maximum(var, 0.0)  # guard tiny negative values from float error
    return np.argsort(var)[::-1][:k]


def zscore(
    X: sp.spmatrix,
    *,
    center: bool = True,
) -> tuple[np.ndarray | sp.csr_matrix, np.ndarray, np.ndarray]:
    """Per-gene z-score (mean 0, unit variance per column).

    Parameters
    ----------
    X
        Sparse matrix (cells × genes).
    center
        If ``True``, subtract the per-gene mean (the result is dense). If ``False``,
        only divide by the per-gene standard deviation, preserving sparsity
        (constants become 0 through ``std=0 -> 1``).

    Returns
    -------
    Xz
        Scaled matrix (dense when ``center=True``, else CSR).
    mean
        Per-gene means.
    std
        Per-gene standard deviations (``std == 1`` where a gene was constant).
    """
    Xc = X.tocsr()
    mean = np.asarray(Xc.mean(axis=0)).ravel()
    mean_sq = np.asarray(Xc.multiply(Xc).mean(axis=0)).ravel()
    std = np.sqrt(np.maximum(mean_sq - mean**2, 0.0))
    std[std == 0] = 1.0

    if center:
        D = Xc.toarray()
        D -= mean
        D /= std
        return D, mean, std
    return Xc.multiply(1.0 / std).tocsr(), mean, std


def fit_pca(
    X: sp.spmatrix,
    n_pcs: int,
    *,
    pca_backend: str = "auto",
    max_dense_mem_bytes: int = 2_000_000_000,
    z_score: bool = False,
    seed: int = 0,
) -> tuple[np.ndarray, PCA | TruncatedSVD, dict]:
    """Reduce the (HVG-subset) expression matrix to ``n_pcs`` principal components.

    The dense path uses mean-centered randomized PCA (``sklearn.decomposition.PCA``,
    which needs dense input). The sparse path uses randomized ``TruncatedSVD``
    directly on the sparse matrix — it cannot center, so an optional variance-only
    scaling (``z_score=True``) is applied instead. The switch is driven by
    ``pca_backend`` or by the ``n_cells * n_genes * 8 <= max_dense_mem_bytes`` budget.

    Parameters
    ----------
    X
        Sparse matrix (cells × genes), typically the HVG subset.
    n_pcs
        Requested number of components (capped at ``min(n_cells - 1, n_genes)``).
    pca_backend
        ``'auto'`` (default), ``'dense'`` or ``'sparse'``.
    max_dense_mem_bytes
        Dense-matrix budget (bytes) above which the sparse path is used.
    z_score
        Whether to variance-scale (and, on the dense path, center) genes first.
    seed
        Random seed for reproducibility.

    Returns
    -------
    Z
        Component scores, shape ``(n_cells, n_pcs_used)``.
    pca
        Fitted ``PCA`` or ``TruncatedSVD`` exposing ``.transform`` (used to project
        simulated doublets onto the same space).
    stats
        Dictionary with ``center``, ``scaled`` (== ``z_score``), ``mean`` and
        ``std`` used for the transform — needed to project counts-space doublets.
    """
    n_cells, n_genes = X.shape
    if n_cells < 3:
        raise ValueError(
            f"PCA requires at least 3 cells, got {n_cells}; "
            "cannot run doublet detection"
        )
    if pca_backend not in _VALID_PCA_BACKENDS:
        raise ValueError(
            f"pca_backend must be one of {_VALID_PCA_BACKENDS}, got {pca_backend!r}"
        )
    n_pcs_used = max(1, min(int(n_pcs), n_cells - 1, n_genes))

    dense_bytes = n_cells * n_genes * 8
    use_dense = (pca_backend == "dense") or (
        pca_backend == "auto" and dense_bytes <= max_dense_mem_bytes
    )

    if use_dense:
        if z_score:
            D, mean, std = zscore(X, center=True)
        else:
            D = X.toarray()
            mean, std = None, None
        pca = PCA(n_components=n_pcs_used, svd_solver="randomized", random_state=seed)
        Z = pca.fit_transform(D)
        stats = {"center": True, "scaled": z_score, "mean": mean, "std": std}
        return Z, pca, stats

    if z_score:
        Xs, mean, std = zscore(X, center=False)
    else:
        Xs = X.tocsr()
        mean, std = None, None
    pca = TruncatedSVD(
        n_components=n_pcs_used, algorithm="randomized", random_state=seed
    )
    Z = pca.fit_transform(Xs)
    stats = {"center": False, "scaled": z_score, "mean": mean, "std": std}
    return Z, pca, stats

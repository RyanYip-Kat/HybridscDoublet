"""Shared pytest fixtures for the hybridscdoublet test-suite.

- ``pbmc``: a deterministic subset (first N rows) of ``testdata/pbmc50k_data.h5ad``
  loaded once per session. Keeps the suite fast and memory-light while still running
  against the real test data.
- ``warm_numba``: runs one tiny ``NNDescent`` build+query so the ~30-45 s numba JIT
  compilation happens once per session instead of inside individual tests.
- ``synthetic_adata``: a small in-memory AnnData with two planted cell types and a
  handful of planted doublets, used as a semi-ground-truth sanity check.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

DATA_PATH = Path(__file__).resolve().parent.parent / "testdata" / "pbmc50k_data.h5ad"
N_PBMC_SUBSET = 4000


@pytest.fixture(scope="session")
def warm_numba():
    """One tiny NNDescent build+query to pay the numba JIT cost up front."""
    from pynndescent import NNDescent

    rng = np.random.default_rng(0)
    z = rng.normal(size=(64, 8)).astype(np.float32)
    idx = NNDescent(z, n_neighbors=5, n_jobs=1, random_state=0, low_memory=True)
    idx.prepare()
    idx.query(z, k=5)
    return True


@pytest.fixture(scope="session")
def pbmc():
    """Deterministic subset of the real test data (first ``N_PBMC_SUBSET`` rows)."""
    if not DATA_PATH.exists():
        pytest.skip(f"test data not found: {DATA_PATH}")
    f = ad.read_h5ad(str(DATA_PATH), backed="r")
    try:
        sub = f[:N_PBMC_SUBSET].to_memory()
    finally:
        f.file.close()
    return sub


def _build_synthetic_counts(rng: np.random.Generator) -> sp.csr_matrix:
    """Poisson counts with two cell-type profiles.

    Doublets are the *sum of two real count vectors* (one cell from each cluster),
    so their embeddings are scattered along the A–B midpoint line exactly like the
    simulated doublets produced by the algorithm.
    """
    n_genes = 500
    n_a = 95
    n_b = 95
    n_doublet = 10
    n_cells = n_a + n_b + n_doublet

    # moderate fold change (3x) between marker genes and background, like real
    # scRNA-seq data — strong (40x) differentials exaggerate the Jensen gap of the
    # PCA-space doublet approximation and would make planted doublets undetectable.
    profile_a = np.full(n_genes, 2.0)
    profile_a[:100] = 6.0
    profile_b = np.full(n_genes, 2.0)
    profile_b[100:200] = 6.0

    counts = np.zeros((n_cells, n_genes), dtype=np.int64)
    for i in range(n_a):
        counts[i] = rng.poisson(profile_a)
    for i in range(n_b):
        counts[n_a + i] = rng.poisson(profile_b)
    for i in range(n_doublet):
        a_idx = int(rng.integers(0, n_a))
        b_idx = int(rng.integers(0, n_b))
        counts[n_a + n_b + i] = counts[a_idx] + counts[n_a + b_idx]
    return sp.csr_matrix(counts)


@pytest.fixture(scope="session")
def synthetic_adata():
    """AnnData with ``layers['counts']`` (integer counts) and log-normalized ``X``."""
    rng = np.random.default_rng(123)
    n_a, n_b, n_doublet = 95, 95, 10
    counts = _build_synthetic_counts(rng)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    norm = (counts / totals[:, None] * 1e4).tocsr()
    X = norm.log1p()

    adata = ad.AnnData(X=X, layers={"counts": counts})
    celltypes = ["A"] * n_a + ["B"] * n_b + ["Doublet"] * n_doublet
    adata.obs["celltype"] = celltypes
    adata.obs["is_planted_doublet"] = np.array(celltypes) == "Doublet"
    return adata

"""Tests for ``hybridscdoublet._preprocess``: filtering, normalization, HVG, z-score, PCA."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from hybridscdoublet import _preprocess as pp

rng = np.random.default_rng(0)


# ------------------------------------------------------------------ filter_cells_genes


def test_filter_cells_genes_masks_and_submatrix():
    mat = np.array(
        [
            [3, 1, 0, 0],  # total 4
            [2, 0, 1, 0],  # total 3
            [1, 2, 0, 0],  # total 3
            [1, 0, 0, 0],  # total 1  -> filtered (min_umi=3)
            [0, 0, 0, 4],  # total 4
            [0, 0, 0, 5],  # total 5
        ]
    )
    C = sp.csr_matrix(mat)
    C_ok, cell_mask, gene_mask = pp.filter_cells_genes(C, min_umi=3, min_cells=2)
    assert cell_mask.tolist() == [True, True, True, False, True, True]
    assert gene_mask.tolist() == [True, True, False, True]
    expected = np.array([[3, 1, 0], [2, 0, 0], [1, 2, 0], [0, 0, 4], [0, 0, 5]])
    assert sp.isspmatrix_csr(C_ok)
    assert np.array_equal(C_ok.toarray(), expected)


def test_filter_cells_genes_all_cells_filtered_raises():
    C = sp.csr_matrix([[1, 1], [1, 1]])  # totals = 2 < min_umi
    with pytest.raises(ValueError, match="cell|cell"):
        pp.filter_cells_genes(C, min_umi=3, min_cells=2)


def test_filter_cells_genes_all_genes_filtered_raises():
    C = sp.csr_matrix([[1, 1], [1, 1], [1, 1]])
    with pytest.raises(ValueError, match="gene"):
        pp.filter_cells_genes(C, min_umi=2, min_cells=4)


# -------------------------------------------------------------------- normalize_counts


def test_normalize_counts_matches_hand_computation():
    C = sp.csr_matrix(np.array([[2.0, 0.0, 4.0], [0.0, 6.0, 0.0], [2.0, 2.0, 2.0]]))
    X, sf = pp.normalize_counts(C)
    expected = np.log1p(np.array([[2.0, 0.0, 4.0], [0.0, 6.0, 0.0], [2.0, 2.0, 2.0]]))
    assert sp.isspmatrix_csr(X)
    assert np.allclose(X.toarray(), expected)
    assert np.allclose(sf, [1.0, 1.0, 1.0])


def test_normalize_counts_varying_library_size():
    C = sp.csr_matrix(np.array([[2.0, 0.0], [0.0, 8.0], [4.0, 0.0]]))  # totals 2,8,4
    X, sf = pp.normalize_counts(C)
    assert np.allclose(sf, [0.5, 2.0, 1.0])  # median = 4
    expected = np.log1p(np.array([[4.0, 0.0], [0.0, 4.0], [4.0, 0.0]]))
    assert np.allclose(X.toarray(), expected)


def test_normalize_counts_all_zero_raises():
    C = sp.csr_matrix(np.zeros((4, 5)))
    with pytest.raises(ValueError, match="median|zero"):
        pp.normalize_counts(C)


def test_normalize_counts_zero_total_cell_guarded():
    # a zero-total row must not produce NaN (sf floored at 1)
    C = sp.csr_matrix(np.array([[0.0, 0.0], [4.0, 4.0]]))  # totals 0, 8
    X, _ = pp.normalize_counts(C)
    assert not np.isnan(X.toarray()).any()


# ------------------------------------------------------------------------ hvg_indices


def test_hvg_indices_top_k_matches_argsort():
    A = rng.normal(size=(10, 6))
    var = A.var(axis=0)
    hvg = pp.hvg_indices(sp.csr_matrix(A), 3)
    expected = np.sort(np.argsort(var)[::-1][:3])
    assert len(hvg) == 3
    assert np.array_equal(np.sort(hvg), expected)


def test_hvg_indices_returns_all_when_n_top_too_large():
    A = rng.normal(size=(10, 6))
    hvg = pp.hvg_indices(sp.csr_matrix(A), 100)
    assert np.array_equal(hvg, np.arange(6))


def test_hvg_indices_constant_genes_handled():
    A = np.zeros((10, 4))
    A[:, 1] = 5.0
    A[:, 3] = np.arange(10)
    hvg = pp.hvg_indices(sp.csr_matrix(A), 4)
    assert len(hvg) == 4


# ----------------------------------------------------------------------------- zscore


def test_zscore_dense_centers_and_scales():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    Xz, mean, std = pp.zscore(sp.csr_matrix(X), center=True)
    expected = (X - X.mean(axis=0)) / X.std(axis=0)
    assert np.allclose(Xz, expected)
    assert np.allclose(mean, X.mean(axis=0))
    assert np.allclose(std, X.std(axis=0))


def test_zscore_constant_gene_does_not_crash():
    X = np.array([[2.0, 1.0], [2.0, 3.0], [2.0, 5.0]])  # gene 0 constant
    Xz, _, std = pp.zscore(sp.csr_matrix(X), center=True)
    assert np.allclose(Xz[:, 0], 0.0)
    assert std[0] == pytest.approx(1.0)


def test_zscore_sparse_scale_only_preserves_sparsity():
    X = np.array([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0], [7.0, 4.0]])
    Xs, _, _ = pp.zscore(sp.csr_matrix(X), center=False)
    assert sp.issparse(Xs)
    expected = X / X.std(axis=0, ddof=0)
    assert np.allclose(Xs.toarray(), expected)


# --------------------------------------------------------------------------- fit_pca


def test_fit_pca_dense_path_shape():
    X = rng.normal(size=(20, 30))
    Z, pca, stats = pp.fit_pca(sp.csr_matrix(X), n_pcs=10, seed=0)
    assert Z.shape == (20, 10)
    assert hasattr(pca, "transform")


def test_fit_pca_reduces_n_pcs_when_cells_few():
    X = rng.normal(size=(20, 30))
    Z, _, _ = pp.fit_pca(sp.csr_matrix(X), n_pcs=50, seed=0)
    assert Z.shape == (20, 19)  # min(50, n-1=19, 30)


def test_fit_pca_sparse_path_shape():
    X = rng.normal(size=(20, 30))
    Z, pca, _ = pp.fit_pca(sp.csr_matrix(X), n_pcs=10, pca_backend="sparse", seed=0)
    assert Z.shape == (20, 10)
    assert hasattr(pca, "transform")


def test_fit_pca_auto_picks_sparse_for_large_matrix():
    X = rng.normal(size=(100, 50))
    # max_dense_mem_bytes forces sparse: 100*50*8 = 40_000 > 1000
    Z, _, stats = pp.fit_pca(
        sp.csr_matrix(X), n_pcs=8, pca_backend="auto", max_dense_mem_bytes=1000, seed=0
    )
    assert Z.shape == (100, 8)
    assert stats["center"] is False


def test_fit_pca_too_few_cells_raises():
    X = rng.normal(size=(2, 30))
    with pytest.raises(ValueError, match="at least 3"):
        pp.fit_pca(sp.csr_matrix(X), n_pcs=10)


def test_fit_pca_bad_backend_raises():
    X = rng.normal(size=(20, 30))
    with pytest.raises(ValueError, match="pca_backend"):
        pp.fit_pca(sp.csr_matrix(X), n_pcs=5, pca_backend="nope")

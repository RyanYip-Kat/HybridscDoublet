"""Tests for ``hybridscdoublet._io``: counts-matrix resolution and obs/uns write-back."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from anndata import AnnData

from hybridscdoublet import _io


def _int_counts_adata():
    rng = np.random.default_rng(0)
    counts = sp.csr_matrix(rng.poisson(2.0, size=(30, 40)))
    return AnnData(X=counts)


def _float_adata():
    rng = np.random.default_rng(0)
    X = np.abs(rng.normal(size=(30, 40))).astype(np.float64)
    return AnnData(X=X)


def _same(a, b) -> bool:
    """Matrix-agnostic equality (handles sparse vs dense operands)."""
    a_arr = a.toarray() if sp.issparse(a) else np.asarray(a)
    b_arr = b.toarray() if sp.issparse(b) else np.asarray(b)
    return bool(np.array_equal(a_arr, b_arr))


# ---------------------------------------------------------------- get_counts_matrix


def test_auto_detects_integer_x_as_counts():
    adata = _int_counts_adata()
    C, source = _io.get_counts_matrix(adata, counts_mode="auto")
    assert source == "counts"
    assert _same(C, adata.X)


def test_auto_prefers_counts_layer_over_normalized_x():
    rng = np.random.default_rng(1)
    counts = sp.csr_matrix(rng.poisson(2.0, size=(30, 40)))
    X = np.abs(rng.normal(size=(30, 40)))
    adata = AnnData(X=X, layers={"counts": counts})
    C, source = _io.get_counts_matrix(adata, counts_mode="auto")
    assert source == "counts"
    assert _same(C, counts)


def test_auto_prefers_raw_over_normalized_x():
    rng = np.random.default_rng(1)
    counts = sp.csr_matrix(rng.poisson(2.0, size=(30, 40)))
    X = np.abs(rng.normal(size=(30, 40)))
    adata = AnnData(X=X)
    adata.raw = AnnData(X=counts)
    C, source = _io.get_counts_matrix(adata, counts_mode="auto")
    assert source == "counts"
    assert _same(C, counts)


def test_auto_falls_back_to_normalized_x():
    adata = _float_adata()
    C, source = _io.get_counts_matrix(adata, counts_mode="auto")
    assert source == "normalized"
    assert _same(C, adata.X)


def test_auto_falls_through_normalized_counts_layer_to_raw():
    rng = np.random.default_rng(1)
    counts = sp.csr_matrix(rng.poisson(2.0, size=(30, 40)))  # integer raw
    layer = sp.csr_matrix(np.abs(rng.normal(size=(30, 40))))  # float "counts" layer
    X = np.abs(rng.normal(size=(30, 40)))
    adata = AnnData(X=X, layers={"counts": layer})
    adata.raw = AnnData(X=counts)
    C, source = _io.get_counts_matrix(adata, counts_mode="auto")
    assert source == "counts"
    assert _same(C, counts)


def test_force_counts_mode_overrides_detection():
    adata = _float_adata()
    C, source = _io.get_counts_matrix(adata, counts_mode="counts")
    assert source == "counts"
    assert _same(C, adata.X)


def test_force_normalized_mode_uses_x():
    adata = _int_counts_adata()
    C, source = _io.get_counts_matrix(adata, counts_mode="normalized")
    assert source == "normalized"
    assert _same(C, adata.X)


def test_all_zero_matrix_raises():
    adata = AnnData(X=sp.csr_matrix(np.zeros((10, 10))))
    with pytest.raises(ValueError, match="empty|zero|no non"):
        _io.get_counts_matrix(adata, counts_mode="auto")


def test_returns_csr_and_matches_shape():
    adata = _float_adata()
    C, _ = _io.get_counts_matrix(adata)
    assert sp.isspmatrix_csr(C)
    assert C.shape == adata.shape


# ---------------------------------------------------------------------- write_back


def _kept_result():
    kept = np.array([1, 3, 5])
    score_kept = np.array([0.1, 0.9, 0.4])
    mask_kept = np.array([False, True, False])
    meta = {"n_real": np.int64(30), "rate": np.float64(0.05), "notes": ["a", "b"]}
    return kept, score_kept, mask_kept, meta


def test_write_back_aligns_full_length_arrays():
    adata = _float_adata()  # 30 cells
    kept, score_kept, mask_kept, meta = _kept_result()
    _io.write_back(
        adata,
        kept_cells=kept,
        score_kept=score_kept,
        is_doublet_kept=mask_kept,
        threshold=0.5,
        meta=meta,
        obs_score="doublet_score",
        obs_doublet="is_doublet",
        uns_key="hybridsc_doublet",
    )
    score = adata.obs["doublet_score"].to_numpy()
    is_d = adata.obs["is_doublet"].to_numpy()
    assert score.shape == (30,)
    assert is_d.shape == (30,)
    # kept cells carry their values; filtered cells are NaN / False
    assert np.isnan(score[0]) and not is_d[0]
    assert score[1] == pytest.approx(0.1)
    assert np.isnan(score[2]) and not is_d[2]
    assert score[3] == pytest.approx(0.9) and is_d[3]
    assert np.isnan(score[4]) and not is_d[4]
    assert score[5] == pytest.approx(0.4) and not is_d[5]


def test_write_back_uns_uses_plain_python_scalars():
    adata = _float_adata()
    kept, score_kept, mask_kept, meta = _kept_result()
    _io.write_back(
        adata,
        kept_cells=kept,
        score_kept=score_kept,
        is_doublet_kept=mask_kept,
        threshold=np.float64(0.5),
        meta=meta,
    )
    uns = adata.uns["hybridsc_doublet"]
    assert type(uns["threshold"]) is float
    assert type(uns["n_real"]) is int
    assert type(uns["rate"]) is float
    assert isinstance(uns["notes"], list)


def test_write_back_is_doublet_is_plain_bool_dtype():
    adata = _float_adata()
    kept, score_kept, mask_kept, meta = _kept_result()
    _io.write_back(adata, kept_cells=kept, score_kept=score_kept,
                   is_doublet_kept=mask_kept, threshold=0.5, meta=meta)
    assert adata.obs["is_doublet"].dtype == bool

"""End-to-end tests for ``hybridscdoublet.detect_doublets``."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
from anndata import AnnData

from hybridscdoublet import detect_doublets

FAST = dict(n_pcs=15, k=20, max_sim=500, n_hvg=500)


def test_pipeline_writes_obs_and_uns(pbmc):
    adata = pbmc.copy()
    out = detect_doublets(adata, **FAST, seed=0)
    assert out is adata  # in-place by default
    assert "doublet_score" in adata.obs.columns
    assert "is_doublet" in adata.obs.columns
    score = adata.obs["doublet_score"].to_numpy()
    kept = ~np.isnan(score)
    assert kept.any()
    assert (score[kept] >= 0).all() and (score[kept] <= 1).all()
    assert adata.obs["is_doublet"].dtype == bool
    uns = adata.uns["hybridsc_doublet"]
    assert uns["counts_source"] == "counts"  # layers['counts'] resolved via auto
    assert uns["threshold"] == pytest.approx(np.quantile(score[kept], 0.95))


def test_pipeline_flagged_rate(pbmc):
    adata = pbmc.copy()
    rate = 0.1
    detect_doublets(adata, expected_doublet_rate=rate, **FAST, seed=0)
    score = adata.obs["doublet_score"].to_numpy()
    is_d = adata.obs["is_doublet"].to_numpy()
    kept = ~np.isnan(score)
    frac = is_d[kept].mean()
    assert rate <= frac <= rate + 0.02


def test_pipeline_deterministic(pbmc):
    a, b = pbmc.copy(), pbmc.copy()
    detect_doublets(a, **FAST, seed=0)
    detect_doublets(b, **FAST, seed=0)
    np.testing.assert_array_equal(
        a.obs["doublet_score"].to_numpy(), b.obs["doublet_score"].to_numpy()
    )
    np.testing.assert_array_equal(
        a.obs["is_doublet"].to_numpy(), b.obs["is_doublet"].to_numpy()
    )


def test_pipeline_gmm_mode(pbmc):
    adata = pbmc.copy()
    detect_doublets(adata, expected_doublet_rate=None, **FAST, seed=0)
    assert adata.obs["is_doublet"].dtype == bool
    assert adata.uns["hybridsc_doublet"]["threshold_method"] in ("gmm", "quantile")


def test_pipeline_exclude_self_false(pbmc):
    adata = pbmc.copy()
    detect_doublets(adata, exclude_self_doublets=False, **FAST, seed=0)
    assert not adata.obs["doublet_score"].isna().all()


def test_pipeline_counts_mode_normalized(synthetic_adata):
    adata = synthetic_adata.copy()
    detect_doublets(adata, counts_mode="normalized", **FAST, seed=0)
    assert adata.uns["hybridsc_doublet"]["counts_source"] == "normalized"


def test_pipeline_auto_sim_mode_uses_counts_when_available(pbmc):
    adata = pbmc.copy()
    detect_doublets(adata, **FAST, seed=0)
    assert adata.uns["hybridsc_doublet"]["sim_mode"] == "counts"


def test_pipeline_auto_sim_mode_falls_back_to_pca(synthetic_adata):
    adata = synthetic_adata.copy()
    detect_doublets(adata, counts_mode="normalized", **FAST, seed=0)
    assert adata.uns["hybridsc_doublet"]["sim_mode"] == "pca"


def test_pipeline_counts_sim_matches_count_sum_formula(synthetic_adata):
    """counts-space simulation should equal the real-cell embeddings of summed
    count vectors — the defining property that makes it accurate."""
    import numpy as np
    import scipy.sparse as sp

    from hybridscdoublet import _preprocess as pp
    from hybridscdoublet import _simulate as sim

    adata = synthetic_adata.copy()
    C = adata.layers["counts"].tocsr()
    X, sf = pp.normalize_counts(C)
    hvg = pp.hvg_indices(X, 200)
    Z, pca, stats = pp.fit_pca(X[:, hvg].tocsr(), n_pcs=8, seed=0)
    median_total = float(np.median(np.asarray(C.sum(axis=1)).ravel()))
    rng = np.random.default_rng(0)
    Z_sim, parents = sim.simulate_counts_doublets(
        C, Z, n_sim=50, rng=rng, homotypic_q=0.0, median_total=median_total,
        hvg=hvg, pca=pca, pca_stats=stats,
    )
    # a simulated doublet should land where a real summed-count doublet projects
    i, j = parents[0]
    C_dbl = (C[i] + C[j]).tocsr()
    tot_dbl = np.asarray(C_dbl.sum(axis=1)).ravel()
    X_dbl = (sp.diags(1.0 / np.maximum(tot_dbl / median_total, 1e-3)) @ C_dbl).tocsr().log1p()
    Z_manual = pca.transform(X_dbl[:, hvg].toarray())[0]
    assert np.allclose(Z_sim[0], Z_manual, atol=1e-6)


def test_pipeline_inplace_false_returns_copy(pbmc):
    orig = pbmc
    result = detect_doublets(orig, inplace=False, **FAST, seed=0)
    assert result is not orig
    assert "doublet_score" not in orig.obs.columns
    assert "doublet_score" in result.obs.columns


def test_pipeline_filtered_cells_get_nan():
    # 5 cells, one with very low total UMI
    counts = sp.csr_matrix(
        np.array(
            [
                [50.0, 0.0, 0.0, 0.0],   # total 50 -> filtered (min_umi=100)
                [0.0, 40.0, 0.0, 60.0],  # total 100
                [30.0, 0.0, 70.0, 0.0],  # total 100
                [0.0, 90.0, 0.0, 10.0],  # total 100
                [20.0, 20.0, 20.0, 40.0],  # total 100
            ]
        )
    )
    adata = AnnData(X=counts)
    detect_doublets(adata, min_umi=100, n_pcs=3, k=2, max_sim=4, n_hvg=4, seed=0)
    score = adata.obs["doublet_score"].to_numpy()
    is_d = adata.obs["is_doublet"].to_numpy()
    assert np.isnan(score[0]) and not is_d[0]
    assert np.isfinite(score[1:]).all()


def test_pipeline_synthetic_planted_doublets_scores_higher(synthetic_adata):
    adata = synthetic_adata.copy()
    detect_doublets(adata, min_umi=10, n_pcs=8, k=10, max_sim=100, n_hvg=200, seed=0)
    score = adata.obs["doublet_score"].to_numpy()
    planted = adata.obs["is_planted_doublet"].to_numpy()
    assert score[planted].mean() > score[~planted].mean() + 0.05


def test_pipeline_uns_roundtrips_through_h5ad(pbmc, tmp_path):
    adata = pbmc.copy()
    detect_doublets(adata, **FAST, seed=0)
    path = tmp_path / "out.h5ad"
    adata.write_h5ad(path)
    back = ad.read_h5ad(path)
    assert "doublet_score" in back.obs.columns
    assert "is_doublet" in back.obs.columns
    assert back.uns["hybridsc_doublet"]["threshold"] == adata.uns["hybridsc_doublet"]["threshold"]

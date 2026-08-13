"""Tests for ``hybridscdoublet._simulate``: pair sampling and doublet generation."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from hybridscdoublet import _preprocess as pp
from hybridscdoublet import _simulate as sim

rng = np.random.default_rng(0)


# ---------------------------------------------------------------------- sample_pairs


def test_sample_pairs_never_self():
    i, j = sim.sample_pairs(50, 5000, rng)
    assert i.shape == (5000,)
    assert (i != j).all()
    assert (i >= 0).all() and (i < 50).all()
    assert (j >= 0).all() and (j < 50).all()


def test_sample_pairs_reproducible():
    a_i, a_j = sim.sample_pairs(50, 500, np.random.default_rng(42))
    b_i, b_j = sim.sample_pairs(50, 500, np.random.default_rng(42))
    assert np.array_equal(a_i, b_i)
    assert np.array_equal(a_j, b_j)


def test_sample_pairs_two_cells_works():
    i, j = sim.sample_pairs(2, 50, rng)
    assert (i != j).all()
    assert set(i).issubset({0, 1}) and set(j).issubset({0, 1})


# --------------------------------------------------------- simulate_pca_doublets


def test_pca_doublets_exact_average_without_noise():
    Z = rng.normal(size=(30, 10))
    Z_sim, parents = sim.simulate_pca_doublets(Z, n_sim=100, rng=rng, noise=0.0)
    expected = 0.5 * (Z[parents[:, 0]] + Z[parents[:, 1]])
    assert Z_sim.shape == expected.shape
    assert np.array_equal(Z_sim, expected)


def test_pca_doublets_homotypic_filter_reduces_within_cluster_pairs():
    # two tight, far-apart clusters: the q10-closest sampled pairs are within-cluster
    A = rng.normal(0.0, 0.05, size=(20, 5))
    B = rng.normal(10.0, 0.05, size=(20, 5))
    Z = np.vstack([A, B])
    n_sim = 4000
    _, parents = sim.simulate_pca_doublets(
        Z, n_sim=n_sim, rng=rng, homotypic_q=0.1, noise=0.0
    )
    assert parents.shape[0] < n_sim  # some pairs filtered
    same_cluster = (parents[:, 0] < 20) == (parents[:, 1] < 20)
    # population within-cluster fraction ~0.49; the filter must cut it below that
    assert same_cluster.mean() < 0.46


def test_pca_doublets_q1_falls_back_to_keep_all():
    Z = rng.normal(size=(20, 6))
    Z_sim, parents = sim.simulate_pca_doublets(
        Z, n_sim=300, rng=rng, homotypic_q=1.0, noise=0.0
    )
    assert parents.shape[0] == 300
    assert Z_sim.shape[0] == 300


def test_pca_doublets_noise_perturbs():
    Z = rng.normal(size=(30, 10))
    Z_sim, parents = sim.simulate_pca_doublets(Z, n_sim=50, rng=rng, noise=0.2)
    expected = 0.5 * (Z[parents[:, 0]] + Z[parents[:, 1]])
    assert Z_sim.shape == expected.shape
    assert not np.array_equal(Z_sim, expected)  # noise added
    assert np.allclose(Z_sim, expected, atol=1.0)  # but still close


# ------------------------------------------------------- simulate_counts_doublets


def test_counts_doublets_shape_and_finite():
    C = sp.csr_matrix(rng.poisson(5.0, size=(30, 20)).astype(np.float64))
    X, sf = pp.normalize_counts(C)
    Z, pca, stats = pp.fit_pca(X, n_pcs=5, z_score=True, seed=0)
    median_total = float(np.median(np.asarray(C.sum(axis=1)).ravel()))
    Z_sim, parents = sim.simulate_counts_doublets(
        C,
        Z,
        n_sim=200,
        rng=rng,
        median_total=median_total,
        hvg=np.arange(20),
        pca=pca,
        pca_stats=stats,
    )
    assert Z_sim.shape[1] == 5
    assert Z_sim.shape[0] == parents.shape[0] > 0
    assert np.isfinite(Z_sim).all()


def test_counts_doublets_reproducible():
    C = sp.csr_matrix(rng.poisson(5.0, size=(30, 20)).astype(np.float64))
    X, _ = pp.normalize_counts(C)
    Z, pca, stats = pp.fit_pca(X, n_pcs=5, z_score=False, seed=0)
    median_total = float(np.median(np.asarray(C.sum(axis=1)).ravel()))
    kw = dict(
        n_sim=100,
        homotypic_q=0.0,
        median_total=median_total,
        hvg=np.arange(20),
        pca=pca,
        pca_stats=stats,
    )
    z1, p1 = sim.simulate_counts_doublets(C, Z, rng=np.random.default_rng(7), **kw)
    z2, p2 = sim.simulate_counts_doublets(C, Z, rng=np.random.default_rng(7), **kw)
    assert np.array_equal(z1, z2)
    assert np.array_equal(p1, p2)

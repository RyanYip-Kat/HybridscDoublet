"""Tests for ``hybridscdoublet._neighbors``: approximate/exact kNN building."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from hybridscdoublet import _neighbors as nb

rng = np.random.default_rng(0)


def test_exact_backend_matches_brute_force(warm_numba):
    Z = rng.normal(size=(40, 6))
    kn, dist = nb.build_knn(Z, k=8, backend="exact")
    assert kn.shape == (40, 8)
    assert dist.shape == (40, 8)
    D = cdist(Z, Z)
    for row in range(40):
        expected = np.argsort(D[row])[1:9]  # exclude self (closest, distance 0)
        assert set(kn[row]) == set(expected)


def test_exact_backend_excludes_self():
    Z = rng.normal(size=(30, 5))
    kn, _ = nb.build_knn(Z, k=6, backend="exact")
    rows = np.arange(30)
    assert (kn == rows[:, None]).sum() == 0


def test_pynndescent_backend_runs(warm_numba):
    Z = rng.normal(size=(600, 10))
    kn, dist = nb.build_knn(Z, k=12, backend="pynndescent", seed=0)
    assert kn.shape == (600, 12)
    assert dist.shape == (600, 12)
    assert (kn >= 0).all() and (kn < 600).all()


def test_pynndescent_reproducible(warm_numba):
    Z = rng.normal(size=(600, 10))
    kn1, _ = nb.build_knn(Z, k=12, backend="pynndescent", seed=5)
    kn2, _ = nb.build_knn(Z, k=12, backend="pynndescent", seed=5)
    assert np.array_equal(kn1, kn2)


def test_auto_uses_exact_for_small_n(warm_numba):
    Z = rng.normal(size=(30, 5))
    kn, _ = nb.build_knn(Z, k=6, backend="auto")  # N=30 < min_exact=512
    D = cdist(Z, Z)
    for row in range(30):
        assert set(kn[row]) == set(np.argsort(D[row])[1:7])


def test_k_capped_at_n_minus_1(warm_numba):
    Z = rng.normal(size=(10, 5))
    kn, _ = nb.build_knn(Z, k=50, backend="exact")
    assert kn.shape == (10, 9)  # k capped to N-1


def test_k_less_than_1_raises():
    Z = rng.normal(size=(10, 5))
    with pytest.raises(ValueError, match="k"):
        nb.build_knn(Z, k=0)


def test_bad_backend_raises():
    Z = rng.normal(size=(10, 5))
    with pytest.raises(ValueError, match="backend"):
        nb.build_knn(Z, k=3, backend="nope")


def test_too_few_points_raises():
    Z = rng.normal(size=(2, 5))
    with pytest.raises(ValueError, match="at least 3|too few"):
        nb.build_knn(Z, k=2)

"""Tests for ``hybridscdoublet._scoring``: kNN-ratio scoring and thresholding."""

from __future__ import annotations

import numpy as np
import pytest

from hybridscdoublet import _scoring as sc


# --------------------------------------------------------------- score_neighbors


def test_score_is_mean_sim_fraction():
    n_real, n_sim_kept = 4, 3
    # Z_all indices: real 0..3, sim 4..6
    kn_real = np.array(
        [
            [4, 5],  # two sims   -> 1.0
            [0, 4],  # real + sim -> 0.5
            [1, 2],  # two reals  -> 0.0
            [6, 4],  # two sims   -> 1.0
        ]
    )
    parents = np.array([[0, 1], [2, 3], [0, 2]])
    scores = sc.score_neighbors(kn_real, n_real, n_sim_kept, parents,
                                exclude_self_doublets=False)
    assert np.allclose(scores, [1.0, 0.5, 0.0, 1.0])


def test_score_exclude_self_doublets():
    # real 0,1,2 ; sim3 = parents(0,1) ; sim4 = parents(1,2)
    n_real, n_sim_kept = 3, 2
    parents = np.array([[0, 1], [1, 2]])
    kn_real = np.array(
        [
            [3, 4, 2],  # cell0: sim3 is its own child  -> excluded; sim4 kept
            [4, 3, 1],  # cell1: both sims are its children -> all excluded
            [3, 4, 0],  # cell2: sim4 is its own child  -> excluded; sim3 kept
        ]
    )
    scores = sc.score_neighbors(kn_real, n_real, n_sim_kept, parents,
                                exclude_self_doublets=True)
    assert np.allclose(scores, [0.5, 0.0, 0.5])

    # without exclusion: plain fraction of sims among the 3 neighbours
    plain = sc.score_neighbors(kn_real, n_real, n_sim_kept, parents,
                               exclude_self_doublets=False)
    assert np.allclose(plain, [2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0])


def test_score_no_sims_returns_zero():
    kn_real = np.array([[0, 1], [2, 0]])
    parents = np.empty((0, 2))
    scores = sc.score_neighbors(kn_real, 3, 0, parents, exclude_self_doublets=True)
    assert np.allclose(scores, [0.0, 0.0])


# ------------------------------------------------------------- threshold_quantile


def test_threshold_quantile_matches_np():
    scores = np.linspace(0.0, 1.0, 100)
    assert sc.threshold_quantile(scores, 0.05) == pytest.approx(np.quantile(scores, 0.95))
    assert sc.threshold_quantile(scores, 0.2) == pytest.approx(np.quantile(scores, 0.8))


@pytest.mark.parametrize("rate", [0.0, 1.0, -0.1, 1.5])
def test_threshold_quantile_validates_rate(rate):
    scores = np.linspace(0.0, 1.0, 100)
    with pytest.raises(ValueError, match="rate"):
        sc.threshold_quantile(scores, rate)


# ----------------------------------------------------------------- threshold_gmm


def test_gmm_splits_bimodal_scores():
    rng = np.random.default_rng(0)
    lo = rng.normal(0.05, 0.02, 500)
    hi = rng.normal(0.85, 0.05, 100)
    scores = np.concatenate([lo, hi])
    prob, threshold, method = sc.threshold_gmm(scores, seed=0)
    assert method == "gmm"
    assert threshold == 0.5
    # low-mode cells mostly get posterior < 0.5, high-mode cells > 0.5
    low_mask = lo < 0.1
    hi_mask = hi > 0.8
    assert prob[:500][low_mask].mean() < 0.5
    assert prob[500:][hi_mask].mean() > 0.5


def test_gmm_constant_scores_falls_back_to_quantile():
    scores = np.full(50, 0.3)
    prob, threshold, method = sc.threshold_gmm(scores, seed=0, fallback_rate=0.05)
    assert method == "quantile"
    assert np.isnan(prob).all()
    assert threshold == pytest.approx(np.quantile(scores, 0.95))


def test_gmm_two_values_falls_back():
    scores = np.array([0.1, 0.1, 0.9])
    prob, threshold, method = sc.threshold_gmm(scores, seed=0)
    assert method == "gmm" or method == "quantile"
    assert threshold >= 0.5

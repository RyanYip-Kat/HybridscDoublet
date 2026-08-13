"""Doublet scoring and thresholding.

For every real cell we count the fraction of simulated doublets among its ``k``
nearest neighbours. The optional Scrublet-style correction drops a cell's *own*
simulated children from its neighbourhood, avoiding self-inflation. The final
doublet call comes from either the expected-doublet-rate quantile or a two-component
Gaussian mixture over the raw scores.
"""

from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture


def score_neighbors(
    kn_real: np.ndarray,
    n_real: int,
    n_sim_kept: int,
    parents: np.ndarray,
    *,
    exclude_self_doublets: bool = True,
) -> np.ndarray:
    """Fraction of simulated-doublet neighbours for every real cell.

    Parameters
    ----------
    kn_real
        Neighbour indices into the joint embedding ``[0, n_real + n_sim_kept)``,
        shape ``(n_real, k)``. Indices ``< n_real`` are real cells (label 0),
        indices ``>= n_real`` are simulated doublets (label 1).
    n_real
        Number of real cells.
    n_sim_kept
        Number of simulated doublets.
    parents
        Parent cell indices for each simulated doublet, shape ``(n_sim_kept, 2)``.
    exclude_self_doublets
        If ``True`` (Scrublet-style), when scoring cell ``i`` exclude simulated
        doublets that have ``i`` as a parent, and renormalize by the reduced
        denominator. If ``False``, reproduce the literal methods.md formula
        ``score = mean(label of k neighbours)``.

    Returns
    -------
    ndarray
        Per-real-cell score in ``[0, 1]``, higher = more doublet-like.
    """
    k = kn_real.shape[1]
    labels = np.concatenate(
        [np.zeros(n_real, dtype=np.int8), np.ones(n_sim_kept, dtype=np.int8)]
    )
    raw = labels[kn_real].sum(axis=1).astype(np.float64)  # (n_real,)

    if not exclude_self_doublets or n_sim_kept == 0:
        return raw / k

    rows = np.arange(n_real)[:, None]
    is_sim = kn_real >= n_real
    sloc = np.clip(kn_real - n_real, 0, n_sim_kept - 1)
    par1, par2 = parents[:, 0], parents[:, 1]
    is_child = (par1[sloc] == rows) | (par2[sloc] == rows)
    excl = is_sim & is_child
    excl_cnt = excl.sum(axis=1)

    denom = k - excl_cnt
    safe_denom = np.where(denom > 0, denom, 1)
    scores = (raw - excl_cnt) / safe_denom
    # a cell whose whole neighbourhood is its own children gets score 0
    return np.where(denom > 0, scores, 0.0)


def threshold_quantile(scores: np.ndarray, rate: float) -> float:
    """Threshold such that ~``rate`` of the highest scores are flagged.

    Uses ``np.quantile(scores, 1 - rate)``; ``score >= threshold`` may flag slightly
    more than ``rate`` when ties occur at the threshold.

    Parameters
    ----------
    scores
        Per-cell doublet scores.
    rate
        Expected doublet rate, must be in ``(0, 1)``.

    Returns
    -------
    float
        Score threshold.
    """
    if not (0.0 < rate < 1.0):
        raise ValueError(f"expected_doublet_rate must be in (0, 1), got {rate}")
    return float(np.quantile(scores, 1.0 - rate))


def threshold_gmm(
    scores: np.ndarray,
    *,
    seed: int = 0,
    fallback_rate: float = 0.05,
) -> tuple[np.ndarray, float, str]:
    """Fit a two-component Gaussian mixture over the scores (methods.md branch).

    The higher-mean component is treated as the doublet component; the returned
    ``prob`` is the posterior probability of belonging to it and ``threshold`` is
    ``0.5``. If the scores are degenerate (constant, near-constant or with a
    collapsed component), fall back to :func:`threshold_quantile` with
    ``fallback_rate`` and return ``prob`` as NaN.

    Parameters
    ----------
    scores
        Per-cell doublet scores.
    seed
        Random seed for the mixture fit.
    fallback_rate
        Doublet rate used if the mixture degenerates.

    Returns
    -------
    prob
        Posterior of the high-mean component (NaN when falling back), length
        ``len(scores)``.
    threshold
        Score threshold (``0.5`` for GMM, else the quantile threshold).
    method
        ``'gmm'`` or ``'quantile'`` (fallback).
    """
    x = scores.reshape(-1, 1)
    if np.unique(scores).size < 2 or scores.std() < 1e-9:
        threshold = threshold_quantile(scores, fallback_rate)
        return np.full(scores.shape, np.nan), threshold, "quantile"

    gmm = GaussianMixture(
        n_components=2,
        random_state=seed,
        reg_covar=1e-6,
        n_init=1,
    ).fit(x)
    hi = int(np.argmax(gmm.means_.ravel()))
    if gmm.weights_[hi] < 1e-4:
        threshold = threshold_quantile(scores, fallback_rate)
        return np.full(scores.shape, np.nan), threshold, "quantile"

    prob = gmm.predict_proba(x)[:, hi]
    return prob, 0.5, "gmm"

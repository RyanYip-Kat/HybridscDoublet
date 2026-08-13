"""Orchestration for :func:`detect_doublets`.

Glues the individual stages together:

    counts resolution → QC filtering → normalization → HVG → PCA →
    simulated doublets → joint kNN graph → neighbour-ratio scoring → thresholding
    → write back to ``adata.obs`` / ``adata.uns``.
"""

from __future__ import annotations

import numpy as np
from anndata import AnnData

from ._io import get_counts_matrix, write_back
from ._neighbors import MIN_EXACT_DEFAULT, build_knn
from ._preprocess import (
    filter_cells_genes,
    fit_pca,
    hvg_indices,
    normalize_counts,
)
from ._scoring import score_neighbors, threshold_gmm, threshold_quantile
from ._simulate import simulate_counts_doublets, simulate_pca_doublets


def _log(verbose: bool, msg: str) -> None:
    if verbose:
        print(f"[hybridscdoublet] {msg}")


def detect_doublets(
    adata: AnnData,
    *,
    expected_doublet_rate: float | None = 0.05,
    n_pcs: int = 30,
    k: int = 50,
    max_sim: int = 10000,
    min_umi: float = 200,
    min_cells: int = 3,
    filter_cells: bool = True,
    n_hvg: int = 2000,
    hvg_method: str = "variance",
    z_score: bool = False,
    sim_mode: str = "auto",
    homotypic_q: float = 0.1,
    sim_noise: float = 0.0,
    exclude_self_doublets: bool = True,
    counts_mode: str = "auto",
    pca_backend: str = "auto",
    max_dense_mem_bytes: int = 2_000_000_000,
    ann_backend: str = "auto",
    n_jobs: int = 1,
    seed: int = 0,
    inplace: bool = True,
    obs_score: str = "doublet_score",
    obs_doublet: str = "is_doublet",
    uns_key: str = "hybridsc_doublet",
    verbose: bool = False,
) -> AnnData:
    """Run HybridscDoublet doublet detection on an AnnData object.

    Simulates artificial doublets in PCA space (or counts space), scores every real
    cell by the fraction of simulated doublets among its k nearest neighbours, and
    flags doublets using either an expected-doublet-rate quantile threshold or a
    two-component Gaussian mixture over the raw scores.

    Parameters
    ----------
    adata
        AnnData whose ``X`` (or ``layers['counts']`` / ``raw.X``) holds the
        expression matrix. Raw UMI counts are preferred; ``counts_mode`` controls
        detection when only normalized data is present.
    expected_doublet_rate
        Expected doublet fraction used for the quantile threshold. If ``None``, a
        two-component Gaussian mixture is fit over the scores instead.
    n_pcs
        Number of principal components for the embedding.
    k
        Number of nearest neighbours used for scoring.
    max_sim
        Cap on the number of simulated doublets.
    min_umi, min_cells
        QC filters: drop cells below ``min_umi`` total UMI, and genes expressed in
        fewer than ``min_cells`` cells.
    filter_cells
        Master switch for the QC filtering step.
    n_hvg
        Number of highly variable genes (by variance) kept before PCA.
    hvg_method
        HVG selection method; currently only ``'variance'``.
    z_score
        Per-gene z-score before PCA (optional in methods.md).
    sim_mode
        ``'auto'`` (default): simulate doublets in counts space when raw counts are
        available — a doublet *is* the sum of two count vectors, so this is far more
        accurate than the PCA-space average — and fall back to PCA space otherwise.
        ``'pca'`` / ``'counts'`` force a specific simulation space.
    homotypic_q
        Quantile of parent distances below which homotypic (too-similar) simulated
        doublets are dropped.
    sim_noise
        Standard deviation of Gaussian noise added to PCA-space simulations.
    exclude_self_doublets
        Scrublet-style correction: drop a cell's own simulated children from its
        neighbourhood when scoring (set ``False`` for the literal methods.md formula).
    counts_mode
        ``'auto'`` (default), ``'counts'`` or ``'normalized'``.
    pca_backend, max_dense_mem_bytes
        PCA backend selection and dense-memory budget.
    ann_backend
        ``'auto'`` (default), ``'pynndescent'`` or ``'exact'``.
    n_jobs
        Parallel workers for approximate nearest neighbours.
    seed
        Random seed (pairs, PCA, kNN and GMM).
    inplace
        If ``True``, write results into ``adata`` and return it; otherwise operate on
        and return a copy.
    obs_score, obs_doublet, uns_key
        Output column / ``uns`` slot names.
    verbose
        Print progress messages to stdout.

    Returns
    -------
    AnnData
        The (possibly copied) AnnData with ``obs[obs_score]`` (float, NaN for
        filtered cells), ``obs[obs_doublet]`` (bool) and ``uns[uns_key]`` metadata.
    """
    if not inplace:
        adata = adata.copy()

    # 1. counts resolution
    C, counts_source = get_counts_matrix(adata, counts_mode=counts_mode)
    _log(verbose, f"resolved {counts_source} matrix of shape {C.shape}")

    # 2. QC filtering
    if filter_cells:
        C_f, cell_mask, gene_mask = filter_cells_genes(
            C, min_umi=min_umi, min_cells=min_cells
        )
    else:
        C_f = C.tocsr()
        cell_mask = np.ones(C.shape[0], dtype=bool)
        gene_mask = np.ones(C.shape[1], dtype=bool)
    kept_cells = np.flatnonzero(cell_mask)
    n_real = C_f.shape[0]
    if n_real < 3:
        raise ValueError(
            f"only {n_real} cells pass QC filtering; at least 3 are required"
        )
    _log(verbose, f"QC: {n_real}/{C.shape[0]} cells kept")

    # 3. normalization
    median_total = None
    if counts_source == "counts":
        X, _sf = normalize_counts(C_f)
        median_total = float(np.median(np.asarray(C_f.sum(axis=1)).ravel()))
        _log(verbose, "normalized counts (median size factor + log1p)")
    else:
        X = C_f.tocsr()
        _log(verbose, "input already normalized; skipping size-factor step")

    # 4. HVG
    if hvg_method != "variance":
        raise NotImplementedError(
            f"hvg_method={hvg_method!r} is not implemented; use 'variance'"
        )
    hvg = hvg_indices(X, n_hvg)
    X_hvg = X[:, hvg].tocsr()
    _log(verbose, f"selected {hvg.size} highly variable genes")

    # 5. PCA
    Z, pca, pca_stats = fit_pca(
        X_hvg,
        n_pcs,
        pca_backend=pca_backend,
        max_dense_mem_bytes=max_dense_mem_bytes,
        z_score=z_score,
        seed=seed,
    )
    n_pcs_used = Z.shape[1]
    _log(verbose, f"PCA -> {n_pcs_used} components ({'dense' if pca_stats['center'] else 'sparse'})")

    # 6. simulated doublets
    if sim_mode == "auto":
        sim_mode_used = "counts" if counts_source == "counts" else "pca"
    elif sim_mode in ("pca", "counts"):
        sim_mode_used = sim_mode
    else:
        raise ValueError(
            f"sim_mode must be 'auto', 'pca' or 'counts', got {sim_mode!r}"
        )
    if sim_mode_used == "counts" and counts_source != "counts":
        raise ValueError(
            "counts-space simulation requires raw counts as input "
            f"(resolved source: {counts_source!r}); use sim_mode='pca' instead"
        )
    n_sim = min(int(max_sim), n_real)
    rng = np.random.default_rng(seed)
    if sim_mode_used == "pca":
        Z_sim, parents = simulate_pca_doublets(
            Z, n_sim, rng, homotypic_q=homotypic_q, noise=sim_noise
        )
    else:
        Z_sim, parents = simulate_counts_doublets(
            C_f,
            Z,
            n_sim,
            rng,
            homotypic_q=homotypic_q,
            median_total=median_total,
            hvg=hvg,
            pca=pca,
            pca_stats=pca_stats,
        )
    n_sim_kept = Z_sim.shape[0]
    _log(verbose, f"simulated {n_sim_kept} doublets (requested {n_sim})")

    # 7. joint kNN graph
    Z_all = np.concatenate([Z, Z_sim], axis=0)
    kn, _dist = build_knn(
        Z_all, k, n_jobs=n_jobs, seed=seed, backend=ann_backend
    )
    kn_real = kn[:n_real]
    ann_backend_used = "pynndescent" if (
        ann_backend == "pynndescent"
        or (ann_backend == "auto" and Z_all.shape[0] >= MIN_EXACT_DEFAULT)
    ) else "exact"

    # 8. scoring
    scores = score_neighbors(
        kn_real,
        n_real,
        n_sim_kept,
        parents,
        exclude_self_doublets=exclude_self_doublets,
    )

    # 9. threshold
    if expected_doublet_rate is not None:
        threshold = threshold_quantile(scores, expected_doublet_rate)
        is_doublet = scores >= threshold
        threshold_method = "quantile"
    else:
        gmm_prob, threshold, threshold_method = threshold_gmm(scores, seed=seed)
        is_doublet = gmm_prob > 0.5 if threshold_method == "gmm" else scores >= threshold

    # 10. write back
    meta = {
        "counts_source": counts_source,
        "threshold_method": threshold_method,
        "expected_doublet_rate": expected_doublet_rate,
        "n_cells_total": int(C.shape[0]),
        "n_real": int(n_real),
        "n_filtered": int(cell_mask.size - int(cell_mask.sum())),
        "n_sim_requested": int(n_sim),
        "n_sim_kept": int(n_sim_kept),
        "n_pcs_used": int(n_pcs_used),
        "n_hvg_used": int(hvg.size),
        "pca_backend_used": "dense" if pca_stats["center"] else "sparse",
        "ann_backend_used": ann_backend_used,
        "sim_mode": sim_mode_used,
        "exclude_self_doublets": bool(exclude_self_doublets),
        "params": {
            "expected_doublet_rate": expected_doublet_rate,
            "n_pcs": int(n_pcs),
            "k": int(k),
            "max_sim": int(max_sim),
            "min_umi": float(min_umi),
            "min_cells": int(min_cells),
            "n_hvg": int(n_hvg),
            "hvg_method": hvg_method,
            "z_score": bool(z_score),
            "sim_mode": sim_mode,
            "homotypic_q": float(homotypic_q),
            "sim_noise": float(sim_noise),
            "exclude_self_doublets": bool(exclude_self_doublets),
            "counts_mode": counts_mode,
            "pca_backend": pca_backend,
            "ann_backend": ann_backend,
            "seed": int(seed),
        },
    }
    write_back(
        adata,
        kept_cells=kept_cells,
        score_kept=scores,
        is_doublet_kept=is_doublet,
        threshold=threshold,
        meta=meta,
        obs_score=obs_score,
        obs_doublet=obs_doublet,
        uns_key=uns_key,
    )
    _log(
        verbose,
        f"flagged {int(is_doublet.sum())}/{n_real} cells "
        f"(threshold={threshold:.4f}, method={threshold_method})",
    )
    return adata

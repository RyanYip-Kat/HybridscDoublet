"""AnnData plumbing: resolving the counts matrix and writing results back to obs/uns.

The package works on :class:`anndata.AnnData` objects. Two concerns live here:

- :func:`get_counts_matrix` decides *which* matrix feeds the pipeline. Counts are
  resolved from ``adata.layers['counts']`` → ``adata.raw.X`` → ``adata.X`` in that
  order, with ``counts_mode='auto'`` detecting whether a candidate holds integer UMI
  counts or already-log-normalized expression.
- :func:`write_back` writes per-cell scores back into ``adata.obs`` as full-length
  arrays (cells that failed QC filtering get ``NaN`` score / ``False`` label) and
  stores plain-Python metadata in ``adata.uns`` so the object round-trips through
  ``.write_h5ad()``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from anndata import AnnData

DEFAULT_OBS_SCORE = "doublet_score"
DEFAULT_OBS_DOUBLET = "is_doublet"
DEFAULT_UNS_KEY = "hybridsc_doublet"

_VALID_COUNTS_MODES = ("auto", "counts", "normalized")


def _is_integer_like(mat: Any, sample_size: int = 2000) -> bool:
    """Heuristic: does ``mat`` hold integer (UMI-count-like) values?

    Samples a prefix of the stored non-zero entries and checks they are all
    non-negative and (approximately) integers. Works for scipy sparse matrices,
    dense arrays, and anndata's backed CSR/CSC dataset objects.
    """
    if hasattr(mat, "data"):  # scipy sparse or anndata backed dataset
        data = np.asarray(mat.data[:sample_size])
    else:
        data = np.asarray(mat).ravel()[:sample_size]
    if data.size == 0:
        return False
    positive = data[data > 0]
    if positive.size == 0:
        return False
    return bool(np.all(positive >= 0) and np.allclose(positive, np.round(positive), atol=1e-6))


def _as_csr(mat: Any) -> sp.csr_matrix:
    """Convert any supported matrix representation to an in-memory CSR matrix."""
    if sp.issparse(mat):
        return mat.tocsr()
    return sp.csr_matrix(mat)


def get_counts_matrix(
    adata: AnnData,
    *,
    counts_mode: str = "auto",
    sample_size: int = 2000,
) -> tuple[sp.csr_matrix, str]:
    """Resolve the expression matrix used by the pipeline.

    Parameters
    ----------
    adata
        AnnData object.
    counts_mode
        ``'auto'`` (default): pick the first candidate matrix that looks like integer
        UMI counts, falling back to ``adata.X`` if none does. ``'counts'``: use the
        highest-priority candidate unconditionally (caller asserts it is counts).
        ``'normalized'``: use ``adata.X`` unconditionally.
    sample_size
        Number of non-zero entries sampled for the integer heuristic.

    Returns
    -------
    C
        In-memory CSR matrix (cells × genes).
    source
        ``'counts'`` if the resolved matrix is treated as raw UMI counts, or
        ``'normalized'`` if it is treated as already-log-normalized data.
    """
    if counts_mode not in _VALID_COUNTS_MODES:
        raise ValueError(
            f"counts_mode must be one of {_VALID_COUNTS_MODES}, got {counts_mode!r}"
        )

    # Candidate matrices in priority order.
    candidates: list[Any] = []
    if "counts" in adata.layers:
        candidates.append(adata.layers["counts"])
    if adata.raw is not None:
        candidates.append(adata.raw.X)
    candidates.append(adata.X)

    if counts_mode == "counts":
        C, source = _as_csr(candidates[0]), "counts"
    elif counts_mode == "normalized":
        C, source = _as_csr(adata.X), "normalized"
    else:  # auto
        C, source = None, None
        for mat in candidates:
            if _is_integer_like(mat, sample_size):
                C, source = _as_csr(mat), "counts"
                break
        if C is None:
            C, source = _as_csr(adata.X), "normalized"

    if C.nnz == 0:
        raise ValueError(
            "input expression matrix is empty (no non-zero entries); "
            "cannot run doublet detection"
        )
    return C, source


def _py(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays to plain Python types (h5ad-safe)."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_py(v) for v in value.tolist()]
    if isinstance(value, list):
        return [_py(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_py(v) for v in value)
    if isinstance(value, dict):
        return {k: _py(v) for k, v in value.items()}
    return value


def write_back(
    adata: AnnData,
    *,
    kept_cells: np.ndarray,
    score_kept: np.ndarray,
    is_doublet_kept: np.ndarray,
    threshold: float,
    meta: dict[str, Any] | None = None,
    obs_score: str = DEFAULT_OBS_SCORE,
    obs_doublet: str = DEFAULT_OBS_DOUBLET,
    uns_key: str = DEFAULT_UNS_KEY,
) -> None:
    """Write detection results into ``adata.obs`` and ``adata.uns`` in place.

    Parameters
    ----------
    adata
        AnnData object (mutated in place).
    kept_cells
        Integer positions of cells that passed QC filtering.
    score_kept
        Per-kept-cell doublet score (higher = more doublet-like).
    is_doublet_kept
        Per-kept-cell boolean doublet prediction.
    threshold
        Final score threshold used for the prediction.
    meta
        Extra plain metadata to store under ``uns[uns_key]``.
    obs_score, obs_doublet, uns_key
        Names of the output columns / uns slot.
    """
    n = adata.n_obs
    score = np.full(n, np.nan, dtype=np.float64)
    score[kept_cells] = np.asarray(score_kept, dtype=np.float64)
    mask = np.zeros(n, dtype=bool)
    mask[kept_cells] = np.asarray(is_doublet_kept, dtype=bool)

    adata.obs[obs_score] = score
    adata.obs[obs_doublet] = mask

    record: dict[str, Any] = {"threshold": float(threshold)}
    if meta:
        for key, value in meta.items():
            record[key] = _py(value)
    adata.uns[uns_key] = record

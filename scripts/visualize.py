#!/usr/bin/env python
"""Shared figure-making for HybridscDoublet results.

Reads an AnnData that carries ``obs['doublet_score']`` / ``obs['is_doublet']``
(the output of :func:`hybridscdoublet.detect_doublets`) and writes four figures:

    1. ``score_histogram.png``   — doublet-score distribution + threshold line
    2. ``umap_doublet_score.png`` — embedding coloured by doublet score
    3. ``umap_is_doublet.png``    — embedding coloured single (blue) / doublet (orange)
    4. ``umap_celltype.png``      — embedding coloured by celltype (if a column exists)

Colours follow the validated dataviz palette: magnitude = one-hue blue sequential
ramp; identity = categorical slots in fixed order (celltypes beyond the cap fold
into "Other"). Usable from both ``scripts/pipeline.py`` (library mode) and the CLI::

    python scripts/visualize.py results/out.h5ad results/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# --- validated palette (dataviz reference instance) ---------------------------
BLUE_SEQ = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
       "#4a3aa7", "#e34948"]
GRAY = "#898781"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
GRID = "#e1e0d9"
THRESHOLD = "#d03b3b"

SCORE_CMAP = LinearSegmentedColormap.from_list("blue_seq", BLUE_SEQ, N=256)

SCORE_COL = "doublet_score"
DOUBLET_COL = "is_doublet"
UNS_KEY = "hybridsc_doublet"

_MAX_CELLTYPES = 7  # categorical scatter cap; extras fold into "Other"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": SECONDARY,
            "ytick.color": SECONDARY,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "font.size": 10,
        }
    )


def _embedding(adata: ad.AnnData, umap_key: str | None) -> np.ndarray | None:
    """Best available 2-D embedding: ``umap_key`` → ``X_pca`` (first 2 PCs)."""
    for key in (umap_key, "X_umap", "X_pca"):
        if key and key in adata.obsm:
            return np.asarray(adata.obsm[key])[:, :2]
    return None


def _plot_score_histogram(
    adata: ad.AnnData, outdir: Path, *, score_col: str, doublet_col: str,
    threshold: float | None, title_prefix: str,
) -> Path:
    score = adata.obs[score_col].to_numpy(dtype=float)
    is_d = adata.obs[doublet_col].to_numpy(dtype=bool)
    kept = ~np.isnan(score)
    n_flag = int(is_d.sum())

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(score[kept], bins=60, color=BLUE_SEQ[5], alpha=0.85, edgecolor="none")
    if threshold is not None:
        ax.axvline(threshold, color=THRESHOLD, linestyle="--", lw=1.5)
        ymax = ax.get_ylim()[1]
        ax.annotate(
            f"threshold = {threshold:.3f}",
            xy=(threshold, ymax * 0.97),
            xytext=(6, 0),
            textcoords="offset points",
            color=THRESHOLD,
            ha="left",
            va="top",
            fontsize=9,
        )
    ax.set_xlabel("doublet score")
    ax.set_ylabel("cells")
    ax.set_title(f"{title_prefix}Doublet score distribution — {n_flag} / {len(is_d)} cells flagged")
    fig.tight_layout()
    path = outdir / "score_histogram.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_umap_score(
    adata: ad.AnnData, emb: np.ndarray, outdir: Path, *, score_col: str,
    title_prefix: str,
) -> Path:
    score = adata.obs[score_col].to_numpy(dtype=float)
    kept = ~np.isnan(score)
    s = 1.0 if emb.shape[0] > 50_000 else 4.0
    alpha = 0.15 if emb.shape[0] > 50_000 else 0.7

    fig, ax = plt.subplots(figsize=(7, 5.5))
    if (~kept).any():  # QC-filtered cells in gray, first
        ax.scatter(emb[~kept, 0], emb[~kept, 1], s=s, c=GRAY, alpha=alpha,
                   linewidths=0, label="QC-filtered")
    sc = ax.scatter(emb[kept, 0], emb[kept, 1], s=s, c=score[kept],
                    cmap=SCORE_CMAP, alpha=alpha, linewidths=0, vmin=0, vmax=1)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("doublet score")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title(f"{title_prefix}Doublet score on UMAP")
    fig.tight_layout()
    path = outdir / "umap_doublet_score.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_umap_doublet(
    adata: ad.AnnData, emb: np.ndarray, outdir: Path, *, doublet_col: str,
    title_prefix: str,
) -> Path:
    is_d = adata.obs[doublet_col].to_numpy(dtype=bool)
    score = adata.obs.get("doublet_score")
    kept = np.isfinite(score.to_numpy()) if score is not None else np.ones(len(is_d), bool)
    singles = kept & ~is_d
    doublets = kept & is_d
    s = 1.0 if emb.shape[0] > 50_000 else 5.0
    alpha = 0.2 if emb.shape[0] > 50_000 else 0.8

    fig, ax = plt.subplots(figsize=(7, 5.5))
    if (~kept).any():
        ax.scatter(emb[~kept, 0], emb[~kept, 1], s=s, c=GRAY, alpha=alpha,
                   linewidths=0, label="QC-filtered")
    ax.scatter(emb[singles, 0], emb[singles, 1], s=s, c=CAT[0], alpha=alpha,
               linewidths=0, label=f"single ({int(singles.sum())})")
    ax.scatter(emb[doublets, 0], emb[doublets, 1], s=s, c=CAT[1], alpha=alpha,
               linewidths=0, label=f"doublet ({int(doublets.sum())})")
    ax.legend(loc="best", frameon=True, framealpha=0.9, fontsize=9)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title(f"{title_prefix}Doublet calls on UMAP")
    fig.tight_layout()
    path = outdir / "umap_is_doublet.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_umap_celltype(
    adata: ad.AnnData, emb: np.ndarray, outdir: Path, *, celltype_col: str,
    title_prefix: str,
) -> Path:
    ct = adata.obs[celltype_col]
    counts = ct.value_counts(dropna=True)
    top = counts.index[:_MAX_CELLTYPES].tolist()
    labels = ct.map(lambda v: v if v in top else "Other").astype(str)
    cats = [f"{c} ({int(counts[c])})" for c in top] + ["Other"]
    order = top + ["Other"]
    s = 1.0 if emb.shape[0] > 50_000 else 4.0
    alpha = 0.25 if emb.shape[0] > 50_000 else 0.8

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i, cat in enumerate(order):
        mask = labels.values == cat
        color = CAT[i] if i < len(CAT) else GRAY
        ax.scatter(emb[mask, 0], emb[mask, 1], s=s, c=color, alpha=alpha,
                   linewidths=0, label=cat)
    ax.legend(loc="best", frameon=True, framealpha=0.9, fontsize=7, markerscale=2)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title(f"{title_prefix}Cell type on UMAP")
    fig.tight_layout()
    path = outdir / "umap_celltype.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def make_figures(
    adata: ad.AnnData,
    outdir: str | Path,
    *,
    score_col: str = SCORE_COL,
    doublet_col: str = DOUBLET_COL,
    threshold: float | None = None,
    umap_key: str = "X_umap",
    celltype_col: str | None = "celltype",
    title_prefix: str = "",
) -> list[Path]:
    """Render all result figures into ``outdir``; return the list of saved paths.

    ``threshold`` defaults to ``adata.uns['hybridsc_doublet']['threshold']`` when
    present. Embeddings come from ``obsm[umap_key]`` (fallback: ``X_pca``); if no
    embedding exists the UMAP figures are skipped with a note.
    """
    _setup_style()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    prefix = f"{title_prefix} — " if title_prefix else ""

    if threshold is None and UNS_KEY in adata.uns:
        threshold = adata.uns[UNS_KEY].get("threshold")

    saved: list[Path] = [_plot_score_histogram(
        adata, outdir, score_col=score_col, doublet_col=doublet_col,
        threshold=threshold, title_prefix=prefix,
    )]

    emb = _embedding(adata, umap_key)
    if emb is None:
        print("[visualize] no embedding (obsm X_umap / X_pca) found; "
              "skipping UMAP figures")
        return saved

    saved.append(_plot_umap_score(adata, emb, outdir, score_col=score_col,
                                  title_prefix=prefix))
    saved.append(_plot_umap_doublet(adata, emb, outdir, doublet_col=doublet_col,
                                    title_prefix=prefix))
    if celltype_col and celltype_col in adata.obs.columns:
        saved.append(_plot_umap_celltype(adata, emb, outdir,
                                         celltype_col=celltype_col,
                                         title_prefix=prefix))
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", metavar="INPUT.h5ad",
                        help="annotated h5ad produced by detect_doublets")
    parser.add_argument("outdir", metavar="OUTDIR", help="figure output directory")
    parser.add_argument("--umap-key", default="X_umap")
    parser.add_argument("--celltype-col", default="celltype")
    parser.add_argument("--title-prefix", default="")
    args = parser.parse_args(argv)

    adata = ad.read_h5ad(args.input)
    saved = make_figures(
        adata, args.outdir, umap_key=args.umap_key,
        celltype_col=args.celltype_col, title_prefix=args.title_prefix,
    )
    for path in saved:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

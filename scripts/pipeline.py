#!/usr/bin/env python
"""HybridscDoublet **library-mode** pipeline with visualisation.

Loads an h5ad (default: ``testdata/pbmc50k_data.h5ad``), runs
:func:`hybridscdoublet.detect_doublets`, saves the annotated results under
``./results`` and renders the doublet-score / is-doublet figures under
``./results/figures``.

::

    python scripts/pipeline.py                         # full test-data run
    python scripts/pipeline.py --max-cells 5000        # quick subset run (random cells)
    python scripts/pipeline.py -i other.h5ad -o out/   # custom input / output dir
    python scripts/pipeline.py --sim-mode pca          # force PCA-space simulation

Results are written to ``<out-dir>`` (default ``./results``):

Results written to ``<out-dir>``:
    <out-dir>/pbmc50k_doublets.h5ad    annotated h5ad (obs + uns)
    <out-dir>/pbmc50k_scores.csv       per-cell doublet_score / is_doublet
    <out-dir>/summary.json             parameters + detection summary
    <out-dir>/figures/                 the visualisation figures
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import hybridscdoublet as hs
import numpy as np
from visualize import make_figures

DEFAULT_INPUT = "testdata/pbmc50k_data.h5ad"
DEFAULT_OUT = "results"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-i", "--input", default=DEFAULT_INPUT)
    parser.add_argument("-o", "--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--max-cells", type=int, default=None,
                        help="use N random cells (quick testing; keeps cell-type "
                             "diversity, unlike taking the first N)")
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--n-pcs", type=int, default=30)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--max-sim", type=int, default=10000)
    parser.add_argument("--n-hvg", type=int, default=2000)
    parser.add_argument("--sim-mode", choices=["auto", "pca", "counts"], default="auto",
                        help="'auto' (default): counts-space simulation when raw "
                             "counts are available (more accurate), else PCA space")
    parser.add_argument("--ann-backend", choices=["auto", "exact", "pynndescent"],
                        default="auto",
                        help="'auto' (default): exact kNN up to ~200k points "
                             "(no numba JIT), pynndescent beyond")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-figures", action="store_true",
                        help="skip figure generation (results only)")
    args = parser.parse_args(argv)

    out = Path(args.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("== HybridscDoublet library pipeline ==")

    # 1. load
    print(f"[1/4] loading {args.input} ...")
    if args.max_cells:
        f = ad.read_h5ad(args.input, backed="r")
        try:
            n_total = f.shape[0]
            if args.max_cells < n_total:
                # random (not first-N) sampling keeps cell-type diversity
                idx = np.sort(
                    np.random.default_rng(args.seed).choice(
                        n_total, args.max_cells, replace=False
                    )
                )
                adata = f[idx].to_memory()
            else:
                adata = f.to_memory()
        finally:
            f.file.close()
    else:
        adata = ad.read_h5ad(args.input)
    print(f"      shape: {adata.shape[0]} cells x {adata.shape[1]} genes")

    # 2. detect
    print(f"[2/4] detecting doublets (rate={args.rate}, n_pcs={args.n_pcs}, "
          f"k={args.k}, max_sim={args.max_sim}, sim_mode={args.sim_mode}) ...")
    hs.detect_doublets(
        adata,
        expected_doublet_rate=args.rate,
        n_pcs=args.n_pcs,
        k=args.k,
        max_sim=args.max_sim,
        n_hvg=args.n_hvg,
        sim_mode=args.sim_mode,
        ann_backend=args.ann_backend,
        seed=args.seed,
        verbose=True,
    )
    uns = adata.uns["hybridsc_doublet"]

    # 3. save results
    print("[3/4] saving results ...")
    h5_path = out / "pbmc50k_doublets.h5ad"
    csv_path = out / "pbmc50k_scores.csv"
    json_path = out / "summary.json"
    adata.write_h5ad(h5_path, compression="gzip")
    adata.obs[["doublet_score", "is_doublet"]].to_csv(csv_path)
    summary = {
        "input": str(args.input),
        "shape": [int(adata.shape[0]), int(adata.shape[1])],
        "elapsed_sec": round(time.time() - t0, 1),
        "n_cells": int(adata.n_obs),
        "n_flagged": int(adata.obs["is_doublet"].sum()),
        "flag_rate": float(adata.obs["is_doublet"].mean()),
        "params": uns["params"],
        "threshold": uns["threshold"],
        "threshold_method": uns["threshold_method"],
        "counts_source": uns["counts_source"],
        "sim_mode": uns["sim_mode"],               # resolved ('counts' or 'pca')
        "n_real": uns["n_real"],
        "n_sim_kept": uns["n_sim_kept"],
        "pca_backend_used": uns["pca_backend_used"],
        "ann_backend_used": uns["ann_backend_used"],
    }
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"      {h5_path}")
    print(f"      {csv_path}")
    print(f"      {json_path}")

    # 4. figures
    if args.no_figures:
        print("[4/4] figures skipped (--no-figures)")
    else:
        print("[4/4] generating figures ...")
        saved = make_figures(
            adata, out / "figures", threshold=uns["threshold"],
            umap_key="X_umap", celltype_col="celltype",
            title_prefix=Path(args.input).stem,
        )
        for path in saved:
            print(f"      wrote {path}")

    print(f"== done in {time.time() - t0:.1f}s — "
          f"{summary['n_flagged']}/{adata.n_obs} cells flagged "
          f"(threshold={uns['threshold']:.4f}, method={uns['threshold_method']}, "
          f"sim_mode={uns['sim_mode']}, kNN={uns['ann_backend_used']})")
    print(f"== results: {out}   figures: {out / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

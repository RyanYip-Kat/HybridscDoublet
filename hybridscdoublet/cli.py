"""Command-line interface for hybridscdoublet.

Two subcommands:

- ``detect`` (default): read an h5ad, run :func:`detect_doublets`, write the
  annotated h5ad (plus an optional per-cell CSV).
- ``inspect``: print a lightweight summary of an h5ad (shape, obs columns, layers,
  counts-source hint) without loading the full matrix.
"""

from __future__ import annotations

import argparse
import sys

import anndata as ad
import pandas as pd

from . import __version__
from ._io import (
    DEFAULT_OBS_DOUBLET,
    DEFAULT_OBS_SCORE,
    DEFAULT_UNS_KEY,
    _is_integer_like,
)
from ._pipeline import detect_doublets

_SUBCOMMANDS = ("detect", "inspect")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybridscdoublet",
        description="Hybrid single-cell doublet detection (PCA-space simulation + "
        "kNN neighbour-ratio scoring).",
    )
    parser.add_argument(
        "--version", action="version", version=f"hybridscdoublet {__version__}"
    )
    sub = parser.add_subparsers(dest="command", metavar="{detect,inspect}")

    d = sub.add_parser("detect", help="run doublet detection and write annotated h5ad")
    d.add_argument("input", metavar="INPUT.h5ad")
    d.add_argument("-o", "--output", metavar="OUTPUT.h5ad", required=True,
                   help="annotated output h5ad")
    d.add_argument("--out-csv", metavar="PATH", default=None,
                   help="optional per-cell score CSV (barcode, score, is_doublet)")
    d.add_argument("--rate", dest="expected_doublet_rate", type=float, default=0.05,
                   help="expected doublet rate for the quantile threshold")
    d.add_argument("--gmm", action="store_true", default=False,
                   help="fit a two-component Gaussian mixture instead of using --rate")
    d.add_argument("--n-pcs", type=int, default=30)
    d.add_argument("--k", type=int, default=50, help="number of nearest neighbours")
    d.add_argument("--max-sim", type=int, default=10000)
    d.add_argument("--min-umi", type=float, default=200)
    d.add_argument("--min-cells", type=int, default=3)
    d.add_argument("--no-filter-cells", dest="filter_cells", action="store_false",
                   default=True, help="skip the QC filtering step")
    d.add_argument("--n-hvg", type=int, default=2000)
    d.add_argument("--hvg-method", choices=["variance"], default="variance")
    d.add_argument("--z-score", action="store_true", default=False)
    d.add_argument("--sim-mode", choices=["auto", "pca", "counts"], default="auto")
    d.add_argument("--homotypic-q", type=float, default=0.1)
    d.add_argument("--sim-noise", type=float, default=0.0)
    d.add_argument("--exclude-self-doublets", dest="exclude_self_doublets",
                   action="store_true", default=True)
    d.add_argument("--no-exclude-self-doublets", dest="exclude_self_doublets",
                   action="store_false", help="use the literal methods.md score formula")
    d.add_argument("--counts-mode", choices=["auto", "counts", "normalized"],
                   default="auto")
    d.add_argument("--pca-backend", choices=["auto", "dense", "sparse"], default="auto")
    d.add_argument("--max-dense-mem-bytes", type=int, default=2_000_000_000)
    d.add_argument("--ann-backend", choices=["auto", "pynndescent", "exact"],
                   default="auto")
    d.add_argument("--n-jobs", type=int, default=1)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--verbose", action="store_true", default=False)
    d.set_defaults(func=_cmd_detect)

    i = sub.add_parser("inspect", help="print a lightweight summary of an h5ad")
    i.add_argument("input", metavar="INPUT.h5ad")
    i.set_defaults(func=_cmd_inspect)

    return parser


def _cmd_detect(args: argparse.Namespace) -> int:
    adata = ad.read_h5ad(args.input)
    detect_doublets(
        adata,
        expected_doublet_rate=None if args.gmm else args.expected_doublet_rate,
        n_pcs=args.n_pcs,
        k=args.k,
        max_sim=args.max_sim,
        min_umi=args.min_umi,
        min_cells=args.min_cells,
        filter_cells=args.filter_cells,
        n_hvg=args.n_hvg,
        hvg_method=args.hvg_method,
        z_score=args.z_score,
        sim_mode=args.sim_mode,
        homotypic_q=args.homotypic_q,
        sim_noise=args.sim_noise,
        exclude_self_doublets=args.exclude_self_doublets,
        counts_mode=args.counts_mode,
        pca_backend=args.pca_backend,
        max_dense_mem_bytes=args.max_dense_mem_bytes,
        ann_backend=args.ann_backend,
        n_jobs=args.n_jobs,
        seed=args.seed,
        verbose=args.verbose,
    )
    adata.write_h5ad(args.output, compression="gzip")

    if args.out_csv:
        pd.DataFrame(
            {
                "barcode": adata.obs_names,
                DEFAULT_OBS_SCORE: adata.obs[DEFAULT_OBS_SCORE],
                DEFAULT_OBS_DOUBLET: adata.obs[DEFAULT_OBS_DOUBLET],
            }
        ).to_csv(args.out_csv, index=False)

    uns = adata.uns[DEFAULT_UNS_KEY]
    n_flagged = int(adata.obs[DEFAULT_OBS_DOUBLET].sum())
    print(
        f"detected {n_flagged}/{adata.n_obs} cells as doublets "
        f"(threshold={uns['threshold']:.4f}, method={uns['threshold_method']}, "
        f"counts_source={uns['counts_source']})"
    )
    print(f"wrote {args.output}")
    return 0


def _hint_counts_source(f: ad.AnnData) -> str:
    """Lightweight, no-full-load guess of which matrix holds integer counts."""
    candidates = []
    if "counts" in f.layers:
        candidates.append(("layers['counts']", f.layers["counts"]))
    if f.raw is not None:
        candidates.append(("raw.X", f.raw.X))
    candidates.append(("X", f.X))
    for label, mat in candidates:
        try:
            if _is_integer_like(mat):
                return f"{label} (integer-like counts)"
        except Exception:
            continue
    return "X (log-normalized)"


def _cmd_inspect(args: argparse.Namespace) -> int:
    f = ad.read_h5ad(args.input, backed="r")
    try:
        print(f"shape: {f.shape[0]} cells x {f.shape[1]} genes")
        print(f"obs columns: {list(f.obs.columns)}")
        print(f"layers: {list(f.layers.keys())}")
        print(f"raw present: {f.raw is not None}")
        print(f"obsm: {list(f.obsm.keys())}")
        print(f"counts source hint: {_hint_counts_source(f)}")
    finally:
        f.file.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # allow `hybridscdoublet file.h5ad -o out.h5ad` without the `detect` keyword
    if argv and argv[0] not in (*_SUBCOMMANDS, "-h", "--help", "--version"):
        argv.insert(0, "detect")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    try:
        return args.func(args)
    except Exception as exc:  # surface errors cleanly to stderr
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

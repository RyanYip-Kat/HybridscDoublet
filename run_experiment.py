#!/usr/bin/env python
"""Ablation / benchmarking experiment for HybridscDoublet.

Compares HybridscDoublet against the Python-implemented doublet-detection
baselines that are actually available as pip packages:

    hybridscdoublet    ours
    scrublet           Scrublet           https://github.com/AllonKleinLab/scrublet
    doubletdetection   DoubletDetection    https://github.com/JonathanShor/DoubletDetection
    pydoubletfinder    Pure-Python DoubletFinder port  https://pypi.org/project/pydoubletfinder/

``scDblFinder`` is **excluded** — it has no official Python implementation
(R/Bioconductor only), matching the "Python-only" comparison rule.

**Gold standard.** ``pbmc50k_data.h5ad`` has no ground-truth doublet labels, so
we inject them in silico: ``n_inj = rate * n_real`` heterotypic doublets are
created by summing two real count vectors from *different* cell types. Truth
labels are therefore exact.

**Metrics.**
    * wall-clock runtime (s) and peak RSS memory (MB) — measured inside an
      isolated subprocess so each method's peak is not polluted by the others;
    * AUROC over the score;
    * precision / recall / F1 at the true doublet rate (top-``n_inj``);
    * precision / recall / F1 at each method's own doublet call.

Run::

    python run_experiment.py --max-cells 5000
    python run_experiment.py --max-cells 2000 --methods scrublet,hybridscdoublet

Results go to ``./experiment`` (tables) and ``./experiment/figures``
(comparison figures with all methods together).
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "testdata" / "pbmc50k_data.h5ad"
DEFAULT_OUT = ROOT / "experiment"
DEFAULT_METHODS = ["hybridscdoublet", "scrublet", "doubletdetection", "pydoubletfinder"]

METHODS_LABELS = {
    "hybridscdoublet": "HybridscDoublet",
    "scrublet": "Scrublet",
    "doubletdetection": "DoubletDetection",
    "pydoubletfinder": "pydoubletfinder (DoubletFinder)",
}

# dataviz categorical slots, in fixed order
METHODS_COLORS = {
    "hybridscdoublet": "#2a78d6",
    "scrublet": "#eb6834",
    "doubletdetection": "#1baf7a",
    "pydoubletfinder": "#eda100",
}

# ------------------------------------------------------------------------- data --


def _extract_counts(sub) -> sp.csr_matrix:
    """Raw counts: layers['counts'] → raw.X → X (mirrors hybridscdoublet._io)."""
    if "counts" in sub.layers:
        return sub.layers["counts"].tocsr()
    if sub.raw is not None:
        return sub.raw.X.tocsr()
    return sub.X.tocsr()


def build_injected_data(
    counts: sp.spmatrix,
    celltype,
    n_inj: int,
    rng: np.random.Generator,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Build the in-silico doublet benchmark set.

    ``n_inj`` doublets are made by summing the count vectors of two *different*
    cell types (heterotypic doublets — the detectable gold standard).

    Returns
    -------
    X
        ``[real_counts; doublet_counts]``, shape ``(n_real + n_inj, n_genes)``.
    truth
        Boolean label per row (``True`` = injected doublet).
    a, b
        Parent indices of the injected doublets (for inspection).
    """
    n_real = counts.shape[0]
    if n_inj <= 0:
        return counts.tocsr(), np.zeros(n_real, dtype=bool), np.array([], int), np.array([], int)

    ctypes = np.asarray(celltype) if celltype is not None else None
    a = np.zeros(n_inj, dtype=int)
    b = np.zeros(n_inj, dtype=int)
    for t in range(n_inj):
        a[t] = int(rng.integers(0, n_real))
        if ctypes is not None:
            pool = np.flatnonzero(ctypes != ctypes[a[t]])
            if pool.size:
                b[t] = int(pool[rng.integers(0, pool.size)])
            else:
                b[t] = int(rng.integers(0, n_real))
        else:
            b[t] = int(rng.integers(0, n_real - 1))
            b[t] = b[t] + int(b[t] >= a[t])
    dbl = (counts[a] + counts[b]).tocsr()
    X = sp.vstack([counts, dbl]).tocsr()
    truth = np.zeros(X.shape[0], dtype=bool)
    truth[n_real:] = True
    return X, truth, a, b


def _save_data(data_dir: Path, X: sp.csr_matrix, truth: np.ndarray) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(data_dir / "counts.npz", X)
    np.save(data_dir / "truth.npy", truth)


def _load_data(data_dir: Path) -> tuple[sp.csr_matrix, np.ndarray]:
    X = sp.load_npz(data_dir / "counts.npz")
    truth = np.load(data_dir / "truth.npy")
    return X, truth


# -------------------------------------------------------------- method runners --

def _run_hybridscdoublet(X: sp.csr_matrix, p: dict) -> tuple[np.ndarray, np.ndarray]:
    from anndata import AnnData

    import hybridscdoublet as hs

    adata = AnnData(X=X)
    hs.detect_doublets(
        adata,
        expected_doublet_rate=p["rate"],
        n_pcs=p.get("n_pcs", 30),
        k=p.get("k", 50),
        max_sim=p.get("max_sim", 10000),
        sim_mode = "auto",
        n_hvg=p.get("n_hvg", 2000),
        seed=p["seed"],
        verbose=False,
    )
    scores = np.nan_to_num(adata.obs["doublet_score"].to_numpy(dtype=float), nan=0.0)
    calls = adata.obs["is_doublet"].to_numpy(dtype=bool)
    return scores, calls


def _run_scrublet(X: sp.csr_matrix, p: dict) -> tuple[np.ndarray, np.ndarray]:
    import scrublet

    s = scrublet.Scrublet(X, expected_doublet_rate=p["rate"], random_state=p["seed"])
    s.scrub_doublets(verbose=False)
    scores = np.asarray(s.doublet_scores_obs_, dtype=float)
    calls = np.asarray(s.predicted_doublets_, dtype=bool)
    return scores, calls


def _run_doubletdetection(X: sp.csr_matrix, p: dict) -> tuple[np.ndarray, np.ndarray]:
    import doubletdetection

    clf = doubletdetection.BoostClassifier(
        n_iters=p.get("n_iters", 10), random_state=p["seed"], verbose=False, n_jobs=1
    )
    clf.fit(X)
    # predict()/doublet_score() can return a masked array: undetermined cells are
    # masked, which would leak NaN into downstream metrics. Fill them as singlet.
    calls = np.ma.filled(clf.predict(), 0.0).astype(bool)
    scores = np.ma.filled(clf.doublet_score(), 0.0)
    scores = np.nan_to_num(scores, nan=0.0)
    return scores, calls


def _run_pydoubletfinder(X: sp.csr_matrix, p: dict) -> tuple[np.ndarray, np.ndarray]:
    from anndata import AnnData

    import pydoubletfinder as pdp

    adata = AnnData(X=X)
    res = pdp.DoubletFinder(adata, random_state=p["seed"]).run(
        nExp=p["n_inj"],
        pK=p.get("pK", 0.01),
        PCs=p.get("PCs", 10),
        n_top_genes=p.get("n_top_genes", 2000),
    )
    score_col = [c for c in res.obs.columns if c.startswith("pANN_")][-1]
    call_col = [c for c in res.obs.columns if c.startswith("DF.classifications_")][-1]
    scores = np.nan_to_num(res.obs[score_col].to_numpy(dtype=float), nan=0.0)
    calls = res.obs[call_col].to_numpy() == "Doublet"
    return scores, calls


_RUNNERS = {
    "hybridscdoublet": _run_hybridscdoublet,
    "scrublet": _run_scrublet,
    "doubletdetection": _run_doubletdetection,
    "pydoubletfinder": _run_pydoubletfinder,
}


def _run_method(method: str, X: sp.csr_matrix, p: dict) -> tuple[np.ndarray, np.ndarray]:
    if method not in _RUNNERS:
        raise ValueError(f"unknown method: {method!r}")
    scores, calls = _RUNNERS[method](X, p)
    if len(scores) != X.shape[0]:
        raise RuntimeError(
            f"{method}: scores length {len(scores)} != n_cells {X.shape[0]}; "
            "the method dropped cells — align before comparing"
        )
    return scores, calls


# ------------------------------------------------------- subprocess child entry --

def _peak_rss_mb() -> float:
    """True peak RSS of *this* process.

    ``resource.getrusage().ru_maxrss`` is unreliable here: subprocess children are
    forked from a memory-heavy parent and ``ru_maxrss`` is NOT reset by ``exec``,
    so it inherits the parent's peak. ``/proc/self/status`` ``VmHWM`` is tracked per
    memory-map and therefore reflects only this process's own peak.
    """
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 1024.0  # kB -> MB
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _internal_main(args: argparse.Namespace) -> int:
    """Child-process entry: load data, run one method, write a JSON result."""
    X_inj, truth = _load_data(Path(args.data))
    params = {
        "rate": args.rate,
        "seed": args.seed,
        "n_inj": args.n_inj,
        "max_sim": args.max_sim,
        "n_iters": args.n_iters,
        "pK": args.pk,
    }
    t0 = time.perf_counter()
    scores, calls = _run_method(args.method, X_inj, params)
    dt = time.perf_counter() - t0
    rss_mb = _peak_rss_mb()
    out = {
        "method": args.method,
        "time_s": round(dt, 3),
        "peak_rss_mb": round(rss_mb, 1),
        "scores": [float(x) for x in scores],
        "calls": [bool(x) for x in calls],
    }
    Path(args.out).write_text(json.dumps(out))
    print(f"[internal] {args.method}: {dt:.1f}s, peak RSS {rss_mb:.0f} MB")
    return 0


# ---------------------------------------------------------------------- metrics --

def _prf(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float, float]:
    pred = np.asarray(pred, bool)
    truth = np.asarray(truth, bool)
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def _metrics(truth: np.ndarray, scores: np.ndarray, calls: np.ndarray, n_inj: int) -> dict:
    from sklearn.metrics import roc_auc_score

    truth = np.asarray(truth, bool)
    scores = np.nan_to_num(np.asarray(scores, float), nan=0.0)  # safety net
    calls = np.asarray(calls, bool)
    auroc = (
        roc_auc_score(truth, scores)
        if truth.sum() and (~truth).sum()
        else float("nan")
    )
    # call at the true doublet rate: top-n_inj by score
    k = min(int(n_inj), len(scores))
    order = np.argsort(-scores, kind="stable")
    pred_top = np.zeros(len(scores), bool)
    pred_top[order[:k]] = True
    p_at, r_at, f1_at = _prf(pred_top, truth)
    p_own, r_own, f1_own = _prf(calls, truth)
    return {
        "auroc": auroc,
        "precision_at_rate": p_at,
        "recall_at_rate": r_at,
        "f1_at_rate": f1_at,
        "precision_own": p_own,
        "recall_own": r_own,
        "f1_own": f1_own,
        "n_called": int(calls.sum()),
    }


# -------------------------------------------------------------------- figures --

def _setup_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "#fcfcfb",
            "axes.facecolor": "#fcfcfb",
            "axes.edgecolor": "#e1e0d9",
            "axes.labelcolor": "#0b0b0b",
            "text.color": "#0b0b0b",
            "xtick.color": "#52514e",
            "ytick.color": "#52514e",
            "axes.grid": True,
            "grid.color": "#e1e0d9",
            "grid.linewidth": 0.6,
            "font.size": 10,
        }
    )
    return plt


def _make_figures(results: dict, truth: np.ndarray, n_inj: int, fig_dir: Path, rate: float) -> None:
    from sklearn.metrics import auc, roc_curve

    plt = _setup_style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    methods = [m for m in results if "scores" in results[m]]
    if not methods:
        print("[figures] no successful methods to plot; skipping figures")
        return
    labels = {m: METHODS_LABELS[m] for m in methods}
    colors = {m: METHODS_COLORS[m] for m in methods}
    color_list = [colors[m] for m in methods]
    label_list = [labels[m] for m in methods]
    scores = {m: np.asarray(results[m]["scores"], float) for m in methods}
    n_cells = len(truth)

    # 1. ROC curves (all methods together)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for m in methods:
        fpr, tpr, _ = roc_curve(truth, scores[m])
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[m], lw=2, label=f"{labels[m]} (AUC {a:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#898781", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"Doublet-detection ROC curves ({n_cells} cells, {n_inj} injected)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    # 2. performance comparison panel (time / memory / AUROC / F1)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    times = [results[m]["time_s"] for m in methods]
    rss = [results[m]["peak_rss_mb"] for m in methods]
    auroc = [results[m]["metrics"]["auroc"] for m in methods]
    f1 = [results[m]["metrics"]["f1_at_rate"] for m in methods]
    panels = [
        ("Runtime (s, log scale)", np.log10(np.maximum(times, 1e-3)), times),
        ("Peak memory (MB)", rss, rss),
        ("AUROC", auroc, auroc),
        (f"F1 @ true rate ({rate:.0%})", f1, f1),
    ]
    for ax, (title, vals, raw) in zip(axes.flat, panels):
        ax.bar(range(len(methods)), vals, color=color_list)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(label_list, rotation=25, ha="right", fontsize=8)
        ax.set_title(title)
        for i, v in enumerate(raw):
            ax.text(i, vals[i], f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle(
        f"HybridscDoublet vs baselines ({n_cells} cells, {n_inj} injected doublets)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "performance_comparison.png", dpi=150)
    plt.close(fig)

    # 3. score distributions (percentile-ranked, split by truth)
    fig, ax = plt.subplots(figsize=(11, 5))
    positions, tick_pos, tick_lab = [], [], []
    for i, m in enumerate(methods):
        s = scores[m]
        ranks = (s.argsort().argsort() + 1.0) / len(s)  # percentile rank in [0, 1]
        for j, tv in enumerate([False, True]):
            pos = i * 2 + j
            positions.append(pos)
            box = ax.boxplot(
                [ranks[truth == tv]],
                positions=[pos],
                widths=0.7,
                patch_artist=True,
                showfliers=False,
                medianprops=dict(color="#0b0b0b"),
            )
            box["boxes"][0].set_facecolor(colors[m])
            box["boxes"][0].set_alpha(0.35 if tv == 0 else 0.95)
            box["boxes"][0].set_edgecolor(colors[m])
        tick_pos.append(i * 2 + 0.5)
        tick_lab.append(labels[m])
    from matplotlib.patches import Patch

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lab, fontsize=8)
    ax.set_ylabel("Percentile-ranked score")
    ax.set_title("Score distributions by method and truth (singlet vs injected doublet)")
    ax.legend(
        handles=[Patch(facecolor="#898781", alpha=0.35, label="singlet (truth)"),
                 Patch(facecolor="#898781", alpha=0.95, label="doublet (truth)")],
        loc="best", fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "score_distributions.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------- parent orchestration --

def _run_method_subprocess(method: str, args: argparse.Namespace, data_dir: Path) -> dict:
    out_json = data_dir / f"{method}.json"
    cmd = [
        sys.executable, str(ROOT / "run_experiment.py"),
        "--internal-run", method,
        "--data", str(data_dir),
        "--out", str(out_json),
        "--rate", str(args.rate),
        "--seed", str(args.seed),
        "--n-inj", str(args.n_inj),
        "--max-sim", str(args.max_sim),
        "--n-iters", str(args.n_iters),
        "--pk", str(args.pk),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True, timeout=args.timeout,
                   capture_output=True, text=True)
    return json.loads(out_json.read_text())


def main_experiment(args: argparse.Namespace) -> int:
    import anndata as ad
    import pandas as pd

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = out / "data"
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("== HybridscDoublet ablation / benchmark experiment ==")
    print(f"[1/5] loading {args.input} ({args.max_cells} random cells) ...")
    f = ad.read_h5ad(str(args.input), backed="r")
    try:
        n_total = f.shape[0]
        if args.max_cells and args.max_cells < n_total:
            # random (not first-N) sampling keeps cell-type diversity — important
            # because the injected heterotypic doublets need cross-lineage parents
            idx = np.sort(
                np.random.default_rng(args.seed).choice(
                    n_total, args.max_cells, replace=False
                )
            )
            sub = f[idx].to_memory()
        else:
            sub = f.to_memory()
    finally:
        f.file.close()
    counts = _extract_counts(sub)
    celltype = sub.obs["celltype"] if "celltype" in sub.obs else None
    n_real = counts.shape[0]
    n_inj = max(1, round(args.rate * n_real))
    print(f"      {n_real} real cells; injecting {n_inj} heterotypic doublets ({args.rate:.0%})")

    rng = np.random.default_rng(args.seed)
    X_inj, truth, _a, _b = build_injected_data(counts, celltype, n_inj, rng)
    _save_data(data_dir, X_inj, truth)
    args.n_inj = n_inj
    print(f"[2/5] benchmark set: {X_inj.shape[0]} cells x {X_inj.shape[1]} genes "
          f"(saved to {data_dir})")

    print(f"[3/5] running {len(args.methods)} methods (each in an isolated subprocess) ...")
    results: dict = {}
    for m in args.methods:
        print(f"      {METHODS_LABELS[m]} ...", flush=True)
        try:
            res = _run_method_subprocess(m, args, data_dir)
            res["metrics"] = _metrics(truth, res["scores"], res["calls"], n_inj)
            results[m] = res
            met = res["metrics"]
            print(f"        -> {res['time_s']:.1f}s | {res['peak_rss_mb']:.0f} MB | "
                  f"AUROC {met['auroc']:.3f} | F1@{args.rate:.0%} {met['f1_at_rate']:.3f} "
                  f"| F1(own) {met['f1_own']:.3f}")
        except Exception as exc:  # one failure must not kill the whole benchmark
            results[m] = {"method": m, "error": str(exc)}
            print(f"        -> FAILED: {exc}")

    print("[4/5] writing tables ...")
    rows = []
    for m in args.methods:
        res = results[m]
        if "error" in res:
            rows.append({"method": METHODS_LABELS[m], "error": res["error"]})
            continue
        met = res["metrics"]
        rows.append(
            {
                "method": METHODS_LABELS[m],
                "time_s": round(res["time_s"], 2),
                "peak_rss_mb": round(res["peak_rss_mb"], 1),
                "auroc": round(met["auroc"], 4),
                "precision_at_rate": round(met["precision_at_rate"], 4),
                "recall_at_rate": round(met["recall_at_rate"], 4),
                "f1_at_rate": round(met["f1_at_rate"], 4),
                "precision_own": round(met["precision_own"], 4),
                "recall_own": round(met["recall_own"], 4),
                "f1_own": round(met["f1_own"], 4),
                "n_called": met["n_called"],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    (out / "results.md").write_text(_to_markdown(df))
    summary = {
        "input": str(args.input),
        "n_real": int(n_real),
        "n_injected": int(n_inj),
        "rate": args.rate,
        "seed": args.seed,
        "max_cells": args.max_cells,
        "results": {
            m: {k: v for k, v in r.items() if k not in ("scores", "calls")}
            for m, r in results.items()
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"      {out / 'results.csv'}")
    print(f"      {out / 'results.md'}")
    print(f"      {out / 'summary.json'}")

    print("[5/5] generating comparison figures ...")
    _make_figures(results, truth, n_inj, fig_dir, args.rate)
    print(f"      figures in {fig_dir}")

    print("== done ==")
    print(df.to_string(index=False))
    return 0


def _to_markdown(df) -> str:
    cols = list(df.columns)
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [head, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="HybridscDoublet ablation/benchmark vs Python doublet-detection baselines.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", default=str(DEFAULT_INPUT))
    p.add_argument("--max-cells", type=int, default=5000,
                   help="number of real cells to use (experiment scale)")
    p.add_argument("--rate", type=float, default=0.05,
                   help="fraction of injected (ground-truth) doublets")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--methods", default=",".join(DEFAULT_METHODS),
                   help="comma-separated subset of: " + ", ".join(DEFAULT_METHODS))
    p.add_argument("--max-sim", type=int, default=10000,
                   help="hybridscdoublet max_sim")
    p.add_argument("--n-iters", type=int, default=10,
                   help="doubletdetection boosting iterations")
    p.add_argument("--pk", type=float, default=0.01,
                   help="pydoubletfinder pK (fixed to skip the expensive sweep)")
    p.add_argument("--timeout", type=int, default=7200,
                   help="per-method subprocess timeout (s)")
    # internal (subprocess) mode — not for direct use
    p.add_argument("--internal-run", dest="method", choices=DEFAULT_METHODS, default=None)
    p.add_argument("--data", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--n-inj", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.method:
        return _internal_main(args)
    args.methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in args.methods if m not in DEFAULT_METHODS]
    if unknown:
        raise SystemExit(f"unknown methods: {unknown}; choose from {DEFAULT_METHODS}")
    return main_experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())

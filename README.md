# HybridscDoublet

**Hybrid single-cell doublet detection for scRNA-seq** — combines a
Scrublet-style *simulate-doublets + kNN-scoring* framework with homotypic
simulation filtering, **counts-space doublet simulation** and low-memory
embeddings. Near-linear in cell count, accurate, and easy to use from Python or
the command line.

```
testdata/pbmc50k_data.h5ad → detect_doublets → obs['doublet_score'] / obs['is_doublet']
```

| Feature | |
|---|---|
| **Counts-space simulation** | doublets = sum of two real count vectors — matches how doublets actually form, so it is both more accurate and faster than PCA-space averaging |
| **Homotypic filter** | drops simulations whose parents are too close in embedding space (reduces false positives) |
| **Self-doublet exclusion** | a cell's own simulated children are excluded from its score (Scrublet-style correction) |
| **Adaptive threshold** | expected-doublet-rate quantile, or a two-component Gaussian mixture |
| **Scales to 100k+ cells** | exact kNN up to ~200k points (no numba JIT cold-start), approximate NN beyond |
| **AnnData-native** | in/out are `AnnData` (h5ad); results written back to `obs` / `uns` |
| **CLI + library** | `hybridscdoublet detect …` and `import hybridscdoublet` |

---

## Installation

Requires **Python ≥ 3.12**.

```bash
# 1. create and activate the environment
uv venv --python 3.12
source .venv/bin/activate

# 2. install the package (editable) + runtime dependencies
uv sync

# optional extras
uv sync --extra dev        # pytest / pytest-cov, for running the test suite
uv sync --extra benchmark  # scrublet, doubletdetection, pydoubletfinder (for the ablation experiment)
```

Or with pip:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Quick start

```python
import anndata as ad
import hybridscdoublet as hs

adata = ad.read_h5ad("testdata/pbmc50k_data.h5ad")

hs.detect_doublets(
    adata,
    expected_doublet_rate=0.05,   # None → Gaussian-mixture thresholding
    n_pcs=30,
    k=50,
    max_sim=10000,
)

# results are written back (scanpy convention)
adata.obs[["doublet_score", "is_doublet"]]
adata.uns["hybridsc_doublet"]["threshold"]
```

Same thing from the CLI:

```bash
hybridscdoublet detect testdata/pbmc50k_data.h5ad \
    -o out.h5ad --out-csv scores.csv --rate 0.05

hybridscdoublet inspect testdata/pbmc50k_data.h5ad   # quick summary of any h5ad
```

The default input matrix is resolved from `layers['counts'] → raw.X → X` with an
automatic integer-counts check (`counts_mode='auto'`), so both raw-count and
already-log-normalized h5ads work out of the box.

---

## Pipelines

Two ready-to-run workflows exercise both invocation modes end to end and render
doublet-score / is-doublet figures. See **[usage.md](usage.md)** for the full
guide; results go to `./results` (library) and `./results/cli` (CLI).

```bash
python scripts/pipeline.py                # library mode
./scripts/pipeline.sh                     # CLI mode
```

| Library mode (`pipeline.py`) | CLI mode (`pipeline.sh`) |
|---|---|
| ![library histogram](figures/pipeline/library_score_histogram.png) | ![cli histogram](figures/pipeline/cli_score_histogram.png) |
| ![library UMAP doublet](figures/pipeline/library_umap_is_doublet.png) | ![cli UMAP doublet](figures/pipeline/cli_umap_is_doublet.png) |

Each run saves an annotated h5ad, a per-cell score CSV, `summary.json`, and four
figures (score histogram, UMAP coloured by score / is-doublet / celltype).

---

## Ablation / benchmark

`run_experiment.py` benchmarks HybridscDoublet against the **Python-implemented**
doublet detectors (`Scrublet`, `DoubletDetection`, the pure-Python DoubletFinder
port `pydoubletfinder`). `scDblFinder` is excluded — it is R-only. A gold
standard is created by injecting in-silico heterotypic doublets (sums of two real
count vectors from different cell types), so metrics are exact:

```bash
uv sync --extra benchmark
python run_experiment.py --max-cells 5000
./run_experiments.sh       # sweep 5000 → 10000 → 20000 → 50000 → 100000 → all
```

| Method | time (s) | peak RSS (MB) | AUROC | F1 @ 5% |
|---|---|---|---|---|
| **HybridscDoublet** | **5.2** | 832 | **0.950** | **0.484** |
| Scrublet | 9.4 | 698 | 0.909 | 0.444 |
| DoubletDetection | 79.7 | 1236 | 0.939 | 0.440 |
| pydoubletfinder | 19.6 | 7332 | 0.927 | 0.428 |

![ROC curves](figures/benchmark/roc_curves.png)

On this benchmark HybridscDoublet is the **fastest and most accurate** of the
four, with memory second only to Scrublet. Results and per-scale sweeps land in
`./experiments/`.

---

## Development

```bash
uv run pytest            # test suite (uses a subset of testdata/pbmc50k_data.h5ad)
```

## Documentation

- [usage.md](usage.md) — installation & usage guide with figures
- [hybridscDoublet.md](hybridscDoublet.md) — the algorithm in detail (flow, design, trade-offs)

## License

MIT

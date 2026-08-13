# HybridscDoublet — Algorithm

HybridscDoublet detects single-cell doublets by **simulating artificial
doublets**, embedding them together with the real cells, and scoring each real
cell by how many simulated doublets sit among its nearest neighbours. It is a
"hybrid" of ideas from [Scrublet](https://github.com/AllonKleinLab/scrublet)
(simulation + kNN scoring), [scDblFinder](https://github.com/plger/scDblFinder) /
[DoubletFinder](https://github.com/chris-mcginnis-ucsf/DoubletFinder)
(homotypic-simulation filtering) and randomized low-memory PCA, with a
**counts-space doublet simulation** that matches how doublets actually form.

---

## Algorithm flow

```mermaid
flowchart TD
    A["AnnData (h5ad)"] --> B["counts resolution<br/>layers['counts'] → raw.X → X<br/>(auto integer detection)"]
    B --> C["QC filtering<br/>min UMI ≥ 200 · genes in ≥ 3 cells"]
    C --> D["Normalize<br/>median size factor → log1p"]
    D --> E["HVG selection<br/>top 2000 by variance"]
    E --> F["Randomized PCA → Z<br/>(n_cells × n_pcs)"]
    F --> G["Simulate doublets<br/>counts-space: C_i + C_j<br/>PCA-space option: ½(Z_i + Z_j)"]
    G --> H["Homotypic filter<br/>drop parents closer than the q₁₀ distance"]
    H --> I["Joint kNN graph<br/>exact (≤200k pts) / pynndescent"]
    I --> J["Score<br/>fraction of sim-neighbours<br/>(self-children excluded)"]
    J --> K{"Expected rate given?"}
    K -- yes --> L["quantile(score, 1 − rate)"]
    K -- no --> M["2-component Gaussian mixture"]
    L --> N["doublet_score / is_doublet<br/>→ obs + uns"]
    M --> N
```

### Step by step

1. **Counts resolution.** The input matrix is taken from `layers['counts']` →
   `raw.X` → `X`; `counts_mode='auto'` samples values to detect whether the matrix
   holds integer UMI counts or already-log-normalized data. Already-normalized
   inputs skip the size-factor step.

2. **QC filtering.** Cells with total UMI below `min_umi` and genes expressed in
   fewer than `min_cells` cells are dropped. Filtered cells are written back as
   `NaN` score / `False` call so results stay aligned with `adata.obs`.

3. **Normalization.** Median size-factor scaling `sf_i = total_i / median(total)`
   followed by `log1p`.

4. **HVG selection.** The top `n_hvg` (default 2000) genes ranked by variance
   (computed on the sparse matrix via `E[x²] − E[x]²`).

5. **PCA.** Randomized SVD to `n_pcs` components. A dense mean-centered PCA is
   used when affordable (memory budget, default 2 GB); otherwise a sparse
   randomized `TruncatedSVD` keeps memory at `O(n_cells · n_pcs)`.

6. **Doublet simulation.** `n_sim = min(max_sim, n_real)` parent pairs are
   sampled (no self-pairs). The default simulates **in counts space**:
   `C_doublet = C_a + C_b`, then re-normalized, HVG-subset and projected with the
   fitted PCA. Because a real doublet *is* the sum of two count vectors, this is
   an exact model rather than an approximation.

7. **Homotypic filter.** Parent pairs whose PCA-space distance falls below the
   `homotypic_q` (default 0.1) quantile are dropped — they would be same-cell-type
   doublets that add no signal and bias the kNN score.

8. **Joint kNN graph.** Real + simulated cells are embedded together and a
   `k`-nearest-neighbour graph is built. **Exact** scikit-learn nearest neighbours
   are used up to ~200 000 points — deterministic and without the ~40 s numba JIT
   cold-start that approximate methods pay — and `pynndescent` takes over for very
   large inputs.

9. **Scoring.** Each real cell is scored by the fraction of simulated doublets
   among its `k` neighbours. The Scrublet-style **self-doublet exclusion**
   (`exclude_self_doublets=True`) removes the cell's own simulated children from
   both numerator and denominator, avoiding self-inflation.

10. **Thresholding.** With an expected doublet rate, the threshold is the
    `(1 − rate)`-quantile of the scores. Without one, a two-component Gaussian
    mixture is fit and the posterior of the high-mean component becomes the
    doublet score (with a safe quantile fallback if the mixture degenerates).

---

## Key characteristics

### Counts-space simulation (accuracy)
A real doublet is `C_a + C_b` in counts space. Simulating it that way and then
projecting through the *same* normalization → HVG → PCA transform places
simulated doublets exactly where real doublets live. The common PCA-space trick
`Z_sim = ½(Z_i + Z_j)` is only an approximation: because `log1p` is convex, the
midpoint of two log-normalized profiles sits *below* a real doublet on
highly-expressed genes (a "Jensen gap"), which systematically lowers sensitivity
on strongly-differential genes. Counts-space simulation removes that gap and —
counter-intuitively — is **faster** too, since the projection is a sparse
matmul. For very large atlases where holding the simulated count matrix is
undesirable, `sim_mode='pca'` remains available.

### Self-doublet exclusion (precision)
Simulated doublets descended from cell `i` are naturally close to `i`. Without a
correction they would inflate `i`'s score. HybridscDoublet excludes them from
`i`'s neighbourhood before averaging (a vectorized `O(n·k)` mask — no large
parent matrix is materialized).

### Homotypic filtering (precision)
Same-type pairs are the closest in embedding space; removing the bottom quantile
of parent distances reduces false-positive bias from homotypic doublets that a
kNN score cannot distinguish.

### Exact kNN by default (speed)
For up to a few hundred thousand points, exact scikit-learn nearest neighbours
are both *faster* and *deterministic* — and they avoid the one-time numba JIT
compilation (~40 s) that approximate backends pay on every fresh process. Only
genuinely large inputs (≥ 200 k points) switch to `pynndescent`.

### Robust input handling
Works with raw counts or already-log-normalized `AnnData`; the counts source and
simulation space actually used are recorded in `uns['hybridsc_doublet']`.

### Deterministic and reproducible
All randomness (pair sampling, PCA, kNN, GMM) is driven by a single `seed`.

---

## Performance

Measured on `testdata/pbmc50k_data.h5ad` (5 000 cells, 5% injected heterotypic
doublets, see [README](README.md#ablation--benchmark)):

| metric | value |
|---|---|
| detection time (5k cells) | ~5 s |
| peak memory (5k cells) | ~0.8 GB |
| AUROC vs injected doublets | **0.950** |
| F1 at true doublet rate | 0.484 |
| scaling | near-linear; exact kNN up to ~200k points |

At this scale HybridscDoublet is the fastest and most accurate of
HybridscDoublet / Scrublet / DoubletDetection / pydoubletfinder, with memory
second only to Scrublet.

## Known limitations

- **Homotypic doublets** (same cell type) are fundamentally hard for expression-
  based methods; for samples with HTO / SNP / genetic barcodes prefer
  Demuxlet / Vireo / HTODemux.
- **Low-heterogeneity data** — few or continuous cell types — compresses the
  doublet signal in low-dimensional space.
- PCA-space simulation (`sim_mode='pca'`) trades a little accuracy for the
  lowest memory footprint; it is recommended only for very large atlases.

## References & related work

- Scrublet — Wolock, Lopez & Klein (2019), *Cell Systems*.
- DoubletFinder — McGinnis, Murrow & Gartner (2019), *Cell Systems*.
- scDblFinder — Germain, Robinson, Lun et al. (2021), *Bioinformatics* (R-only;
  included here for methodology, not benchmarked).

#!/usr/bin/env bash
#
# HybridscDoublet **CLI-mode** pipeline with visualisation.
#
# Runs the command-line interface (hybridscdoublet detect) on the test data and
# renders the doublet-score / is-doublet figures from the CLI output:
#
#   ./scripts/pipeline.sh                       # full test-data run
#   MAX_CELLS=5000 ./scripts/pipeline.sh        # quick subset run
#   INPUT=other.h5ad OUT_DIR=results/my ./scripts/pipeline.sh
#
# Results are written under ./results/cli, figures under ./results/cli/figures.
#
set -euo pipefail

# --- resolve interpreter / CLI (prefer the project venv) ----------------------
PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" && -x ".venv/bin/python" ]]; then
    PYTHON=".venv/bin/python"
fi
PYTHON="${PYTHON:-python}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

INPUT="${INPUT:-testdata/pbmc50k_data.h5ad}"
OUT_DIR="${OUT_DIR:-results/cli}"
MAX_CELLS="${MAX_CELLS:-}"
RATE="${RATE:-0.05}"
SIM_MODE="${SIM_MODE:-auto}"        # auto (counts when available) | pca | counts
ANN_BACKEND="${ANN_BACKEND:-auto}"  # auto (exact kNN up to ~200k pts) | exact | pynndescent
SEED="${SEED:-0}"

mkdir -p "$OUT_DIR/figures"

echo "== HybridscDoublet CLI pipeline =="
echo "input : $INPUT"
echo "output: $OUT_DIR"
echo "sim_mode: $SIM_MODE | ann_backend: $ANN_BACKEND | seed: $SEED"

# --- 1. input (optionally subset to a manageable size for quick runs) --------
WORK="$INPUT"
if [[ -n "$MAX_CELLS" ]]; then
    WORK="$OUT_DIR/input.h5ad"
    echo "[1/3] subsetting $MAX_CELLS random cells -> $WORK"
    "$PYTHON" - "$INPUT" "$WORK" "$MAX_CELLS" "$SEED" <<'PY'
import sys
import numpy as np
import anndata as ad
src, dst, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
f = ad.read_h5ad(src, backed="r")
try:
    n_total = f.shape[0]
    if n < n_total:
        # random (not first-N) sampling keeps cell-type diversity
        idx = np.sort(np.random.default_rng(seed).choice(n_total, n, replace=False))
        sub = f[idx].to_memory()
    else:
        sub = f.to_memory()
finally:
    f.file.close()
sub.write_h5ad(dst)
print(f"      wrote {dst} ({sub.shape[0]} cells x {sub.shape[1]} genes)")
PY
else
    echo "[1/3] using full input file"
fi

# --- 2. detection via the CLI ------------------------------------------------
echo "[2/3] running detection (CLI mode) ..."
"$PYTHON" -m hybridscdoublet detect "$WORK" \
    -o "$OUT_DIR/out.h5ad" \
    --out-csv "$OUT_DIR/scores.csv" \
    --rate "$RATE" --sim-mode "$SIM_MODE" --ann-backend "$ANN_BACKEND" \
    --seed "$SEED" --verbose

# --- 3. figures --------------------------------------------------------------
echo "[3/3] generating figures ..."
"$PYTHON" scripts/visualize.py "$OUT_DIR/out.h5ad" "$OUT_DIR/figures" \
    --title-prefix "CLI"

echo "== done: results in $OUT_DIR, figures in $OUT_DIR/figures =="

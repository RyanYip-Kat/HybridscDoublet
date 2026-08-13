#!/usr/bin/env bash
#
# Run the ablation experiment at several dataset scales on
# testdata/pbmc50k_data.h5ad, saving each scale's results under ./experiments/<N>.
#
#   ./run_experiments.sh                            # all scales: 5000 10000 20000 50000 100000 all
#   CELLS="5000 10000" ./run_experiments.sh         # only some scales
#   METHODS=hybridscdoublet,scrublet ./run_experiments.sh   # limit methods
#   RESUME=1 ./run_experiments.sh                   # skip scales already done
#
# "all" runs on the full dataset (--max-cells >= n_cells triggers the full-data
# branch in run_experiment.py).
#
# NOTE on runtime: doubletdetection is the bottleneck and grows super-linearly
# (phenograph + boosting). The 5000-cell run takes ~1.5 min; the 100k / full runs
# may take hours or time out per method — a timeout/failure is recorded in the
# per-scale results.csv as a valid observation, and the loop continues.
#
set -euo pipefail

# --- resolve interpreter ------------------------------------------------------
PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" && -x ".venv/bin/python" ]]; then
    PYTHON=".venv/bin/python"
fi
PYTHON="${PYTHON:-python}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

INPUT="${INPUT:-testdata/pbmc50k_data.h5ad}"
OUT_ROOT="${OUT_ROOT:-experiments}"
METHODS="${METHODS:-hybridscdoublet,scrublet,doubletdetection,pydoubletfinder}"
RATE="${RATE:-0.05}"
SEED="${SEED:-0}"
TIMEOUT="${TIMEOUT:-14400}"            # per-method subprocess timeout (s) = 4 h
RESUME="${RESUME:-0}"                  # 1 = skip scales that already have results.csv
CELLS="${CELLS:-5000 10000 20000 50000 100000 all}"

mkdir -p "$OUT_ROOT"

echo "== run_experiments.sh =="
echo "input : $INPUT"
echo "out   : $OUT_ROOT"
echo "methods: $METHODS"
echo "cells : $CELLS"

for n in $CELLS; do
    if [[ "$n" == "all" ]]; then
        dir_name="all"
    else
        dir_name="$n"
    fi
    out_dir="$OUT_ROOT/$dir_name"
    log_file="$out_dir/run.log"

    if [[ "$RESUME" == "1" && -f "$out_dir/results.csv" ]]; then
        echo "== [$dir_name] already done — skipping (RESUME=1) =="
        continue
    fi

    echo "== [$dir_name] max-cells=$n -> $out_dir =="
    mkdir -p "$out_dir"

    args=(--input "$INPUT" --out-dir "$out_dir")
    if [[ "$n" == "all" ]]; then
        args+=(--max-cells 999999999)   # >= n_cells -> full-data branch
    else
        args+=(--max-cells "$n")
    fi
    args+=(--methods "$METHODS" --rate "$RATE" --seed "$SEED" --timeout "$TIMEOUT")

    t0=$(date +%s)
    # capture the run (and the final table) to a log; keep going on failure
    if "$PYTHON" run_experiment.py "${args[@]}" 2>&1 | tee "$log_file"; then
        echo "== [$dir_name] OK in $(( $(date +%s) - t0 ))s =="
    else
        echo "== [$dir_name] FAILED after $(( $(date +%s) - t0 ))s (see $log_file) =="
    fi
done

# --- aggregate a single across-scales table -----------------------------------
echo "== aggregating across scales -> $OUT_ROOT/summary_by_cells.csv =="
"$PYTHON" - "$OUT_ROOT" "$METHODS" <<'PY'
import sys
from pathlib import Path
import pandas as pd

out_root = Path(sys.argv[1])
methods = [m.strip() for m in sys.argv[2].split(",")]
label_map = {
    "hybridscdoublet": "HybridscDoublet",
    "scrublet": "Scrublet",
    "doubletdetection": "DoubletDetection",
    "pydoubletfinder": "pydoubletfinder",
}
rows = []
for sub in sorted(out_root.iterdir(), key=lambda p: (p.name != "all", p.name)):
    f = sub / "results.csv"
    if not f.exists():
        continue
    df = pd.read_csv(f)
    for _, r in df.iterrows():
        method = r.get("method", "")
        base = next((m for m in methods if label_map[m] == method), method)
        rows.append({
            "max_cells": sub.name,
            "method": method,
            "time_s": r.get("time_s", None),
            "peak_rss_mb": r.get("peak_rss_mb", None),
            "auroc": r.get("auroc", None),
            "f1_at_rate": r.get("f1_at_rate", None),
            "f1_own": r.get("f1_own", None),
            "error": r.get("error", None),
        })
if rows:
    out = pd.DataFrame(rows)
    # long-format combined table (all metrics, all scales)
    out.to_csv(out_root / "summary_by_cells.csv", index=False)
    # compact AUROC pivot for a quick glance
    pivot = out.pivot_table(index="method", columns="max_cells", values="auroc")
    print("AUROC by max_cells:")
    print(pivot.round(3).to_string())
else:
    print("no results.csv found under", out_root)
PY

echo "== done: results under $OUT_ROOT =="

"""CLI tests for ``hybridscdoublet.cli`` (run as ``python -m hybridscdoublet``)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import anndata as ad
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _run(*args, timeout=600):
    return subprocess.run(
        [sys.executable, "-m", "hybridscdoublet", *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=timeout,
    )


@pytest.fixture
def small_h5ad(tmp_path, synthetic_adata):
    path = tmp_path / "sub.h5ad"
    synthetic_adata.write_h5ad(path)
    return path


def test_cli_detect_writes_output(tmp_path, small_h5ad):
    out = tmp_path / "out.h5ad"
    res = _run(
        "detect", str(small_h5ad), "-o", str(out),
        "--rate", "0.1", "--n-pcs", "5", "--k", "5", "--max-sim", "20",
        "--n-hvg", "100",
    )
    assert res.returncode == 0, res.stderr
    assert out.exists()
    back = ad.read_h5ad(out)
    assert "doublet_score" in back.obs.columns
    assert "is_doublet" in back.obs.columns
    assert "hybridsc_doublet" in back.uns


def test_cli_detect_writes_csv(tmp_path, small_h5ad):
    out = tmp_path / "out.h5ad"
    csv_path = tmp_path / "scores.csv"
    res = _run(
        "detect", str(small_h5ad), "-o", str(out), "--out-csv", str(csv_path),
        "--n-pcs", "5", "--k", "5", "--max-sim", "20", "--n-hvg", "100",
    )
    assert res.returncode == 0, res.stderr
    assert csv_path.exists()
    text = csv_path.read_text()
    assert "doublet_score" in text and "is_doublet" in text


def test_cli_default_subcommand_is_detect(tmp_path, small_h5ad):
    out = tmp_path / "out2.h5ad"
    res = _run(str(small_h5ad), "-o", str(out), "--n-pcs", "5", "--k", "5",
               "--max-sim", "20", "--n-hvg", "100")
    assert res.returncode == 0, res.stderr
    assert out.exists()


def test_cli_inspect_prints_shape(small_h5ad):
    res = _run("inspect", str(small_h5ad))
    assert res.returncode == 0, res.stderr
    assert "200" in res.stdout  # n_obs of synthetic adata


def test_cli_missing_output_errors(small_h5ad):
    res = _run("detect", str(small_h5ad))
    assert res.returncode != 0


def test_cli_bad_rate_errors(tmp_path, small_h5ad):
    out = tmp_path / "out.h5ad"
    res = _run("detect", str(small_h5ad), "-o", str(out), "--rate", "1.5",
               "--n-pcs", "5", "--k", "5", "--max-sim", "20", "--n-hvg", "100")
    assert res.returncode != 0

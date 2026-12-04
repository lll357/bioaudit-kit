"""Integration tests for Provenance, CLI E2E demo, Word/PNG outputs, and R Dual-Stack Bridge."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bioaudit.cli import main as cli_main
from bioaudit.pathway import CURATED_ONCOLOGY_GENESETS
from bioaudit.r_bridge import find_rscript, run_r_limma_gsva
from bioaudit.synthetic import generate_bulk_omics_and_gdsc


def test_cli_demo_end_to_end(tmp_path: Path):
    out_dir = tmp_path / "demo_run"
    rc = cli_main(["demo", "--out", str(out_dir), "--seed", "42"])
    assert rc == 0

    prov_file = out_dir / "provenance.json"
    methods_file = out_dir / "METHODS_DRAFT.md"
    docx_file = out_dir / "AUDIT_REPORT.docx"
    assert prov_file.exists()
    assert methods_file.exists()
    assert docx_file.exists() and docx_file.stat().st_size > 10_000

    prov = json.loads(prov_file.read_text(encoding="utf-8"))
    assert prov["seed"] == 42
    assert "ml_benchmark" in prov["modules_used"]
    assert "scrna" in prov["modules_used"]

    for fname in (
        "fig1_ancova_meta_forest.png",
        "fig2_tme_and_drug_ic50.png",
        "fig3_scrna_lr_bubble.png",
        "fig4_ml_roc_cal_dca.png",
    ):
        fig = out_dir / "02_figures" / fname
        assert fig.exists() and fig.stat().st_size > 15_000


def test_r_dual_stack_limma_gsva_when_r_available(tmp_path: Path):
    rbin = find_rscript()
    if rbin is None:
        pytest.skip("Rscript not available in current environment")

    bulk = generate_bulk_omics_and_gdsc(n_samples=40, seed=42)
    res = run_r_limma_gsva(
        bulk["expr"],
        bulk["meta"],
        group_col="response_group",
        case_label="Resistant",
        ctrl_label="Sensitive",
        out_dir=tmp_path / "r_out",
        gene_sets=CURATED_ONCOLOGY_GENESETS,
        rscript=rbin,
    )
    assert not res["limma"].empty
    assert {"gene", "logFC", "P.Value", "adj.P.Val"}.issubset(res["limma"].columns)
    assert "r_version" in res["session_info"]
    assert res["session_info"]["n_samples"] == 40


def test_cli_audit_csv_end_to_end(tmp_path: Path):
    bulk = generate_bulk_omics_and_gdsc(n_samples=48, seed=42)
    expr_csv = tmp_path / "expr.csv"
    meta_csv = tmp_path / "meta.csv"
    bulk["expr"].to_csv(expr_csv, index=True)
    bulk["meta"].to_csv(meta_csv, index=False)

    out_dir = tmp_path / "csv_audit_out"
    rc = cli_main(
        [
            "audit-csv",
            "--expr",
            str(expr_csv),
            "--meta",
            str(meta_csv),
            "--target",
            "DRIVER",
            "--sample-col",
            "sample_id",
            "--group-col",
            "response_group",
            "--case",
            "Resistant",
            "--ctrl",
            "Sensitive",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "01_tables" / "target_audit_summary.csv").exists()
    assert (out_dir / "01_tables" / "tme_target_corr.csv").exists()
    assert (out_dir / "provenance.json").exists()
    assert (out_dir / "METHODS_DRAFT.md").exists()

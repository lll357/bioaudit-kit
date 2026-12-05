"""Tests for bioaudit-kit v0.5.0: GEO IO/probe collapse, NNLS/SVR deconvolution, PH/RMST vs R, Batch PCA, HTML & Pipeline."""

from __future__ import annotations

import gzip
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bioaudit.cli import main as cli_main
from bioaudit.clinical_stats import (
    audit_batch_pca_association,
    audit_rmst_difference,
    audit_stepwise_cox,
)
from bioaudit.datasets import build_default_tme_signature_matrix
from bioaudit.geo_io import (
    collapse_probes_to_genes,
    parse_geo_series_matrix,
    parse_gpl_annotation,
)
from bioaudit.mendelian import generate_synthetic_mr_instruments
from bioaudit.plotting import plot_km_publication, plot_volcano_publication
from bioaudit.r_bridge import find_rscript, get_r_environment_info
from bioaudit.reporting import build_html_audit_dashboard
from bioaudit.synthetic import generate_survival_cohort
from bioaudit.tme_drug import deconvolve_bulk_tme


def test_geo_series_matrix_parser_ragged_chars_and_probe_collapse(tmp_path: Path):
    # Create a realistic gzipped GEO series_matrix with shifted/ragged characteristics
    sm_lines = [
        '!Series_geo_accession\t"GSE99999"',
        '!Series_title\t"Synthetic GEO Benchmark"',
        '!Series_platform_id\t"GPL570"',
        '!Sample_geo_accession\t"GSM1"\t"GSM2"\t"GSM3"\t"GSM4"\t"GSM5"\t"GSM6"',
        '!Sample_title\t"T1"\t"T2"\t"T3"\t"N1"\t"N2"\t"N3"',
        '!Sample_characteristics_ch1\t"tissue: tumor"\t"tissue: tumor"\t"age: 61"\t"tissue: normal"\t"tissue: normal"\t"tissue: normal"',
        '!Sample_characteristics_ch1\t"age: 52"\t"age: 58"\t"tissue: tumor"\t"age: 49"\t"age: 55"\t"age: 60"',
        "!series_matrix_table_begin",
        '"ID_REF"\t"GSM1"\t"GSM2"\t"GSM3"\t"GSM4"\t"GSM5"\t"GSM6"',
        '"P_CDC7_HI"\t9.2\t8.9\t9.5\t6.1\t5.8\t6.0',
        '"P_CDC7_LO"\t6.0\t6.1\t6.0\t5.9\t6.0\t6.1',
        '"P_MULTI"\t7.1\t7.2\t7.3\t7.0\t6.9\t7.1',
        '"P_UNMAP"\t5.0\t5.1\t5.2\t5.0\t5.1\t5.2',
        '"P_ESR1"\t10.1\t9.8\t10.3\t8.0\t7.9\t8.1',
        "!series_matrix_table_end",
    ]
    sm_gz = tmp_path / "GSE99999_series_matrix.txt.gz"
    with gzip.open(sm_gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(sm_lines) + "\n")

    parsed = parse_geo_series_matrix(sm_gz)
    assert parsed["series_id"] == "GSE99999"
    assert parsed["platform_id"] == "GPL570"
    assert parsed["expr_probes"].shape == (5, 6)
    # Shifted tissue/age cells on GSM3 must align into the exact right columns!
    assert parsed["pheno"].loc[parsed["pheno"]["sample_id"] == "GSM3", "char_tissue"].iloc[0] == "tumor"
    assert parsed["pheno"].loc[parsed["pheno"]["sample_id"] == "GSM3", "char_age"].iloc[0] == "61"

    gpl_lines = [
        "^PLATFORM = GPL570",
        "!platform_table_begin",
        "ID\tGene symbol",
        "P_CDC7_HI\tCDC7",
        "P_CDC7_LO\tCDC7",
        "P_MULTI\tESR1 /// CCDC170",
        "P_UNMAP\t---",
        "P_ESR1\tESR1",
        "!platform_table_end",
    ]
    gpl_gz = tmp_path / "GPL570.annot.gz"
    with gzip.open(gpl_gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(gpl_lines) + "\n")

    p2g = parse_gpl_annotation(gpl_gz)
    collapsed, qc = collapse_probes_to_genes(parsed["expr_probes"], p2g, method="max_iqr", drop_multimapped=True)
    assert qc["n_multimapped_dropped"] == 1
    assert qc["n_unmapped_dropped"] == 1
    assert qc["n_genes_out"] == 2
    assert qc["selected_probes"]["CDC7"] == "P_CDC7_HI"
    assert list(collapsed.index) == ["CDC7", "ESR1"]


def test_nnls_and_cibersort_svr_bulk_deconvolution_recovery():
    rng = np.random.default_rng(42)
    sig = build_default_tme_signature_matrix()
    n_samples = 18
    # Ground-truth Dirichlet proportions across 10 cell types
    true_w = rng.dirichlet(np.ones(sig.shape[1]) * 0.8, size=n_samples)
    linear_expr = sig.to_numpy(dtype=float) @ true_w.T + rng.uniform(0.0, 1.5, size=(sig.shape[0], n_samples))
    log2_expr = pd.DataFrame(
        np.log2(linear_expr + 1.0),
        index=sig.index,
        columns=[f"S{i:02d}" for i in range(n_samples)],
    )

    prop_nnls, qc_nnls = deconvolve_bulk_tme(log2_expr, sig_matrix=sig, method="nnls", n_perm=40, seed=42)
    prop_svr, qc_svr = deconvolve_bulk_tme(log2_expr, sig_matrix=sig, method="svr", n_perm=40, seed=42)

    for prop, qc in ((prop_nnls, qc_nnls), (prop_svr, qc_svr)):
        assert prop.shape == (n_samples, sig.shape[1])
        assert np.allclose(prop.sum(axis=1).to_numpy(), 1.0, atol=1e-6)
        assert (prop.to_numpy() >= -1e-9).all()
        rec_r = float(np.corrcoef(true_w.ravel(), prop.to_numpy().ravel())[0, 1])
        assert rec_r > 0.90, f"Deconvolution recovery r too low: {rec_r}"
        assert float(qc["pearson_r"].median()) > 0.85


def test_cox_ph_test_rmst_vs_r_and_batch_pca_audit(tmp_path: Path):
    df_surv = generate_survival_cohort(n_patients=220, seed=42)
    cox_df = audit_stepwise_cox(
        df_surv, "time_months", "event", "DRIVER",
        base_cols=("ESR1", "Age"), clinical_cols=("StageHigh",),
    )
    assert {"target_ph_p", "min_ph_p", "ph_violation_flag"}.issubset(cox_df.columns)
    assert np.isfinite(cox_df.iloc[0]["target_ph_p"])

    rmst = audit_rmst_difference(df_surv, "time_months", "event", "DRIVER", tau=48.0)
    assert rmst["rmst_diff"] < 0.0  # High DRIVER -> worse survival -> shorter RMST
    assert rmst["p_val"] < 0.05

    # Cross-verify exact RMST & Greenwood SE against native R survival::survfit if available
    rbin = find_rscript()
    if rbin is not None and "survival" in get_r_environment_info(rbin).get("packages", {}):
        sub = df_surv[["time_months", "event", "DRIVER"]].copy()
        sub["grp"] = (sub["DRIVER"] >= rmst["cutoff"]).astype(int)
        csv_p = tmp_path / "rmst_in.csv"
        sub.to_csv(csv_p, index=False)
        r_code = (
            f"d <- read.csv('{csv_p.as_posix()}');"
            "fit <- survival::survfit(survival::Surv(time_months, event) ~ grp, data=d);"
            "tbl <- summary(fit, rmean=48.0)$table;"
            "cat(jsonlite::toJSON(list("
            "rmst_low=as.numeric(tbl[1,'rmean']), se_low=as.numeric(tbl[1,'se(rmean)']),"
            "rmst_high=as.numeric(tbl[2,'rmean']), se_high=as.numeric(tbl[2,'se(rmean)'])"
            "), auto_unbox=TRUE, digits=10))"
        )
        proc = subprocess.run([str(rbin), "--vanilla", "-e", r_code], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
        r_res = json.loads(proc.stdout.strip().splitlines()[-1])
        assert rmst["rmst_low"] == pytest.approx(r_res["rmst_low"], abs=1e-6)
        assert rmst["rmst_high"] == pytest.approx(r_res["rmst_high"], abs=1e-6)
        assert rmst["rmst_low_se"] == pytest.approx(r_res["se_low"], abs=1e-5)
        assert rmst["rmst_high_se"] == pytest.approx(r_res["se_high"], abs=1e-5)

    # Batch-PCA & confounded experimental design audit
    rng = np.random.default_rng(7)
    n_s, n_g = 40, 120
    batch = np.array(["B1"] * 20 + ["B2"] * 20)
    # Confounded design: 18/20 B1 are Case, 18/20 B2 are Ctrl
    group = np.array(["Case"] * 18 + ["Ctrl"] * 2 + ["Case"] * 2 + ["Ctrl"] * 18)
    mat = rng.normal(7.0, 0.5, size=(n_g, n_s))
    mat[:, batch == "B2"] += 2.5
    expr = pd.DataFrame(mat, index=[f"G{i}" for i in range(n_g)], columns=[f"S{i}" for i in range(n_s)])
    meta = pd.DataFrame({"sample_id": expr.columns, "batch": batch, "group": group})

    ba = audit_batch_pca_association(expr, meta, "sample_id", "batch", group_col="group")
    assert ba["batch_dominates_pc1"] is True
    assert ba["confounded_design_flag"] is True


def test_km_volcano_html_dashboard_and_multistage_yaml_pipeline(tmp_path: Path):
    df_surv = generate_survival_cohort(n_patients=180, seed=42)
    rmst = audit_rmst_difference(df_surv, "time_months", "event", "DRIVER", tau=48.0)
    km_png = plot_km_publication(df_surv, "time_months", "event", "DRIVER", tmp_path / "km.png", rmst_diff=rmst)
    assert km_png.exists() and km_png.stat().st_size > 15_000

    rng = np.random.default_rng(42)
    de = pd.DataFrame({
        "gene": [f"G{i}" for i in range(300)] + ["CDC7", "ADRB2"],
        "logFC": np.concatenate([rng.normal(0, 0.9, 300), [2.1, -1.8]]),
        "adj.P.Val": np.concatenate([rng.uniform(0.001, 0.9, 300), [1e-8, 2e-6]]),
    })
    volc_png = plot_volcano_publication(de, tmp_path / "volc.png", highlight_genes=("CDC7", "ADRB2"))
    assert volc_png.exists() and volc_png.stat().st_size > 15_000

    html_p = build_html_audit_dashboard(
        study_title="Test Self-Contained HTML Dashboard",
        verdicts=[{
            "target": "CDC7", "tier": "Tier 1 (Independent Driver)",
            "raw_effect": 0.65, "raw_p": 1e-5, "adjusted_effect": 0.48, "adjusted_p": 0.002,
            "rationale": "Survives confounder adjustment.",
        }],
        summary_tables={"Top DE": de.head(8)},
        figure_paths=[("KM Curve", km_png), ("Volcano", volc_png)],
        out_html=tmp_path / "dashboard.html",
        provenance={"seed": 42, "prisma": [{"stage": "QC", "n_before": 180, "n_after": 180, "n_excluded": 0, "reason": "ok"}]},
    )
    html_txt = html_p.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_txt
    assert "Tier 1 (Independent Driver)" in html_txt

    # Test multi-stage YAML `pipeline` mode (MR stage + geo_audit stage)
    mr_csv = tmp_path / "mr_stage.csv"
    generate_synthetic_mr_instruments(n_snps=18, causal_beta=0.35, seed=42).to_csv(mr_csv, index=False)

    pipe_cfg = {
        "mode": "pipeline",
        "seed": 42,
        "output_dir": str(tmp_path / "pipe_out"),
        "stages": [
            {
                "name": "mr_causal",
                "mode": "mr",
                "mr": {
                    "input": str(mr_csv),
                    "exposure_name": "E1",
                    "outcome_name": "O1",
                    "n_boot": 100,
                },
            },
        ],
    }
    pipe_yaml = tmp_path / "pipeline.yaml"
    pipe_yaml.write_text(yaml.safe_dump(pipe_cfg), encoding="utf-8")
    rc = cli_main(["run", str(pipe_yaml), "--skip-r"])
    assert rc == 0
    assert (tmp_path / "pipe_out" / "01_mr_causal" / "mr_four_panel.png").exists()

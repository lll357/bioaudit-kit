"""Tests for bioaudit-kit v0.6.0: GEO Survival Integration, Multi-Cohort Meta-GEO, and TCGA Pan-Cancer Audit."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bioaudit.cli import main as cli_main
from bioaudit.meta_geo import run_multi_geo_meta
from bioaudit.tcga_io import PANCAN_TME_MARKERS, run_tcga_pancancer_audit


def _write_synthetic_geo_cohort(
    out_gz: Path,
    series_id: str,
    n_case: int = 24,
    n_ctrl: int = 16,
    target_shift: float = 1.4,
    seed: int = 42,
    sample_prefix: str = "GSM",
    with_survival: bool = False,
) -> Path:
    rng = np.random.default_rng(seed)
    n_tot = n_case + n_ctrl
    sids = [f"{sample_prefix}{i:04d}" for i in range(n_tot)]
    groups = ["tumor"] * n_case + ["normal"] * n_ctrl
    genes = ["CDC7", "MKI67", "PGR", "ESR1", "FABP4", "PECAM1", "EPCAM", "COL1A1", "PTPRC", "CD8A", "CD163", "VIM"]
    mat = rng.normal(7.0, 0.7, size=(len(genes), n_tot))
    # True signal for CDC7 & positive control MKI67 up, PGR/FABP4 down in tumor
    mat[0, :n_case] += target_shift
    mat[1, :n_case] += 1.6
    mat[2, :n_case] -= 1.2
    mat[4, :n_case] -= 1.5

    lines = [
        f'!Series_geo_accession\t"{series_id}"',
        f'!Series_title\t"Synthetic {series_id}"',
        '!Series_platform_id\t"GPL570"',
        "!Sample_geo_accession\t" + "\t".join(f'"{s}"' for s in sids),
        "!Sample_characteristics_ch1\t" + "\t".join(f'"tissue: {g}"' for g in groups),
    ]
    if with_survival:
        # High CDC7 -> shorter survival time among tumor samples
        surv_days = []
        surv_ev = []
        grades = []
        for i in range(n_tot):
            if i < n_case:
                rate = 0.0012 * np.exp(0.9 * (mat[0, i] - 7.5))
                t_d = float(np.clip(rng.exponential(1.0 / rate), 30.0, 2400.0))
                ev = int(t_d < 1500.0)
                surv_days.append(f'"rfs_time_days: {t_d:.0f}"')
                surv_ev.append(f'"rfs_event: {ev}"')
                grades.append(f'"grade: {int(rng.choice([1, 2, 3]))}"')
            else:
                surv_days.append('"rfs_time_days: NA"')
                surv_ev.append('"rfs_event: NA"')
                grades.append('"grade: NA"')
        lines.append("!Sample_characteristics_ch1\t" + "\t".join(surv_days))
        lines.append("!Sample_characteristics_ch1\t" + "\t".join(surv_ev))
        lines.append("!Sample_characteristics_ch1\t" + "\t".join(grades))

    lines.append("!series_matrix_table_begin")
    lines.append('"ID_REF"\t' + "\t".join(f'"{s}"' for s in sids))
    for gi, g in enumerate(genes):
        vals_str = "\t".join(f"{mat[gi, si]:.4f}" for si in range(n_tot))
        lines.append(f'"{g}"\t{vals_str}')
    lines.append("!series_matrix_table_end")

    with gzip.open(out_gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return out_gz


def test_geo_audit_survival_km_rmst_and_cox_ph(tmp_path: Path):
    gse_gz = _write_synthetic_geo_cohort(
        tmp_path / "GSE88001_series_matrix.txt.gz",
        "GSE88001",
        n_case=55,
        n_ctrl=15,
        target_shift=1.5,
        seed=42,
        with_survival=True,
    )
    out_dir = tmp_path / "geo_surv_out"
    rc = cli_main([
        "geo-audit",
        "--matrix", str(gse_gz),
        "--target", "CDC7",
        "--group-col", "char_tissue",
        "--case", "tumor",
        "--ctrl", "normal",
        "--time-col", "char_rfs_time_days",
        "--event-col", "char_rfs_event",
        "--survival-covariates", "char_grade",
        "--out", str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "01_tables" / "geo_stepwise_cox.csv").exists()
    assert (out_dir / "02_figures" / "fig_km_survival.png").exists()
    assert (out_dir / "AUDIT_REPORT.html").exists()

    cox_df = pd.read_csv(out_dir / "01_tables" / "geo_stepwise_cox.csv")
    assert {"hr", "p_val", "target_ph_p"}.issubset(cox_df.columns)
    assert float(cox_df.iloc[0]["hr"]) > 1.2

    km_json = json.loads((out_dir / "01_tables" / "geo_km_rmst_summary.json").read_text(encoding="utf-8"))
    assert km_json["rmst"]["rmst_diff"] < 0.0


def test_multi_geo_meta_engine_gates_and_cli(tmp_path: Path):
    c1 = _write_synthetic_geo_cohort(tmp_path / "C1.txt.gz", "GSE70001", seed=11, sample_prefix="GSM1_")
    c2 = _write_synthetic_geo_cohort(tmp_path / "C2.txt.gz", "GSE70002", seed=22, sample_prefix="GSM2_")
    c3 = _write_synthetic_geo_cohort(tmp_path / "C3.txt.gz", "GSE70003", seed=33, sample_prefix="GSM3_")

    cfg = {
        "mode": "meta_geo",
        "target": "CDC7",
        "expected_direction": 1,
        "meta_method": "reml",
        "positive_controls": {"MKI67": 1, "PGR": -1},
        "cohorts": [
            {"cohort_id": "GSE70001", "matrix": str(c1), "group_col": "char_tissue", "case": "tumor", "ctrl": "normal"},
            {"cohort_id": "GSE70002", "matrix": str(c2), "group_col": "char_tissue", "case": "tumor", "ctrl": "normal"},
            {"cohort_id": "GSE70003", "matrix": str(c3), "group_col": "char_tissue", "case": "tumor", "ctrl": "normal"},
        ],
    }
    cfg_yaml = tmp_path / "meta_geo.yaml"
    cfg_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    out_dir = tmp_path / "meta_out"
    rc = cli_main(["meta-geo", "--config", str(cfg_yaml), "--out", str(out_dir)])
    assert rc == 0
    ms = json.loads((out_dir / "meta_summary.json").read_text(encoding="utf-8"))
    assert ms["meta_raw"]["k"] == 3
    assert ms["meta_raw"]["pooled_effect"] > 1.2
    assert ms["meta_raw"]["p_val"] < 1e-4
    assert ms["positive_controls"]["passed"] is True
    assert "Tier 1" in ms["verdict"]["tier"]
    assert (out_dir / "02_figures" / "fig1_multi_cohort_meta_forest.png").exists()
    assert (out_dir / "AUDIT_REPORT.html").exists()

    # Gate 1 HARD STOP on shared GSM sample IDs
    c_dup = _write_synthetic_geo_cohort(tmp_path / "C_dup.txt.gz", "GSE70099", seed=44, sample_prefix="GSM1_")
    with pytest.raises(ValueError, match="Gate 1 HARD STOP"):
        run_multi_geo_meta(
            [
                {"cohort_id": "GSE70001", "matrix": str(c1), "group_col": "char_tissue", "case": "tumor", "ctrl": "normal"},
                {"cohort_id": "GSE70099", "matrix": str(c_dup), "group_col": "char_tissue", "case": "tumor", "ctrl": "normal"},
            ],
            target_gene="CDC7",
            out_dir=tmp_path / "meta_dup",
        )


def test_tcga_pancancer_audit_offline_pipeline(tmp_path: Path):
    rng = np.random.default_rng(42)
    cancers = ["BRCA", "LUAD", "LUSC", "COAD", "LIHC", "KIRC"]
    rows = []
    for ci, ct in enumerate(cancers):
        n_t, n_n = 70, 12
        for i in range(n_t + n_n):
            is_t = i < n_t
            prolif = rng.normal(1.2 if is_t else -1.0, 0.8)
            cdc7 = 6.5 + 1.1 * prolif + rng.normal(0, 0.4)
            # Make CDC7 high-risk in most cancers
            hazard = 0.0009 * np.exp((0.55 if ci < 4 else 0.1) * (cdc7 - 6.5))
            os_days = float(np.clip(rng.exponential(1.0 / hazard), 20.0, 3000.0))
            os_ev = int(os_days < 1600.0) if is_t else np.nan
            rec = {
                "sample_id": f"TCGA-{ct}-{i:04d}-{'01' if is_t else '11'}",
                "patient_id": f"TCGA-{ct}-{i:04d}",
                "cancer_type": ct,
                "sample_group": "Primary_Tumor" if is_t else "Normal",
                "Redaction": "Redacted" if (ci == 0 and i == 0) else "",
                "OS": os_ev,
                "OS.time": os_days if is_t else np.nan,
                "CDC7": cdc7,
            }
            for mk in PANCAN_TME_MARKERS:
                if mk == "MKI67":
                    rec[mk] = 6.0 + 1.2 * prolif + rng.normal(0, 0.35)
                elif mk == "FABP4":
                    rec[mk] = 7.0 - 0.8 * prolif + rng.normal(0, 0.5)
                else:
                    rec[mk] = rng.normal(6.5, 0.8)
            rows.append(rec)

    df_tcga = pd.DataFrame(rows)
    res = run_tcga_pancancer_audit(
        target_gene="CDC7",
        out_dir=tmp_path / "tcga_out",
        endpoint="OS",
        df_merged=df_tcga,
    )
    assert res["summary"]["n_cancers_tumor_vs_normal"] == 6
    assert res["summary"]["n_cancers_up_fdr05"] >= 5
    assert res["summary"]["n_cancers_cox"] == 6
    assert res["summary"]["pancancer_meta_hr"] > 1.25
    assert res["summary"]["pancancer_meta_p"] < 0.01
    assert (tmp_path / "tcga_out" / "02_figures" / "fig1_pancancer_tumor_vs_normal.png").exists()
    assert (tmp_path / "tcga_out" / "02_figures" / "fig2_pancancer_cox_OS_forest.png").exists()
    assert (tmp_path / "tcga_out" / "02_figures" / "fig3_pancancer_tme_heatmap.png").exists()
    assert (tmp_path / "tcga_out" / "AUDIT_REPORT.html").exists()

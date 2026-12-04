"""Unit tests for Single-Cell Downstream Mechanism Trio and Anti-Leakage ML Benchmark."""

from __future__ import annotations

import numpy as np

from bioaudit.ml_benchmark import (
    compute_decision_curve,
    run_nested_cv_classification_benchmark,
    run_survival_cv_benchmark,
)
from bioaudit.scrna import (
    audit_donor_pseudobulk,
    audit_ligand_receptor_comm,
    audit_malignant_cnv_proxy,
    audit_stemness_and_pseudotime,
)
from bioaudit.synthetic import (
    generate_bulk_omics_and_gdsc,
    generate_scrna_dataset,
    generate_survival_cohort,
)


def test_scrna_pseudobulk_lr_stemness_and_cnv():
    sc = generate_scrna_dataset(n_cells=320, seed=42)
    pb_drv, ambient = audit_donor_pseudobulk(
        sc["meta_cells"], "donor", "group", "DRIVER", "celltype", "NR", "R", ambient_markers=("ESR1",)
    )
    epi_row = pb_drv.loc[pb_drv["celltype"] == "Epithelial_Tumor"].iloc[0]
    assert epi_row["hedges_g"] > 1.0
    assert epi_row["mw_p"] < 0.05
    assert "ESR1" in ambient

    lr = audit_ligand_receptor_comm(sc["expr_cells"], sc["meta_cells"]["celltype"], n_perm=100, seed=42)
    assert not lr.empty
    top_pairs = set(zip(lr.head(8)["ligand"], lr.head(8)["receptor"]))
    assert ("COL1A1", "ITGB1") in top_pairs or ("VEGFA", "KDR") in top_pairs

    stem = audit_stemness_and_pseudotime(sc["expr_cells"])
    assert stem["stemness_score"].between(0.0, 1.0).all()
    assert stem["pseudotime"].between(0.0, 1.0).all()

    cnv = audit_malignant_cnv_proxy(
        sc["expr_cells"], sc["genomic_order"], sc["meta_cells"]["celltype"],
        ref_celltypes=("T_cell", "Endothelial"),
    )
    epi_malig_rate = float(cnv.loc[cnv["celltype"] == "Epithelial_Tumor", "putative_malignant"].mean())
    ref_malig_rate = float(cnv.loc[cnv["is_reference"], "putative_malignant"].mean())
    assert epi_malig_rate > 0.65
    assert ref_malig_rate == 0.0


def test_anti_leakage_ml_classification_and_survival_benchmarks():
    bulk_tr = generate_bulk_omics_and_gdsc(n_samples=80, seed=42)
    bulk_ext = generate_bulk_omics_and_gdsc(n_samples=50, seed=99)

    res = run_nested_cv_classification_benchmark(
        bulk_tr["expr"].T,
        bulk_tr["meta"]["is_NR"],
        outer_folds=4,
        inner_folds=3,
        external_X=bulk_ext["expr"].T,
        external_y=bulk_ext["meta"]["is_NR"],
        seed=42,
    )
    assert len(res["summary"]) == 5
    best_auc = float(res["summary"].iloc[0]["oof_roc_auc"])
    ext_auc = float(res["summary"].iloc[0]["external_roc_auc"])
    assert best_auc > 0.70
    assert ext_auc > 0.65
    assert not res["feature_importance"].empty

    dca = compute_decision_curve(bulk_tr["meta"]["is_NR"].to_numpy(), res["oof_probs"][res["best_model"]])
    assert {"threshold", "net_benefit_model", "net_benefit_all", "net_benefit_none"}.issubset(dca.columns)

    df_tr = generate_survival_cohort(n_patients=160, seed=42)
    df_ext = generate_survival_cohort(n_patients=100, seed=77)
    surv_cv = run_survival_cv_benchmark(
        df_tr,
        ["DRIVER", "MKI67", "ESR1", "StageHigh", "LumB"],
        "time_months",
        "event",
        n_folds=4,
        external_df=df_ext,
        seed=42,
    )
    assert surv_cv["oof_c_index"] > 0.62
    assert surv_cv["external_c_index"] > 0.62

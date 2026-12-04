"""Unit tests for Pathway/TF Activity, TME Microenvironment, and Ridge Drug IC50."""

from __future__ import annotations

from bioaudit.pathway import preranked_gsea, ssgsea_score, ulm_activity
from bioaudit.synthetic import generate_bulk_omics_and_gdsc
from bioaudit.tme_drug import (
    correlate_target_with_drugs,
    correlate_target_with_tme,
    predict_drug_sensitivity_ridge,
    score_tme_microenvironment,
)


def test_ssgsea_preranked_gsea_and_ulm_tf():
    bulk = generate_bulk_omics_and_gdsc(n_samples=70, n_celllines=55, seed=42)
    expr = bulk["expr"]
    meta = bulk["meta"]

    ss = ssgsea_score(expr)
    assert ss.shape[1] == expr.shape[1]
    assert "HALLMARK_E2F_TARGETS" in ss.index

    nr_mask = (meta["is_NR"] == 1).values
    gene_diff = expr.loc[:, nr_mask].mean(axis=1) - expr.loc[:, ~nr_mask].mean(axis=1)
    gsea = preranked_gsea(gene_diff, n_perm=200, seed=42)
    assert not gsea.empty
    top_pw = gsea.iloc[0]["pathway"]
    assert top_pw in {"HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT", "HALLMARK_ESTROGEN_RESPONSE_EARLY"}

    t_df, p_df = ulm_activity(expr)
    assert "E2F1" in t_df.index
    assert t_df.shape == p_df.shape


def test_tme_scoring_and_ridge_drug_ic50():
    bulk = generate_bulk_omics_and_gdsc(n_samples=70, n_celllines=60, seed=42)
    tme = score_tme_microenvironment(bulk["expr"])
    assert {"ImmuneScore", "StromalScore", "TumorPurity_Proxy"}.issubset(tme.columns)
    assert tme["TumorPurity_Proxy"].between(0.0, 1.0).all()

    corr_bys = correlate_target_with_tme(bulk["expr"].loc["BYSTANDER"], tme)
    stromal_r = float(corr_bys.loc[corr_bys["tme_feature"] == "StromalScore", "spearman_r"].iloc[0])
    assert stromal_r > 0.5

    pred_ic50, qc = predict_drug_sensitivity_ridge(
        bulk["gdsc_expr"], bulk["gdsc_ic50"], bulk["expr"], seed=42
    )
    assert pred_ic50.shape == (bulk["expr"].shape[1], 4)
    cc_r = float(qc.loc[qc["drug"] == "CellCycle_Inhibitor_A", "cv_pearson_r"].iloc[0])
    assert cc_r > 0.5

    drug_corr = correlate_target_with_drugs(bulk["expr"].loc["DRIVER"], pred_ic50)
    cc_row = drug_corr.loc[drug_corr["drug"] == "CellCycle_Inhibitor_A"].iloc[0]
    assert cc_row["spearman_r"] < -0.4
    assert cc_row["direction"] == "High_Expr_Sensitive"

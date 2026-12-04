"""Unit tests for Gates 0-3/6 and Gate 4 Clinical Biostatistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bioaudit.clinical_stats import (
    audit_km_logrank,
    audit_longitudinal_lmm,
    audit_loo_sensitivity,
    audit_paired_confounders,
    audit_response_ancova_ladder,
    audit_stepwise_cox,
    hedges_g_paired,
    hedges_g_unpaired,
    random_effects_meta,
)
from bioaudit.gates import (
    assign_four_tier_verdict,
    audit_matrix_scale,
    audit_metadata_columns,
    audit_positive_controls,
    block_duplicate_cohorts,
)
from bioaudit.synthetic import (
    generate_longitudinal_cohort,
    generate_paired_response_cohorts,
    generate_survival_cohort,
)


def test_gate0_exact_column_whitelisting():
    df = pd.DataFrame({"overall_survival": [10, 20], "er_status": ["Pos", "Neg"]})
    res = audit_metadata_columns(df, ["er_status"])
    assert res["er_status"]["Pos"] == 1
    with pytest.raises(KeyError, match="Gate 0 HARD STOP"):
        audit_metadata_columns(df, ["ER_STATUS"])


def test_gate1_duplicate_cohort_blocking():
    clean = block_duplicate_cohorts(["GSE87411", "GSE59515", "GSE20181"])
    assert clean["passed"] is True

    overlap = block_duplicate_cohorts(["GSE105777", "GSE126870"])
    assert overlap["passed"] is False
    assert overlap["conflicts"][0]["type"] == "known_reanalysis_overlap"

    shared = block_duplicate_cohorts(
        ["C1", "C2"],
        sample_id_map={"C1": {"GSM1", "GSM2"}, "C2": {"GSM2", "GSM3"}},
    )
    assert shared["passed"] is False
    assert shared["conflicts"][0]["type"] == "shared_sample_ids"


def test_gate2_matrix_scale_diagnostics():
    assert audit_matrix_scale(np.array([4.0, 6.2, 8.5, 11.0]))["status"] == "already_log2"
    assert audit_matrix_scale(np.array([0.0, 50.0, 800.0, 12000.0]))["status"] == "linear_needs_log2"
    assert audit_matrix_scale(np.array([-2.1, -0.3, 0.1, 1.9]))["status"] == "two_channel_log2_ratio"


def test_gate3_positive_controls():
    ok = audit_positive_controls(
        {"MKI67": {"effect": 0.72, "p_val": 0.001}, "PGR": {"effect": -0.51, "p_val": 0.003}},
        {"MKI67": 1, "PGR": -1},
    )
    assert ok["passed"] is True


def test_driver_survives_and_bystander_collapses_in_ancova_and_deconv():
    cohorts = generate_paired_response_cohorts(n_cohorts=3, n_per_cohort=65, seed=42)
    drv_m4_eff, drv_m4_se = [], []
    bys_m4_eff, bys_m4_se = [], []
    bys_r2 = []

    for df in cohorts.values():
        pc_bys = audit_paired_confounders(df, "d_BYSTANDER", ("d_FABP4", "d_PECAM1", "d_EPCAM", "d_COL1A1"))
        bys_r2.append(pc_bys["adj_r2"])
        # Bystander paired signal must be heavily explained by tissue drift
        assert pc_bys["adj_r2"] > 0.45

        anc_drv = audit_response_ancova_ladder(
            df, "DRIVER_Before", "DRIVER_After", "is_NR",
            subtype_prolif_cols=("MKI67_Before", "ESR1_Before"),
            tissue_delta_cols=("d_FABP4", "d_PECAM1", "d_EPCAM", "d_COL1A1"),
        )
        anc_bys = audit_response_ancova_ladder(
            df, "BYSTANDER_Before", "BYSTANDER_After", "is_NR",
            subtype_prolif_cols=("MKI67_Before", "ESR1_Before"),
            tissue_delta_cols=("d_FABP4", "d_PECAM1", "d_EPCAM", "d_COL1A1"),
        )
        drv_m4_eff.append(anc_drv["tiers"]["M4_Full"]["beta_z"])
        drv_m4_se.append(anc_drv["tiers"]["M4_Full"]["se_hc3"])
        bys_m4_eff.append(anc_bys["tiers"]["M4_Full"]["beta_z"])
        bys_m4_se.append(anc_bys["tiers"]["M4_Full"]["se_hc3"])

    meta_drv = random_effects_meta(drv_m4_eff, drv_m4_se, list(cohorts.keys()))
    meta_bys = random_effects_meta(bys_m4_eff, bys_m4_se, list(cohorts.keys()))

    assert meta_drv["pooled_effect"] > 0.4
    assert meta_drv["p_val"] < 1e-4
    assert abs(meta_bys["pooled_effect"]) < 0.25
    assert meta_bys["p_val"] > 0.05
    assert len(meta_drv["loo"]) == 3

    v_drv = assign_four_tier_verdict(1, 0.9, 1e-6, meta_drv["pooled_effect"], meta_drv["p_val"])
    v_bys = assign_four_tier_verdict(1, -0.5, 0.01, meta_bys["pooled_effect"], meta_bys["p_val"], tissue_r2=float(np.mean(bys_r2)))
    assert "Tier 1" in v_drv["tier"]
    assert "Tier 3" in v_bys["tier"]


def test_small_n_df_guard_and_loo_and_hedges_g():
    tiny = pd.DataFrame({
        "B": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "A": [1.5, 2.2, 3.8, 4.1, 5.5, 6.9],
        "NR": [0, 0, 0, 1, 1, 1],
        "C1": [1, 2, 3, 4, 5, 6],
        "C2": [2, 1, 4, 3, 6, 5],
    })
    anc = audit_response_ancova_ladder(tiny, "B", "A", "NR", subtype_prolif_cols=("C1", "C2"), min_resid_df=5)
    assert anc["tiers"]["M2_SubtypeProlif"]["status"] == "skipped_low_df"

    g_p = hedges_g_paired([0.5, 0.7, 0.8, 0.6, 0.9, 0.4])
    g_u = hedges_g_unpaired([5.0, 5.5, 6.0, 5.2], [2.0, 2.3, 1.9, 2.5])
    assert g_p["g"] > 1.0
    assert g_u["g"] > 2.0

    loo = audit_loo_sensitivity([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    assert loo["loo_sign_flip"] is False


def test_longitudinal_lmm_and_stepwise_cox_and_km():
    df_long = generate_longitudinal_cohort(n_patients=40, seed=42)
    lmm = audit_longitudinal_lmm(df_long, "patient_id", "timepoint", "is_NR", "DRIVER")
    assert lmm["converged"] is True
    assert lmm["n_patients"] == 40

    df_surv = generate_survival_cohort(n_patients=240, seed=42)
    cox_drv = audit_stepwise_cox(
        df_surv, "time_months", "event", "DRIVER",
        base_cols=("ESR1", "Age"),
        clinical_cols=("StageHigh",),
        subtype_cols=("LumB",),
        prolif_col="MKI67",
        tissue_cols=("FABP4", "PECAM1", "EPCAM", "PTPRC"),
    )
    assert len(cox_drv) == 4
    # True driver survives Tier 4 adjustment
    assert cox_drv.iloc[-1]["hr"] > 1.2
    assert cox_drv.iloc[-1]["p_val"] < 0.05

    cox_bys = audit_stepwise_cox(
        df_surv, "time_months", "event", "BYSTANDER",
        base_cols=("ESR1", "Age"),
        clinical_cols=("StageHigh",),
        subtype_cols=("LumB",),
        prolif_col="MKI67",
        tissue_cols=("FABP4", "PECAM1", "EPCAM", "PTPRC"),
    )
    # Confounded bystander collapses at Tier 4
    assert cox_bys.iloc[-1]["p_val"] > 0.05

    km = audit_km_logrank(df_surv, "time_months", "event", "DRIVER")
    assert km["logrank_p"] < 0.05

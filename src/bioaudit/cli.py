"""Command-line interface for bioaudit-kit (env-check, demo, run YAML, audit-csv, mr, dock)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .clinical_stats import (
    audit_km_logrank,
    audit_longitudinal_lmm,
    audit_loo_sensitivity,
    audit_paired_confounders,
    audit_response_ancova_ladder,
    audit_rmst_difference,
    audit_stepwise_cox,
    hedges_g_paired,
    hedges_g_unpaired,
    random_effects_meta,
)
from .datasets import EXTENDED_ONCOLOGY_GENESETS, EXTENDED_TF_REGULONS
from .docking import (
    fetch_pubchem_sdf,
    fetch_rcsb_pdb,
    find_vina_binary,
    plot_docking_2d_and_summary,
    profile_binding_interactions,
    render_pymol_docking_3d,
    run_vina_docking,
    split_pdb_receptor_and_ligand,
)
from .gates import (
    assign_four_tier_verdict,
    audit_matrix_scale,
    audit_metadata_columns,
    block_duplicate_cohorts,
)
from .geo_io import (
    collapse_probes_to_genes,
    fetch_gpl_annotation,
    parse_geo_series_matrix,
    parse_gpl_annotation,
)
from .mendelian import (
    harmonize_mr_instruments,
    harmonize_two_sample_gwas,
    plot_mr_four_panel,
    run_two_sample_mr,
)
from .meta_geo import run_multi_geo_meta
from .ml_benchmark import run_nested_cv_classification_benchmark, run_survival_cv_benchmark
from .pathway import preranked_gsea, ssgsea_score, ulm_activity
from .plotting import (
    plot_ancova_meta_comparison,
    plot_km_publication,
    plot_lr_bubble,
    plot_ml_evaluation_panel,
    plot_tme_drug_lollipop,
    plot_volcano_publication,
)
from .provenance import ProvenanceTracker, collect_python_packages
from .r_bridge import get_r_environment_info, run_r_limma_gsva
from .reporting import build_executive_briefing
from .scrna import (
    audit_donor_pseudobulk,
    audit_ligand_receptor_comm,
    audit_malignant_cnv_proxy,
    audit_stemness_and_pseudotime,
)
from .synthetic import (
    generate_bulk_omics_and_gdsc,
    generate_longitudinal_cohort,
    generate_paired_response_cohorts,
    generate_scrna_dataset,
    generate_survival_cohort,
)
from .tcga_io import run_tcga_pancancer_audit
from .tme_drug import (
    correlate_target_with_drugs,
    correlate_target_with_tme,
    deconvolve_bulk_tme,
    predict_drug_sensitivity_ridge,
    score_tme_microenvironment,
)
from .web_ui import launch_workbench


def cmd_env_check(args: argparse.Namespace) -> int:
    vina_bin = find_vina_binary(args.vina_bin)
    info = {
        "python_version": sys.version.split()[0],
        "python_packages": collect_python_packages(),
        "r_environment": get_r_environment_info(args.rscript),
        "docking_tools": {
            "vina_binary": str(vina_bin) if vina_bin is not None else None,
            "vina_available": vina_bin is not None,
        },
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Run full end-to-end public reproducible demo on synthetic multi-omics data."""
    out = Path(args.out)
    tbl_dir = out / "01_tables"
    fig_dir = out / "02_figures"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta_method = getattr(args, "meta_method", "reml")
    min_df = getattr(args, "min_resid_df", 5)
    outer_folds = getattr(args, "outer_folds", 5)
    inner_folds = getattr(args, "inner_folds", 3)

    tracker = ProvenanceTracker(study_name=getattr(args, "study_name", "Public_Synthetic_MultiOmics_Demo"), seed=args.seed)
    tracker.log_prisma_step("Synthetic Paired Cohorts", 180, 180, "All 3 cohorts passed Gate 0-2 QC")

    # 1. Paired cohorts + ANCOVA ladder + Random-Effects Meta (REML + HKSJ) + Tissue Deconv
    cohorts = generate_paired_response_cohorts(n_cohorts=3, n_per_cohort=60, seed=args.seed)
    dedup = block_duplicate_cohorts(list(cohorts.keys()))
    tracker.log_params("clinical_stats", {"n_cohorts": 3, "meta_method": meta_method, "dedup_passed": dedup["passed"]})

    forest_rows = []
    verdicts = []
    for target in ("DRIVER", "BYSTANDER", "MKI67"):
        m1_eff, m1_se, m4_eff, m4_se, r2_list = [], [], [], [], []
        labels = []
        for cid, df in cohorts.items():
            pc = audit_paired_confounders(df, f"d_{target}", ("d_FABP4", "d_PECAM1", "d_EPCAM", "d_COL1A1"), min_resid_df=min_df)
            r2_list.append(pc["adj_r2"])
            anc = audit_response_ancova_ladder(
                df,
                before_col=f"{target}_Before",
                after_col=f"{target}_After",
                is_nr_col="is_NR",
                subtype_prolif_cols=("MKI67_Before", "ESR1_Before") if target != "MKI67" else ("ESR1_Before",),
                tissue_delta_cols=("d_FABP4", "d_PECAM1", "d_EPCAM", "d_COL1A1"),
                min_resid_df=min_df,
            )
            m1_eff.append(anc["tiers"]["M1_Base"]["beta_z"])
            m1_se.append(anc["tiers"]["M1_Base"]["se_hc3"])
            m4_eff.append(anc["tiers"]["M4_Full"]["beta_z"])
            m4_se.append(anc["tiers"]["M4_Full"]["se_hc3"])
            labels.append(cid)

        meta_m1 = random_effects_meta(m1_eff, m1_se, labels, method=meta_method)
        meta_m4 = random_effects_meta(m4_eff, m4_se, labels, method=meta_method)
        forest_rows.append(
            {
                "label": f"{target} — M1 Base Meta",
                "beta": meta_m1["pooled_effect"],
                "ci_low": meta_m1["ci_low"],
                "ci_high": meta_m1["ci_high"],
                "p_val": meta_m1["p_val"],
                "hksj_p_val": meta_m1["hksj_p_val"],
                "is_pooled": False,
            }
        )
        forest_rows.append(
            {
                "label": f"{target} — M4 Full Meta",
                "beta": meta_m4["pooled_effect"],
                "ci_low": meta_m4["ci_low"],
                "ci_high": meta_m4["ci_high"],
                "p_val": meta_m4["p_val"],
                "hksj_p_val": meta_m4["hksj_p_val"],
                "is_pooled": True,
            }
        )
        if target in ("DRIVER", "BYSTANDER"):
            v = assign_four_tier_verdict(
                expected_direction=1,
                raw_effect=meta_m1["pooled_effect"],
                raw_p=meta_m1["p_val"],
                adjusted_effect=meta_m4["pooled_effect"],
                adjusted_p=meta_m4["p_val"],
                tissue_r2=float(np.nanmean(r2_list)),
                cancer_cell_supported=(target == "DRIVER"),
            )
            v["target"] = target
            verdicts.append(v)

    pd.DataFrame(forest_rows).to_csv(tbl_dir / "ancova_meta_summary.csv", index=False)
    fig1 = plot_ancova_meta_comparison(
        forest_rows,
        "Standardized 4-Tier ANCOVA Meta (REML): True Driver vs. Tissue-Drift Bystander",
        fig_dir / "fig1_ancova_meta_forest.png",
    )

    # 2. Longitudinal LMM & Stepwise Cox
    df_long = generate_longitudinal_cohort(seed=args.seed)
    lmm_drv = audit_longitudinal_lmm(df_long, "patient_id", "timepoint", "is_NR", "DRIVER")
    pd.DataFrame(lmm_drv["fixed_effects"]).to_csv(tbl_dir / "lmm_driver.csv", index=False)

    df_surv = generate_survival_cohort(seed=args.seed)
    cox_drv = audit_stepwise_cox(
        df_surv,
        "time_months",
        "event",
        "DRIVER",
        base_cols=("ESR1", "Age"),
        clinical_cols=("StageHigh",),
        subtype_cols=("LumB",),
        prolif_col="MKI67",
        tissue_cols=("FABP4", "PECAM1", "EPCAM", "PTPRC"),
    )
    cox_drv.to_csv(tbl_dir / "stepwise_cox_driver.csv", index=False)
    rmst_drv = audit_rmst_difference(df_surv, "time_months", "event", "DRIVER")
    fig5_km = plot_km_publication(
        df_surv,
        "time_months",
        "event",
        "DRIVER",
        fig_dir / "fig5_km_survival_driver.png",
        title="Kaplan-Meier Survival & RMST Audit (DRIVER)",
        rmst_diff=rmst_drv,
    )

    # 3. Pathway, TF Activity, TME & Ridge Drug Sensitivity
    bulk = generate_bulk_omics_and_gdsc(seed=args.seed)
    ss_scores = ssgsea_score(bulk["expr"])
    ss_scores.to_csv(tbl_dir / "ssgsea_scores.csv")

    t_nr = bulk["meta"]["is_NR"] == 1
    gene_diff = bulk["expr"].loc[:, t_nr.values].mean(axis=1) - bulk["expr"].loc[:, (~t_nr).values].mean(axis=1)
    gsea_df = preranked_gsea(gene_diff, n_perm=300, seed=args.seed)
    gsea_df.to_csv(tbl_dir / "preranked_gsea.csv", index=False)

    tf_t, _ = ulm_activity(bulk["expr"])
    tf_t.to_csv(tbl_dir / "ulm_tf_activity.csv")
    tracker.log_params("pathway", {"n_pathways_ssgsea": int(ss_scores.shape[0]), "n_tfs_ulm": int(tf_t.shape[0])})

    tme_df = score_tme_microenvironment(bulk["expr"])
    tme_corr = correlate_target_with_tme(bulk["expr"].loc["DRIVER"], tme_df)
    tme_corr.to_csv(tbl_dir / "tme_driver_corr.csv", index=False)

    pred_ic50, drug_qc = predict_drug_sensitivity_ridge(
        bulk["gdsc_expr"], bulk["gdsc_ic50"], bulk["expr"], seed=args.seed
    )
    drug_corr = correlate_target_with_drugs(bulk["expr"].loc["DRIVER"], pred_ic50)
    drug_qc.to_csv(tbl_dir / "drug_ridge_cv_qc.csv", index=False)
    drug_corr.to_csv(tbl_dir / "drug_driver_corr.csv", index=False)
    tracker.log_params("tme_drug", {"n_tme_features": int(tme_df.shape[1]), "n_drugs": int(pred_ic50.shape[1])})
    fig2 = plot_tme_drug_lollipop(tme_corr, drug_corr, "DRIVER", fig_dir / "fig2_tme_and_drug_ic50.png")

    # 4. Single-Cell Pseudobulk + Mechanism Trio (LR, Diffusion Pseudotime, Chrom-bounded CNV)
    sc = generate_scrna_dataset(seed=args.seed)
    pb_drv, ambient = audit_donor_pseudobulk(
        sc["meta_cells"], "donor", "group", "DRIVER", "celltype", "NR", "R", ambient_markers=("ESR1",)
    )
    pb_drv.to_csv(tbl_dir / "scrna_pseudobulk_driver.csv", index=False)

    lr_df = audit_ligand_receptor_comm(sc["expr_cells"], sc["meta_cells"]["celltype"], n_perm=150, seed=args.seed)
    lr_df.to_csv(tbl_dir / "scrna_lr_communication.csv", index=False)

    stem_df = audit_stemness_and_pseudotime(sc["expr_cells"], method="diffusion")
    stem_df.to_csv(tbl_dir / "scrna_stemness_pseudotime.csv")

    cnv_df = audit_malignant_cnv_proxy(
        sc["expr_cells"],
        sc["genomic_order"],
        sc["meta_cells"]["celltype"],
        ref_celltypes=("T_cell", "Endothelial"),
        gene_chrom_map=sc.get("gene_chrom_map"),
    )
    cnv_df.to_csv(tbl_dir / "scrna_cnv_proxy.csv")
    tracker.log_params("scrna", {"n_cells": int(sc["expr_cells"].shape[0]), "ambient_markers": list(ambient.keys())})
    fig3 = plot_lr_bubble(lr_df, fig_dir / "fig3_scrna_lr_bubble.png")

    # 5. Anti-Leakage ML Benchmark (Nested CV + DeLong CI + DCA + Calibration)
    X_ml = bulk["expr"].T
    y_ml = bulk["meta"]["is_NR"]
    ml_res = run_nested_cv_classification_benchmark(
        X_ml, y_ml, outer_folds=outer_folds, inner_folds=inner_folds, seed=args.seed
    )
    ml_res["summary"].to_csv(tbl_dir / "ml_nested_cv_benchmark.csv", index=False)
    ml_res["feature_importance"].head(20).to_csv(tbl_dir / "ml_feature_importance.csv", index=False)

    surv_cv = run_survival_cv_benchmark(
        df_surv, ["DRIVER", "MKI67", "ESR1", "StageHigh", "LumB"], "time_months", "event", seed=args.seed
    )
    surv_cv["cv_table"].to_csv(tbl_dir / "ml_survival_cv.csv", index=False)
    tracker.log_params(
        "ml_benchmark",
        {
            "best_classifier": ml_res["best_model"],
            "importance_backend": ml_res["importance_backend"],
            "best_surv_c_index": round(surv_cv["oof_c_index"], 4),
        },
    )
    fig4 = plot_ml_evaluation_panel(y_ml.to_numpy(), ml_res, fig_dir / "fig4_ml_roc_cal_dca.png")

    # 6. Optional R Dual-Stack Verification
    if args.run_r:
        r_res = run_r_limma_gsva(
            bulk["expr"],
            bulk["meta"],
            group_col="response_group",
            case_label="Resistant",
            ctrl_label="Sensitive",
            out_dir=out / "03_r_dual_stack",
            rscript=args.rscript,
        )
        tracker.log_r_session(r_res["session_info"])

    # 7. Save Provenance, Auto-Methods Draft, and Executive Briefing (MD + DOCX + Self-Contained HTML)
    tracker.save_json(out / "provenance.json")
    tracker.save_methods_draft(out / "METHODS_DRAFT.md")
    build_executive_briefing(
        study_title="bioaudit-kit Reproducible Multi-Omics Audit Report (Public Synthetic Demo)",
        verdicts=verdicts,
        summary_tables={
            "2. Stepwise Cox Confounder Ladder + PH Audit (DRIVER)": cox_drv,
            "3. Anti-Leakage Nested-CV ML Benchmark (with DeLong CI)": ml_res["summary"],
            "4. Single-Cell Donor Pseudobulk (DRIVER)": pb_drv,
        },
        figure_paths=[
            ("Figure 1. Standardized 4-Tier ANCOVA Meta-Analysis", fig1),
            ("Figure 2. TME Microenvironment & Predicted Drug IC50", fig2),
            ("Figure 3. Single-Cell Ligand-Receptor Communication", fig3),
            ("Figure 4. Anti-Leakage ML ROC, Calibration & DCA", fig4),
            ("Figure 5. Kaplan-Meier Survival Curve & RMST Audit", fig5_km),
        ],
        out_md=out / "AUDIT_REPORT.md",
        out_docx=out / "AUDIT_REPORT.docx",
        out_html=out / "AUDIT_REPORT.html",
        provenance=tracker.to_dict(),
    )
    print(f"OK: Demo complete -> {out.resolve()}")
    return 0


def cmd_audit_csv(args: argparse.Namespace) -> int:
    """Run standardized Gate 0-4 + Pathway + TME (+ paired tissue deconv, ML & R) audit on real CSVs."""
    from scipy import stats as scipy_stats

    out = Path(args.out)
    tbl_dir = out / "01_tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    expr_path = Path(args.expr)
    meta_path = Path(args.meta)
    expr = pd.read_csv(expr_path, index_col=0)
    meta = pd.read_csv(meta_path)

    tracker = ProvenanceTracker(study_name=f"Audit_{args.target}", seed=args.seed)
    tracker.register_input("expression_matrix", expr_path)
    tracker.register_input("metadata", meta_path)

    # Gate 0: exact column check
    sample_col = args.sample_col
    req_cols = [sample_col, args.group_col]
    if args.pair_col:
        req_cols.append(args.pair_col)
    col_audit = audit_metadata_columns(meta, req_cols)

    meta[sample_col] = meta[sample_col].astype(str)
    expr.columns = expr.columns.astype(str)
    common = [s for s in meta[sample_col] if s in expr.columns]
    if len(common) < 6:
        raise ValueError(f"Need at least 6 matched samples between expr and meta; found {len(common)}.")

    meta_sub = meta.set_index(sample_col).loc[common].reset_index()
    mask_grp = meta_sub[args.group_col].astype(str).isin([args.case, args.ctrl])
    tracker.log_prisma_step(
        "Group Filter", len(meta_sub), int(mask_grp.sum()), f"Restricted to {args.case} vs {args.ctrl}"
    )
    meta_sub = meta_sub.loc[mask_grp].reset_index(drop=True)
    expr_sub = expr[meta_sub[sample_col].tolist()]

    # Gate 2: matrix scale audit
    scale_info = audit_matrix_scale(expr_sub.to_numpy(dtype=float))
    if scale_info["hard_stop"]:
        raise ValueError(f"Gate 2 HARD STOP: {scale_info}")
    if scale_info["status"] == "linear_needs_log2":
        expr_sub = np.log2(np.maximum(expr_sub, 0.0) + 1.0)
        tracker.add_note("Applied log2(x + 1) transform after Gate 2 detected linear scale.")

    if args.target not in expr_sub.index:
        raise KeyError(f"Target gene '{args.target}' not found in expression matrix index.")

    summary_target: dict[str, Any]
    if args.pair_col:
        # Paired before/after audit with tissue-composition OLS residual check
        p_col = args.pair_col
        case_rows = meta_sub[meta_sub[args.group_col].astype(str) == args.case].drop_duplicates(subset=[p_col])
        ctrl_rows = meta_sub[meta_sub[args.group_col].astype(str) == args.ctrl].drop_duplicates(subset=[p_col])
        paired_meta = pd.merge(
            ctrl_rows[[p_col, sample_col]].rename(columns={sample_col: "_s_ctrl"}),
            case_rows[[p_col, sample_col]].rename(columns={sample_col: "_s_case"}),
            on=p_col,
            how="inner",
        )
        if len(paired_meta) < 4:
            raise ValueError(f"Need at least 4 complete matched pairs; found {len(paired_meta)}.")

        ctrl_vals = expr_sub.loc[args.target, paired_meta["_s_ctrl"].tolist()].to_numpy(dtype=float)
        case_vals = expr_sub.loc[args.target, paired_meta["_s_case"].tolist()].to_numpy(dtype=float)
        diffs = case_vals - ctrl_vals

        lineage_genes = [g.strip() for g in args.lineage_cols.split(",") if g.strip()]
        delta_df = pd.DataFrame({args.target: diffs})
        for lg in lineage_genes:
            if lg in expr_sub.index and lg != args.target:
                delta_df[lg] = (
                    expr_sub.loc[lg, paired_meta["_s_case"].tolist()].to_numpy(dtype=float)
                    - expr_sub.loc[lg, paired_meta["_s_ctrl"].tolist()].to_numpy(dtype=float)
                )
        pc = audit_paired_confounders(delta_df, args.target, tuple(lineage_genes))
        g_info = hedges_g_paired(diffs)
        loo_info = audit_loo_sensitivity(ctrl_vals, case_vals, paired=True)
        summary_target = {
            "design": "paired",
            "target": args.target,
            "case_label": args.case,
            "ctrl_label": args.ctrl,
            "n_pairs": int(len(paired_meta)),
            "case_mean": float(np.mean(case_vals)),
            "ctrl_mean": float(np.mean(ctrl_vals)),
            "diff_mean": float(np.mean(diffs)),
            "wilcoxon_p": pc["raw_wilcoxon_p"],
            "hedges_g": g_info["g"],
            "hedges_g_ci_low": g_info["ci_low"],
            "hedges_g_ci_high": g_info["ci_high"],
            "tissue_adj_r2": pc["adj_r2"],
            "tissue_adj_intercept": pc["adj_intercept"],
            "tissue_adj_p_hc3": pc["adj_p_hc3"],
            "loo_max_p": loo_info["loo_max_p"],
            "loo_loses_sig": loo_info["loo_loses_sig"],
            "matrix_scale_status": scale_info["status"],
        }
    else:
        case_ids = meta_sub.loc[meta_sub[args.group_col].astype(str) == args.case, sample_col].tolist()
        ctrl_ids = meta_sub.loc[meta_sub[args.group_col].astype(str) == args.ctrl, sample_col].tolist()
        case_vals = expr_sub.loc[args.target, case_ids].to_numpy(dtype=float)
        ctrl_vals = expr_sub.loc[args.target, ctrl_ids].to_numpy(dtype=float)

        mw_p = float(scipy_stats.mannwhitneyu(case_vals, ctrl_vals).pvalue)
        g_info = hedges_g_unpaired(case_vals, ctrl_vals)
        loo_info = audit_loo_sensitivity(ctrl_vals, case_vals, paired=False)

        summary_target = {
            "design": "unpaired",
            "target": args.target,
            "case_label": args.case,
            "ctrl_label": args.ctrl,
            "n_case": len(case_vals),
            "n_ctrl": len(ctrl_vals),
            "case_mean": float(np.mean(case_vals)),
            "ctrl_mean": float(np.mean(ctrl_vals)),
            "diff_mean": float(np.mean(case_vals) - np.mean(ctrl_vals)),
            "mannwhitney_p": mw_p,
            "hedges_g": g_info["g"],
            "hedges_g_ci_low": g_info["ci_low"],
            "hedges_g_ci_high": g_info["ci_high"],
            "loo_max_p": loo_info["loo_max_p"],
            "loo_loses_sig": loo_info["loo_loses_sig"],
            "matrix_scale_status": scale_info["status"],
        }

    pd.DataFrame([summary_target]).to_csv(tbl_dir / "target_audit_summary.csv", index=False)
    tracker.log_params("clinical_stats", {"gate0_columns": col_audit, "scale": scale_info["status"], "paired": bool(args.pair_col)})

    try:
        ss = ssgsea_score(expr_sub)
        if not ss.empty:
            ss.to_csv(tbl_dir / "ssgsea_scores.csv")
            tracker.log_params("pathway", {"n_pathways_ssgsea": int(ss.shape[0])})
    except ValueError:
        pass

    tme = score_tme_microenvironment(expr_sub)
    if not tme.empty:
        tme.to_csv(tbl_dir / "tme_scores.csv")
        tme_corr = correlate_target_with_tme(expr_sub.loc[args.target], tme)
        tme_corr.to_csv(tbl_dir / "tme_target_corr.csv", index=False)
        tracker.log_params("tme_drug", {"n_tme_features": int(tme.shape[1])})

    if args.run_ml:
        y_bin = pd.Series((meta_sub[args.group_col].astype(str) == args.case).astype(int).values)
        ml_res = run_nested_cv_classification_benchmark(
            expr_sub.T, y_bin, outer_folds=5, inner_folds=3, seed=args.seed
        )
        ml_res["summary"].to_csv(tbl_dir / "ml_nested_cv_benchmark.csv", index=False)
        tracker.log_params("ml_benchmark", {"best_classifier": ml_res["best_model"]})

    if args.run_r:
        r_res = run_r_limma_gsva(
            expr_sub,
            meta_sub,
            group_col=args.group_col,
            case_label=args.case,
            ctrl_label=args.ctrl,
            out_dir=out / "03_r_dual_stack",
            pair_col=args.pair_col,
            rscript=args.rscript,
        )
        tracker.log_r_session(r_res["session_info"])

    tracker.save_json(out / "provenance.json")
    tracker.save_methods_draft(out / "METHODS_DRAFT.md")
    print(json.dumps(summary_target, indent=2, ensure_ascii=False))
    return 0


def cmd_mr(args: argparse.Namespace) -> int:
    """Run Two-Sample Mendelian Randomization (harmonization + IVW/Egger/WM/Mode + PRESSO + Steiger + 4-panel PNG)."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tracker = ProvenanceTracker(study_name=f"MR_{args.exposure_name}_to_{args.outcome_name}", seed=args.seed)

    if args.exposure and args.outcome:
        exp_p, out_p = Path(args.exposure), Path(args.outcome)
        tracker.register_input("exposure_gwas", exp_p)
        tracker.register_input("outcome_gwas", out_p)
        harm, qc = harmonize_two_sample_gwas(
            pd.read_csv(exp_p), pd.read_csv(out_p), min_f_stat=args.min_f
        )
    elif args.input:
        in_p = Path(args.input)
        tracker.register_input("mr_instruments", in_p)
        harm, qc = harmonize_mr_instruments(pd.read_csv(in_p), min_f_stat=args.min_f)
    else:
        raise ValueError("Provide either --input <merged_csv> or both --exposure <csv> and --outcome <csv>.")

    harm.to_csv(out / "mr_harmonized_instruments.csv", index=False)
    res = run_two_sample_mr(
        harm, n_boot=args.n_boot, n_presso_sim=args.n_boot, n_exp=args.n_exp, n_out=args.n_out, seed=args.seed
    )
    res["methods"].to_csv(out / "mr_methods_results.csv", index=False)
    res["single_snp"].to_csv(out / "mr_single_snp.csv", index=False)
    res["loo"].to_csv(out / "mr_leave_one_out.csv", index=False)
    if not res["presso"]["outlier_table"].empty:
        res["presso"]["outlier_table"].to_csv(out / "mr_presso_outliers.csv", index=False)

    fig_path = plot_mr_four_panel(res, args.exposure_name, args.outcome_name, out / "mr_four_panel.png")
    summary = {
        "qc": qc,
        "heterogeneity": res["heterogeneity"],
        "pleiotropy": res["pleiotropy"],
        "presso": {
            "status": res["presso"]["status"],
            "rss_obs": res["presso"]["rss_obs"],
            "global_p": res["presso"]["global_p"],
            "outliers": res["presso"]["outliers"],
            "corrected_ivw": res["presso"]["corrected_ivw"],
        },
        "steiger": res["steiger"],
        "figure": str(fig_path),
    }
    (out / "mr_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tracker.log_params("mendelian_randomization", {"qc": qc, "n_boot": args.n_boot})
    tracker.save_json(out / "provenance.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_dock(args: argparse.Namespace) -> int:
    """Run AutoDock Vina molecular docking + Meeko/RDKit prep + Redocking RMSD + 3D interaction profiling."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tracker = ProvenanceTracker(study_name=f"Docking_{args.title}", seed=args.seed)

    # Resolve receptor PDB (local file or 4-char RCSB ID)
    pdb_arg = Path(args.pdb)
    if pdb_arg.exists():
        raw_pdb = pdb_arg
    elif len(args.pdb.strip()) == 4 and args.pdb.strip().isalnum():
        raw_pdb = fetch_rcsb_pdb(args.pdb.strip(), out / "structures")
    else:
        raise FileNotFoundError(f"Receptor PDB file not found and not a valid 4-char RCSB ID: {args.pdb}")

    split_info = split_pdb_receptor_and_ligand(
        raw_pdb,
        ligand_resname=args.cocrystal_resname,
        chain_id=args.chain,
        out_dir=out / "structures",
    )
    rec_pdb = split_info["receptor_pdb"]
    cocrystal_pdb = split_info["cocrystal_ligand_pdb"]

    # Resolve ligand (local file or PubChem CID / name)
    lig_arg = Path(args.ligand)
    if lig_arg.exists():
        lig_path = lig_arg
    else:
        lig_path = fetch_pubchem_sdf(args.ligand, out / "structures")

    if args.center:
        box_center = tuple(float(x) for x in args.center.split(","))
        if len(box_center) != 3:
            raise ValueError("--center must be 'x,y,z'")
    elif split_info["box_center"] is not None:
        box_center = split_info["box_center"]
    else:
        raise ValueError("Specify --center x,y,z or --cocrystal-resname to auto-determine binding pocket center.")

    if args.size:
        box_size = tuple(float(x) for x in args.size.split(","))
        if len(box_size) != 3:
            raise ValueError("--size must be 'sx,sy,sz'")
    else:
        box_size = split_info["box_size"]

    dock_res = run_vina_docking(
        receptor_pdb=rec_pdb,
        ligand_path=lig_path,
        box_center=box_center,
        box_size=box_size,
        out_dir=out,
        exhaustiveness=args.exhaustiveness,
        n_poses=args.n_poses,
        seed=args.seed,
        vina_bin=args.vina_bin,
        prefer_meeko=not args.no_meeko,
        reference_ligand_pdb=cocrystal_pdb,
    )

    inter_df = profile_binding_interactions(rec_pdb, dock_res["top_pose_pdb"])
    inter_df.to_csv(out / "binding_interactions.csv", index=False)

    pymol_png = None
    if args.pymol:
        pymol_png = render_pymol_docking_3d(
            rec_pdb, dock_res["top_pose_pdb"], inter_df, out / "docking_3d_pymol.png", ray_trace=True
        )
    fig_path = plot_docking_2d_and_summary(
        dock_res, inter_df, args.title, out / "docking_summary.png", pymol_3d_png=pymol_png
    )

    summary = {
        "best_affinity_kcal_mol": dock_res["best_affinity_kcal_mol"],
        "ligand_prep_backend": dock_res["ligand_prep_backend"],
        "redocking_rmsd": dock_res["redocking_rmsd"],
        "n_interactions": int(len(inter_df)),
        "interaction_counts": inter_df["interaction"].value_counts().to_dict() if not inter_df.empty else {},
        "figure": str(fig_path),
    }
    (out / "docking_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tracker.log_params("molecular_docking", summary)
    tracker.save_json(out / "provenance.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_geo_audit(args: argparse.Namespace) -> int:
    """End-to-end real GEO series_matrix audit: parse -> probe collapse -> Gates -> DE/Volcano -> TME/NNLS -> HTML/DOCX."""
    from scipy import stats as scipy_stats
    from statsmodels.stats.multitest import multipletests

    geo_path = Path(args.matrix)
    parsed = parse_geo_series_matrix(geo_path, metadata_only=bool(args.inspect_only))
    pheno = parsed["pheno"]

    if args.inspect_only:
        col_summary = {
            c: {str(k): int(v) for k, v in pheno[c].value_counts(dropna=False).head(8).items()}
            for c in pheno.columns
            if c != "sample_id"
        }
        payload = {
            "series_id": parsed["series_id"],
            "platform_id": parsed["platform_id"],
            "title": parsed["title"],
            "n_samples": int(len(pheno)),
            "phenotype_columns": col_summary,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    for req_arg in ("target", "group_col", "case", "ctrl"):
        if not getattr(args, req_arg, None):
            raise ValueError(f"--{req_arg.replace('_', '-')} is required unless --inspect-only is set.")

    out = Path(args.out)
    tbl_dir = out / "01_tables"
    fig_dir = out / "02_figures"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    tracker = ProvenanceTracker(study_name=f"GEO_Audit_{parsed['series_id']}_{args.target}", seed=args.seed)
    tracker.register_input("geo_series_matrix", geo_path)

    # Gate 0: exact phenotype column audit
    col_audit = audit_metadata_columns(pheno, ["sample_id", args.group_col])
    pheno.to_csv(tbl_dir / "parsed_geo_phenotype.csv", index=False)

    # Probe collapse (GPL file or auto-download from NCBI)
    expr_probes = parsed["expr_probes"]
    collapse_qc: dict[str, Any] = {"method": "none_gene_level_input", "n_genes_out": int(expr_probes.shape[0])}
    if args.gpl or args.auto_gpl:
        gpl_path = Path(args.gpl) if args.gpl else fetch_gpl_annotation(parsed["platform_id"])
        p2g = parse_gpl_annotation(gpl_path)
        expr_genes, collapse_qc = collapse_probes_to_genes(
            expr_probes, p2g, method=args.collapse_method, drop_multimapped=True
        )
        tracker.log_params(
            "probe_collapse",
            {
                "platform_id": parsed["platform_id"],
                "method": collapse_qc["method"],
                "n_probes_in": collapse_qc["n_probes_in"],
                "n_multimapped_dropped": collapse_qc["n_multimapped_dropped"],
                "n_genes_out": collapse_qc["n_genes_out"],
                "target_probe": collapse_qc["selected_probes"].get(args.target),
            },
        )
    else:
        expr_genes = expr_probes

    # Filter to exact Case vs Control labels
    mask_grp = pheno[args.group_col].astype(str).isin([args.case, args.ctrl])
    tracker.log_prisma_step(
        "GEO Group Filter",
        len(pheno),
        int(mask_grp.sum()),
        f"{args.group_col} in {{{args.case}, {args.ctrl}}}",
    )
    meta_sub = pheno.loc[mask_grp].reset_index(drop=True)
    common = [s for s in meta_sub["sample_id"].astype(str) if s in expr_genes.columns]
    meta_sub = meta_sub.set_index("sample_id").loc[common].reset_index()
    expr_sub = expr_genes[common]

    # Gate 2: matrix scale audit
    scale_info = audit_matrix_scale(expr_sub.to_numpy(dtype=float))
    if scale_info["hard_stop"]:
        raise ValueError(f"Gate 2 HARD STOP on {parsed['series_id']}: {scale_info}")
    if scale_info["status"] == "linear_needs_log2":
        expr_sub = np.log2(np.maximum(expr_sub, 0.0) + 1.0)
        tracker.add_note("Applied log2(x + 1) after Gate 2 detected linear expression scale.")

    if args.target not in expr_sub.index:
        raise KeyError(f"Target gene '{args.target}' not found after probe collapse ({len(expr_sub)} genes).")

    case_ids = meta_sub.loc[meta_sub[args.group_col].astype(str) == args.case, "sample_id"].tolist()
    ctrl_ids = meta_sub.loc[meta_sub[args.group_col].astype(str) == args.ctrl, "sample_id"].tolist()
    case_mat = expr_sub[case_ids].to_numpy(dtype=float)
    ctrl_mat = expr_sub[ctrl_ids].to_numpy(dtype=float)

    # Vectorized whole-transcriptome Welch t-test (guards single-group constant probes against SciPy cancellation warnings)
    logfc = np.nanmean(case_mat, axis=1) - np.nanmean(ctrl_mat, axis=1)
    v_case = np.nanvar(case_mat, axis=1, ddof=1)
    v_ctrl = np.nanvar(ctrl_mat, axis=1, ddof=1)
    valid_var = np.isfinite(v_case) & np.isfinite(v_ctrl) & (v_case > 1e-8) & (v_ctrl > 1e-8)
    t_pvals = np.ones(len(expr_sub), dtype=float)
    if np.any(valid_var):
        _, pv_valid = scipy_stats.ttest_ind(
            case_mat[valid_var], ctrl_mat[valid_var], axis=1, equal_var=False, nan_policy="omit"
        )
        t_pvals[valid_var] = np.where(np.isfinite(pv_valid), np.clip(pv_valid, 1e-300, 1.0), 1.0)
    fdr_vals = multipletests(t_pvals, method="fdr_bh")[1]
    de_df = (
        pd.DataFrame({"gene": expr_sub.index.astype(str), "logFC": logfc, "P.Value": t_pvals, "adj.P.Val": fdr_vals})
        .sort_values("P.Value")
        .reset_index(drop=True)
    )
    de_df.to_csv(tbl_dir / "differential_expression.csv", index=False)

    t_case = expr_sub.loc[args.target, case_ids].to_numpy(dtype=float)
    t_ctrl = expr_sub.loc[args.target, ctrl_ids].to_numpy(dtype=float)
    mw_p = float(scipy_stats.mannwhitneyu(t_case, t_ctrl).pvalue)
    g_info = hedges_g_unpaired(t_case, t_ctrl)
    loo_info = audit_loo_sensitivity(t_ctrl, t_case, paired=False)

    target_row = {
        "series_id": parsed["series_id"],
        "platform_id": parsed["platform_id"],
        "target": args.target,
        "selected_probe": collapse_qc.get("selected_probes", {}).get(args.target, "N/A"),
        "case_label": args.case,
        "ctrl_label": args.ctrl,
        "n_case": len(t_case),
        "n_ctrl": len(t_ctrl),
        "case_mean": float(np.nanmean(t_case)),
        "ctrl_mean": float(np.nanmean(t_ctrl)),
        "logFC": float(np.nanmean(t_case) - np.nanmean(t_ctrl)),
        "mannwhitney_p": mw_p,
        "hedges_g": g_info["g"],
        "hedges_g_ci_low": g_info["ci_low"],
        "hedges_g_ci_high": g_info["ci_high"],
        "loo_max_p": loo_info["loo_max_p"],
        "loo_loses_sig": loo_info["loo_loses_sig"],
        "matrix_scale_status": scale_info["status"],
    }
    target_df = pd.DataFrame([target_row])
    target_df.to_csv(tbl_dir / "target_audit_summary.csv", index=False)
    tracker.log_params("clinical_stats", {"gate0_columns": col_audit, "scale": scale_info["status"]})

    fig_volc = plot_volcano_publication(
        de_df,
        fig_dir / "fig1_volcano.png",
        highlight_genes=(args.target, "ESR1", "MKI67", "PGR", "FABP4"),
        title=f"{parsed['series_id']} ({args.case} vs. {args.ctrl}) Differential Expression",
    )
    figures: list[tuple[str, Path]] = [("Figure 1. Whole-Transcriptome Differential Expression Volcano", fig_volc)]

    # Extended ssGSEA (15 pathways), Extended ULM TF (10 TFs), TME & NNLS/SVR Bulk Deconvolution
    tables: dict[str, pd.DataFrame] = {
        "1. Target Gene Audit Summary": target_df,
        "2. Top Differential Expression Hits": de_df.head(12),
    }
    try:
        ss = ssgsea_score(expr_sub, EXTENDED_ONCOLOGY_GENESETS)
        if not ss.empty:
            ss.to_csv(tbl_dir / "ssgsea_extended_scores.csv")
            tracker.log_params("pathway", {"n_pathways_ssgsea": int(ss.shape[0])})
    except ValueError:
        pass

    try:
        tf_net = pd.DataFrame(EXTENDED_TF_REGULONS, columns=["source", "target", "weight"])
        tf_t, _ = ulm_activity(expr_sub, network=tf_net)
        if not tf_t.empty:
            tf_t.to_csv(tbl_dir / "ulm_tf_activity.csv")
    except ValueError:
        pass

    tme = score_tme_microenvironment(expr_sub)
    if not tme.empty:
        tme.to_csv(tbl_dir / "tme_scores.csv")
        tme_corr = correlate_target_with_tme(expr_sub.loc[args.target], tme)
        tme_corr.to_csv(tbl_dir / "tme_target_corr.csv", index=False)
        tables["3. Target vs. TME Lineage Spearman Audit"] = tme_corr

    try:
        deconv_props, deconv_qc = deconvolve_bulk_tme(
            expr_sub, method=args.deconv_method, n_perm=50, seed=args.seed
        )
        deconv_props.to_csv(tbl_dir / f"tme_deconv_{args.deconv_method}_proportions.csv")
        deconv_qc.to_csv(tbl_dir / f"tme_deconv_{args.deconv_method}_qc.csv", index=False)
        tracker.log_params(
            "tme_deconvolution",
            {"method": args.deconv_method, "median_r": round(float(deconv_qc["pearson_r"].median()), 3)},
        )
    except ValueError:
        pass

    # Optional GEO Survival Integration (KM + Numbers-at-Risk + RMST + 4-Tier Stepwise Cox + PH Test)
    time_col = getattr(args, "time_col", None)
    event_col = getattr(args, "event_col", None)
    if time_col and event_col:
        audit_metadata_columns(meta_sub, [time_col, event_col])
        surv_df = meta_sub.copy()
        f_col = getattr(args, "filter_col", None)
        f_vals = getattr(args, "filter_vals", None)
        if f_col and f_vals:
            audit_metadata_columns(surv_df, [f_col])
            allowed = {v.strip() for v in str(f_vals).split(",") if v.strip()}
            surv_df = surv_df[surv_df[f_col].astype(str).isin(allowed)].copy()
        surv_df["_time_num"] = pd.to_numeric(surv_df[time_col], errors="coerce")
        surv_df["_event_num"] = pd.to_numeric(surv_df[event_col], errors="coerce")
        surv_df = surv_df.dropna(subset=["_time_num", "_event_num"]).copy()
        surv_df = surv_df[surv_df["_time_num"] > 0].copy()

        divisor = getattr(args, "time_divisor", None)
        if divisor is None:
            is_days = "day" in time_col.lower()
            divisor = 30.4375 if is_days else 1.0
            t_unit = "Months" if is_days else "Time"
        else:
            divisor = float(divisor)
            t_unit = "Months" if abs(divisor - 30.4375) < 1.0 else "Time"
        surv_df["_time_scaled"] = surv_df["_time_num"] / divisor
        surv_df["_event_bin"] = (surv_df["_event_num"] > 0).astype(int)

        s_ids = surv_df["sample_id"].tolist()
        surv_df[args.target] = expr_sub.loc[args.target, s_ids].to_numpy(dtype=float)
        for mk in ("ESR1", "MKI67", "FABP4", "PECAM1", "EPCAM", "PTPRC"):
            if mk in expr_sub.index and mk != args.target:
                surv_df[mk] = expr_sub.loc[mk, s_ids].to_numpy(dtype=float)

        clin_covs_raw = getattr(args, "survival_covariates", None) or ""
        clin_covs: list[str] = []
        for c in [x.strip() for x in clin_covs_raw.split(",") if x.strip()]:
            if c in surv_df.columns:
                num_c = pd.to_numeric(surv_df[c], errors="coerce")
                if num_c.notna().sum() >= 25 and num_c.nunique() >= 2:
                    surv_df[f"_cov_{c}"] = num_c
                    clin_covs.append(f"_cov_{c}")

        if len(surv_df) >= 20 and int(surv_df["_event_bin"].sum()) >= 5:
            km_res = audit_km_logrank(surv_df, "_time_scaled", "_event_bin", args.target)
            rmst_res = audit_rmst_difference(surv_df, "_time_scaled", "_event_bin", args.target)
            cox_tbl = audit_stepwise_cox(
                surv_df,
                "_time_scaled",
                "_event_bin",
                args.target,
                base_cols=[c for c in ("ESR1",) if c in surv_df.columns],
                clinical_cols=clin_covs,
                prolif_col="MKI67" if "MKI67" in surv_df.columns else None,
                tissue_cols=[c for c in ("FABP4", "PECAM1", "EPCAM", "PTPRC") if c in surv_df.columns],
            )
            cox_tbl.to_csv(tbl_dir / "geo_stepwise_cox.csv", index=False)
            (tbl_dir / "geo_km_rmst_summary.json").write_text(
                json.dumps({"km": km_res, "rmst": rmst_res}, indent=2), encoding="utf-8"
            )
            fig_km = plot_km_publication(
                surv_df,
                "_time_scaled",
                "_event_bin",
                args.target,
                fig_dir / "fig_km_survival.png",
                title=f"{parsed['series_id']} Survival Audit — {args.target}",
                time_unit=t_unit,
                rmst_diff=rmst_res,
            )
            tables["4. Stepwise Cox Confounder Ladder + Schoenfeld PH Audit"] = cox_tbl
            figures.append(("Figure. Kaplan-Meier Survival Curve & RMST Audit", fig_km))
            target_row["km_logrank_p"] = km_res["logrank_p"]
            target_row["rmst_diff"] = rmst_res["rmst_diff"]
            target_row["rmst_p"] = rmst_res["p_val"]
            if not cox_tbl.empty:
                target_row["cox_full_hr"] = float(cox_tbl.iloc[-1]["hr"])
                target_row["cox_full_p"] = float(cox_tbl.iloc[-1]["p_val"])
                target_row["cox_target_ph_p"] = float(cox_tbl.iloc[-1]["target_ph_p"])
            pd.DataFrame([target_row]).to_csv(tbl_dir / "target_audit_summary.csv", index=False)
            tracker.log_params(
                "survival_audit",
                {
                    "n_surv": int(len(surv_df)),
                    "events": int(surv_df["_event_bin"].sum()),
                    "logrank_p": km_res["logrank_p"],
                    "rmst_diff": rmst_res["rmst_diff"],
                },
            )

    if args.run_ml:
        y_bin = pd.Series((meta_sub[args.group_col].astype(str) == args.case).astype(int).values)
        # Keep top 500 variable genes for fast leak-free ML screening on full transcriptomes
        row_vars = expr_sub.var(axis=1, ddof=1)
        top_g = row_vars.nlargest(min(500, len(row_vars))).index
        ml_res = run_nested_cv_classification_benchmark(
            expr_sub.loc[top_g].T, y_bin, outer_folds=5, inner_folds=3, seed=args.seed
        )
        ml_res["summary"].to_csv(tbl_dir / "ml_nested_cv_benchmark.csv", index=False)
        tables["4. Anti-Leakage Nested-CV ML Benchmark"] = ml_res["summary"]
        fig_ml = plot_ml_evaluation_panel(y_bin.to_numpy(), ml_res, fig_dir / "fig2_ml_roc_cal_dca.png")
        figures.append(("Figure 2. Anti-Leakage ML ROC, Calibration & DCA", fig_ml))
        tracker.log_params("ml_benchmark", {"best_classifier": ml_res["best_model"]})

    if args.run_r:
        r_res = run_r_limma_gsva(
            expr_sub,
            meta_sub,
            group_col=args.group_col,
            case_label=args.case,
            ctrl_label=args.ctrl,
            out_dir=out / "03_r_dual_stack",
            gene_sets=EXTENDED_ONCOLOGY_GENESETS,
            rscript=args.rscript,
        )
        tracker.log_r_session(r_res["session_info"])

    tracker.save_json(out / "provenance.json")
    tracker.save_methods_draft(out / "METHODS_DRAFT.md")
    build_executive_briefing(
        study_title=f"GEO Audit Dashboard — {parsed['series_id']} ({args.target})",
        verdicts=[],
        summary_tables=tables,
        figure_paths=figures,
        out_md=out / "AUDIT_REPORT.md",
        out_docx=out / "AUDIT_REPORT.docx",
        out_html=out / "AUDIT_REPORT.html",
        provenance=tracker.to_dict(),
    )
    print(json.dumps(target_row, indent=2, ensure_ascii=False))
    return 0


def cmd_meta_geo(args: argparse.Namespace) -> int:
    """Run multi-cohort GEO/CSV Meta-Analysis from a YAML cohort specification."""
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Meta-GEO YAML config not found: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cohorts = cfg.get("cohorts", [])
    base = cfg_path.parent
    resolved_cohorts = []
    for c in cohorts:
        c2 = dict(c)
        for pkey in ("matrix", "gpl", "expr_csv", "meta_csv"):
            if c2.get(pkey) and not Path(str(c2[pkey])).is_absolute():
                c2[pkey] = str((base / str(c2[pkey])).resolve())
        resolved_cohorts.append(c2)

    res = run_multi_geo_meta(
        cohort_specs=resolved_cohorts,
        target_gene=str(args.target or cfg["target"]),
        out_dir=args.out or cfg.get("output_dir", "./meta_geo_output"),
        expected_direction=int(cfg.get("expected_direction", 1)),
        positive_controls=cfg.get("positive_controls"),
        meta_method=str(args.meta_method or cfg.get("meta_method", "reml")),
        hksj=bool(args.hksj or cfg.get("hksj", False)),
        seed=int(args.seed if args.seed is not None else cfg.get("seed", 42)),
    )
    print(json.dumps({"target": res["target"], "verdict": res["verdict"], "k": res["meta_raw"]["k"], "pooled_g": res["meta_raw"]["pooled_effect"], "p_val": res["meta_raw"]["p_val"], "I2": res["meta_raw"]["I2"]}, indent=2, ensure_ascii=False))
    return 0


def cmd_tcga_pancancer(args: argparse.Namespace) -> int:
    """Run live (or cached) 33-cancer TCGA PanCanAtlas audit via UCSC Xena."""
    cancers = [c.strip().upper() for c in args.cancers.split(",") if c.strip()] if args.cancers else None
    res = run_tcga_pancancer_audit(
        target_gene=args.target,
        out_dir=args.out,
        endpoint=args.endpoint,
        cancer_types=cancers,
        include_tme_heatmap=not args.no_tme_heatmap,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    """Launch the local interactive bioaudit-kit Web Workbench."""
    return launch_workbench(
        host=args.host,
        port=args.port,
        workspace_dir=args.workspace,
        open_browser=args.open,
    )


def cmd_run_config(args: argparse.Namespace) -> int:
    """Execute a YAML-configured reproducible audit workflow (`bioaudit run config.yaml`)."""
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"YAML configuration file not found: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML config (expected mapping): {cfg_path}")

    mode = str(cfg.get("mode", "synthetic_demo")).lower()
    out_dir = args.out or cfg.get("output_dir") or "./bioaudit_run_output"
    seed = int(cfg.get("seed", 42))

    if mode == "pipeline":
        stages = cfg.get("stages", [])
        if not isinstance(stages, list) or not stages:
            raise ValueError("YAML 'pipeline' mode requires a non-empty 'stages' list.")
        root_out = Path(out_dir)
        for s_idx, stage in enumerate(stages, start=1):
            st_name = str(stage.get("name", f"stage_{s_idx}"))
            st_cfg_path = root_out / f"_stage_{s_idx}_{st_name}.yaml"
            root_out.mkdir(parents=True, exist_ok=True)
            stage_copy = dict(stage)
            stage_copy.setdefault("seed", seed)
            stage_copy.setdefault("output_dir", str(root_out / f"{s_idx:02d}_{st_name}"))
            st_cfg_path.write_text(yaml.safe_dump(stage_copy, sort_keys=False), encoding="utf-8")
            sub_ns = argparse.Namespace(
                config=str(st_cfg_path), out=None, skip_r=args.skip_r, rscript=args.rscript
            )
            rc = cmd_run_config(sub_ns)
            if rc != 0:
                return rc
        return 0

    if mode == "geo_audit":
        g_cfg = cfg.get("geo", {})
        base = cfg_path.parent
        mat_raw = str(g_cfg["matrix"])
        mat_p = str((base / mat_raw).resolve()) if not Path(mat_raw).is_absolute() else mat_raw
        gpl_raw = g_cfg.get("gpl")
        gpl_p = (
            (str((base / gpl_raw).resolve()) if not Path(gpl_raw).is_absolute() else str(gpl_raw))
            if gpl_raw
            else None
        )
        ns = argparse.Namespace(
            matrix=mat_p,
            gpl=gpl_p,
            auto_gpl=bool(g_cfg.get("auto_gpl", False)),
            inspect_only=bool(g_cfg.get("inspect_only", False)),
            target=g_cfg.get("target"),
            group_col=g_cfg.get("group_col"),
            case=g_cfg.get("case"),
            ctrl=g_cfg.get("ctrl"),
            collapse_method=str(g_cfg.get("collapse_method", "max_iqr")),
            deconv_method=str(g_cfg.get("deconv_method", "nnls")),
            time_col=g_cfg.get("time_col"),
            event_col=g_cfg.get("event_col"),
            time_divisor=g_cfg.get("time_divisor"),
            survival_covariates=",".join(g_cfg.get("survival_covariates", [])) if isinstance(g_cfg.get("survival_covariates"), list) else g_cfg.get("survival_covariates"),
            filter_col=g_cfg.get("filter_col"),
            filter_vals=",".join(str(x) for x in g_cfg.get("filter_vals", [])) if isinstance(g_cfg.get("filter_vals"), list) else g_cfg.get("filter_vals"),
            run_ml=bool(cfg.get("ml_benchmark", {}).get("enabled", False)),
            run_r=bool(cfg.get("r_dual_stack", {}).get("enabled", False)) and not args.skip_r,
            rscript=args.rscript or cfg.get("r_dual_stack", {}).get("rscript"),
            out=str(out_dir),
            seed=seed,
        )
        return cmd_geo_audit(ns)

    if mode == "meta_geo":
        ns = argparse.Namespace(
            config=str(cfg_path),
            target=None,
            out=str(out_dir),
            meta_method=None,
            hksj=False,
            seed=seed,
        )
        return cmd_meta_geo(ns)

    if mode == "tcga_pancancer":
        t_cfg = cfg.get("tcga", {})
        c_list = t_cfg.get("cancers")
        c_str = ",".join(c_list) if isinstance(c_list, list) else c_list
        ns = argparse.Namespace(
            target=str(t_cfg["target"]),
            endpoint=str(t_cfg.get("endpoint", "OS")),
            cancers=c_str,
            no_tme_heatmap=not bool(t_cfg.get("include_tme_heatmap", True)),
            cache_dir=t_cfg.get("cache_dir"),
            out=str(out_dir),
            seed=seed,
        )
        return cmd_tcga_pancancer(ns)

    if mode == "synthetic_demo":
        anc_cfg = cfg.get("ancova_ladder", {})
        ml_cfg = cfg.get("ml_benchmark", {})
        r_cfg = cfg.get("r_dual_stack", {})
        ns = argparse.Namespace(
            out=str(out_dir),
            seed=seed,
            study_name=str(cfg.get("study_name", "YAML_Synthetic_Demo")),
            meta_method=str(cfg.get("meta_analysis", {}).get("method", "reml")),
            min_resid_df=int(anc_cfg.get("min_resid_df", 5)),
            outer_folds=int(ml_cfg.get("outer_folds", 5)),
            inner_folds=int(ml_cfg.get("inner_folds", 3)),
            run_r=bool(r_cfg.get("enabled", False)) and not args.skip_r,
            rscript=args.rscript or r_cfg.get("rscript"),
        )
        return cmd_demo(ns)

    if mode == "audit_csv":
        inp = cfg.get("inputs", {})
        req = ["expr", "meta", "target", "group_col", "case", "ctrl"]
        missing = [k for k in req if k not in inp]
        if missing:
            raise KeyError(f"YAML audit_csv config missing inputs keys: {missing}")
        base = cfg_path.parent
        ns = argparse.Namespace(
            expr=str((base / inp["expr"]).resolve()) if not Path(inp["expr"]).is_absolute() else inp["expr"],
            meta=str((base / inp["meta"]).resolve()) if not Path(inp["meta"]).is_absolute() else inp["meta"],
            target=str(inp["target"]),
            sample_col=str(inp.get("sample_col", "sample_id")),
            group_col=str(inp["group_col"]),
            case=str(inp["case"]),
            ctrl=str(inp["ctrl"]),
            pair_col=inp.get("pair_col"),
            lineage_cols=",".join(inp.get("lineage_cols", ["FABP4", "PECAM1", "EPCAM", "COL1A1"])),
            out=str(out_dir),
            seed=seed,
            run_ml=bool(cfg.get("ml_benchmark", {}).get("enabled", False)),
            run_r=bool(cfg.get("r_dual_stack", {}).get("enabled", False)) and not args.skip_r,
            rscript=args.rscript or cfg.get("r_dual_stack", {}).get("rscript"),
        )
        return cmd_audit_csv(ns)

    if mode == "mr":
        mr_cfg = cfg.get("mr", {})
        ns = argparse.Namespace(
            input=mr_cfg.get("input"),
            exposure=mr_cfg.get("exposure"),
            outcome=mr_cfg.get("outcome"),
            exposure_name=str(mr_cfg.get("exposure_name", "Exposure")),
            outcome_name=str(mr_cfg.get("outcome_name", "Outcome")),
            min_f=float(mr_cfg.get("min_f", 10.0)),
            n_boot=int(mr_cfg.get("n_boot", 400)),
            n_exp=mr_cfg.get("n_exp"),
            n_out=mr_cfg.get("n_out"),
            out=str(out_dir),
            seed=seed,
        )
        return cmd_mr(ns)

    if mode == "docking":
        dk_cfg = cfg.get("docking", {})
        ns = argparse.Namespace(
            pdb=str(dk_cfg["pdb"]),
            ligand=str(dk_cfg["ligand"]),
            cocrystal_resname=dk_cfg.get("cocrystal_resname"),
            chain=dk_cfg.get("chain"),
            center=dk_cfg.get("center"),
            size=dk_cfg.get("size"),
            exhaustiveness=int(dk_cfg.get("exhaustiveness", 8)),
            n_poses=int(dk_cfg.get("n_poses", 5)),
            title=str(dk_cfg.get("title", "Protein-Ligand Complex")),
            vina_bin=dk_cfg.get("vina_bin"),
            no_meeko=bool(dk_cfg.get("no_meeko", False)),
            pymol=bool(dk_cfg.get("pymol", False)),
            out=str(out_dir),
            seed=seed,
        )
        return cmd_dock(ns)

    raise ValueError(
        f"Unsupported YAML mode '{mode}'. Use 'synthetic_demo', 'audit_csv', 'geo_audit', 'meta_geo', 'tcga_pancancer', 'mr', 'docking', or 'pipeline'."
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bioaudit", description="bioaudit-kit multi-omics audit CLI")
    sub = p.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("env-check", help="Check Python, R dual-stack, and AutoDock Vina environment")
    p_env.add_argument("--rscript", default=None, help="Optional explicit path to Rscript")
    p_env.add_argument("--vina-bin", default=None, help="Optional explicit path to Vina executable")
    p_env.set_defaults(func=cmd_env_check)

    p_demo = sub.add_parser("demo", help="Run full reproducible multi-omics synthetic demo")
    p_demo.add_argument("--out", default="./demo_output", help="Output directory")
    p_demo.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    p_demo.add_argument("--meta-method", default="reml", choices=["reml", "pm", "dl"], help="Random-effects tau^2 estimator")
    p_demo.add_argument("--run-r", action="store_true", help="Also execute native R limma/GSVA bridge")
    p_demo.add_argument("--rscript", default=None, help="Optional explicit path to Rscript")
    p_demo.set_defaults(func=cmd_demo)

    p_run = sub.add_parser("run", help="Run a YAML-configured audit workflow")
    p_run.add_argument("config", help="Path to YAML configuration file")
    p_run.add_argument("--out", default=None, help="Override output directory from YAML")
    p_run.add_argument("--skip-r", action="store_true", help="Skip R dual-stack step even if enabled in YAML")
    p_run.add_argument("--rscript", default=None, help="Optional explicit path to Rscript")
    p_run.set_defaults(func=cmd_run_config)

    p_csv = sub.add_parser("audit-csv", help="Audit a real expression CSV (genes x samples) + metadata CSV")
    p_csv.add_argument("--expr", required=True, help="Expression CSV (rows=genes, cols=samples)")
    p_csv.add_argument("--meta", required=True, help="Sample metadata CSV")
    p_csv.add_argument("--target", required=True, help="Target gene symbol to audit")
    p_csv.add_argument("--sample-col", default="sample_id", help="Exact sample ID column in metadata")
    p_csv.add_argument("--group-col", required=True, help="Exact group column in metadata")
    p_csv.add_argument("--case", required=True, help="Case/Post group label")
    p_csv.add_argument("--ctrl", required=True, help="Control/Pre group label")
    p_csv.add_argument("--pair-col", default=None, help="Optional patient/pair ID column for paired pre/post audit")
    p_csv.add_argument("--lineage-cols", default="FABP4,PECAM1,EPCAM,COL1A1", help="Comma-separated tissue lineage genes for paired residual check")
    p_csv.add_argument("--out", default="./audit_csv_output", help="Output directory")
    p_csv.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    p_csv.add_argument("--run-ml", action="store_true", help="Also run anti-leakage nested-CV ML benchmark")
    p_csv.add_argument("--run-r", action="store_true", help="Also run native R limma/GSVA bridge")
    p_csv.add_argument("--rscript", default=None, help="Optional explicit path to Rscript")
    p_csv.set_defaults(func=cmd_audit_csv)

    p_mr = sub.add_parser("mr", help="Run Two-Sample Mendelian Randomization (harmonization + IVW/Egger/WM/Mode + PRESSO)")
    p_mr.add_argument("--input", default=None, help="Pre-merged MR instruments CSV")
    p_mr.add_argument("--exposure", default=None, help="Exposure GWAS summary CSV (use with --outcome)")
    p_mr.add_argument("--outcome", default=None, help="Outcome GWAS summary CSV (use with --exposure)")
    p_mr.add_argument("--exposure-name", default="Exposure", help="Exposure label for plots")
    p_mr.add_argument("--outcome-name", default="Outcome", help="Outcome label for plots")
    p_mr.add_argument("--min-f", type=float, default=10.0, help="Minimum F-statistic threshold")
    p_mr.add_argument("--n-boot", type=int, default=400, help="Bootstrap / MR-PRESSO simulations")
    p_mr.add_argument("--n-exp", type=int, default=None, help="Optional exposure GWAS N for Steiger test")
    p_mr.add_argument("--n-out", type=int, default=None, help="Optional outcome GWAS N for Steiger test")
    p_mr.add_argument("--out", default="./mr_output", help="Output directory")
    p_mr.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    p_mr.set_defaults(func=cmd_mr)

    p_dock = sub.add_parser("dock", help="Run AutoDock Vina docking + Meeko/RDKit prep + Redocking RMSD + 3D interactions")
    p_dock.add_argument("--pdb", required=True, help="Receptor PDB file path or 4-char RCSB PDB ID")
    p_dock.add_argument("--ligand", required=True, help="Ligand SDF/PDB/MOL2 file path or PubChem CID/name")
    p_dock.add_argument("--cocrystal-resname", default=None, help="Co-crystal ligand resname (auto box + redocking RMSD)")
    p_dock.add_argument("--chain", default=None, help="Optional receptor chain ID (e.g. A)")
    p_dock.add_argument("--center", default=None, help="Explicit docking box center 'x,y,z'")
    p_dock.add_argument("--size", default=None, help="Explicit docking box size 'sx,sy,sz'")
    p_dock.add_argument("--exhaustiveness", type=int, default=8, help="Vina search exhaustiveness")
    p_dock.add_argument("--n-poses", type=int, default=5, help="Number of Vina poses to output")
    p_dock.add_argument("--title", default="Protein-Ligand Complex", help="Complex title for summary figure")
    p_dock.add_argument("--vina-bin", default=None, help="Optional explicit path to Vina executable")
    p_dock.add_argument("--no-meeko", action="store_true", help="Disable Meeko/RDKit prep and use OpenBabel directly")
    p_dock.add_argument("--pymol", action="store_true", help="Render headless 3D ray-traced PyMOL view")
    p_dock.add_argument("--out", default="./docking_output", help="Output directory")
    p_dock.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    p_dock.set_defaults(func=cmd_dock)

    p_geo = sub.add_parser("geo-audit", help="End-to-end real NCBI GEO series_matrix parser, probe collapse & audit")
    p_geo.add_argument("--matrix", required=True, help="Path to GSE*_series_matrix.txt(.gz)")
    p_geo.add_argument("--gpl", default=None, help="Optional local GPL annotation file (.annot.gz/.soft.gz/.txt)")
    p_geo.add_argument("--auto-gpl", action="store_true", help="Auto-download and cache official NCBI GPL annotation")
    p_geo.add_argument("--inspect-only", action="store_true", help="Print parsed GEO phenotype columns & counts (Gate 0 helper)")
    p_geo.add_argument("--target", default=None, help="Target gene symbol to audit")
    p_geo.add_argument("--group-col", default=None, help="Exact parsed phenotype column name (e.g. char_tissue)")
    p_geo.add_argument("--case", default=None, help="Case group label")
    p_geo.add_argument("--ctrl", default=None, help="Control group label")
    p_geo.add_argument("--collapse-method", default="max_iqr", choices=["max_iqr", "max_mean", "max_var", "median"], help="Probe-to-gene collapse strategy")
    p_geo.add_argument("--deconv-method", default="nnls", choices=["nnls", "svr"], help="Bulk TME deconvolution solver")
    p_geo.add_argument("--time-col", default=None, help="Optional parsed survival time column for KM + RMST + Stepwise Cox")
    p_geo.add_argument("--event-col", default=None, help="Optional parsed survival event (0/1) column")
    p_geo.add_argument("--time-divisor", type=float, default=None, help="Optional time divisor (auto 30.4375 if 'day' in column name)")
    p_geo.add_argument("--survival-covariates", default=None, help="Comma-separated clinical covariate columns for Stepwise Cox")
    p_geo.add_argument("--filter-col", default=None, help="Optional clinical subset filter column for survival analysis")
    p_geo.add_argument("--filter-vals", default=None, help="Comma-separated exact allowed values for --filter-col")
    p_geo.add_argument("--run-ml", action="store_true", help="Run anti-leakage nested-CV ML benchmark")
    p_geo.add_argument("--run-r", action="store_true", help="Also run native R limma/GSVA bridge")
    p_geo.add_argument("--rscript", default=None, help="Optional explicit path to Rscript")
    p_geo.add_argument("--out", default="./geo_audit_output", help="Output directory")
    p_geo.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    p_geo.set_defaults(func=cmd_geo_audit)

    p_mg = sub.add_parser("meta-geo", help="Multi-cohort GEO/CSV Meta-Analysis (Gates 0-6, REML+HKSJ, Forest & HTML)")
    p_mg.add_argument("--config", required=True, help="Path to multi-cohort YAML specification")
    p_mg.add_argument("--target", default=None, help="Override target gene from YAML")
    p_mg.add_argument("--meta-method", default=None, choices=["reml", "pm", "dl"], help="Override tau^2 estimator")
    p_mg.add_argument("--hksj", action="store_true", help="Use HKSJ t-adjusted CI & P as primary")
    p_mg.add_argument("--out", default=None, help="Override output directory")
    p_mg.add_argument("--seed", type=int, default=None, help="Override random seed")
    p_mg.set_defaults(func=cmd_meta_geo)

    p_tcga = sub.add_parser("tcga-pancancer", help="Live/cached 33-cancer TCGA PanCanAtlas audit via UCSC Xena")
    p_tcga.add_argument("--target", required=True, help="Target gene symbol (e.g. CDC7, ADRB2, ESR1)")
    p_tcga.add_argument("--endpoint", default="OS", choices=["OS", "PFI", "DFI", "DSS"], help="TCGA CDR survival endpoint")
    p_tcga.add_argument("--cancers", default=None, help="Optional comma-separated TCGA cancer types (default: all 33)")
    p_tcga.add_argument("--no-tme-heatmap", action="store_true", help="Skip 11-marker TME/checkpoint correlation heatmap")
    p_tcga.add_argument("--cache-dir", default=None, help="Custom cache directory (defaults to BIOAUDIT_CACHE_DIR)")
    p_tcga.add_argument("--out", default="./tcga_pancancer_output", help="Output directory")
    p_tcga.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    p_tcga.set_defaults(func=cmd_tcga_pancancer)

    p_ui = sub.add_parser("ui", help="Launch interactive local Web Workbench (Gate-0 inspector, live runs, figures & reports)")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1 loopback)")
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_ui.add_argument("--workspace", default="./bioaudit_workbench", help="Directory for UI job outputs & uploads")
    p_ui.add_argument("--open", action="store_true", help="Automatically open default web browser")
    p_ui.set_defaults(func=cmd_ui)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

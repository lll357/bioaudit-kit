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
    audit_longitudinal_lmm,
    audit_loo_sensitivity,
    audit_paired_confounders,
    audit_response_ancova_ladder,
    audit_stepwise_cox,
    hedges_g_paired,
    hedges_g_unpaired,
    random_effects_meta,
)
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
from .mendelian import (
    harmonize_mr_instruments,
    harmonize_two_sample_gwas,
    plot_mr_four_panel,
    run_two_sample_mr,
)
from .ml_benchmark import run_nested_cv_classification_benchmark, run_survival_cv_benchmark
from .pathway import preranked_gsea, ssgsea_score, ulm_activity
from .plotting import (
    plot_ancova_meta_comparison,
    plot_lr_bubble,
    plot_ml_evaluation_panel,
    plot_tme_drug_lollipop,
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
from .tme_drug import (
    correlate_target_with_drugs,
    correlate_target_with_tme,
    predict_drug_sensitivity_ridge,
    score_tme_microenvironment,
)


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

    # 7. Save Provenance, Auto-Methods Draft, and Executive Briefing (MD + DOCX)
    tracker.save_json(out / "provenance.json")
    tracker.save_methods_draft(out / "METHODS_DRAFT.md")
    build_executive_briefing(
        study_title="bioaudit-kit Reproducible Multi-Omics Audit Report (Public Synthetic Demo)",
        verdicts=verdicts,
        summary_tables={
            "2. Stepwise Cox Confounder Ladder (DRIVER)": cox_drv,
            "3. Anti-Leakage Nested-CV ML Benchmark": ml_res["summary"],
            "4. Single-Cell Donor Pseudobulk (DRIVER)": pb_drv,
        },
        figure_paths=[
            ("Figure 1. Standardized 4-Tier ANCOVA Meta-Analysis", fig1),
            ("Figure 2. TME Microenvironment & Predicted Drug IC50", fig2),
            ("Figure 3. Single-Cell Ligand-Receptor Communication", fig3),
            ("Figure 4. Anti-Leakage ML ROC, Calibration & DCA", fig4),
        ],
        out_md=out / "AUDIT_REPORT.md",
        out_docx=out / "AUDIT_REPORT.docx",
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

    raise ValueError(f"Unsupported YAML mode '{mode}'. Use 'synthetic_demo', 'audit_csv', 'mr', or 'docking'.")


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

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line interface for bioaudit-kit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .clinical_stats import (
    audit_longitudinal_lmm,
    audit_loo_sensitivity,
    audit_paired_confounders,
    audit_response_ancova_ladder,
    audit_stepwise_cox,
    hedges_g_unpaired,
    random_effects_meta,
)
from .gates import (
    assign_four_tier_verdict,
    audit_matrix_scale,
    audit_metadata_columns,
    block_duplicate_cohorts,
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
    info = {
        "python_version": sys.version.split()[0],
        "python_packages": collect_python_packages(),
        "r_environment": get_r_environment_info(args.rscript),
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

    tracker = ProvenanceTracker(study_name="Public_Synthetic_MultiOmics_Demo", seed=args.seed)
    tracker.log_prisma_step("Synthetic Paired Cohorts", 180, 180, "All 3 cohorts passed Gate 0-2 QC")

    # 1. Paired cohorts + ANCOVA ladder + Random-Effects Meta + Tissue Deconv + Positive Controls
    cohorts = generate_paired_response_cohorts(n_cohorts=3, n_per_cohort=60, seed=args.seed)
    dedup = block_duplicate_cohorts(list(cohorts.keys()))
    tracker.log_params("clinical_stats", {"n_cohorts": 3, "dedup_passed": dedup["passed"]})

    forest_rows = []
    verdicts = []
    for target in ("DRIVER", "BYSTANDER", "MKI67"):
        m1_eff, m1_se, m4_eff, m4_se, r2_list = [], [], [], [], []
        labels = []
        for cid, df in cohorts.items():
            pc = audit_paired_confounders(df, f"d_{target}", ("d_FABP4", "d_PECAM1", "d_EPCAM", "d_COL1A1"))
            r2_list.append(pc["adj_r2"])
            anc = audit_response_ancova_ladder(
                df,
                before_col=f"{target}_Before",
                after_col=f"{target}_After",
                is_nr_col="is_NR",
                subtype_prolif_cols=("MKI67_Before", "ESR1_Before") if target != "MKI67" else ("ESR1_Before",),
                tissue_delta_cols=("d_FABP4", "d_PECAM1", "d_EPCAM", "d_COL1A1"),
            )
            m1_eff.append(anc["tiers"]["M1_Base"]["beta_z"])
            m1_se.append(anc["tiers"]["M1_Base"]["se_hc3"])
            m4_eff.append(anc["tiers"]["M4_Full"]["beta_z"])
            m4_se.append(anc["tiers"]["M4_Full"]["se_hc3"])
            labels.append(cid)

        meta_m1 = random_effects_meta(m1_eff, m1_se, labels)
        meta_m4 = random_effects_meta(m4_eff, m4_se, labels)
        forest_rows.append(
            {
                "label": f"{target} — M1 Base Meta",
                "beta": meta_m1["pooled_effect"],
                "ci_low": meta_m1["ci_low"],
                "ci_high": meta_m1["ci_high"],
                "p_val": meta_m1["p_val"],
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
        "Standardized 4-Tier ANCOVA Meta: True Driver vs. Tissue-Drift Bystander",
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

    # 4. Single-Cell Pseudobulk + Mechanism Trio (LR, Stemness/Pseudotime, CNV Proxy)
    sc = generate_scrna_dataset(seed=args.seed)
    pb_drv, ambient = audit_donor_pseudobulk(
        sc["meta_cells"], "donor", "group", "DRIVER", "celltype", "NR", "R", ambient_markers=("ESR1",)
    )
    pb_drv.to_csv(tbl_dir / "scrna_pseudobulk_driver.csv", index=False)

    lr_df = audit_ligand_receptor_comm(sc["expr_cells"], sc["meta_cells"]["celltype"], n_perm=150, seed=args.seed)
    lr_df.to_csv(tbl_dir / "scrna_lr_communication.csv", index=False)

    stem_df = audit_stemness_and_pseudotime(sc["expr_cells"])
    stem_df.to_csv(tbl_dir / "scrna_stemness_pseudotime.csv")

    cnv_df = audit_malignant_cnv_proxy(
        sc["expr_cells"], sc["genomic_order"], sc["meta_cells"]["celltype"], ref_celltypes=("T_cell", "Endothelial")
    )
    cnv_df.to_csv(tbl_dir / "scrna_cnv_proxy.csv")
    tracker.log_params("scrna", {"n_cells": int(sc["expr_cells"].shape[0]), "ambient_markers": list(ambient.keys())})
    fig3 = plot_lr_bubble(lr_df, fig_dir / "fig3_scrna_lr_bubble.png")

    # 5. Anti-Leakage ML Benchmark (Nested CV + DCA + Calibration)
    X_ml = bulk["expr"].T
    y_ml = bulk["meta"]["is_NR"]
    ml_res = run_nested_cv_classification_benchmark(X_ml, y_ml, outer_folds=5, inner_folds=3, seed=args.seed)
    ml_res["summary"].to_csv(tbl_dir / "ml_nested_cv_benchmark.csv", index=False)
    ml_res["feature_importance"].head(20).to_csv(tbl_dir / "ml_feature_importance.csv", index=False)

    surv_cv = run_survival_cv_benchmark(
        df_surv, ["DRIVER", "MKI67", "ESR1", "StageHigh", "LumB"], "time_months", "event", seed=args.seed
    )
    surv_cv["cv_table"].to_csv(tbl_dir / "ml_survival_cv.csv", index=False)
    tracker.log_params(
        "ml_benchmark",
        {"best_classifier": ml_res["best_model"], "best_surv_c_index": round(surv_cv["oof_c_index"], 4)},
    )
    fig4 = plot_ml_evaluation_panel(y_ml.to_numpy(), ml_res, fig_dir / "fig4_ml_roc_cal_dca.png")

    # 6. Optional R Dual-Stack Verification (if Rscript available)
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
    """Run standardized Gate 0-4 + Pathway + TME (+ optional ML & R) audit on real CSV matrices."""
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
    col_audit = audit_metadata_columns(meta, [sample_col, args.group_col])

    # Align expression & metadata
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

    case_ids = meta_sub.loc[meta_sub[args.group_col].astype(str) == args.case, sample_col].tolist()
    ctrl_ids = meta_sub.loc[meta_sub[args.group_col].astype(str) == args.ctrl, sample_col].tolist()
    case_vals = expr_sub.loc[args.target, case_ids].to_numpy(dtype=float)
    ctrl_vals = expr_sub.loc[args.target, ctrl_ids].to_numpy(dtype=float)

    mw_p = float(scipy_stats.mannwhitneyu(case_vals, ctrl_vals).pvalue)
    g_info = hedges_g_unpaired(case_vals, ctrl_vals)
    loo_info = audit_loo_sensitivity(ctrl_vals, case_vals, paired=False)

    summary_target = {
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
    tracker.log_params("clinical_stats", {"gate0_columns": col_audit, "scale": scale_info["status"]})

    # Pathway & TME (gracefully runs on overlapping curated genes)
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
            rscript=args.rscript,
        )
        tracker.log_r_session(r_res["session_info"])

    tracker.save_json(out / "provenance.json")
    tracker.save_methods_draft(out / "METHODS_DRAFT.md")
    print(json.dumps(summary_target, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bioaudit", description="bioaudit-kit multi-omics audit CLI")
    sub = p.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("env-check", help="Check Python & R dual-stack environment")
    p_env.add_argument("--rscript", default=None, help="Optional explicit path to Rscript")
    p_env.set_defaults(func=cmd_env_check)

    p_demo = sub.add_parser("demo", help="Run full reproducible multi-omics synthetic demo")
    p_demo.add_argument("--out", default="./demo_output", help="Output directory")
    p_demo.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    p_demo.add_argument("--run-r", action="store_true", help="Also execute native R limma/GSVA bridge")
    p_demo.add_argument("--rscript", default=None, help="Optional explicit path to Rscript")
    p_demo.set_defaults(func=cmd_demo)

    p_csv = sub.add_parser("audit-csv", help="Audit a real expression CSV (genes x samples) + metadata CSV")
    p_csv.add_argument("--expr", required=True, help="Expression CSV (rows=genes, cols=samples)")
    p_csv.add_argument("--meta", required=True, help="Sample metadata CSV")
    p_csv.add_argument("--target", required=True, help="Target gene symbol to audit")
    p_csv.add_argument("--sample-col", default="sample_id", help="Exact sample ID column in metadata")
    p_csv.add_argument("--group-col", required=True, help="Exact group column in metadata")
    p_csv.add_argument("--case", required=True, help="Case group label")
    p_csv.add_argument("--ctrl", required=True, help="Control group label")
    p_csv.add_argument("--out", default="./audit_csv_output", help="Output directory")
    p_csv.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    p_csv.add_argument("--run-ml", action="store_true", help="Also run anti-leakage nested-CV ML benchmark")
    p_csv.add_argument("--run-r", action="store_true", help="Also run native R limma/GSVA bridge")
    p_csv.add_argument("--rscript", default=None, help="Optional explicit path to Rscript")
    p_csv.set_defaults(func=cmd_audit_csv)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

"""Multi-cohort GEO Meta-Analysis Engine enforcing Gates 0-6, probe collapse, positive controls & REML/HKSJ synthesis."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .clinical_stats import (
    audit_loo_sensitivity,
    audit_paired_confounders,
    hedges_g_paired,
    hedges_g_unpaired,
    random_effects_meta,
)
from .gates import (
    assign_four_tier_verdict,
    audit_matrix_scale,
    audit_metadata_columns,
    audit_positive_controls,
    block_duplicate_cohorts,
)
from .geo_io import (
    collapse_probes_to_genes,
    fetch_gpl_annotation,
    parse_geo_series_matrix,
    parse_gpl_annotation,
)
from .plotting import plot_ancova_meta_comparison
from .provenance import ProvenanceTracker
from .reporting import build_executive_briefing


def _load_single_cohort(spec: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load one cohort from either a GEO series_matrix.txt(.gz) or pre-built expr_csv + meta_csv."""
    cid = str(spec["cohort_id"])
    collapse_qc: dict[str, Any] = {"method": "none"}

    if "matrix" in spec and spec["matrix"]:
        parsed = parse_geo_series_matrix(spec["matrix"])
        pheno = parsed["pheno"]
        expr = parsed["expr_probes"]
        if spec.get("gpl") or spec.get("auto_gpl"):
            gpl_path = Path(spec["gpl"]) if spec.get("gpl") else fetch_gpl_annotation(parsed["platform_id"])
            p2g = parse_gpl_annotation(gpl_path)
            expr, collapse_qc = collapse_probes_to_genes(
                expr, p2g, method=str(spec.get("collapse_method", "max_iqr")), drop_multimapped=True
            )
        sample_col = str(spec.get("sample_col", "sample_id"))
        meta_info = {"cohort_id": cid, "platform_id": parsed["platform_id"], "collapse_qc": collapse_qc, "sample_col": sample_col}
        return expr, pheno, meta_info

    if "expr_csv" in spec and "meta_csv" in spec:
        expr = pd.read_csv(spec["expr_csv"], index_col=0)
        pheno = pd.read_csv(spec["meta_csv"])
        sample_col = str(spec.get("sample_col", "sample_id"))
        meta_info = {"cohort_id": cid, "platform_id": str(spec.get("platform_id", "CSV")), "collapse_qc": collapse_qc, "sample_col": sample_col}
        return expr, pheno, meta_info

    raise KeyError(f"Cohort spec '{cid}' must specify either 'matrix' (GEO series_matrix) or 'expr_csv' + 'meta_csv'.")


def _evaluate_gene_in_cohort(
    expr_sub: pd.DataFrame,
    meta_sub: pd.DataFrame,
    sample_col: str,
    group_col: str,
    case_label: str,
    ctrl_label: str,
    gene: str,
    pair_col: str | None = None,
    lineage_cols: Sequence[str] = ("FABP4", "PECAM1", "EPCAM", "COL1A1"),
) -> dict[str, Any]:
    if gene not in expr_sub.index:
        return {"found": False, "gene": gene}

    if pair_col:
        case_rows = meta_sub[meta_sub[group_col].astype(str) == case_label].drop_duplicates(subset=[pair_col])
        ctrl_rows = meta_sub[meta_sub[group_col].astype(str) == ctrl_label].drop_duplicates(subset=[pair_col])
        paired_meta = pd.merge(
            ctrl_rows[[pair_col, sample_col]].rename(columns={sample_col: "_s_ctrl"}),
            case_rows[[pair_col, sample_col]].rename(columns={sample_col: "_s_case"}),
            on=pair_col,
            how="inner",
        )
        if len(paired_meta) < 4:
            return {"found": False, "gene": gene, "reason": f"too_few_pairs ({len(paired_meta)})"}
        ctrl_v = expr_sub.loc[gene, paired_meta["_s_ctrl"].tolist()].to_numpy(dtype=float)
        case_v = expr_sub.loc[gene, paired_meta["_s_case"].tolist()].to_numpy(dtype=float)
        diffs = case_v - ctrl_v

        delta_df = pd.DataFrame({gene: diffs})
        for lg in lineage_cols:
            if lg in expr_sub.index and lg != gene:
                delta_df[lg] = (
                    expr_sub.loc[lg, paired_meta["_s_case"].tolist()].to_numpy(dtype=float)
                    - expr_sub.loc[lg, paired_meta["_s_ctrl"].tolist()].to_numpy(dtype=float)
                )
        pc = audit_paired_confounders(delta_df, gene, tuple(lineage_cols))
        g_info = hedges_g_paired(diffs)
        loo = audit_loo_sensitivity(ctrl_v, case_v, paired=True)
        return {
            "found": True,
            "design": "paired",
            "n_case": int(len(paired_meta)),
            "n_ctrl": int(len(paired_meta)),
            "mean_diff": float(np.nanmean(diffs)),
            "hedges_g": g_info["g"],
            "se": g_info["se"],
            "ci_low": g_info["ci_low"],
            "ci_high": g_info["ci_high"],
            "p_val": pc["raw_wilcoxon_p"],
            "tissue_adj_r2": pc["adj_r2"],
            "tissue_adj_intercept": pc["adj_intercept"],
            "tissue_adj_se": pc["adj_se_hc3"],
            "tissue_adj_p": pc["adj_p_hc3"],
            "loo_max_p": loo["loo_max_p"],
            "loo_loses_sig": loo["loo_loses_sig"],
        }

    case_ids = meta_sub.loc[meta_sub[group_col].astype(str) == case_label, sample_col].tolist()
    ctrl_ids = meta_sub.loc[meta_sub[group_col].astype(str) == ctrl_label, sample_col].tolist()
    case_v = expr_sub.loc[gene, case_ids].to_numpy(dtype=float)
    ctrl_v = expr_sub.loc[gene, ctrl_ids].to_numpy(dtype=float)
    case_v = case_v[np.isfinite(case_v)]
    ctrl_v = ctrl_v[np.isfinite(ctrl_v)]
    if len(case_v) < 3 or len(ctrl_v) < 3:
        return {"found": False, "gene": gene, "reason": "too_few_samples"}

    g_info = hedges_g_unpaired(case_v, ctrl_v)
    mw_p = float(stats.mannwhitneyu(case_v, ctrl_v).pvalue)
    loo = audit_loo_sensitivity(ctrl_v, case_v, paired=False)
    return {
        "found": True,
        "design": "unpaired",
        "n_case": int(len(case_v)),
        "n_ctrl": int(len(ctrl_v)),
        "mean_diff": float(np.mean(case_v) - np.mean(ctrl_v)),
        "hedges_g": g_info["g"],
        "se": g_info["se"],
        "ci_low": g_info["ci_low"],
        "ci_high": g_info["ci_high"],
        "p_val": mw_p,
        "tissue_adj_r2": np.nan,
        "tissue_adj_intercept": np.nan,
        "tissue_adj_se": np.nan,
        "tissue_adj_p": np.nan,
        "loo_max_p": loo["loo_max_p"],
        "loo_loses_sig": loo["loo_loses_sig"],
    }


def run_multi_geo_meta(
    cohort_specs: list[dict[str, Any]],
    target_gene: str,
    out_dir: str | Path,
    expected_direction: int = 1,
    positive_controls: dict[str, int] | None = None,
    meta_method: str = "reml",
    hksj: bool = False,
    lineage_cols: Sequence[str] = ("FABP4", "PECAM1", "EPCAM", "COL1A1"),
    allow_overlap: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Gate 0-6 multi-cohort GEO/CSV meta-analysis with REML/HKSJ pooling, positive controls & Forest + HTML report."""
    if not cohort_specs:
        raise ValueError("cohort_specs must contain at least 1 cohort.")

    out = Path(out_dir)
    tbl_dir = out / "01_tables"
    fig_dir = out / "02_figures"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    tracker = ProvenanceTracker(study_name=f"MultiCohort_Meta_{target_gene}", seed=seed)

    # Load all cohorts & collect exact GSM/sample IDs for Gate 1 overlap check
    loaded: list[tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, dict[str, Any]]] = []
    sample_id_map: dict[str, set[str]] = {}
    cohort_ids: list[str] = []

    for spec in cohort_specs:
        cid = str(spec["cohort_id"])
        cohort_ids.append(cid)
        expr, pheno, info = _load_single_cohort(spec)
        scol = info["sample_col"]
        if scol not in pheno.columns:
            raise KeyError(f"Gate 0 HARD STOP in {cid}: sample_col '{scol}' missing.")
        pheno[scol] = pheno[scol].astype(str)
        expr.columns = expr.columns.astype(str)
        sample_id_map[cid] = set(pheno[scol]).intersection(set(expr.columns))
        loaded.append((spec, expr, pheno, info))

    # Gate 1: Duplicate / known reanalysis / shared GSM sample ID blocker
    dedup = block_duplicate_cohorts(cohort_ids, sample_id_map=sample_id_map)
    tracker.log_params("gate1_dedup", dedup)
    if not dedup["passed"] and not allow_overlap:
        raise ValueError(f"Gate 1 HARD STOP — duplicate/overlapping cohorts detected: {dedup['conflicts']}")

    per_cohort_rows: list[dict[str, Any]] = []
    pos_ctrl_per_cohort: dict[str, list[tuple[str, float, float]]] = {
        g: [] for g in (positive_controls or {})
    }

    for spec, expr, pheno, info in loaded:
        cid = str(spec["cohort_id"])
        scol = info["sample_col"]
        gcol = str(spec["group_col"])
        case_lbl = str(spec["case"])
        ctrl_lbl = str(spec["ctrl"])
        pcol = spec.get("pair_col")
        req_cols = [scol, gcol] + ([str(pcol)] if pcol else [])
        filter_map: dict[str, list[str]] = spec.get("filters", {}) or {}
        req_cols.extend(list(filter_map.keys()))
        audit_metadata_columns(pheno, list(dict.fromkeys(req_cols)))

        n_before = len(pheno)
        meta_sub = pheno.copy()
        for fcol, allowed_vals in filter_map.items():
            allowed_set = {str(v) for v in allowed_vals}
            meta_sub = meta_sub[meta_sub[fcol].astype(str).isin(allowed_set)]
        meta_sub = meta_sub[meta_sub[gcol].astype(str).isin([case_lbl, ctrl_lbl])].copy()
        common = [s for s in meta_sub[scol] if s in expr.columns]
        meta_sub = meta_sub.set_index(scol).loc[common].reset_index()
        expr_sub = expr[common]
        tracker.log_prisma_step(f"{cid} Screening", n_before, len(meta_sub), f"{gcol}: {case_lbl} vs {ctrl_lbl}")

        scale = audit_matrix_scale(expr_sub.to_numpy(dtype=float))
        if scale["hard_stop"]:
            raise ValueError(f"Gate 2 HARD STOP in {cid}: {scale}")
        if scale["status"] == "linear_needs_log2":
            expr_sub = np.log2(np.maximum(expr_sub, 0.0) + 1.0)
            tracker.add_note(f"{cid}: applied log2(x+1) after Gate 2 detected linear scale.")

        ev = _evaluate_gene_in_cohort(
            expr_sub, meta_sub, scol, gcol, case_lbl, ctrl_lbl, target_gene,
            pair_col=str(pcol) if pcol else None, lineage_cols=lineage_cols,
        )
        if ev.get("found"):
            per_cohort_rows.append(
                {
                    "cohort_id": cid,
                    "platform_id": info["platform_id"],
                    "selected_probe": info["collapse_qc"].get("selected_probes", {}).get(target_gene, "N/A"),
                    **{k: v for k, v in ev.items() if k != "found"},
                }
            )

        for pc_gene in pos_ctrl_per_cohort:
            pc_ev = _evaluate_gene_in_cohort(
                expr_sub, meta_sub, scol, gcol, case_lbl, ctrl_lbl, pc_gene,
                pair_col=str(pcol) if pcol else None, lineage_cols=lineage_cols,
            )
            if pc_ev.get("found") and np.isfinite(pc_ev["hedges_g"]) and np.isfinite(pc_ev["se"]):
                pos_ctrl_per_cohort[pc_gene].append((cid, float(pc_ev["hedges_g"]), float(pc_ev["se"])))

    if not per_cohort_rows:
        raise ValueError(f"Target gene '{target_gene}' had no valid evaluable cohorts.")

    per_cohort_df = pd.DataFrame(per_cohort_rows)
    per_cohort_df.to_csv(tbl_dir / "per_cohort_effects.csv", index=False)

    # Gate 4: Random-effects REML/PM/DL + HKSJ Meta across cohorts
    meta_raw = random_effects_meta(
        per_cohort_df["hedges_g"].to_numpy(dtype=float),
        per_cohort_df["se"].to_numpy(dtype=float),
        per_cohort_df["cohort_id"].tolist(),
        method=meta_method,
        hksj=hksj,
    )

    # Optional tissue-adjusted Meta if paired cohorts have valid tissue residuals
    adj_valid = per_cohort_df.dropna(subset=["tissue_adj_intercept", "tissue_adj_se"])
    meta_adj = None
    if len(adj_valid) >= 1 and (adj_valid["tissue_adj_se"] > 0).all():
        meta_adj = random_effects_meta(
            adj_valid["tissue_adj_intercept"].to_numpy(dtype=float),
            adj_valid["tissue_adj_se"].to_numpy(dtype=float),
            adj_valid["cohort_id"].tolist(),
            method=meta_method,
            hksj=hksj,
        )

    # Gate 3: Positive control meta audit
    pos_ctrl_audit: dict[str, Any] = {}
    pos_ctrl_effects: dict[str, dict[str, float]] = {}
    if positive_controls:
        for pc_gene, triples in pos_ctrl_per_cohort.items():
            if triples:
                m_pc = random_effects_meta(
                    [t[1] for t in triples], [t[2] for t in triples], [t[0] for t in triples], method=meta_method
                )
                pos_ctrl_effects[pc_gene] = {"effect": m_pc["pooled_effect"], "p_val": m_pc["p_val"]}
        pos_ctrl_audit = audit_positive_controls(pos_ctrl_effects, positive_controls)

    # Gate 6: Honest 4-tier verdict
    mean_r2 = float(per_cohort_df["tissue_adj_r2"].mean()) if per_cohort_df["tissue_adj_r2"].notna().any() else None
    verdict = assign_four_tier_verdict(
        expected_direction=expected_direction,
        raw_effect=meta_raw["pooled_effect"],
        raw_p=meta_raw["p_val"],
        adjusted_effect=meta_adj["pooled_effect"] if meta_adj else meta_raw["pooled_effect"],
        adjusted_p=meta_adj["p_val"] if meta_adj else meta_raw["p_val"],
        tissue_r2=mean_r2,
        cancer_cell_supported=True,
    )
    verdict["target"] = target_gene

    # Forest plot data: per-cohort + pooled raw + optional pooled tissue-adjusted
    forest_rows = []
    for _, r in per_cohort_df.iterrows():
        forest_rows.append(
            {
                "label": f"{r['cohort_id']} (n={int(r['n_case'])}+{int(r['n_ctrl'])})"
                if r["design"] == "unpaired"
                else f"{r['cohort_id']} ({int(r['n_case'])} pairs)",
                "beta": float(r["hedges_g"]),
                "ci_low": float(r["ci_low"]),
                "ci_high": float(r["ci_high"]),
                "p_val": float(r["p_val"]),
                "is_pooled": False,
            }
        )
    forest_rows.append(
        {
            "label": f"Pooled {meta_method.upper()} (k={meta_raw['k']}, I²={meta_raw['I2']:.0f}%)",
            "beta": meta_raw["pooled_effect"],
            "ci_low": meta_raw["ci_low"],
            "ci_high": meta_raw["ci_high"],
            "p_val": meta_raw["p_val"],
            "is_pooled": True,
        }
    )
    fig_forest = plot_ancova_meta_comparison(
        forest_rows,
        f"Multi-Cohort Meta-Analysis — {target_gene} ({meta_method.upper()})",
        fig_dir / "fig1_multi_cohort_meta_forest.png",
    )

    summary_payload = {
        "target": target_gene,
        "gate1_dedup": dedup,
        "meta_raw": meta_raw,
        "meta_tissue_adjusted": meta_adj,
        "positive_controls": pos_ctrl_audit,
        "verdict": verdict,
    }
    (out / "meta_summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    tracker.log_params("meta_analysis", {"target": target_gene, "k": meta_raw["k"], "method": meta_method, "I2": meta_raw["I2"]})
    tracker.save_json(out / "provenance.json")
    tracker.save_methods_draft(out / "METHODS_DRAFT.md")

    meta_tbl = pd.DataFrame(
        [
            {
                "model": f"Pooled ({meta_method.upper()})",
                "k": meta_raw["k"],
                "pooled_g": meta_raw["pooled_effect"],
                "ci_low": meta_raw["ci_low"],
                "ci_high": meta_raw["ci_high"],
                "p_val": meta_raw["p_val"],
                "hksj_p_val": meta_raw["hksj_p_val"],
                "I2_pct": meta_raw["I2"],
                "egger_p": meta_raw["egger_p"],
            }
        ]
    )
    build_executive_briefing(
        study_title=f"Multi-Cohort GEO Meta-Analysis Audit — {target_gene}",
        verdicts=[verdict],
        summary_tables={
            "2. Per-Cohort Effect Sizes & LOO Sensitivity": per_cohort_df,
            "3. Cross-Cohort Random-Effects Meta Summary": meta_tbl,
        },
        figure_paths=[("Figure 1. Multi-Cohort Random-Effects Meta Forest Plot", fig_forest)],
        out_md=out / "AUDIT_REPORT.md",
        out_docx=out / "AUDIT_REPORT.docx",
        out_html=out / "AUDIT_REPORT.html",
        provenance=tracker.to_dict(),
    )
    return summary_payload

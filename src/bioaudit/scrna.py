"""Single-cell pseudobulk QC + Downstream Mechanism Trio (LR Communication, Stemness/Pseudotime, CNV Proxy)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests

from .clinical_stats import hedges_g_unpaired

CURATED_LR_PAIRS: list[tuple[str, str, str]] = [
    # (ligand, receptor, pathway)
    ("COL1A1", "ITGB1", "COLLAGEN"),
    ("FN1", "ITGB1", "FN1"),
    ("VEGFA", "KDR", "VEGF"),
    ("CXCL12", "CXCR4", "CXCL"),
    ("CXCL9", "CXCR3", "CXCL"),
    ("TGFB1", "TGFBR1", "TGFb"),
    ("CD274", "PDCD1", "PD-L1"),
    ("ADIPOQ", "ADIPOR1", "ADIPONECTIN"),
    ("MDK", "NCL", "MK"),
    ("MIF", "CD74", "MIF"),
]


def audit_donor_pseudobulk(
    df_cells: pd.DataFrame,
    donor_col: str,
    group_col: str,
    target_col: str,
    celltype_col: str,
    case_label: Any,
    ctrl_label: Any,
    min_donors_per_group: int = 3,
    ambient_markers: Sequence[str] = (),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate single-cell expression to donor x cell-type pseudobulk with BH-FDR & ambient QC."""
    pb = (
        df_cells.groupby([celltype_col, donor_col, group_col], dropna=False)[target_col]
        .agg(
            mean_expr="mean",
            detect_rate=lambda s: float((s > 0).mean()),
            n_cells="count",
        )
        .reset_index()
    )
    rows: list[dict[str, Any]] = []
    for ct, grp in pb.groupby(celltype_col):
        case = grp[grp[group_col] == case_label]["mean_expr"].dropna().values
        ctrl = grp[grp[group_col] == ctrl_label]["mean_expr"].dropna().values
        det_case = float(grp[grp[group_col] == case_label]["detect_rate"].mean()) if len(case) else np.nan
        det_ctrl = float(grp[grp[group_col] == ctrl_label]["detect_rate"].mean()) if len(ctrl) else np.nan
        if len(case) >= min_donors_per_group and len(ctrl) >= min_donors_per_group:
            mw_p = float(stats.mannwhitneyu(case, ctrl).pvalue)
            g_info = hedges_g_unpaired(case, ctrl)
            g_val = g_info["g"]
        else:
            mw_p = np.nan
            g_val = np.nan
        rows.append(
            {
                "celltype": str(ct),
                "n_donors_case": int(len(case)),
                "n_donors_ctrl": int(len(ctrl)),
                "case_mean": float(np.mean(case)) if len(case) else np.nan,
                "ctrl_mean": float(np.mean(ctrl)) if len(ctrl) else np.nan,
                "case_detect_pct": det_case * 100.0 if np.isfinite(det_case) else np.nan,
                "ctrl_detect_pct": det_ctrl * 100.0 if np.isfinite(det_ctrl) else np.nan,
                "hedges_g": g_val,
                "mw_p": mw_p,
            }
        )

    res = pd.DataFrame(rows)
    valid = res["mw_p"].notna()
    res["fdr_bh"] = np.nan
    if valid.any():
        res.loc[valid, "fdr_bh"] = multipletests(res.loc[valid, "mw_p"].values, method="fdr_bh")[1]

    # Ambient RNA leakage audit across cell types
    ambient_report: dict[str, Any] = {}
    for mk in ambient_markers:
        if mk in df_cells.columns:
            det_by_ct = df_cells.groupby(celltype_col)[mk].apply(lambda s: float((s > 0).mean() * 100.0))
            ambient_report[mk] = {
                "detect_pct_by_celltype": {str(k): round(v, 2) for k, v in det_by_ct.items()},
                "suspected_ambient_leakage": bool((det_by_ct > 50.0).sum() >= max(2, len(det_by_ct) // 2)),
            }

    return res.sort_values("mw_p", na_position="last").reset_index(drop=True), ambient_report


def audit_ligand_receptor_comm(
    expr_cells: pd.DataFrame,
    celltypes: pd.Series,
    lr_pairs: list[tuple[str, str, str]] | None = None,
    min_pct: float = 0.05,
    n_perm: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """LIANA/CellPhoneDB-style cell-cell communication specificity via permutation testing.

    Parameters
    ----------
    expr_cells : pd.DataFrame
        Normalized log-expression matrix (cells x genes).
    celltypes : pd.Series
        Cell-type labels indexed identically to expr_cells.
    """
    pairs = lr_pairs or CURATED_LR_PAIRS
    avail_pairs = [
        (lig, rec, pw)
        for (lig, rec, pw) in pairs
        if lig in expr_cells.columns and rec in expr_cells.columns
    ]
    if not avail_pairs:
        return pd.DataFrame(
            columns=["source", "target", "ligand", "receptor", "pathway", "lr_score", "src_pct", "tgt_pct", "p_val", "fdr_bh"]
        )

    genes_needed = sorted({g for lig, rec, _ in avail_pairs for g in (lig, rec)})
    X = expr_cells[genes_needed].to_numpy(dtype=float)
    gene_idx = {g: i for i, g in enumerate(genes_needed)}
    ct_labels = celltypes.loc[expr_cells.index].astype(str).to_numpy()
    uniq_cts = sorted(np.unique(ct_labels))
    ct_masks = {ct: (ct_labels == ct) for ct in uniq_cts}

    # Observed means and detection fractions per cell type
    means = {ct: np.mean(X[mask], axis=0) for ct, mask in ct_masks.items()}
    pcts = {ct: np.mean(X[mask] > 0, axis=0) for ct, mask in ct_masks.items()}

    # Pre-generate permuted means for fast specificity P-values
    rng = np.random.default_rng(seed)
    n_cells = X.shape[0]
    ct_counts = {ct: int(mask.sum()) for ct, mask in ct_masks.items()}
    perm_means = {ct: np.empty((n_perm, len(genes_needed)), dtype=float) for ct in uniq_cts}
    for p_i in range(n_perm):
        perm_order = rng.permutation(n_cells)
        cursor = 0
        for ct in uniq_cts:
            cnt = ct_counts[ct]
            perm_means[ct][p_i] = np.mean(X[perm_order[cursor : cursor + cnt]], axis=0)
            cursor += cnt

    rows: list[dict[str, Any]] = []
    for l_gene, r_gene, pw in avail_pairs:
        li, ri = gene_idx[l_gene], gene_idx[r_gene]
        for src in uniq_cts:
            sp = float(pcts[src][li])
            if sp < min_pct:
                continue
            for tgt in uniq_cts:
                tp = float(pcts[tgt][ri])
                if tp < min_pct:
                    continue
                obs_score = 0.5 * (float(means[src][li]) + float(means[tgt][ri]))
                null_scores = 0.5 * (perm_means[src][:, li] + perm_means[tgt][:, ri])
                pval = float((np.sum(null_scores >= obs_score) + 1) / (n_perm + 1))
                rows.append(
                    {
                        "source": src,
                        "target": tgt,
                        "ligand": l_gene,
                        "receptor": r_gene,
                        "pathway": pw,
                        "lr_score": obs_score,
                        "src_pct": sp,
                        "tgt_pct": tp,
                        "p_val": pval,
                    }
                )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_bh"] = multipletests(out["p_val"].values, method="fdr_bh")[1]
        out = out.sort_values(["p_val", "lr_score"], ascending=[True, False]).reset_index(drop=True)
    return out


def audit_stemness_and_pseudotime(
    expr_cells: pd.DataFrame,
    root_cell_idx: int | None = None,
    n_pcs: int = 5,
) -> pd.DataFrame:
    """Compute CytoTRACE-like transcriptional stemness score and PCA-diffusion pseudotime."""
    X = expr_cells.to_numpy(dtype=float)
    n_cells, n_genes = X.shape
    # 1. CytoTRACE-like stemness: number of expressed genes per cell -> gene-wise correlation signature
    gene_counts = np.sum(X > 0, axis=1).astype(float)
    gc_c = gene_counts - np.mean(gene_counts)
    gc_sd = float(np.std(gc_c))

    if gc_sd > 0:
        X_c = X - np.mean(X, axis=0, keepdims=True)
        X_sd = np.std(X_c, axis=0)
        valid = X_sd > 1e-8
        corrs = np.zeros(n_genes, dtype=float)
        corrs[valid] = (gc_c @ X_c[:, valid]) / (n_cells * gc_sd * X_sd[valid])
        top_k = max(5, min(200, n_genes // 4))
        top_idx = np.argsort(-corrs)[:top_k]
        raw_stem = np.mean(X[:, top_idx], axis=1)
    else:
        raw_stem = gene_counts

    span = float(np.max(raw_stem) - np.min(raw_stem))
    stem_score = (raw_stem - np.min(raw_stem)) / span if span > 0 else np.zeros(n_cells)

    # 2. PCA embedding + Euclidean distance from root (highest stemness cell if unspecified)
    k = max(2, min(n_pcs, n_cells - 1, n_genes))
    pcs = PCA(n_components=k, random_state=42).fit_transform(X)
    root = int(root_cell_idx) if root_cell_idx is not None else int(np.argmax(stem_score))
    dists = np.linalg.norm(pcs - pcs[root], axis=1)
    d_span = float(np.max(dists) - np.min(dists))
    pseudotime = (dists - np.min(dists)) / d_span if d_span > 0 else np.zeros(n_cells)

    return pd.DataFrame(
        {
            "n_expressed_genes": gene_counts.astype(int),
            "stemness_score": stem_score,
            "pseudotime": pseudotime,
            "PC1": pcs[:, 0],
            "PC2": pcs[:, 1],
        },
        index=expr_cells.index,
    )


def audit_malignant_cnv_proxy(
    expr_cells: pd.DataFrame,
    genomic_gene_order: Sequence[str],
    celltypes: pd.Series,
    ref_celltypes: Sequence[str],
    window_size: int = 15,
    clip_val: float = 3.0,
) -> pd.DataFrame:
    """inferCNV-style sliding-window genomic expression CNV proxy & malignancy classification."""
    ordered_genes = [g for g in genomic_gene_order if g in expr_cells.columns]
    if len(ordered_genes) < window_size:
        raise ValueError(
            f"Need at least window_size={window_size} ordered genes; found {len(ordered_genes)}."
        )

    X = expr_cells[ordered_genes].to_numpy(dtype=float)
    ct = celltypes.loc[expr_cells.index].astype(str)
    ref_mask = ct.isin(ref_celltypes).to_numpy()
    if ref_mask.sum() < 5:
        raise ValueError("Need at least 5 reference normal cells to baseline CNV proxy.")

    # Subtract reference normal gene mean, clip outliers, apply genomic moving average
    ref_mean = np.mean(X[ref_mask], axis=0, keepdims=True)
    resid = np.clip(X - ref_mean, -clip_val, clip_val)
    kernel = np.ones(window_size, dtype=float) / float(window_size)
    smoothed = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, resid)
    # Re-center each cell to remove global library shift
    smoothed = smoothed - np.mean(smoothed, axis=1, keepdims=True)

    cnv_signal = np.mean(smoothed ** 2, axis=1)
    # Reference top-5% putative malignant profile for correlation (classic Tirosh/inferCNV dual-metric)
    non_ref_idx = np.where(~ref_mask)[0]
    if len(non_ref_idx) >= 5:
        top_n = max(3, int(len(non_ref_idx) * 0.1))
        top_cells = non_ref_idx[np.argsort(-cnv_signal[non_ref_idx])[:top_n]]
        malig_profile = np.mean(smoothed[top_cells], axis=0)
        mp_c = malig_profile - np.mean(malig_profile)
        mp_norm = float(np.linalg.norm(mp_c))
        cnv_corr = np.zeros(X.shape[0], dtype=float)
        if mp_norm > 0:
            for i in range(X.shape[0]):
                v = smoothed[i] - np.mean(smoothed[i])
                vn = float(np.linalg.norm(v))
                cnv_corr[i] = float(np.dot(v, mp_c) / (vn * mp_norm)) if vn > 0 else 0.0
    else:
        cnv_corr = np.zeros(X.shape[0], dtype=float)

    ref_thresh = float(np.percentile(cnv_signal[ref_mask], 95))
    return pd.DataFrame(
        {
            "celltype": ct.values,
            "is_reference": ref_mask,
            "cnv_signal": cnv_signal,
            "cnv_malignant_corr": cnv_corr,
            "putative_malignant": (~ref_mask) & (cnv_signal > ref_thresh) & (cnv_corr > 0.25),
        },
        index=expr_cells.index,
    )

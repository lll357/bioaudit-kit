"""Single-cell pseudobulk QC (Mean/PyDESeq2) + Sparse/AnnData Downstream Trio (LR, Diffusion Pseudotime, Chrom-CNV)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import sparse, stats
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import eigsh
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.neighbors import NearestNeighbors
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


def _is_anndata(obj: Any) -> bool:
    """Duck-type AnnData check without requiring anndata as a hard dependency."""
    return hasattr(obj, "X") and hasattr(obj, "obs") and hasattr(obj, "var_names")


def _extract_matrix_and_labels(
    expr_or_adata: pd.DataFrame | Any,
    genes: Sequence[str] | None = None,
    layer: str | None = None,
) -> tuple[np.ndarray | sparse.spmatrix, pd.Index, pd.Index]:
    """Extract (X_cells_by_genes, cell_ids, gene_names) from DataFrame or AnnData without forced densification."""
    if _is_anndata(expr_or_adata):
        cell_ids = pd.Index(expr_or_adata.obs_names.astype(str))
        var_names = pd.Index(expr_or_adata.var_names.astype(str))
        X = expr_or_adata.layers[layer] if (layer and layer in expr_or_adata.layers) else expr_or_adata.X
        if genes is not None:
            g_idx = [var_names.get_loc(g) for g in genes if g in var_names]
            sel_genes = pd.Index([g for g in genes if g in var_names])
            X_sub = X[:, g_idx]
        else:
            sel_genes = var_names
            X_sub = X
        if sparse.issparse(X_sub):
            return X_sub.tocsr(), cell_ids, sel_genes
        return np.asarray(X_sub, dtype=float), cell_ids, sel_genes

    df: pd.DataFrame = expr_or_adata
    cell_ids = df.index
    if genes is not None:
        sel_genes = pd.Index([g for g in genes if g in df.columns])
        return df[sel_genes].to_numpy(dtype=float), cell_ids, sel_genes
    return df.to_numpy(dtype=float), cell_ids, pd.Index(df.columns.astype(str))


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

    ambient_report: dict[str, Any] = {}
    for mk in ambient_markers:
        if mk in df_cells.columns:
            det_by_ct = df_cells.groupby(celltype_col)[mk].apply(lambda s: float((s > 0).mean() * 100.0))
            ambient_report[mk] = {
                "detect_pct_by_celltype": {str(k): round(v, 2) for k, v in det_by_ct.items()},
                "suspected_ambient_leakage": bool((det_by_ct > 50.0).sum() >= max(2, len(det_by_ct) // 2)),
            }

    return res.sort_values("mw_p", na_position="last").reset_index(drop=True), ambient_report


def audit_donor_pseudobulk_de(
    counts_or_adata: pd.DataFrame | Any,
    meta_cells: pd.DataFrame | None = None,
    donor_col: str = "donor",
    group_col: str = "group",
    celltype_col: str = "celltype",
    target_celltype: str | None = None,
    case_label: str = "NR",
    ctrl_label: str = "R",
    covariate_cols: Sequence[str] = (),
    min_cells_per_donor: int = 10,
    backend: str = "auto",
    layer: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Sum-aggregated donor pseudobulk differential expression via PyDESeq2 (auto) or log-CPM OLS-HC3 fallback."""
    X, cell_ids, gene_names = _extract_matrix_and_labels(counts_or_adata, layer=layer)
    meta = counts_or_adata.obs.copy() if (_is_anndata(counts_or_adata) and meta_cells is None) else meta_cells.loc[cell_ids].copy()

    if target_celltype is not None:
        keep_ct = meta[celltype_col].astype(str) == str(target_celltype)
        meta = meta.loc[keep_ct]
        X = X[keep_ct.to_numpy()]

    keep_grp = meta[group_col].astype(str).isin([str(case_label), str(ctrl_label)])
    meta = meta.loc[keep_grp]
    X = X[keep_grp.to_numpy()]

    donors = meta[donor_col].astype(str).to_numpy()
    uniq_donors = sorted(np.unique(donors))
    pb_rows = []
    pb_meta = []
    for d in uniq_donors:
        mask = donors == d
        if int(mask.sum()) < min_cells_per_donor:
            continue
        sub_x = X[mask]
        summed = np.asarray(sub_x.sum(axis=0)).ravel() if sparse.issparse(sub_x) else np.sum(sub_x, axis=0)
        pb_rows.append(summed)
        first_row = meta.iloc[int(np.where(mask)[0][0])]
        rec = {
            "donor": d,
            "condition": str(first_row[group_col]),
            "n_cells": int(mask.sum()),
        }
        for c in covariate_cols:
            if c in meta.columns:
                rec[c] = first_row[c]
        pb_meta.append(rec)

    if len(pb_rows) < 4:
        raise ValueError(f"Need at least 4 qualifying donors for pseudobulk DE; found {len(pb_rows)}.")

    pb_counts = pd.DataFrame(pb_rows, index=[r["donor"] for r in pb_meta], columns=gene_names)
    pb_meta_df = pd.DataFrame(pb_meta).set_index("donor")

    use_pydeseq2 = backend in ("auto", "pydeseq2")
    if use_pydeseq2:
        try:
            from pydeseq2.dds import DeseqDataSet
            from pydeseq2.ds import DeseqStats

            counts_int = np.rint(np.maximum(pb_counts.to_numpy(dtype=float), 0.0)).astype(int)
            counts_df = pd.DataFrame(counts_int, index=pb_counts.index, columns=pb_counts.columns)
            keep_g = counts_df.sum(axis=0) >= 10
            counts_df = counts_df.loc[:, keep_g]
            factors = ["condition"] + [c for c in covariate_cols if c in pb_meta_df.columns]
            dds = DeseqDataSet(counts=counts_df, metadata=pb_meta_df, design_factors=factors, quiet=True)
            dds.deseq2()
            stat_res = DeseqStats(dds, contrast=["condition", str(case_label), str(ctrl_label)], quiet=True)
            stat_res.summary()
            out = stat_res.results_df.reset_index().rename(
                columns={"index": "gene", "log2FoldChange": "log2fc", "pvalue": "p_val", "padj": "fdr_bh"}
            )
            return out.sort_values("p_val", na_position="last").reset_index(drop=True), "pydeseq2"
        except ImportError:
            if backend == "pydeseq2":
                raise

    # Log2-CPM + OLS-HC3 fallback (works offline with zero extra dependencies)
    lib_sizes = np.maximum(pb_counts.sum(axis=1).to_numpy(dtype=float), 1.0)
    log_cpm = np.log2(pb_counts.div(lib_sizes, axis=0) * 1e6 + 1.0)
    is_case = (pb_meta_df["condition"] == str(case_label)).astype(float).to_numpy()
    cov_mat = [is_case]
    for c in covariate_cols:
        if c in pb_meta_df.columns:
            vals = pd.to_numeric(pb_meta_df[c], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if np.std(vals) > 0:
                cov_mat.append(vals)
    X_des = sm.add_constant(np.column_stack(cov_mat), has_constant="add")

    rows = []
    for gene in log_cpm.columns:
        y = log_cpm[gene].to_numpy(dtype=float)
        if np.std(y) < 1e-8:
            continue
        mod = sm.OLS(y, X_des).fit(cov_type="HC3")
        rows.append(
            {
                "gene": str(gene),
                "log2fc": float(mod.params[1]),
                "se": float(mod.bse[1]),
                "p_val": float(mod.pvalues[1]),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_bh"] = multipletests(out["p_val"].values, method="fdr_bh")[1]
        out = out.sort_values("p_val").reset_index(drop=True)
    return out, "logcpm_ols_hc3"


def audit_ligand_receptor_comm(
    expr_cells: pd.DataFrame | Any,
    celltypes: pd.Series | str,
    lr_pairs: list[tuple[str, str, str]] | None = None,
    min_pct: float = 0.05,
    n_perm: int = 200,
    score_method: str = "geometric",
    seed: int = 42,
) -> pd.DataFrame:
    """LIANA/CellPhoneDB-style cell-cell communication specificity via permutation testing.

    Accepts either a dense DataFrame (cells x genes) or an AnnData object (pass `celltypes="obs_col"`
    or a pandas Series). Supports `score_method="geometric"` (sqrt(L*R)) or `"arithmetic"`.
    """
    pairs = lr_pairs or CURATED_LR_PAIRS
    if _is_anndata(expr_cells):
        all_genes = set(expr_cells.var_names.astype(str))
        ct_series = expr_cells.obs[celltypes] if isinstance(celltypes, str) else celltypes
    else:
        all_genes = set(expr_cells.columns.astype(str))
        ct_series = celltypes

    avail_pairs = [(lig, rec, pw) for (lig, rec, pw) in pairs if lig in all_genes and rec in all_genes]
    if not avail_pairs:
        return pd.DataFrame(
            columns=["source", "target", "ligand", "receptor", "pathway", "lr_score", "src_pct", "tgt_pct", "p_val", "fdr_bh"]
        )

    genes_needed = sorted({g for lig, rec, _ in avail_pairs for g in (lig, rec)})
    X_raw, cell_ids, _ = _extract_matrix_and_labels(expr_cells, genes=genes_needed)
    # Only the small subset of LR genes is densified (tiny memory footprint even at 250k cells)
    X = X_raw.toarray().astype(float) if sparse.issparse(X_raw) else np.asarray(X_raw, dtype=float)
    gene_idx = {g: i for i, g in enumerate(genes_needed)}
    ct_labels = ct_series.loc[cell_ids].astype(str).to_numpy()
    uniq_cts = sorted(np.unique(ct_labels))
    ct_masks = {ct: (ct_labels == ct) for ct in uniq_cts}

    means = {ct: np.mean(X[mask], axis=0) for ct, mask in ct_masks.items()}
    pcts = {ct: np.mean(X[mask] > 0, axis=0) for ct, mask in ct_masks.items()}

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

    use_geom = score_method.lower() == "geometric"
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
                ml, mr = float(means[src][li]), float(means[tgt][ri])
                pl, pr = perm_means[src][:, li], perm_means[tgt][:, ri]
                if use_geom:
                    obs_score = float(np.sqrt(max(ml, 0.0) * max(mr, 0.0)))
                    null_scores = np.sqrt(np.maximum(pl, 0.0) * np.maximum(pr, 0.0))
                else:
                    obs_score = 0.5 * (ml + mr)
                    null_scores = 0.5 * (pl + pr)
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
    expr_cells: pd.DataFrame | Any,
    root_cell_idx: int | None = None,
    n_pcs: int = 10,
    n_neighbors: int = 15,
    n_dcs: int = 5,
    method: str = "diffusion",
) -> pd.DataFrame:
    """Compute sparse-safe CytoTRACE-like stemness score and true Diffusion / Geodesic Pseudotime.

    `method="diffusion"` implements Haghverdi et al. (2016) locally-scaled Gaussian kNN diffusion map
    pseudotime (exact mathematical core of scanpy.tl.dpt); `method="geodesic"` computes kNN shortest
    path distances; `method="euclidean"` uses direct PCA distance.
    """
    X, cell_ids, _ = _extract_matrix_and_labels(expr_cells)
    is_sp = sparse.issparse(X)
    n_cells, n_genes = X.shape

    # 1. Sparse-safe CytoTRACE-like stemness score (number of expressed genes -> correlated gene signature)
    if is_sp:
        gene_counts = np.asarray((X > 0).sum(axis=1)).ravel().astype(float)
    else:
        gene_counts = np.sum(X > 0, axis=1).astype(float)

    gc_c = gene_counts - np.mean(gene_counts)
    gc_sd = float(np.std(gc_c))

    if gc_sd > 0:
        if is_sp:
            col_mean = np.asarray(X.mean(axis=0)).ravel()
            col_mean_sq = np.asarray(X.power(2).mean(axis=0)).ravel()
            X_sd = np.sqrt(np.maximum(col_mean_sq - col_mean ** 2, 0.0))
            valid = X_sd > 1e-8
            cov = np.asarray(gc_c @ X).ravel() / float(n_cells)
            corrs = np.zeros(n_genes, dtype=float)
            corrs[valid] = cov[valid] / (gc_sd * X_sd[valid])
            top_k = max(5, min(200, n_genes // 4))
            top_idx = np.argsort(-corrs)[:top_k]
            raw_stem = np.asarray(X[:, top_idx].mean(axis=1)).ravel()
        else:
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

    # 2. Low-dimensional embedding (TruncatedSVD for sparse, PCA for dense)
    k_pca = max(2, min(n_pcs, n_cells - 1, n_genes - 1 if is_sp else n_genes))
    if is_sp:
        pcs = TruncatedSVD(n_components=k_pca, random_state=42).fit_transform(X)
    else:
        pcs = PCA(n_components=k_pca, random_state=42).fit_transform(X)

    root = int(root_cell_idx) if root_cell_idx is not None else int(np.argmax(stem_score))
    meth = method.lower()

    if meth == "euclidean" or n_cells < 6:
        dists = np.linalg.norm(pcs - pcs[root], axis=1)
    else:
        k_nn = max(3, min(n_neighbors, n_cells - 1))
        nbrs = NearestNeighbors(n_neighbors=k_nn + 1, metric="euclidean").fit(pcs)
        knn_d, knn_i = nbrs.kneighbors(pcs)
        # Drop self-neighbor (col 0)
        knn_d = knn_d[:, 1:]
        knn_i = knn_i[:, 1:]

        if meth == "geodesic":
            rows_idx = np.repeat(np.arange(n_cells), k_nn)
            cols_idx = knn_i.ravel()
            g_sp = sparse.csr_matrix((knn_d.ravel(), (rows_idx, cols_idx)), shape=(n_cells, n_cells))
            g_sym = g_sp.maximum(g_sp.T)
            dists = shortest_path(g_sym, directed=False, indices=root)
            finite = np.isfinite(dists)
            if not np.all(finite):
                max_f = float(np.max(dists[finite])) if np.any(finite) else 1.0
                dists = np.where(finite, dists, max_f * 1.1)
        else:
            # Locally-scaled Gaussian kernel diffusion map (Haghverdi et al. 2016)
            sigma = np.maximum(knn_d[:, -1], 1e-6)
            rows_idx = np.repeat(np.arange(n_cells), k_nn)
            cols_idx = knn_i.ravel()
            sig_i = sigma[rows_idx]
            sig_j = sigma[cols_idx]
            denom = sig_i ** 2 + sig_j ** 2
            prefactor = np.sqrt((2.0 * sig_i * sig_j) / denom)
            w_vals = prefactor * np.exp(-(knn_d.ravel() ** 2) / denom)
            W = sparse.csr_matrix((w_vals, (rows_idx, cols_idx)), shape=(n_cells, n_cells))
            W = 0.5 * (W + W.T)
            deg = np.asarray(W.sum(axis=1)).ravel()
            inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
            D_inv = sparse.diags(inv_sqrt_d)
            T_sym = D_inv @ W @ D_inv

            n_eigs = min(n_dcs + 1, n_cells - 2)
            if n_cells <= 500:
                evals, evecs = np.linalg.eigh(T_sym.toarray())
                order = np.argsort(evals)[::-1]
                evals = evals[order[:n_eigs]]
                evecs = evecs[:, order[:n_eigs]]
            else:
                evals, evecs = eigsh(T_sym, k=n_eigs, which="LA")
                order = np.argsort(evals)[::-1]
                evals = evals[order]
                evecs = evecs[:, order]

            # Multi-scale diffusion coordinates M_j = (lambda_j / (1 - lambda_j)) * phi_j for j >= 1
            lam = np.clip(evals[1:], -0.99, 0.995)
            phi = evecs[:, 1:]
            scale = lam / np.maximum(1.0 - lam, 1e-3)
            M = phi * scale[None, :]
            dists = np.linalg.norm(M - M[root], axis=1)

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
        index=cell_ids,
    )


def audit_malignant_cnv_proxy(
    expr_cells: pd.DataFrame | Any,
    genomic_gene_order: Sequence[str] | Sequence[tuple[str, str]],
    celltypes: pd.Series | str,
    ref_celltypes: Sequence[str],
    gene_chrom_map: dict[str, str] | None = None,
    window_size: int = 15,
    clip_val: float = 3.0,
) -> pd.DataFrame:
    """Chromosome-bounded inferCNV-style sliding-window CNV proxy & malignancy classification.

    When `gene_chrom_map` is supplied (or `genomic_gene_order` contains `(gene, chrom)` tuples),
    smoothing is strictly isolated within each chromosome to prevent cross-chromosome bleed.
    """
    if genomic_gene_order and isinstance(genomic_gene_order[0], tuple):
        ordered_pairs = [(str(g), str(ch)) for g, ch in genomic_gene_order]  # type: ignore[misc]
    elif gene_chrom_map is not None:
        ordered_pairs = [(str(g), str(gene_chrom_map.get(str(g), "UNKNOWN"))) for g in genomic_gene_order]
    else:
        ordered_pairs = [(str(g), "ALL") for g in genomic_gene_order]

    all_avail = (
        set(expr_cells.var_names.astype(str))
        if _is_anndata(expr_cells)
        else set(expr_cells.columns.astype(str))
    )
    filtered_pairs = [(g, ch) for g, ch in ordered_pairs if g in all_avail]
    ordered_genes = [g for g, _ in filtered_pairs]
    chroms = [ch for _, ch in filtered_pairs]
    if len(ordered_genes) < min(window_size, 5):
        raise ValueError(
            f"Need at least {min(window_size, 5)} ordered genes; found {len(ordered_genes)}."
        )

    X_raw, cell_ids, _ = _extract_matrix_and_labels(expr_cells, genes=ordered_genes)
    X = X_raw.toarray().astype(float) if sparse.issparse(X_raw) else np.asarray(X_raw, dtype=float)
    ct_series = expr_cells.obs[celltypes] if (_is_anndata(expr_cells) and isinstance(celltypes, str)) else celltypes
    ct = ct_series.loc[cell_ids].astype(str)
    ref_mask = ct.isin(ref_celltypes).to_numpy()
    if ref_mask.sum() < 5:
        raise ValueError("Need at least 5 reference normal cells to baseline CNV proxy.")

    ref_mean = np.mean(X[ref_mask], axis=0, keepdims=True)
    resid = np.clip(X - ref_mean, -clip_val, clip_val)

    # Chromosome-bounded edge-normalized sliding-window smoothing (no cross-chromosome bleed)
    smoothed = np.empty_like(resid)
    # Identify contiguous chromosome spans
    spans: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(chroms) + 1):
        if i == len(chroms) or chroms[i] != chroms[start]:
            spans.append((start, i))
            start = i

    for s_idx, e_idx in spans:
        block = resid[:, s_idx:e_idx]
        blen = e_idx - s_idx
        eff_w = max(1, min(window_size, blen))
        if eff_w == 1:
            smoothed[:, s_idx:e_idx] = block
            continue
        # Edge-normalized rolling mean via prefix sums (O(N * G), fully vectorized)
        half_l = eff_w // 2
        half_r = eff_w - 1 - half_l
        pad = np.pad(block, ((0, 0), (half_l, half_r)), mode="constant", constant_values=0.0)
        cs = np.concatenate([np.zeros((block.shape[0], 1)), np.cumsum(pad, axis=1)], axis=1)
        win_sum = cs[:, eff_w:] - cs[:, :-eff_w]
        ones_pad = np.pad(np.ones(blen, dtype=float), (half_l, half_r), mode="constant", constant_values=0.0)
        ones_cs = np.concatenate([[0.0], np.cumsum(ones_pad)])
        counts = ones_cs[eff_w:] - ones_cs[:-eff_w]
        smoothed[:, s_idx:e_idx] = win_sum / np.maximum(counts[None, :], 1.0)

    # Re-center each cell to remove global library shift
    smoothed = smoothed - np.mean(smoothed, axis=1, keepdims=True)
    cnv_signal = np.mean(smoothed ** 2, axis=1)

    # Vectorized Tirosh/inferCNV dual-metric correlation to top putative malignant profile
    non_ref_idx = np.where(~ref_mask)[0]
    if len(non_ref_idx) >= 5:
        top_n = max(3, int(len(non_ref_idx) * 0.1))
        top_cells = non_ref_idx[np.argsort(-cnv_signal[non_ref_idx])[:top_n]]
        malig_profile = np.mean(smoothed[top_cells], axis=0)
        mp_c = malig_profile - np.mean(malig_profile)
        mp_norm = float(np.linalg.norm(mp_c))
        if mp_norm > 0:
            s_c = smoothed - np.mean(smoothed, axis=1, keepdims=True)
            s_norm = np.linalg.norm(s_c, axis=1)
            cnv_corr = np.where(s_norm > 0, (s_c @ mp_c) / np.maximum(s_norm * mp_norm, 1e-18), 0.0)
        else:
            cnv_corr = np.zeros(X.shape[0], dtype=float)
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
        index=cell_ids,
    )

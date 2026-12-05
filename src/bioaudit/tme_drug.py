"""Tumor Microenvironment (TME) scoring, NNLS/Nu-SVR bulk deconvolution, and Ridge IC50 drug sensitivity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.svm import NuSVR
from statsmodels.stats.multitest import multipletests

from .datasets import build_default_tme_signature_matrix
from .gates import audit_matrix_scale

TME_LINEAGE_SIGNATURES: dict[str, list[str]] = {
    "CD8_T": ["CD8A", "CD8B", "GZMA", "GZMB", "PRF1", "NKG7"],
    "Treg": ["FOXP3", "IL2RA", "CTLA4", "TIGIT", "IKZF2"],
    "NK_cell": ["GNLY", "KLRD1", "KLRK1", "NCAM1", "NCR1"],
    "B_cell": ["MS4A1", "CD79A", "CD79B", "CD19", "BANK1"],
    "Macrophage_M1": ["CD80", "CD86", "NOS2", "CXCL9", "CXCL10", "IL1B"],
    "Macrophage_M2": ["CD163", "MRC1", "MSR1", "TGFB1", "IL10", "ARG1"],
    "CAF_Stromal": ["COL1A1", "COL1A2", "COL3A1", "FAP", "ACTA2", "PDGFRB", "LUM", "DCN"],
    "Endothelial": ["PECAM1", "CDH5", "VWF", "KDR", "ENG", "CLDN5"],
    "Adipocyte": ["FABP4", "ADIPOQ", "PLIN1", "LPL", "PPARG", "CIDEC"],
    "Epithelial_Tumor": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "ESR1"],
}

IMMUNE_CHECKPOINTS: list[str] = [
    "PDCD1", "CD274", "PDCD1LG2", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "IDO1",
]


def score_tme_microenvironment(
    expr: pd.DataFrame,
    signatures: dict[str, list[str]] | None = None,
    min_genes: int = 2,
) -> pd.DataFrame:
    """Compute Z-standardized 10-lineage TME scores plus Immune/Stromal/Purity composites."""
    sigs = signatures or TME_LINEAGE_SIGNATURES
    row_mean = expr.mean(axis=1)
    row_std = expr.std(axis=1, ddof=1).replace(0, np.nan)
    z_expr = expr.sub(row_mean, axis=0).div(row_std, axis=0).dropna(how="all")

    out: dict[str, pd.Series] = {}
    for name, markers in sigs.items():
        present = [g for g in markers if g in z_expr.index]
        if len(present) >= min_genes:
            out[name] = z_expr.loc[present].mean(axis=0)

    tme = pd.DataFrame(out, index=expr.columns)

    immune_cols = [c for c in ["CD8_T", "Treg", "NK_cell", "B_cell", "Macrophage_M1", "Macrophage_M2"] if c in tme.columns]
    stromal_cols = [c for c in ["CAF_Stromal", "Endothelial", "Adipocyte"] if c in tme.columns]

    if immune_cols:
        tme["ImmuneScore"] = tme[immune_cols].mean(axis=1)
    if stromal_cols:
        tme["StromalScore"] = tme[stromal_cols].mean(axis=1)
    if "ImmuneScore" in tme.columns and "StromalScore" in tme.columns:
        tme["ESTIMATE_Composite"] = 0.5 * (tme["ImmuneScore"] + tme["StromalScore"])
        tme["TumorPurity_Proxy"] = 1.0 / (1.0 + np.exp(tme["ESTIMATE_Composite"]))
    return tme


def correlate_target_with_tme(
    target_expr: pd.Series,
    tme_scores: pd.DataFrame,
) -> pd.DataFrame:
    """Spearman correlation audit of a target gene against TME lineages and purity."""
    common = target_expr.index.intersection(tme_scores.index)
    y = target_expr.loc[common].astype(float)
    rows: list[dict[str, Any]] = []
    for col in tme_scores.columns:
        x = tme_scores.loc[common, col].astype(float)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 6 or x[mask].nunique() < 2 or y[mask].nunique() < 2:
            continue
        r, p = stats.spearmanr(y[mask], x[mask])
        rows.append(
            {
                "tme_feature": col,
                "n": int(mask.sum()),
                "spearman_r": float(r),
                "p_val": float(p),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["fdr_bh"] = multipletests(df["p_val"].values, method="fdr_bh")[1]
        df = df.sort_values("p_val").reset_index(drop=True)
    return df


def deconvolve_bulk_tme(
    expr: pd.DataFrame,
    sig_matrix: pd.DataFrame | None = None,
    method: str = "nnls",
    is_log2: bool | None = None,
    n_perm: int = 100,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """True linear-space bulk deconvolution via NNLS (EPIC-style) or Nu-SVR (CIBERSORT-style).

    Automatically detects log2 matrices and anti-logs (`2^x - 1`) into linear space before solving
    `y ≈ S w` (w >= 0, sum(w) = 1), returning `(proportions_df [samples x celltypes], qc_df)`.
    """
    m = method.lower()
    if m not in ("nnls", "svr"):
        raise ValueError(f"Unsupported deconvolution method '{method}'. Use 'nnls' or 'svr'.")

    sig = sig_matrix.copy() if sig_matrix is not None else build_default_tme_signature_matrix()
    common_genes = expr.index.intersection(sig.index)
    if len(common_genes) < max(8, sig.shape[1]):
        raise ValueError(
            f"Need at least {max(8, sig.shape[1])} overlapping genes with signature matrix; found {len(common_genes)}."
        )

    expr_all_vals = expr.to_numpy(dtype=float)
    if is_log2 is None:
        scale_status = audit_matrix_scale(expr_all_vals)["status"]
        convert_from_log2 = scale_status == "already_log2"
    else:
        convert_from_log2 = bool(is_log2)

    Y_sub = expr.loc[common_genes].to_numpy(dtype=float)
    if convert_from_log2:
        Y_sub = np.maximum(np.power(2.0, np.clip(Y_sub, -5.0, 25.0)) - 1.0, 0.0)
        Y_pool = np.maximum(np.power(2.0, np.clip(expr_all_vals, -5.0, 25.0)) - 1.0, 0.0)
    else:
        Y_sub = np.maximum(Y_sub, 0.0)
        Y_pool = np.maximum(expr_all_vals, 0.0)

    S = np.maximum(sig.loc[common_genes].to_numpy(dtype=float), 0.0)
    celltypes = list(sig.columns)
    samples = list(expr.columns)
    n_sig_genes, n_ct = S.shape

    def _solve_one(y_vec: np.ndarray) -> tuple[np.ndarray, float, float]:
        if m == "nnls":
            col_norms = np.maximum(np.linalg.norm(S, axis=0), 1e-12)
            S_sc = S / col_norms[None, :]
            y_norm = float(np.linalg.norm(y_vec))
            if y_norm <= 1e-12:
                return np.full(n_ct, 1.0 / n_ct), 0.0, np.nan
            y_sc = y_vec / y_norm
            w_raw, _ = optimize.nnls(S_sc, y_sc)
            w_orig = w_raw / col_norms
            recon = S @ w_orig
            w_sum = float(np.sum(w_orig))
            frac = w_orig / w_sum if w_sum > 0 else np.full(n_ct, 1.0 / n_ct)
            r_val = float(np.corrcoef(y_vec, recon)[0, 1]) if (np.std(y_vec) > 0 and np.std(recon) > 0) else 0.0
            y_z = (y_vec - np.mean(y_vec)) / max(float(np.std(y_vec)), 1e-12)
            rc_z = (recon - np.mean(recon)) / max(float(np.std(recon)), 1e-12)
            rmse = float(np.sqrt(np.mean((y_z - rc_z) ** 2)))
            return frac, r_val, rmse

        # CIBERSORT-style Nu-SVR over nu in (0.25, 0.5, 0.75) in Z-standardized gene space
        s_mu, s_sd = np.mean(S, axis=0), np.std(S, axis=0)
        S_z = (S - s_mu[None, :]) / np.where(s_sd > 1e-12, s_sd, 1.0)[None, :]
        y_sd = float(np.std(y_vec))
        if y_sd <= 1e-12:
            return np.full(n_ct, 1.0 / n_ct), 0.0, np.nan
        y_z = (y_vec - float(np.mean(y_vec))) / y_sd

        best_rmse = float("inf")
        best_frac = np.full(n_ct, 1.0 / n_ct)
        best_r = 0.0
        for nu in (0.25, 0.5, 0.75):
            svr = NuSVR(kernel="linear", nu=nu, C=1.0, tol=1e-3, max_iter=-1)
            svr.fit(S_z, y_z)
            w = np.clip(svr.coef_.ravel(), 0.0, None)
            w_sum = float(np.sum(w))
            if w_sum <= 0:
                continue
            frac_c = w / w_sum
            recon = S_z @ frac_c
            rc_sd = float(np.std(recon))
            rc_z = (recon - float(np.mean(recon))) / rc_sd if rc_sd > 1e-12 else recon
            rmse_c = float(np.sqrt(np.mean((y_z - rc_z) ** 2)))
            if rmse_c < best_rmse:
                best_rmse = rmse_c
                best_frac = frac_c
                best_r = float(np.corrcoef(y_z, recon)[0, 1]) if rc_sd > 1e-12 else 0.0
        return best_frac, best_r, best_rmse

    rng = np.random.default_rng(seed)
    null_corrs = np.empty(max(0, n_perm), dtype=float)
    flat_pool = Y_pool[np.isfinite(Y_pool)]
    if n_perm > 0 and flat_pool.size >= n_sig_genes:
        for p_i in range(n_perm):
            y_null = rng.choice(flat_pool, size=n_sig_genes, replace=False)
            _, r_null, _ = _solve_one(y_null)
            null_corrs[p_i] = r_null

    prop_rows: list[np.ndarray] = []
    qc_rows: list[dict[str, Any]] = []
    for s_i, s_name in enumerate(samples):
        y_s = Y_sub[:, s_i]
        frac, r_val, rmse = _solve_one(y_s)
        pval = (
            float((np.sum(null_corrs >= r_val) + 1) / (len(null_corrs) + 1))
            if len(null_corrs) > 0
            else np.nan
        )
        prop_rows.append(frac)
        qc_rows.append(
            {
                "sample_id": str(s_name),
                "method": m,
                "n_sig_genes": int(n_sig_genes),
                "pearson_r": float(r_val),
                "rmse": float(rmse),
                "p_val": pval,
            }
        )

    prop_df = pd.DataFrame(prop_rows, index=samples, columns=celltypes)
    qc_df = pd.DataFrame(qc_rows)
    return prop_df, qc_df


def predict_drug_sensitivity_ridge(
    train_expr: pd.DataFrame,
    train_ic50: pd.DataFrame,
    test_expr: pd.DataFrame,
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0),
    align_zscore: bool = True,
    cv_folds: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Geeleher / oncoPredict-aligned Ridge regression IC50 predictor."""
    common_genes = train_expr.index.intersection(test_expr.index)
    if len(common_genes) < 10:
        raise ValueError(f"Need >=10 overlapping genes for Ridge IC50 prediction; got {len(common_genes)}.")

    common_lines = train_expr.columns.intersection(train_ic50.index)
    X_tr = train_expr.loc[common_genes, common_lines].T.to_numpy(dtype=float)
    X_te = test_expr.loc[common_genes].T.to_numpy(dtype=float)

    if align_zscore:
        tr_mu, tr_sd = np.mean(X_tr, axis=0), np.std(X_tr, axis=0, ddof=1)
        te_mu, te_sd = np.mean(X_te, axis=0), np.std(X_te, axis=0, ddof=1)
        keep = (tr_sd > 1e-8) & (te_sd > 1e-8)
        X_tr = (X_tr[:, keep] - tr_mu[keep]) / tr_sd[keep]
        X_te = (X_te[:, keep] - te_mu[keep]) / te_sd[keep]

    preds: dict[str, np.ndarray] = {}
    qc_rows: list[dict[str, Any]] = []
    kf = KFold(n_splits=min(cv_folds, len(common_lines)), shuffle=True, random_state=seed)

    for drug in train_ic50.columns:
        y = train_ic50.loc[common_lines, drug].to_numpy(dtype=float)
        valid = np.isfinite(y)
        if valid.sum() < 12:
            continue
        X_v, y_v = X_tr[valid], y[valid]
        model = RidgeCV(alphas=alphas)
        oof = cross_val_predict(model, X_v, y_v, cv=kf)
        cv_r, cv_p = stats.pearsonr(y_v, oof)
        model.fit(X_v, y_v)
        preds[drug] = model.predict(X_te)
        qc_rows.append(
            {
                "drug": drug,
                "n_train": int(valid.sum()),
                "n_genes": int(X_v.shape[1]),
                "selected_alpha": float(model.alpha_),
                "cv_pearson_r": float(cv_r),
                "cv_p_val": float(cv_p),
            }
        )

    pred_df = pd.DataFrame(preds, index=test_expr.columns)
    qc_df = pd.DataFrame(qc_rows)
    return pred_df, qc_df


def correlate_target_with_drugs(
    target_expr: pd.Series,
    predicted_ic50: pd.DataFrame,
) -> pd.DataFrame:
    """Correlate target gene expression with predicted drug IC50 (r < 0 => higher expression = more sensitive)."""
    common = target_expr.index.intersection(predicted_ic50.index)
    y = target_expr.loc[common].astype(float)
    rows: list[dict[str, Any]] = []
    for drug in predicted_ic50.columns:
        x = predicted_ic50.loc[common, drug].astype(float)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 8:
            continue
        r, p = stats.spearmanr(y[mask], x[mask])
        rows.append(
            {
                "drug": drug,
                "n": int(mask.sum()),
                "spearman_r": float(r),
                "p_val": float(p),
                "direction": "High_Expr_Sensitive" if r < 0 else "High_Expr_Resistant",
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["fdr_bh"] = multipletests(df["p_val"].values, method="fdr_bh")[1]
        df = df.sort_values("p_val").reset_index(drop=True)
    return df

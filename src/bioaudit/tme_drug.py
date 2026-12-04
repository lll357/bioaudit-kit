"""Tumor Microenvironment (TME) scoring and Ridge-regression IC50 drug sensitivity predictor."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from statsmodels.stats.multitest import multipletests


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
    """Compute Z-standardized 10-lineage TME scores plus Immune/Stromal/Purity composites.

    Parameters
    ----------
    expr : pd.DataFrame
        Expression matrix (genes x samples).
    """
    sigs = signatures or TME_LINEAGE_SIGNATURES
    # Gene-wise Z-score across samples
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
        # Monotonic purity proxy in (0, 1): higher Immune+Stromal -> lower tumor purity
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


def predict_drug_sensitivity_ridge(
    train_expr: pd.DataFrame,
    train_ic50: pd.DataFrame,
    test_expr: pd.DataFrame,
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0),
    align_zscore: bool = True,
    cv_folds: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Geeleher / oncoPredict-aligned Ridge regression IC50 predictor.

    Parameters
    ----------
    train_expr : pd.DataFrame
        Reference pharmacogenomic expression matrix (genes x reference_cell_lines).
    train_ic50 : pd.DataFrame
        Reference log(IC50) matrix (reference_cell_lines x drugs).
    test_expr : pd.DataFrame
        Target cohort expression matrix (genes x patient_samples).

    Returns
    -------
    (predicted_ic50_df [samples x drugs], model_qc_df)
    """
    common_genes = train_expr.index.intersection(test_expr.index)
    if len(common_genes) < 10:
        raise ValueError(f"Need >=10 overlapping genes for Ridge IC50 prediction; got {len(common_genes)}.")

    common_lines = train_expr.columns.intersection(train_ic50.index)
    X_tr = train_expr.loc[common_genes, common_lines].T.to_numpy(dtype=float)
    X_te = test_expr.loc[common_genes].T.to_numpy(dtype=float)

    if align_zscore:
        # Homogenize train and test cohorts independently (Geeleher / ComBat-style shift/scale removal)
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

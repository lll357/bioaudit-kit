"""Anti-leakage Machine Learning Benchmark: Nested CV, Calibration, DCA, Permutation Importance."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def compute_decision_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute Vickers & Elkin (2006) Decision Curve Analysis (DCA) net benefit."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    n = len(y)
    prev = float(np.mean(y))
    grid = thresholds if thresholds is not None else np.linspace(0.05, 0.80, 16)

    rows = []
    for pt in grid:
        pred_pos = p >= pt
        tp = int(np.sum(pred_pos & (y == 1)))
        fp = int(np.sum(pred_pos & (y == 0)))
        weight = pt / (1.0 - pt)
        nb_model = (tp / n) - (fp / n) * weight
        nb_all = prev - (1.0 - prev) * weight
        rows.append(
            {
                "threshold": float(pt),
                "net_benefit_model": float(nb_model),
                "net_benefit_all": float(nb_all),
                "net_benefit_none": 0.0,
            }
        )
    return pd.DataFrame(rows)


def _default_model_specs(n_features: int, seed: int) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    k_opts: list[Any] = [k for k in (5, 10, 20) if k < n_features] + ["all"]

    return {
        "Logistic_L2": (
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("vt", VarianceThreshold()),
                    ("sc", StandardScaler()),
                    ("sel", SelectKBest(score_func=f_classif)),
                    ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
            {"sel__k": k_opts, "clf__C": [0.1, 1.0, 10.0]},
        ),
        "Logistic_ElasticNet": (
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("vt", VarianceThreshold()),
                    ("sc", StandardScaler()),
                    ("sel", SelectKBest(score_func=f_classif)),
                    (
                        "clf",
                        LogisticRegression(
                            solver="saga",
                            l1_ratio=0.5,
                            max_iter=4000,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            {"sel__k": k_opts, "clf__C": [0.2, 1.0, 5.0]},
        ),
        "RandomForest": (
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("vt", VarianceThreshold()),
                    ("sel", SelectKBest(score_func=f_classif)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=150,
                            min_samples_leaf=3,
                            random_state=seed,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            {"sel__k": k_opts, "clf__max_depth": [3, 6]},
        ),
        "GradientBoosting": (
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("vt", VarianceThreshold()),
                    ("sel", SelectKBest(score_func=f_classif)),
                    (
                        "clf",
                        GradientBoostingClassifier(
                            n_estimators=80,
                            learning_rate=0.05,
                            max_depth=2,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            {"sel__k": k_opts, "clf__max_depth": [2, 3]},
        ),
        "HistGradientBoosting": (
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("vt", VarianceThreshold()),
                    ("sel", SelectKBest(score_func=f_classif)),
                    (
                        "clf",
                        HistGradientBoostingClassifier(
                            max_iter=80,
                            learning_rate=0.05,
                            min_samples_leaf=5,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            {"sel__k": k_opts, "clf__max_depth": [3, 5]},
        ),
    }


def run_nested_cv_classification_benchmark(
    X: pd.DataFrame,
    y: pd.Series,
    outer_folds: int = 5,
    inner_folds: int = 3,
    external_X: pd.DataFrame | None = None,
    external_y: pd.Series | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Strict anti-leakage Nested CV benchmark with ROC/PR-AUC, Brier, Calibration, DCA & Importance.

    All imputation, scaling, feature selection, and hyperparameter tuning happen strictly inside
    each training split—never touching the outer validation fold or external cohort.
    """
    X_arr = X.to_numpy(dtype=float)
    y_arr = np.asarray(y, dtype=int)
    feature_names = list(X.columns)

    min_class = int(min(np.sum(y_arr == 0), np.sum(y_arr == 1)))
    n_outer = min(outer_folds, min_class)
    n_inner = min(inner_folds, max(2, min_class - 1))
    if n_outer < 2:
        raise ValueError("Need at least 2 observations per class for nested CV.")

    outer_cv = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    specs = _default_model_specs(X_arr.shape[1], seed=seed)

    summary_rows: list[dict[str, Any]] = []
    oof_probs: dict[str, np.ndarray] = {}
    dca_tables: dict[str, pd.DataFrame] = {}
    cal_tables: dict[str, pd.DataFrame] = {}
    best_model_name = ""
    best_auc = -1.0
    best_fitted_pipe: Pipeline | None = None

    for name, (pipe, param_grid) in specs.items():
        oof = np.zeros(len(y_arr), dtype=float)
        fold_aucs: list[float] = []

        for tr_idx, va_idx in outer_cv.split(X_arr, y_arr):
            inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
            gs = GridSearchCV(
                estimator=clone(pipe),
                param_grid=param_grid,
                scoring="roc_auc",
                cv=inner_cv,
                n_jobs=1,
                refit=True,
            )
            gs.fit(X_arr[tr_idx], y_arr[tr_idx])
            prob_va = gs.predict_proba(X_arr[va_idx])[:, 1]
            oof[va_idx] = prob_va
            if len(np.unique(y_arr[va_idx])) == 2:
                fold_aucs.append(float(roc_auc_score(y_arr[va_idx], prob_va)))

        oof_auc = float(roc_auc_score(y_arr, oof))
        oof_ap = float(average_precision_score(y_arr, oof))
        brier = float(brier_score_loss(y_arr, oof))

        # Fit final model on full training cohort with inner CV for external eval & importance
        final_gs = GridSearchCV(
            estimator=clone(pipe),
            param_grid=param_grid,
            scoring="roc_auc",
            cv=StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed),
            n_jobs=1,
            refit=True,
        )
        final_gs.fit(X_arr, y_arr)

        ext_auc = np.nan
        ext_brier = np.nan
        if external_X is not None and external_y is not None:
            ext_prob = final_gs.predict_proba(external_X[feature_names].to_numpy(dtype=float))[:, 1]
            ext_y_arr = np.asarray(external_y, dtype=int)
            ext_auc = float(roc_auc_score(ext_y_arr, ext_prob))
            ext_brier = float(brier_score_loss(ext_y_arr, ext_prob))

        oof_probs[name] = oof
        dca_tables[name] = compute_decision_curve(y_arr, oof)
        prob_true, prob_pred = calibration_curve(y_arr, oof, n_bins=min(8, max(4, len(y_arr) // 15)), strategy="quantile")
        cal_tables[name] = pd.DataFrame({"pred_prob": prob_pred, "obs_freq": prob_true})

        summary_rows.append(
            {
                "model": name,
                "oof_roc_auc": oof_auc,
                "fold_auc_mean": float(np.mean(fold_aucs)) if fold_aucs else np.nan,
                "fold_auc_sd": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
                "oof_pr_auc": oof_ap,
                "oof_brier": brier,
                "external_roc_auc": ext_auc,
                "external_brier": ext_brier,
                "best_params": str(final_gs.best_params_),
            }
        )

        if oof_auc > best_auc:
            best_auc = oof_auc
            best_model_name = name
            best_fitted_pipe = final_gs.best_estimator_

    # Permutation importance on best model (using external set if provided, else training set)
    imp_df = pd.DataFrame(columns=["feature", "importance_mean", "importance_sd"])
    if best_fitted_pipe is not None:
        eval_X = external_X[feature_names].to_numpy(dtype=float) if external_X is not None else X_arr
        eval_y = np.asarray(external_y, dtype=int) if external_y is not None else y_arr
        pi = permutation_importance(
            best_fitted_pipe, eval_X, eval_y, scoring="roc_auc", n_repeats=15, random_state=seed, n_jobs=1
        )
        imp_df = (
            pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance_mean": pi.importances_mean,
                    "importance_sd": pi.importances_std,
                }
            )
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True)
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("oof_roc_auc", ascending=False).reset_index(drop=True)
    return {
        "summary": summary_df,
        "best_model": best_model_name,
        "oof_probs": oof_probs,
        "dca": dca_tables,
        "calibration": cal_tables,
        "feature_importance": imp_df,
    }


def run_survival_cv_benchmark(
    df: pd.DataFrame,
    feature_cols: list[str],
    time_col: str,
    event_col: str,
    penalizers: tuple[float, ...] = (0.01, 0.1, 1.0, 5.0),
    n_folds: int = 5,
    external_df: pd.DataFrame | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Strict anti-leakage K-fold CV penalized CoxPH prognostic benchmark."""
    sub = df[[time_col, event_col] + feature_cols].dropna().copy()
    sub = sub[sub[time_col] > 0].reset_index(drop=True)
    kf = KFold(n_splits=min(n_folds, len(sub) // 10), shuffle=True, random_state=seed)

    rows = []
    best_pen = penalizers[0]
    best_c = -1.0
    oof_best = np.zeros(len(sub), dtype=float)

    for pen in penalizers:
        oof_risk = np.zeros(len(sub), dtype=float)
        for tr_idx, va_idx in kf.split(sub):
            tr = sub.iloc[tr_idx].copy()
            va = sub.iloc[va_idx].copy()
            # Standardize strictly using training-fold mean/SD
            mu = tr[feature_cols].mean()
            sd = tr[feature_cols].std(ddof=1).replace(0, 1.0)
            tr[feature_cols] = (tr[feature_cols] - mu) / sd
            va[feature_cols] = (va[feature_cols] - mu) / sd

            cph = CoxPHFitter(penalizer=pen)
            cph.fit(tr, duration_col=time_col, event_col=event_col)
            oof_risk[va_idx] = cph.predict_partial_hazard(va[feature_cols]).to_numpy()

        c_idx = float(concordance_index(sub[time_col], -oof_risk, sub[event_col]))
        rows.append({"penalizer": pen, "oof_c_index": c_idx})
        if c_idx > best_c:
            best_c = c_idx
            best_pen = pen
            oof_best = oof_risk

    # Final model on full training set for external validation
    ext_c = np.nan
    if external_df is not None:
        ext = external_df[[time_col, event_col] + feature_cols].dropna().copy()
        ext = ext[ext[time_col] > 0].copy()
        tr_full = sub.copy()
        mu = tr_full[feature_cols].mean()
        sd = tr_full[feature_cols].std(ddof=1).replace(0, 1.0)
        tr_full[feature_cols] = (tr_full[feature_cols] - mu) / sd
        ext[feature_cols] = (ext[feature_cols] - mu) / sd
        final_cph = CoxPHFitter(penalizer=best_pen)
        final_cph.fit(tr_full, duration_col=time_col, event_col=event_col)
        ext_risk = final_cph.predict_partial_hazard(ext[feature_cols]).to_numpy()
        ext_c = float(concordance_index(ext[time_col], -ext_risk, ext[event_col]))

    return {
        "cv_table": pd.DataFrame(rows).sort_values("oof_c_index", ascending=False).reset_index(drop=True),
        "best_penalizer": float(best_pen),
        "oof_c_index": float(best_c),
        "external_c_index": ext_c,
        "oof_risk_scores": oof_best,
    }

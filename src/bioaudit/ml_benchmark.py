"""Anti-leakage Machine Learning Benchmark: Fold-Cached Nested CV, DeLong ROC Test, Calibration, DCA, XGBoost/SHAP."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from scipy import stats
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
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _delong_covariance(y_true: np.ndarray, probs_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sun & Xu (2014) fast exact O(N log N) DeLong AUC and covariance matrix estimator."""
    y = np.asarray(y_true, dtype=int)
    pos_mask = y == 1
    neg_mask = y == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m < 2 or n < 2:
        raise ValueError("DeLong test requires at least 2 positive and 2 negative observations.")

    k = probs_matrix.shape[0]
    v10 = np.empty((k, m), dtype=float)
    v01 = np.empty((k, n), dtype=float)
    aucs = np.empty(k, dtype=float)

    for idx in range(k):
        scores = np.asarray(probs_matrix[idx], dtype=float)
        pos_s = scores[pos_mask]
        neg_s = scores[neg_mask]
        all_s = np.concatenate([pos_s, neg_s])
        tx = stats.rankdata(pos_s, method="average")
        ty = stats.rankdata(neg_s, method="average")
        tz = stats.rankdata(all_s, method="average")
        v10[idx] = (tz[:m] - tx) / float(n)
        v01[idx] = 1.0 - (tz[m:] - ty) / float(m)
        aucs[idx] = float(np.mean(v10[idx]))

    s10 = np.cov(v10, ddof=1) if k > 1 else np.array([[float(np.var(v10[0], ddof=1))]])
    s01 = np.cov(v01, ddof=1) if k > 1 else np.array([[float(np.var(v01[0], ddof=1))]])
    cov = s10 / float(m) + s01 / float(n)
    return aucs, np.atleast_2d(cov)


def delong_roc_ci(y_true: np.ndarray, y_prob: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Exact DeLong ROC-AUC, SE, and two-sided (1 - alpha) confidence interval."""
    aucs, cov = _delong_covariance(y_true, np.asarray(y_prob, dtype=float)[None, :])
    auc = float(aucs[0])
    se = float(math.sqrt(max(0.0, float(cov[0, 0]))))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return {
        "auc": auc,
        "se": se,
        "ci_low": float(max(0.0, auc - z_crit * se)),
        "ci_high": float(min(1.0, auc + z_crit * se)),
    }


def delong_roc_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray) -> dict[str, float]:
    """Exact correlated two-sided DeLong test comparing ROC-AUC of two models on the same cohort."""
    mat = np.vstack([np.asarray(prob_a, dtype=float), np.asarray(prob_b, dtype=float)])
    aucs, cov = _delong_covariance(y_true, mat)
    diff = float(aucs[0] - aucs[1])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-18:
        return {
            "auc_a": float(aucs[0]),
            "auc_b": float(aucs[1]),
            "auc_diff": diff,
            "se_diff": 0.0,
            "z": 0.0,
            "p_val": 1.0,
        }
    se_diff = math.sqrt(var_diff)
    z = diff / se_diff
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "auc_diff": diff,
        "se_diff": float(se_diff),
        "z": float(z),
        "p_val": p_val,
    }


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


def _default_model_specs(
    n_features: int,
    seed: int,
    class_weight: str | None = None,
    include_optional_models: bool = True,
    rf_jobs: int = 1,
) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    k_opts: list[Any] = [k for k in (5, 10, 20) if k < n_features] + ["all"]

    specs: dict[str, tuple[Pipeline, dict[str, list[Any]]]] = {
        "Logistic_L2": (
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("vt", VarianceThreshold()),
                    ("sc", StandardScaler()),
                    ("sel", SelectKBest(score_func=f_classif)),
                    ("clf", LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=seed)),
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
                            tol=2e-3,
                            max_iter=1200,
                            class_weight=class_weight,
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
                            n_estimators=100,
                            min_samples_leaf=3,
                            class_weight=class_weight,
                            random_state=seed,
                            n_jobs=rf_jobs,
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
                            max_iter=60,
                            learning_rate=0.06,
                            max_bins=64,
                            min_samples_leaf=5,
                            class_weight=class_weight,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            {"sel__k": k_opts, "clf__max_depth": [3, 5]},
        ),
    }

    if include_optional_models:
        try:
            from xgboost import XGBClassifier

            specs["XGBoost"] = (
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("vt", VarianceThreshold()),
                        ("sel", SelectKBest(score_func=f_classif)),
                        (
                            "clf",
                            XGBClassifier(
                                n_estimators=80,
                                learning_rate=0.05,
                                subsample=0.85,
                                colsample_bytree=0.85,
                                eval_metric="logloss",
                                random_state=seed,
                                n_jobs=1,
                            ),
                        ),
                    ]
                ),
                {"sel__k": k_opts, "clf__max_depth": [2, 4]},
            )
        except ImportError:
            pass

    return specs


def _prepare_leakfree_inner_cache(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
) -> list[dict[str, Any]]:
    """Pre-fit imputer, variance filter, scaler & univariate F-rank strictly inside each inner training fold.

    Eliminates 40x+ redundant preprocessing across models and grid points while preserving zero data leakage.
    """
    cache: list[dict[str, Any]] = []
    for itr, iva in inner_splits:
        X_itr_raw, y_itr = X_tr[itr], y_tr[itr]
        X_iva_raw, y_iva = X_tr[iva], y_tr[iva]

        imp = SimpleImputer(strategy="median")
        X_itr_imp = imp.fit_transform(X_itr_raw)
        X_iva_imp = imp.transform(X_iva_raw)

        vt = VarianceThreshold()
        X_itr_vt = vt.fit_transform(X_itr_imp)
        X_iva_vt = vt.transform(X_iva_imp)

        sc = StandardScaler()
        X_itr_sc = sc.fit_transform(X_itr_vt)
        X_iva_sc = sc.transform(X_iva_vt)

        f_scores, _ = f_classif(X_itr_vt, y_itr)
        f_scores = np.where(np.isfinite(f_scores), f_scores, -np.inf)
        rank_order = np.argsort(-f_scores)

        cache.append(
            {
                "X_itr_vt": X_itr_vt,
                "X_iva_vt": X_iva_vt,
                "X_itr_sc": X_itr_sc,
                "X_iva_sc": X_iva_sc,
                "y_itr": y_itr,
                "y_iva": y_iva,
                "rank_order": rank_order,
            }
        )
    return cache


def _tune_and_refit_with_cache(
    pipe: Pipeline,
    param_grid: dict[str, list[Any]],
    inner_cache: list[dict[str, Any]],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
) -> tuple[Pipeline, dict[str, Any]]:
    """Evaluate all grid combos on the leak-free inner fold cache, then refit the winning Pipeline on (X_tr, y_tr)."""
    needs_scale = "sc" in pipe.named_steps
    base_clf = pipe.steps[-1][1]
    k_vals = param_grid.get("sel__k", ["all"])
    clf_keys = [k for k in param_grid if k.startswith("clf__")]
    clf_combos = (
        [dict(zip(clf_keys, vals, strict=True)) for vals in itertools.product(*(param_grid[k] for k in clf_keys))]
        if clf_keys
        else [{}]
    )

    best_score = -np.inf
    best_params: dict[str, Any] = {}

    for k_val in k_vals:
        for clf_p in clf_combos:
            fold_scores: list[float] = []
            short_p = {ck.split("__", 1)[1]: cv for ck, cv in clf_p.items()}
            for fd in inner_cache:
                X_tr_f = fd["X_itr_sc"] if needs_scale else fd["X_itr_vt"]
                X_va_f = fd["X_iva_sc"] if needs_scale else fd["X_iva_vt"]
                if k_val == "all" or int(k_val) >= X_tr_f.shape[1]:
                    X_tr_k, X_va_k = X_tr_f, X_va_f
                else:
                    cols = fd["rank_order"][: int(k_val)]
                    X_tr_k, X_va_k = X_tr_f[:, cols], X_va_f[:, cols]

                est = clone(base_clf).set_params(**short_p)
                est.fit(X_tr_k, fd["y_itr"])
                if len(np.unique(fd["y_iva"])) == 2:
                    prob = est.predict_proba(X_va_k)[:, 1]
                    fold_scores.append(float(roc_auc_score(fd["y_iva"], prob)))

            mean_auc = float(np.mean(fold_scores)) if fold_scores else -np.inf
            if mean_auc > best_score:
                best_score = mean_auc
                best_params = {"sel__k": k_val, **clf_p}

    best_pipe = clone(pipe).set_params(**best_params)
    best_pipe.fit(X_tr, y_tr)
    return best_pipe, best_params


def _compute_feature_importance(
    best_pipe: Pipeline,
    eval_X: np.ndarray,
    eval_y: np.ndarray,
    feature_names: list[str],
    importance_method: str,
    seed: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, str]:
    """Compute feature attribution via optional SHAP or exact active-feature permutation importance."""
    pre_pipe = Pipeline(best_pipe.steps[:-1])
    clf = best_pipe.steps[-1][1]
    X_trans = pre_pipe.transform(eval_X)
    active_idx = np.arange(len(feature_names))
    if "vt" in pre_pipe.named_steps:
        active_idx = active_idx[pre_pipe.named_steps["vt"].get_support()]
    if "sel" in pre_pipe.named_steps:
        active_idx = active_idx[pre_pipe.named_steps["sel"].get_support()]

    if importance_method in ("auto", "shap"):
        try:
            import shap

            sel_names = np.array(feature_names)[active_idx]
            explainer = shap.Explainer(clf, X_trans)
            sv = explainer(X_trans)
            vals = np.asarray(sv.values)
            if vals.ndim == 3:
                vals = vals[:, :, 1]
            imp_mean = np.mean(np.abs(vals), axis=0)
            imp_sd = np.std(np.abs(vals), axis=0)
            df_imp = (
                pd.DataFrame(
                    {"feature": sel_names.tolist(), "importance_mean": imp_mean, "importance_sd": imp_sd}
                )
                .sort_values("importance_mean", ascending=False)
                .reset_index(drop=True)
            )
            return df_imp, "shap"
        except Exception:
            if importance_method == "shap":
                raise

    pi = permutation_importance(
        clf, X_trans, eval_y, scoring="roc_auc", n_repeats=15, random_state=seed, n_jobs=n_jobs
    )
    imp_mean = np.zeros(len(feature_names), dtype=float)
    imp_sd = np.zeros(len(feature_names), dtype=float)
    imp_mean[active_idx] = pi.importances_mean
    imp_sd[active_idx] = pi.importances_std
    df_imp = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance_mean": imp_mean,
                "importance_sd": imp_sd,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    return df_imp, "permutation"


def run_nested_cv_classification_benchmark(
    X: pd.DataFrame,
    y: pd.Series,
    outer_folds: int = 5,
    inner_folds: int = 3,
    external_X: pd.DataFrame | None = None,
    external_y: pd.Series | None = None,
    class_weight: str | None = None,
    include_optional_models: bool = True,
    importance_method: str = "auto",
    n_jobs: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Strict anti-leakage fold-cached Nested CV benchmark with DeLong 95% CI & P-values, Calibration & DCA.

    All imputation, variance filtering, scaling, feature selection, and hyperparameter tuning happen
    strictly inside each training split—never touching the outer validation fold or external cohort.
    """
    X_arr = X.to_numpy(dtype=float)
    y_arr = np.asarray(y, dtype=int)
    feature_names = list(X.columns)

    is_large = X_arr.shape[0] >= 300 or X_arr.shape[1] >= 500
    eff_jobs = n_jobs if n_jobs is not None else (-1 if is_large else 1)
    rf_jobs = eff_jobs

    min_class = int(min(np.sum(y_arr == 0), np.sum(y_arr == 1)))
    n_outer = min(outer_folds, min_class)
    n_inner = min(inner_folds, max(2, min_class - 1))
    if n_outer < 2:
        raise ValueError("Need at least 2 observations per class for nested CV.")

    outer_cv = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    outer_splits = list(outer_cv.split(X_arr, y_arr))
    specs = _default_model_specs(
        X_arr.shape[1],
        seed=seed,
        class_weight=class_weight,
        include_optional_models=include_optional_models,
        rf_jobs=rf_jobs,
    )

    # Build shared leak-free inner caches ONCE per outer split + ONCE for full training cohort
    outer_inner_caches = []
    for tr_idx, _ in outer_splits:
        inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
        in_splits = list(inner_cv.split(X_arr[tr_idx], y_arr[tr_idx]))
        outer_inner_caches.append(_prepare_leakfree_inner_cache(X_arr[tr_idx], y_arr[tr_idx], in_splits))

    full_inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    full_inner_cache = _prepare_leakfree_inner_cache(X_arr, y_arr, list(full_inner_cv.split(X_arr, y_arr)))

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

        for (tr_idx, va_idx), in_cache in zip(outer_splits, outer_inner_caches, strict=True):
            fitted_fold, _ = _tune_and_refit_with_cache(
                pipe, param_grid, in_cache, X_arr[tr_idx], y_arr[tr_idx]
            )
            prob_va = fitted_fold.predict_proba(X_arr[va_idx])[:, 1]
            oof[va_idx] = prob_va
            if len(np.unique(y_arr[va_idx])) == 2:
                fold_aucs.append(float(roc_auc_score(y_arr[va_idx], prob_va)))

        dl_ci = delong_roc_ci(y_arr, oof)
        oof_auc = dl_ci["auc"]
        oof_ap = float(average_precision_score(y_arr, oof))
        brier = float(brier_score_loss(y_arr, oof))

        final_pipe, final_best_params = _tune_and_refit_with_cache(
            pipe, param_grid, full_inner_cache, X_arr, y_arr
        )

        ext_auc = np.nan
        ext_brier = np.nan
        if external_X is not None and external_y is not None:
            ext_prob = final_pipe.predict_proba(external_X[feature_names].to_numpy(dtype=float))[:, 1]
            ext_y_arr = np.asarray(external_y, dtype=int)
            ext_auc = float(roc_auc_score(ext_y_arr, ext_prob))
            ext_brier = float(brier_score_loss(ext_y_arr, ext_prob))

        oof_probs[name] = oof
        dca_tables[name] = compute_decision_curve(y_arr, oof)
        prob_true, prob_pred = calibration_curve(
            y_arr, oof, n_bins=min(8, max(4, len(y_arr) // 15)), strategy="quantile"
        )
        cal_tables[name] = pd.DataFrame({"pred_prob": prob_pred, "obs_freq": prob_true})

        summary_rows.append(
            {
                "model": name,
                "oof_roc_auc": oof_auc,
                "oof_auc_ci_low": dl_ci["ci_low"],
                "oof_auc_ci_high": dl_ci["ci_high"],
                "fold_auc_mean": float(np.mean(fold_aucs)) if fold_aucs else np.nan,
                "fold_auc_sd": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
                "oof_pr_auc": oof_ap,
                "oof_brier": brier,
                "external_roc_auc": ext_auc,
                "external_brier": ext_brier,
                "best_params": str(final_best_params),
            }
        )

        if oof_auc > best_auc:
            best_auc = oof_auc
            best_model_name = name
            best_fitted_pipe = final_pipe

    for row in summary_rows:
        m = row["model"]
        if m == best_model_name:
            row["delong_vs_best_p"] = 1.0
        else:
            row["delong_vs_best_p"] = delong_roc_test(y_arr, oof_probs[best_model_name], oof_probs[m])["p_val"]

    imp_df = pd.DataFrame(columns=["feature", "importance_mean", "importance_sd"])
    imp_backend = "none"
    if best_fitted_pipe is not None:
        eval_X = external_X[feature_names].to_numpy(dtype=float) if external_X is not None else X_arr
        eval_y = np.asarray(external_y, dtype=int) if external_y is not None else y_arr
        imp_df, imp_backend = _compute_feature_importance(
            best_fitted_pipe, eval_X, eval_y, feature_names, importance_method, seed, eff_jobs
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("oof_roc_auc", ascending=False).reset_index(drop=True)
    return {
        "summary": summary_df,
        "best_model": best_model_name,
        "oof_probs": oof_probs,
        "dca": dca_tables,
        "calibration": cal_tables,
        "feature_importance": imp_df,
        "importance_backend": imp_backend,
    }


def run_survival_cv_benchmark(
    df: pd.DataFrame,
    feature_cols: list[str],
    time_col: str,
    event_col: str,
    penalizers: tuple[float, ...] = (0.01, 0.1, 1.0, 5.0),
    n_folds: int = 5,
    external_df: pd.DataFrame | None = None,
    n_boot_ci: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Strict anti-leakage K-fold CV penalized CoxPH prognostic benchmark with bootstrap 95% C-index CI."""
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

    # Bootstrap 95% CI on out-of-fold C-index
    rng = np.random.default_rng(seed + 19)
    t_arr = sub[time_col].to_numpy(dtype=float)
    e_arr = sub[event_col].to_numpy(dtype=int)
    boot_cs: list[float] = []
    for _ in range(n_boot_ci):
        idx = rng.integers(0, len(sub), size=len(sub))
        if np.sum(e_arr[idx]) >= 3:
            boot_cs.append(float(concordance_index(t_arr[idx], -oof_best[idx], e_arr[idx])))
    ci_low = float(np.percentile(boot_cs, 2.5)) if boot_cs else np.nan
    ci_high = float(np.percentile(boot_cs, 97.5)) if boot_cs else np.nan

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
        "oof_c_index_ci_low": ci_low,
        "oof_c_index_ci_high": ci_high,
        "external_c_index": ext_c,
        "oof_risk_scores": oof_best,
    }

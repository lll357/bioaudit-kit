"""Gate 4 clinical biostatistics engine: ANCOVA ladder, LMM, Meta+LOO+Egger, Cox, Deconv."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy import special, stats
from sklearn.metrics import roc_auc_score


def _hedges_j(df: float) -> float:
    """Exact small-sample bias correction factor J(df) via log-gamma."""
    if df <= 1:
        return 1.0
    return float(
        math.exp(
            special.gammaln(df / 2.0)
            - 0.5 * math.log(df / 2.0)
            - special.gammaln((df - 1.0) / 2.0)
        )
    )


def hedges_g_paired(diff: np.ndarray | Sequence[float]) -> dict[str, float]:
    """Exact paired Hedges' g_z with variance and 95% CI."""
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return {"n": n, "g": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    sd = float(np.std(d, ddof=1))
    if sd == 0:
        return {"n": n, "g": 0.0, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    dz = float(np.mean(d) / sd)
    j = _hedges_j(n - 1)
    g = j * dz
    var_g = (1.0 / n) + (g ** 2) / (2.0 * n)
    se = math.sqrt(var_g)
    return {
        "n": int(n),
        "g": float(g),
        "se": float(se),
        "ci_low": float(g - 1.96 * se),
        "ci_high": float(g + 1.96 * se),
    }


def hedges_g_unpaired(
    case_vals: np.ndarray | Sequence[float],
    ctrl_vals: np.ndarray | Sequence[float],
) -> dict[str, float]:
    """Exact unpaired Hedges' g (case - ctrl) with variance and 95% CI."""
    x1 = np.asarray(case_vals, dtype=float)
    x0 = np.asarray(ctrl_vals, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    n1, n0 = len(x1), len(x0)
    if n1 < 2 or n0 < 2:
        return {"n1": n1, "n0": n0, "g": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    df = n1 + n0 - 2
    s1 = float(np.var(x1, ddof=1))
    s0 = float(np.var(x0, ddof=1))
    sp = math.sqrt(((n1 - 1) * s1 + (n0 - 1) * s0) / df)
    if sp == 0:
        return {"n1": n1, "n0": n0, "g": 0.0, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    d = (float(np.mean(x1)) - float(np.mean(x0))) / sp
    j = _hedges_j(df)
    g = j * d
    var_g = (n1 + n0) / (n1 * n0) + (g ** 2) / (2.0 * (n1 + n0))
    se = math.sqrt(var_g)
    return {
        "n1": int(n1),
        "n0": int(n0),
        "g": float(g),
        "se": float(se),
        "ci_low": float(g - 1.96 * se),
        "ci_high": float(g + 1.96 * se),
    }


def audit_paired_confounders(
    df_delta: pd.DataFrame,
    target_col: str,
    lineage_cols: Sequence[str] = ("FABP4", "PECAM1", "EPCAM", "COL1A1"),
    min_resid_df: int = 5,
) -> dict[str, Any]:
    """Test whether paired delta_target survives OLS tissue-composition adjustment."""
    avail = [c for c in lineage_cols if c in df_delta.columns and c != target_col]
    sub = df_delta[[target_col] + avail].dropna()
    n = len(sub)
    raw_mean = float(sub[target_col].mean()) if n > 0 else np.nan
    raw_med = float(sub[target_col].median()) if n > 0 else np.nan
    raw_w_p = (
        float(stats.wilcoxon(sub[target_col], zero_method="wilcox").pvalue)
        if n >= 5 and np.any(sub[target_col] != 0)
        else np.nan
    )
    g_info = hedges_g_paired(sub[target_col].values)

    corrs: dict[str, dict[str, float]] = {}
    for c in avail:
        if sub[c].nunique() > 1 and sub[target_col].nunique() > 1:
            r, p = stats.spearmanr(sub[target_col], sub[c])
            corrs[c] = {"spearman_r": float(r), "p_val": float(p)}

    if avail and (n - len(avail) - 1) >= min_resid_df:
        X = sm.add_constant(sub[avail], has_constant="add")
        mod = sm.OLS(sub[target_col], X).fit(cov_type="HC3")
        adj_intercept = float(mod.params["const"])
        adj_se = float(mod.bse["const"])
        adj_p = float(mod.pvalues["const"])
        r2 = float(mod.rsquared)
        resid_df = int(mod.df_resid)
    else:
        adj_intercept, adj_se, adj_p, r2, resid_df = np.nan, np.nan, np.nan, np.nan, 0

    return {
        "n_pairs": int(n),
        "raw_delta_mean": raw_mean,
        "raw_delta_median": raw_med,
        "raw_wilcoxon_p": raw_w_p,
        "hedges_g": g_info["g"],
        "hedges_g_se": g_info["se"],
        "adj_covariates": avail,
        "adj_r2": r2,
        "adj_intercept": adj_intercept,
        "adj_se_hc3": adj_se,
        "adj_p_hc3": adj_p,
        "resid_df": resid_df,
        "lineage_corrs": corrs,
    }


def audit_loo_sensitivity(
    values_a: Sequence[float],
    values_b: Sequence[float] | None = None,
    paired: bool = True,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Leave-One-Out fragility audit for paired or unpaired comparisons."""
    a = np.asarray(values_a, dtype=float)
    if values_b is None:
        diff = a[np.isfinite(a)]
        raw_delta = float(np.mean(diff))
        raw_p = float(stats.wilcoxon(diff).pvalue) if len(diff) >= 5 else np.nan
        loo_ps, loo_deltas = [], []
        for i in range(len(diff)):
            sub = np.delete(diff, i)
            loo_deltas.append(float(np.mean(sub)))
            loo_ps.append(float(stats.wilcoxon(sub).pvalue) if len(sub) >= 5 else np.nan)
        n_obs = len(diff)
    elif paired:
        b = np.asarray(values_b, dtype=float)
        mask = np.isfinite(a) & np.isfinite(b)
        diff = b[mask] - a[mask]
        raw_delta = float(np.mean(diff))
        raw_p = float(stats.wilcoxon(diff).pvalue) if len(diff) >= 5 else np.nan
        loo_ps, loo_deltas = [], []
        for i in range(len(diff)):
            sub = np.delete(diff, i)
            loo_deltas.append(float(np.mean(sub)))
            loo_ps.append(float(stats.wilcoxon(sub).pvalue) if len(sub) >= 5 else np.nan)
        n_obs = len(diff)
    else:
        b = np.asarray(values_b, dtype=float)
        ac = a[np.isfinite(a)]
        bc = b[np.isfinite(b)]
        raw_delta = float(np.mean(bc) - np.mean(ac))
        raw_p = float(stats.mannwhitneyu(bc, ac).pvalue) if min(len(ac), len(bc)) >= 3 else np.nan
        loo_ps, loo_deltas = [], []
        for i in range(len(ac)):
            sub_a = np.delete(ac, i)
            loo_deltas.append(float(np.mean(bc) - np.mean(sub_a)))
            loo_ps.append(
                float(stats.mannwhitneyu(bc, sub_a).pvalue) if min(len(sub_a), len(bc)) >= 3 else np.nan
            )
        for j in range(len(bc)):
            sub_b = np.delete(bc, j)
            loo_deltas.append(float(np.mean(sub_b) - np.mean(ac)))
            loo_ps.append(
                float(stats.mannwhitneyu(sub_b, ac).pvalue) if min(len(ac), len(sub_b)) >= 3 else np.nan
            )
        n_obs = len(ac) + len(bc)

    valid_ps = [(idx, p) for idx, p in enumerate(loo_ps) if np.isfinite(p)]
    loo_max_p = float(max(p for _, p in valid_ps)) if valid_ps else np.nan
    most_inf = int(max(valid_ps, key=lambda x: x[1])[0]) if valid_ps else -1
    loo_min_d = float(min(loo_deltas)) if loo_deltas else np.nan
    loo_max_d = float(max(loo_deltas)) if loo_deltas else np.nan
    sign_flip = bool(
        (raw_delta > 0 and loo_min_d <= 0) or (raw_delta < 0 and loo_max_d >= 0)
    )
    loses_sig = bool(
        np.isfinite(raw_p) and raw_p < alpha and np.isfinite(loo_max_p) and loo_max_p >= alpha
    )
    return {
        "n_obs": int(n_obs),
        "raw_mean_delta": raw_delta,
        "raw_p": raw_p,
        "loo_max_p": loo_max_p,
        "loo_min_delta": loo_min_d,
        "loo_max_delta": loo_max_d,
        "loo_sign_flip": sign_flip,
        "loo_loses_sig": loses_sig,
        "most_influential_idx": most_inf,
    }


def _fit_ancova_tier(
    df: pd.DataFrame,
    y_col: str,
    group_col: str,
    cov_cols: list[str],
    min_resid_df: int = 5,
) -> dict[str, Any]:
    """Fit OLS ANCOVA with HC3 robust SE and df >= min_resid_df overfitting guard."""
    cols = [y_col, group_col] + [c for c in cov_cols if c in df.columns]
    sub = df[cols].dropna()
    n = len(sub)
    p = len(cols) - 1  # predictors excluding intercept
    resid_df = n - p - 1
    if resid_df < min_resid_df or sub[group_col].nunique() < 2:
        return {
            "status": "skipped_low_df",
            "n": int(n),
            "resid_df": int(resid_df),
            "beta_z": np.nan,
            "se_ols": np.nan,
            "p_ols": np.nan,
            "se_hc3": np.nan,
            "p_hc3": np.nan,
            "r2": np.nan,
            "covariates": [c for c in cov_cols if c in df.columns],
        }
    X = sm.add_constant(sub[[group_col] + [c for c in cov_cols if c in df.columns]], has_constant="add")
    ols = sm.OLS(sub[y_col], X).fit()
    hc3 = ols.get_robustcov_results(cov_type="HC3")
    g_idx = list(X.columns).index(group_col)
    return {
        "status": "ok",
        "n": int(n),
        "resid_df": int(ols.df_resid),
        "beta_z": float(ols.params[group_col]),
        "se_ols": float(ols.bse[group_col]),
        "p_ols": float(ols.pvalues[group_col]),
        "se_hc3": float(hc3.bse[g_idx]),
        "p_hc3": float(hc3.pvalues[g_idx]),
        "ci_low": float(ols.params[group_col] - 1.96 * hc3.bse[g_idx]),
        "ci_high": float(ols.params[group_col] + 1.96 * hc3.bse[g_idx]),
        "r2": float(ols.rsquared),
        "covariates": [c for c in cov_cols if c in df.columns],
    }


def audit_response_ancova_ladder(
    df: pd.DataFrame,
    before_col: str,
    after_col: str,
    is_nr_col: str,
    subtype_prolif_cols: Sequence[str] = (),
    tissue_delta_cols: Sequence[str] = (),
    min_resid_df: int = 5,
) -> dict[str, Any]:
    """Answer Q1/Q2/Q3 + run standardized 4-tier ANCOVA ladder (M1-M4) for NR (1) vs R (0)."""
    req = [before_col, after_col, is_nr_col]
    sub = df.dropna(subset=req).copy()
    sub[is_nr_col] = sub[is_nr_col].astype(int)

    # Standardize Before and After by cohort Baseline SD (preserves delta scale in SD units)
    b_mean = float(sub[before_col].mean())
    b_sd = float(sub[before_col].std(ddof=1))
    if b_sd <= 0 or not np.isfinite(b_sd):
        raise ValueError(f"Zero or invalid baseline SD for {before_col}")
    sub["_before_z"] = (sub[before_col] - b_mean) / b_sd
    sub["_after_z"] = (sub[after_col] - b_mean) / b_sd
    sub["_delta"] = sub[after_col] - sub[before_col]

    # Standardize optional covariates
    std_sp: list[str] = []
    for c in subtype_prolif_cols:
        if c in sub.columns and sub[c].std(ddof=1) > 0:
            zc = f"_z_{c}"
            sub[zc] = (sub[c] - sub[c].mean()) / sub[c].std(ddof=1)
            std_sp.append(zc)

    std_td: list[str] = []
    for c in tissue_delta_cols:
        if c in sub.columns and sub[c].std(ddof=1) > 0:
            zc = f"_z_{c}"
            sub[zc] = (sub[c] - sub[c].mean()) / sub[c].std(ddof=1)
            std_td.append(zc)

    nr = sub[sub[is_nr_col] == 1]
    r = sub[sub[is_nr_col] == 0]

    # Q1 Baseline, Q2 On-treatment, Q3 Dynamic
    q1_mw = float(stats.mannwhitneyu(nr[before_col], r[before_col]).pvalue)
    q1_auc = float(roc_auc_score(sub[is_nr_col], sub[before_col]))
    q1_g = hedges_g_unpaired(nr[before_col], r[before_col])

    q2_mw = float(stats.mannwhitneyu(nr[after_col], r[after_col]).pvalue)
    q2_g = hedges_g_unpaired(nr[after_col], r[after_col])

    q3_mw = float(stats.mannwhitneyu(nr["_delta"], r["_delta"]).pvalue)
    q3_g = hedges_g_unpaired(nr["_delta"], r["_delta"])

    # Rank-ANCOVA & slope homogeneity check on M1
    sub["_r_before"] = stats.rankdata(sub[before_col])
    sub["_r_after"] = stats.rankdata(sub[after_col])
    rank_m1 = _fit_ancova_tier(sub, "_r_after", is_nr_col, ["_r_before"], min_resid_df=min_resid_df)

    sub["_interact"] = sub["_before_z"] * sub[is_nr_col]
    slope_p = np.nan
    if len(sub) - 4 >= min_resid_df:
        X_int = sm.add_constant(sub[[is_nr_col, "_before_z", "_interact"]], has_constant="add")
        slope_p = float(sm.OLS(sub["_after_z"], X_int).fit().pvalues["_interact"])

    tiers = {
        "M1_Base": _fit_ancova_tier(sub, "_after_z", is_nr_col, ["_before_z"], min_resid_df),
        "M2_SubtypeProlif": _fit_ancova_tier(
            sub, "_after_z", is_nr_col, ["_before_z"] + std_sp, min_resid_df
        ),
        "M3_TissueComp": _fit_ancova_tier(
            sub, "_after_z", is_nr_col, ["_before_z"] + std_td, min_resid_df
        ),
        "M4_Full": _fit_ancova_tier(
            sub, "_after_z", is_nr_col, ["_before_z"] + std_sp + std_td, min_resid_df
        ),
    }

    return {
        "n_total": int(len(sub)),
        "n_nr": int(len(nr)),
        "n_r": int(len(r)),
        "Q1_baseline": {"mw_p": q1_mw, "roc_auc": q1_auc, "hedges_g": q1_g["g"], "se": q1_g["se"]},
        "Q2_on_treatment": {"mw_p": q2_mw, "hedges_g": q2_g["g"], "se": q2_g["se"]},
        "Q3_dynamic_delta": {"mw_p": q3_mw, "hedges_g": q3_g["g"], "se": q3_g["se"]},
        "M1_rank_ancova_p": rank_m1["p_ols"],
        "M1_slope_interaction_p": slope_p,
        "tiers": tiers,
    }


def audit_longitudinal_lmm(
    df_long: pd.DataFrame,
    patient_col: str,
    time_col: str,
    group_col: str,
    expr_col: str,
) -> dict[str, Any]:
    """Fit random-intercept Linear Mixed-Effects Model: Expr_z ~ C(Time) * Group + (1|Patient)."""
    sub = df_long[[patient_col, time_col, group_col, expr_col]].dropna().copy()
    sd = float(sub[expr_col].std(ddof=1))
    if sd <= 0:
        raise ValueError("Zero variance in expression column for LMM.")
    sub["_y_z"] = (sub[expr_col] - sub[expr_col].mean()) / sd
    sub["_grp"] = sub[group_col].astype(int)
    sub["_time"] = sub[time_col].astype(str)
    sub["_pid"] = sub[patient_col].astype(str)

    md = smf.mixedlm("_y_z ~ C(_time) * _grp", data=sub, groups=sub["_pid"])
    res = md.fit(reml=True, method="lbfgs")

    params_table = []
    for term in res.fe_params.index:
        params_table.append(
            {
                "term": str(term),
                "coef": float(res.fe_params[term]),
                "se": float(res.bse_fe[term]),
                "p_val": float(res.pvalues[term]),
            }
        )
    return {
        "n_obs": int(len(sub)),
        "n_patients": int(sub["_pid"].nunique()),
        "converged": bool(res.converged),
        "fixed_effects": params_table,
    }


def random_effects_meta(
    effects: Sequence[float],
    ses: Sequence[float],
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """DerSimonian-Laird random-effects meta-analysis with I², Q, LOO, and Egger's test."""
    yi = np.asarray(effects, dtype=float)
    sei = np.asarray(ses, dtype=float)
    mask = np.isfinite(yi) & np.isfinite(sei) & (sei > 0)
    yi = yi[mask]
    sei = sei[mask]
    lbls = (
        [labels[i] for i, m in enumerate(mask) if m]
        if labels is not None
        else [f"Study_{i + 1}" for i in range(len(yi))]
    )
    k = len(yi)
    if k == 0:
        raise ValueError("No valid studies for meta-analysis.")

    vi = sei ** 2
    wi_fe = 1.0 / vi
    theta_fe = float(np.sum(wi_fe * yi) / np.sum(wi_fe))

    if k == 1:
        se = float(sei[0])
        z = theta_fe / se
        p = float(2.0 * stats.norm.sf(abs(z)))
        return {
            "k": 1,
            "pooled_effect": theta_fe,
            "pooled_se": se,
            "ci_low": theta_fe - 1.96 * se,
            "ci_high": theta_fe + 1.96 * se,
            "z": float(z),
            "p_val": p,
            "Q": 0.0,
            "Q_p": 1.0,
            "I2": 0.0,
            "tau2": 0.0,
            "egger_p": np.nan,
            "loo": [],
        }

    Q = float(np.sum(wi_fe * (yi - theta_fe) ** 2))
    Q_p = float(stats.chi2.sf(Q, df=k - 1))
    C = float(np.sum(wi_fe) - np.sum(wi_fe ** 2) / np.sum(wi_fe))
    tau2 = max(0.0, (Q - (k - 1)) / C) if C > 0 else 0.0
    I2 = max(0.0, (Q - (k - 1)) / Q * 100.0) if Q > 0 else 0.0

    wi_re = 1.0 / (vi + tau2)
    theta_re = float(np.sum(wi_re * yi) / np.sum(wi_re))
    se_re = float(math.sqrt(1.0 / np.sum(wi_re)))
    z_re = theta_re / se_re
    p_re = float(2.0 * stats.norm.sf(abs(z_re)))

    # Egger's regression asymmetry test (requires k >= 3)
    egger_p = np.nan
    if k >= 3:
        precision = 1.0 / sei
        snd = yi / sei
        eg_mod = sm.OLS(snd, sm.add_constant(precision, has_constant="add")).fit()
        egger_p = float(eg_mod.pvalues[0])

    # Leave-One-Out meta sensitivity
    loo_rows = []
    if k >= 2:
        for idx in range(k):
            sub_y = np.delete(yi, idx)
            sub_s = np.delete(sei, idx)
            sub_v = sub_s ** 2
            sub_w = 1.0 / sub_v
            sub_fe = float(np.sum(sub_w * sub_y) / np.sum(sub_w))
            if len(sub_y) > 1:
                sub_q = float(np.sum(sub_w * (sub_y - sub_fe) ** 2))
                sub_c = float(np.sum(sub_w) - np.sum(sub_w ** 2) / np.sum(sub_w))
                sub_t2 = max(0.0, (sub_q - (len(sub_y) - 1)) / sub_c) if sub_c > 0 else 0.0
                sub_wr = 1.0 / (sub_v + sub_t2)
                est = float(np.sum(sub_wr * sub_y) / np.sum(sub_wr))
                se_l = float(math.sqrt(1.0 / np.sum(sub_wr)))
            else:
                est = float(sub_y[0])
                se_l = float(sub_s[0])
            p_l = float(2.0 * stats.norm.sf(abs(est / se_l)))
            loo_rows.append(
                {
                    "omitted_study": lbls[idx],
                    "pooled_effect": est,
                    "pooled_se": se_l,
                    "p_val": p_l,
                }
            )

    return {
        "k": int(k),
        "pooled_effect": theta_re,
        "pooled_se": se_re,
        "ci_low": float(theta_re - 1.96 * se_re),
        "ci_high": float(theta_re + 1.96 * se_re),
        "z": float(z_re),
        "p_val": p_re,
        "Q": Q,
        "Q_p": Q_p,
        "I2": float(I2),
        "tau2": float(tau2),
        "egger_p": egger_p,
        "weights_pct": [float(w / np.sum(wi_re) * 100.0) for w in wi_re],
        "studies": lbls,
        "loo": loo_rows,
    }


def audit_stepwise_cox(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    target_col: str,
    base_cols: Sequence[str] = (),
    clinical_cols: Sequence[str] = (),
    subtype_cols: Sequence[str] = (),
    prolif_col: str | None = "MKI67",
    tissue_cols: Sequence[str] = (),
    penalizer: float = 0.01,
) -> pd.DataFrame:
    """Run 4-tier stepwise Cox proportional hazards confounder ladder."""
    tiers: list[tuple[str, list[str]]] = [("Tier1_Base", [target_col] + list(base_cols))]
    if clinical_cols:
        tiers.append(("Tier2_+Clinical", tiers[-1][1] + list(clinical_cols)))
    if subtype_cols:
        tiers.append(("Tier3_+Subtype", tiers[-1][1] + list(subtype_cols)))
    full_covs = list(tiers[-1][1])
    for c in tissue_cols:
        if c not in full_covs:
            full_covs.append(c)
    if prolif_col and prolif_col != target_col and prolif_col not in full_covs:
        full_covs.append(prolif_col)
    if len(full_covs) > len(tiers[-1][1]):
        tiers.append(("Tier4_+Prolif+TissueComp", full_covs))

    rows: list[dict[str, Any]] = []
    for tname, covs in tiers:
        avail = [c for c in covs if c in df.columns]
        dc = df[[time_col, event_col] + avail].dropna().copy()
        dc = dc[dc[time_col] > 0]
        if len(dc) < 25 or dc[event_col].sum() < 5:
            continue
        for c in avail:
            if dc[c].nunique() > 2:
                sd = float(dc[c].std(ddof=1))
                if sd > 0:
                    dc[c] = (dc[c] - dc[c].mean()) / sd
        cph = CoxPHFitter(penalizer=penalizer)
        cph.fit(dc, duration_col=time_col, event_col=event_col)
        hr = float(np.exp(cph.params_[target_col]))
        cil, cih = np.exp(cph.confidence_intervals_.loc[target_col].values)
        pv = float(cph.summary.loc[target_col, "p"])
        rows.append(
            {
                "tier": tname,
                "n": int(len(dc)),
                "events": int(dc[event_col].sum()),
                "hr": hr,
                "ci_low": float(cil),
                "ci_high": float(cih),
                "p_val": pv,
                "concordance": float(cph.concordance_index_),
            }
        )
    return pd.DataFrame(rows)


def audit_km_logrank(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    target_col: str,
    quantile_cut: float = 0.5,
) -> dict[str, Any]:
    """Median/quantile split Kaplan-Meier median survival & log-rank test."""
    sub = df[[time_col, event_col, target_col]].dropna().copy()
    sub = sub[sub[time_col] > 0]
    cutoff = float(sub[target_col].quantile(quantile_cut))
    high = sub[sub[target_col] >= cutoff]
    low = sub[sub[target_col] < cutoff]

    km_h = KaplanMeierFitter().fit(high[time_col], high[event_col])
    km_l = KaplanMeierFitter().fit(low[time_col], low[event_col])
    lr = logrank_test(high[time_col], low[time_col], high[event_col], low[event_col])
    return {
        "cutoff": cutoff,
        "n_high": int(len(high)),
        "n_low": int(len(low)),
        "median_high": float(km_h.median_survival_time_) if np.isfinite(km_h.median_survival_time_) else np.nan,
        "median_low": float(km_l.median_survival_time_) if np.isfinite(km_l.median_survival_time_) else np.nan,
        "logrank_p": float(lr.p_value),
        "logrank_stat": float(lr.test_statistic),
    }

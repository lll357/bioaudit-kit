"""Two-Sample Mendelian Randomization (MR) engine aligned with TwoSampleMR + 4-panel publication plots."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from .plotting import PALETTE, apply_publication_style


def harmonize_mr_instruments(
    df: pd.DataFrame,
    snp_col: str = "snp",
    beta_exp_col: str = "beta_exp",
    se_exp_col: str = "se_exp",
    beta_out_col: str = "beta_out",
    se_out_col: str = "se_out",
    ea_col: str | None = "effect_allele",
    oa_col: str | None = "other_allele",
    eaf_col: str | None = "eaf",
    min_f_stat: float = 10.0,
    drop_ambiguous_palindromic: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply MR instrument QC: weak-instrument F-stat gate (>10), allele orientation, and palindromic filter."""
    req = [snp_col, beta_exp_col, se_exp_col, beta_out_col, se_out_col]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required MR instrument columns: {missing}")

    sub = df.dropna(subset=req).copy()
    n_start = len(sub)
    sub = sub[(sub[se_exp_col] > 0) & (sub[se_out_col] > 0)].copy()

    # Align to exposure-increasing allele (standard MR orientation for MR-Egger & Funnel)
    flip = sub[beta_exp_col] < 0
    sub.loc[flip, beta_exp_col] = -sub.loc[flip, beta_exp_col]
    sub.loc[flip, beta_out_col] = -sub.loc[flip, beta_out_col]

    # Drop ambiguous palindromic SNPs (A/T or C/G with intermediate EAF 0.42-0.58)
    n_palin_dropped = 0
    if drop_ambiguous_palindromic and ea_col and oa_col and ea_col in sub.columns and oa_col in sub.columns:
        pairs = (sub[ea_col].astype(str).str.upper() + "/" + sub[oa_col].astype(str).str.upper())
        is_palin = pairs.isin({"A/T", "T/A", "C/G", "G/C"})
        if eaf_col and eaf_col in sub.columns:
            ambig = is_palin & sub[eaf_col].between(0.42, 0.58)
        else:
            ambig = is_palin
        n_palin_dropped = int(ambig.sum())
        sub = sub.loc[~ambig].copy()

    # Weak instrument F-statistic gate: F = (beta_exp / se_exp)^2
    sub["f_stat"] = (sub[beta_exp_col] / sub[se_exp_col]) ** 2
    weak_mask = sub["f_stat"] < min_f_stat
    n_weak_dropped = int(weak_mask.sum())
    sub = sub.loc[~weak_mask].copy().reset_index(drop=True)

    # Standardize column names
    out = pd.DataFrame(
        {
            "snp": sub[snp_col].astype(str),
            "beta_exp": sub[beta_exp_col].astype(float),
            "se_exp": sub[se_exp_col].astype(float),
            "beta_out": sub[beta_out_col].astype(float),
            "se_out": sub[se_out_col].astype(float),
            "f_stat": sub["f_stat"].astype(float),
        }
    )
    qc = {
        "n_input": int(n_start),
        "n_palindromic_dropped": n_palin_dropped,
        "n_weak_f_dropped": n_weak_dropped,
        "n_retained": int(len(out)),
        "min_f_stat_retained": float(out["f_stat"].min()) if len(out) else np.nan,
        "mean_f_stat_retained": float(out["f_stat"].mean()) if len(out) else np.nan,
    }
    return out, qc


def _weighted_median_estimate(ratios: np.ndarray, weights: np.ndarray) -> float:
    """Bowden et al. (2016) exact interpolated weighted median MR estimator."""
    order = np.argsort(ratios)
    r_s = ratios[order]
    w_s = weights[order]
    w_norm = w_s / np.sum(w_s)
    cum = np.cumsum(w_norm)
    p = cum - 0.5 * w_norm
    if p[0] >= 0.5:
        return float(r_s[0])
    if p[-1] <= 0.5:
        return float(r_s[-1])
    idx = int(np.searchsorted(p, 0.5))
    lo, hi = idx - 1, idx
    frac = (0.5 - p[lo]) / (p[hi] - p[lo]) if p[hi] != p[lo] else 0.0
    return float(r_s[lo] + frac * (r_s[hi] - r_s[lo]))


def run_two_sample_mr(
    df_harm: pd.DataFrame,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Two-Sample MR suite: IVW (MRE & FE), MR-Egger (+ pleiotropy intercept), Weighted Median, Q, LOO."""
    bx = df_harm["beta_exp"].to_numpy(dtype=float)
    sex = df_harm["se_exp"].to_numpy(dtype=float)
    by = df_harm["beta_out"].to_numpy(dtype=float)
    sey = df_harm["se_out"].to_numpy(dtype=float)
    snps = df_harm["snp"].astype(str).tolist()
    k = len(bx)
    if k < 3:
        raise ValueError(f"Need at least 3 harmonized SNPs for full MR suite; got {k}.")

    # Single-SNP Wald ratios
    wald_b = by / bx
    wald_se = sey / np.abs(bx)
    wald_p = 2.0 * stats.norm.sf(np.abs(wald_b / wald_se))
    single_df = pd.DataFrame(
        {
            "snp": snps,
            "beta_exp": bx,
            "se_exp": sex,
            "beta_out": by,
            "se_out": sey,
            "wald_beta": wald_b,
            "wald_se": wald_se,
            "ci_low": wald_b - 1.96 * wald_se,
            "ci_high": wald_b + 1.96 * wald_se,
            "p_val": wald_p,
        }
    )

    # 1. IVW (Fixed & Multiplicative Random Effects — matches TwoSampleMR::mr_ivw)
    w_ivw = (bx ** 2) / (sey ** 2)
    b_ivw = float(np.sum(w_ivw * wald_b) / np.sum(w_ivw))
    se_fe = float(math.sqrt(1.0 / np.sum(w_ivw)))
    Q_ivw = float(np.sum(w_ivw * (wald_b - b_ivw) ** 2))
    df_q = k - 1
    Q_p = float(stats.chi2.sf(Q_ivw, df=df_q))
    I2 = max(0.0, (Q_ivw - df_q) / Q_ivw * 100.0) if Q_ivw > 0 else 0.0
    sigma2_mre = max(1.0, Q_ivw / df_q)
    se_mre = se_fe * math.sqrt(sigma2_mre)
    p_mre = float(2.0 * stats.norm.sf(abs(b_ivw / se_mre)))
    p_fe = float(2.0 * stats.norm.sf(abs(b_ivw / se_fe)))

    # 2. MR-Egger (weighted OLS by 1/sey^2; slope = causal effect, intercept = horizontal pleiotropy)
    w_eg = 1.0 / (sey ** 2)
    X_eg = sm.add_constant(bx, has_constant="add")
    eg_mod = sm.WLS(by, X_eg, weights=w_eg).fit()
    eg_int = float(eg_mod.params[0])
    eg_slope = float(eg_mod.params[1])
    # TwoSampleMR scales Egger SE by max(1, sqrt(residual_scale))
    eg_scale = math.sqrt(max(1.0, float(eg_mod.mse_resid)))
    eg_int_se = float(eg_mod.bse[0] / math.sqrt(float(eg_mod.mse_resid)) * eg_scale) if eg_mod.mse_resid > 0 else float(eg_mod.bse[0])
    eg_slope_se = float(eg_mod.bse[1] / math.sqrt(float(eg_mod.mse_resid)) * eg_scale) if eg_mod.mse_resid > 0 else float(eg_mod.bse[1])
    eg_int_p = float(2.0 * stats.t.sf(abs(eg_int / eg_int_se), df=k - 2))
    eg_slope_p = float(2.0 * stats.t.sf(abs(eg_slope / eg_slope_se), df=k - 2))

    # 3. Weighted Median (with parametric bootstrap SE)
    b_wm = _weighted_median_estimate(wald_b, w_ivw)
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=float)
    for bi in range(n_boot):
        bx_b = rng.normal(bx, sex)
        by_b = rng.normal(by, sey)
        safe = np.abs(bx_b) > 1e-8
        r_b = by_b[safe] / bx_b[safe]
        w_b = (bx_b[safe] ** 2) / (sey[safe] ** 2)
        boot_vals[bi] = _weighted_median_estimate(r_b, w_b)
    se_wm = float(np.std(boot_vals, ddof=1))
    p_wm = float(2.0 * stats.norm.sf(abs(b_wm / se_wm))) if se_wm > 0 else np.nan

    def _row(method: str, b: float, se: float, pv: float) -> dict[str, Any]:
        return {
            "method": method,
            "nsnp": int(k),
            "beta": b,
            "se": se,
            "ci_low": b - 1.96 * se,
            "ci_high": b + 1.96 * se,
            "or": float(math.exp(b)),
            "or_ci_low": float(math.exp(b - 1.96 * se)),
            "or_ci_high": float(math.exp(b + 1.96 * se)),
            "p_val": pv,
        }

    methods_df = pd.DataFrame(
        [
            _row("IVW (Multiplicative RE)", b_ivw, se_mre, p_mre),
            _row("IVW (Fixed Effects)", b_ivw, se_fe, p_fe),
            _row("Weighted Median", b_wm, se_wm, p_wm),
            _row("MR-Egger", eg_slope, eg_slope_se, eg_slope_p),
        ]
    )

    # 4. Leave-One-Out IVW Sensitivity
    loo_rows = []
    for i in range(k):
        mask = np.ones(k, dtype=bool)
        mask[i] = False
        w_sub = w_ivw[mask]
        r_sub = wald_b[mask]
        b_l = float(np.sum(w_sub * r_sub) / np.sum(w_sub))
        q_l = float(np.sum(w_sub * (r_sub - b_l) ** 2))
        se_l = math.sqrt(1.0 / np.sum(w_sub)) * math.sqrt(max(1.0, q_l / max(1, (k - 2))))
        p_l = float(2.0 * stats.norm.sf(abs(b_l / se_l)))
        loo_rows.append(
            {
                "omitted_snp": snps[i],
                "beta": b_l,
                "se": se_l,
                "ci_low": b_l - 1.96 * se_l,
                "ci_high": b_l + 1.96 * se_l,
                "p_val": p_l,
            }
        )
    loo_df = pd.DataFrame(loo_rows)

    return {
        "methods": methods_df,
        "heterogeneity": {"Q": Q_ivw, "Q_df": df_q, "Q_p": Q_p, "I2_pct": I2},
        "pleiotropy": {
            "egger_intercept": eg_int,
            "egger_intercept_se": eg_int_se,
            "egger_intercept_p": eg_int_p,
            "pleiotropy_flag": bool(eg_int_p < 0.05),
        },
        "single_snp": single_df,
        "loo": loo_df,
    }


def generate_synthetic_mr_instruments(
    n_snps: int = 24,
    causal_beta: float = 0.38,
    pleiotropy_intercept: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic GWAS summary-level MR instruments (F > 15) for demos & CI tests."""
    rng = np.random.default_rng(seed)
    se_exp = rng.uniform(0.015, 0.042, size=n_snps)
    # Strong instruments: z in [4.0, 9.5] -> F in [16, 90]
    beta_exp = se_exp * rng.uniform(4.2, 9.2, size=n_snps)
    se_out = rng.uniform(0.020, 0.055, size=n_snps)
    beta_out = pleiotropy_intercept + causal_beta * beta_exp + rng.normal(0.0, se_out * 1.05, size=n_snps)
    alleles = rng.choice(["A/G", "C/T", "G/A", "T/C"], size=n_snps)
    return pd.DataFrame(
        {
            "snp": [f"rs{100000 + i * 7919}" for i in range(n_snps)],
            "effect_allele": [a.split("/")[0] for a in alleles],
            "other_allele": [a.split("/")[1] for a in alleles],
            "eaf": np.round(rng.uniform(0.12, 0.45, size=n_snps), 3),
            "beta_exp": beta_exp,
            "se_exp": se_exp,
            "beta_out": beta_out,
            "se_out": se_out,
        }
    )


def plot_mr_four_panel(
    mr_result: dict[str, Any],
    exposure_name: str,
    outcome_name: str,
    out_path: str | Path,
) -> Path:
    """Publication 4-panel MR figure: A. Scatter, B. Single-SNP Forest, C. Funnel, D. Leave-One-Out."""
    apply_publication_style()
    sdf = mr_result["single_snp"]
    mdf = mr_result["methods"].set_index("method")
    loo = mr_result["loo"]
    pleio = mr_result["pleiotropy"]
    het = mr_result["heterogeneity"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.4))

    # Panel A: MR Scatter Plot
    ax = axes[0, 0]
    ax.errorbar(
        sdf["beta_exp"], sdf["beta_out"],
        xerr=sdf["se_exp"], yerr=sdf["se_out"],
        fmt="o", color=PALETTE["navy"], ecolor="#94A3B8", elinewidth=0.9,
        markersize=5.0, alpha=0.88, zorder=3,
    )
    x_line = np.linspace(0, float(sdf["beta_exp"].max()) * 1.08, 60)
    b_ivw = float(mdf.loc["IVW (Multiplicative RE)", "beta"])
    p_ivw = float(mdf.loc["IVW (Multiplicative RE)", "p_val"])
    b_wm = float(mdf.loc["Weighted Median", "beta"])
    b_eg = float(mdf.loc["MR-Egger", "beta"])
    int_eg = float(pleio["egger_intercept"])

    ax.plot(x_line, b_ivw * x_line, color=PALETTE["crimson"], lw=2.1, label=f"IVW (β={b_ivw:+.2f}, P={p_ivw:.2e})")
    ax.plot(x_line, b_wm * x_line, color=PALETTE["teal"], lw=1.8, linestyle="-.", label=f"Weighted Median (β={b_wm:+.2f})")
    ax.plot(x_line, int_eg + b_eg * x_line, color=PALETTE["amber"], lw=1.7, linestyle="--", label=f"MR-Egger (int P={pleio['egger_intercept_p']:.2f})")
    ax.axhline(0, color="#CBD5E1", lw=0.8)
    ax.set_xlabel(f"SNP Effect on {exposure_name} (β)")
    ax.set_ylabel(f"SNP Effect on {outcome_name} (β)")
    ax.set_title("A. Two-Sample MR Scatter & Causal Slopes", loc="left")
    ax.legend(loc="upper left", fontsize=7.8)
    ax.grid(linestyle=":", alpha=0.35)

    # Panel B: Single-SNP Forest Plot (top 14 SNPs by precision + Pooled IVW & Egger)
    ax = axes[0, 1]
    show_s = sdf.assign(_prec=1.0 / sdf["wald_se"]).sort_values("_prec", ascending=False).head(14).iloc[::-1]
    n_s = len(show_s)
    y_snps = np.arange(n_s) + 2.4
    ax.axvline(0.0, color="#64748B", linestyle="--", lw=0.9)
    ax.errorbar(
        show_s["wald_beta"], y_snps,
        xerr=1.96 * show_s["wald_se"], fmt="o", color=PALETTE["slate"],
        ecolor="#94A3B8", elinewidth=1.0, markersize=4.2, capsize=2,
    )
    # Pooled diamonds at bottom
    for y_d, mname, col in [(1.1, "MR-Egger", PALETTE["amber"]), (0.2, "IVW (Multiplicative RE)", PALETTE["crimson"])]:
        r = mdf.loc[mname]
        ax.errorbar(
            r["beta"], y_d, xerr=1.96 * r["se"], fmt="D", color=col,
            ecolor=col, elinewidth=1.8, markersize=6.5, capsize=3,
        )
    ax.axhline(1.8, color="#E2E8F0", lw=1.0)
    yticks = [0.2, 1.1] + y_snps.tolist()
    ylabels = ["All — IVW", "All — MR-Egger"] + show_s["snp"].tolist()
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7.3)
    ax.set_xlabel(f"MR Effect Size (β, 95% CI): {exposure_name} → {outcome_name}")
    ax.set_title(f"B. Single-SNP Wald Ratios & Pooled Estimates (I²={het['I2_pct']:.1f}%)", loc="left")
    ax.grid(axis="x", linestyle=":", alpha=0.35)

    # Panel C: MR Funnel Plot
    ax = axes[1, 0]
    prec = 1.0 / sdf["wald_se"]
    ax.scatter(sdf["wald_beta"], prec, s=36, color=PALETTE["navy"], edgecolors="#FFFFFF", lw=0.6, alpha=0.88, zorder=3)
    ax.axvline(b_ivw, color=PALETTE["crimson"], lw=1.9, label="IVW")
    ax.axvline(b_eg, color=PALETTE["amber"], lw=1.6, linestyle="--", label="MR-Egger")
    ax.set_xlabel("Single-SNP Causal Estimate (β_IV)")
    ax.set_ylabel("Instrument Precision (1 / SE_IV)")
    ax.set_title(f"C. Funnel Plot (Cochran Q P={het['Q_p']:.3f})", loc="left")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(linestyle=":", alpha=0.35)

    # Panel D: Leave-One-Out Sensitivity Forest (top 14 SNPs + Full IVW)
    ax = axes[1, 1]
    show_l = loo.head(14).iloc[::-1]
    y_l = np.arange(len(show_l)) + 1.4
    ax.axvline(0.0, color="#64748B", linestyle="--", lw=0.9)
    ax.axvline(b_ivw, color=PALETTE["crimson"], linestyle=":", lw=1.1, alpha=0.6)
    ax.errorbar(
        show_l["beta"], y_l, xerr=1.96 * show_l["se"],
        fmt="o", color=PALETTE["teal"], ecolor="#64748B", elinewidth=1.0, markersize=4.3, capsize=2,
    )
    r_all = mdf.loc["IVW (Multiplicative RE)"]
    ax.errorbar(r_all["beta"], 0.3, xerr=1.96 * r_all["se"], fmt="D", color=PALETTE["crimson"], ecolor=PALETTE["crimson"], elinewidth=1.8, markersize=6.5, capsize=3)
    ax.axhline(0.9, color="#E2E8F0", lw=1.0)
    ax.set_yticks([0.3] + y_l.tolist())
    ax.set_yticklabels(["All SNPs (IVW)"] + [f"Omit {s}" for s in show_l["omitted_snp"]], fontsize=7.3)
    ax.set_xlabel("Leave-One-Out IVW Effect Size (β, 95% CI)")
    ax.set_title("D. Leave-One-Out Sensitivity Analysis", loc="left")
    ax.grid(axis="x", linestyle=":", alpha=0.35)

    fig.tight_layout(h_pad=2.4, w_pad=2.5)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out

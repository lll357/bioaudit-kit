"""Two-Sample Mendelian Randomization (MR) engine aligned with TwoSampleMR + Steiger + MR-PRESSO + 4-panel plots."""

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

_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def _complement_allele(allele: str) -> str:
    a = allele.strip().upper()
    if a and set(a).issubset({"A", "C", "G", "T"}):
        return a.translate(_COMPLEMENT)
    return a


def _is_palindromic(ea: str, oa: str) -> bool:
    return f"{ea.strip().upper()}/{oa.strip().upper()}" in {"A/T", "T/A", "C/G", "G/C"}


def harmonize_two_sample_gwas(
    exp_df: pd.DataFrame,
    out_df: pd.DataFrame,
    snp_col_exp: str = "snp",
    snp_col_out: str = "snp",
    beta_exp_col: str = "beta",
    se_exp_col: str = "se",
    ea_exp_col: str = "effect_allele",
    oa_exp_col: str = "other_allele",
    eaf_exp_col: str | None = "eaf",
    beta_out_col: str = "beta",
    se_out_col: str = "se",
    ea_out_col: str = "effect_allele",
    oa_out_col: str = "other_allele",
    eaf_out_col: str | None = "eaf",
    min_f_stat: float = 10.0,
    palindromic_eaf_bounds: tuple[float, float] = (0.42, 0.58),
    drop_ambiguous_palindromic: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """True two-sample GWAS harmonization across separate exposure and outcome summary tables.

    Handles exact allele alignment, allele swaps (beta_out sign flip), forward/reverse strand
    complements, palindromic EAF strand inference, ambiguous palindromic removal, incompatible
    multi-allelic SNP exclusion, exposure-increasing orientation, and weak-instrument F > 10 QC.
    """
    req_e = [snp_col_exp, beta_exp_col, se_exp_col, ea_exp_col, oa_exp_col]
    req_o = [snp_col_out, beta_out_col, se_out_col, ea_out_col, oa_out_col]
    miss_e = [c for c in req_e if c not in exp_df.columns]
    miss_o = [c for c in req_o if c not in out_df.columns]
    if miss_e:
        raise KeyError(f"Missing required exposure GWAS columns: {miss_e}")
    if miss_o:
        raise KeyError(f"Missing required outcome GWAS columns: {miss_o}")

    e_cols = req_e + ([eaf_exp_col] if eaf_exp_col and eaf_exp_col in exp_df.columns else [])
    o_cols = req_o + ([eaf_out_col] if eaf_out_col and eaf_out_col in out_df.columns else [])

    e_sub = exp_df[e_cols].dropna(subset=req_e).copy()
    o_sub = out_df[o_cols].dropna(subset=req_o).copy()

    e_rename = {
        snp_col_exp: "snp",
        beta_exp_col: "beta_exp",
        se_exp_col: "se_exp",
        ea_exp_col: "ea_exp",
        oa_exp_col: "oa_exp",
    }
    if eaf_exp_col and eaf_exp_col in e_sub.columns:
        e_rename[eaf_exp_col] = "eaf_exp"
    e_sub = e_sub.rename(columns=e_rename)

    o_rename = {
        snp_col_out: "snp",
        beta_out_col: "beta_out",
        se_out_col: "se_out",
        ea_out_col: "ea_out",
        oa_out_col: "oa_out",
    }
    if eaf_out_col and eaf_out_col in o_sub.columns:
        o_rename[eaf_out_col] = "eaf_out"
    o_sub = o_sub.rename(columns=o_rename)

    e_sub["snp"] = e_sub["snp"].astype(str).str.strip()
    o_sub["snp"] = o_sub["snp"].astype(str).str.strip()
    merged = pd.merge(
        e_sub.drop_duplicates(subset=["snp"]),
        o_sub.drop_duplicates(subset=["snp"]),
        on="snp",
        how="inner",
    )

    return harmonize_mr_instruments(
        merged,
        snp_col="snp",
        beta_exp_col="beta_exp",
        se_exp_col="se_exp",
        beta_out_col="beta_out",
        se_out_col="se_out",
        ea_col="ea_exp",
        oa_col="oa_exp",
        eaf_col="eaf_exp" if "eaf_exp" in merged.columns else None,
        ea_out_col="ea_out",
        oa_out_col="oa_out",
        eaf_out_col="eaf_out" if "eaf_out" in merged.columns else None,
        min_f_stat=min_f_stat,
        palindromic_eaf_bounds=palindromic_eaf_bounds,
        drop_ambiguous_palindromic=drop_ambiguous_palindromic,
    )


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
    ea_out_col: str | None = None,
    oa_out_col: str | None = None,
    eaf_out_col: str | None = None,
    min_f_stat: float = 10.0,
    palindromic_eaf_bounds: tuple[float, float] = (0.42, 0.58),
    drop_ambiguous_palindromic: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply full MR instrument QC: allele/strand harmonization, palindromic filter, and F > 10 gate.

    Supports both pre-aligned tables (only `ea_col`/`oa_col`) and two-sample tables with distinct
    outcome allele columns (`ea_out_col`/`oa_out_col`, `eaf_out_col`).
    """
    req = [snp_col, beta_exp_col, se_exp_col, beta_out_col, se_out_col]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required MR instrument columns: {missing}")

    sub = df.dropna(subset=req).copy()
    n_start = len(sub)
    sub = sub[(sub[se_exp_col] > 0) & (sub[se_out_col] > 0)].copy().reset_index(drop=True)

    lo_eaf, hi_eaf = palindromic_eaf_bounds
    n_palin_dropped = 0
    n_incompat_dropped = 0
    n_outcome_flipped = 0
    n_strand_corrected = 0

    has_two_alleles = (
        ea_col is not None
        and oa_col is not None
        and ea_out_col is not None
        and oa_out_col is not None
        and all(c in sub.columns for c in (ea_col, oa_col, ea_out_col, oa_out_col))
    )

    if has_two_alleles:
        keep_mask = np.ones(len(sub), dtype=bool)
        beta_out_vals = sub[beta_out_col].to_numpy(dtype=float).copy()
        has_eaf_e = bool(eaf_col and eaf_col in sub.columns)
        has_eaf_o = bool(eaf_out_col and eaf_out_col in sub.columns)

        for idx in range(len(sub)):
            ea_e = str(sub.at[idx, ea_col]).strip().upper()
            oa_e = str(sub.at[idx, oa_col]).strip().upper()
            ea_o = str(sub.at[idx, ea_out_col]).strip().upper()
            oa_o = str(sub.at[idx, oa_out_col]).strip().upper()
            palin = _is_palindromic(ea_e, oa_e)

            if palin:
                if {ea_e, oa_e} != {ea_o, oa_o}:
                    keep_mask[idx] = False
                    n_incompat_dropped += 1
                    continue
                eaf_e = float(sub.at[idx, eaf_col]) if has_eaf_e else np.nan
                eaf_o = float(sub.at[idx, eaf_out_col]) if has_eaf_o else np.nan
                ambig_e = (not np.isfinite(eaf_e)) or (lo_eaf <= eaf_e <= hi_eaf)
                ambig_o = (not np.isfinite(eaf_o)) or (lo_eaf <= eaf_o <= hi_eaf)
                if ambig_e or ambig_o:
                    if drop_ambiguous_palindromic:
                        keep_mask[idx] = False
                        n_palin_dropped += 1
                        continue
                    # If user explicitly retains ambiguous palindromes, fall back to letter match
                    if (ea_e, oa_e) == (oa_o, ea_o):
                        beta_out_vals[idx] = -beta_out_vals[idx]
                        n_outcome_flipped += 1
                else:
                    # Infer true orientation from minor/major EAF side
                    same_side = (eaf_e < 0.5) == (eaf_o < 0.5)
                    if not same_side:
                        beta_out_vals[idx] = -beta_out_vals[idx]
                        n_outcome_flipped += 1
                    if (ea_e == ea_o and not same_side) or (ea_e == oa_o and same_side):
                        n_strand_corrected += 1
            else:
                cea_e, coa_e = _complement_allele(ea_e), _complement_allele(oa_e)
                if (ea_e, oa_e) == (ea_o, oa_o):
                    pass
                elif (ea_e, oa_e) == (oa_o, ea_o):
                    beta_out_vals[idx] = -beta_out_vals[idx]
                    n_outcome_flipped += 1
                elif (cea_e, coa_e) == (ea_o, oa_o):
                    n_strand_corrected += 1
                elif (cea_e, coa_e) == (oa_o, ea_o):
                    beta_out_vals[idx] = -beta_out_vals[idx]
                    n_outcome_flipped += 1
                    n_strand_corrected += 1
                else:
                    keep_mask[idx] = False
                    n_incompat_dropped += 1

        sub[beta_out_col] = beta_out_vals
        sub = sub.loc[keep_mask].copy().reset_index(drop=True)
    elif drop_ambiguous_palindromic and ea_col and oa_col and ea_col in sub.columns and oa_col in sub.columns:
        pairs = sub[ea_col].astype(str).str.upper() + "/" + sub[oa_col].astype(str).str.upper()
        is_palin = pairs.isin({"A/T", "T/A", "C/G", "G/C"})
        if eaf_col and eaf_col in sub.columns:
            ambig = is_palin & sub[eaf_col].between(lo_eaf, hi_eaf)
        else:
            ambig = is_palin
        n_palin_dropped = int(ambig.sum())
        sub = sub.loc[~ambig].copy().reset_index(drop=True)

    # Align to exposure-increasing allele (standard MR orientation for MR-Egger & Funnel)
    flip_exp = sub[beta_exp_col] < 0
    sub.loc[flip_exp, beta_exp_col] = -sub.loc[flip_exp, beta_exp_col]
    sub.loc[flip_exp, beta_out_col] = -sub.loc[flip_exp, beta_out_col]
    if eaf_col and eaf_col in sub.columns:
        sub.loc[flip_exp, eaf_col] = 1.0 - sub.loc[flip_exp, eaf_col]

    # Weak instrument F-statistic gate: F = (beta_exp / se_exp)^2
    sub["f_stat"] = (sub[beta_exp_col] / sub[se_exp_col]) ** 2
    weak_mask = sub["f_stat"] < min_f_stat
    n_weak_dropped = int(weak_mask.sum())
    sub = sub.loc[~weak_mask].copy().reset_index(drop=True)

    out_cols: dict[str, Any] = {
        "snp": sub[snp_col].astype(str),
        "beta_exp": sub[beta_exp_col].astype(float),
        "se_exp": sub[se_exp_col].astype(float),
        "beta_out": sub[beta_out_col].astype(float),
        "se_out": sub[se_out_col].astype(float),
        "f_stat": sub["f_stat"].astype(float),
    }
    if eaf_col and eaf_col in sub.columns:
        out_cols["eaf"] = sub[eaf_col].astype(float)
    out = pd.DataFrame(out_cols)

    qc = {
        "n_input": int(n_start),
        "n_incompatible_alleles_dropped": n_incompat_dropped,
        "n_palindromic_dropped": n_palin_dropped,
        "n_outcome_alleles_flipped": n_outcome_flipped,
        "n_strand_corrected": n_strand_corrected,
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


def _weighted_mode_estimate(ratios: np.ndarray, wald_se: np.ndarray, phi: float = 1.0) -> float:
    """Hartwig et al. (2017) Weighted Mode (MBE) KDE estimator matching TwoSampleMR::mr_weighted_mode."""
    k = len(ratios)
    inv_var = 1.0 / np.maximum(wald_se ** 2, 1e-18)
    w = inv_var / np.sum(inv_var)
    sd = float(np.std(ratios, ddof=1)) if k > 1 else 0.0
    iqr = float(np.percentile(ratios, 75) - np.percentile(ratios, 25))
    spread = min(sd, iqr / 1.349) if (sd > 0 and iqr > 0) else max(sd, iqr / 1.349)
    if spread <= 1e-10:
        return float(np.sum(w * ratios))
    bw = phi * 0.9 * spread * (k ** (-0.2))
    grid = np.linspace(float(np.min(ratios)), float(np.max(ratios)), 512)
    z = (grid[:, None] - ratios[None, :]) / bw
    dens = np.exp(-0.5 * z ** 2) @ w
    return float(grid[int(np.argmax(dens))])


def steiger_directionality_test(
    df_harm: pd.DataFrame,
    n_exp: int,
    n_out: int,
) -> dict[str, Any]:
    """Hemani et al. (2017) MR-Steiger directionality test (Exposure -> Outcome vs reverse)."""
    if n_exp <= 3 or n_out <= 3:
        raise ValueError("Steiger test requires sample sizes n_exp > 3 and n_out > 3.")
    bx = df_harm["beta_exp"].to_numpy(dtype=float)
    sex = df_harm["se_exp"].to_numpy(dtype=float)
    by = df_harm["beta_out"].to_numpy(dtype=float)
    sey = df_harm["se_out"].to_numpy(dtype=float)

    z_exp = bx / sex
    z_out = by / sey
    r2_exp_snps = (z_exp ** 2) / (z_exp ** 2 + float(n_exp - 2))
    r2_out_snps = (z_out ** 2) / (z_out ** 2 + float(n_out - 2))

    r2_exp = float(min(0.9999, np.sum(r2_exp_snps)))
    r2_out = float(min(0.9999, np.sum(r2_out_snps)))
    r_exp = math.sqrt(max(0.0, r2_exp))
    r_out = math.sqrt(max(0.0, r2_out))

    z_diff = (math.atanh(r_exp) - math.atanh(r_out)) / math.sqrt(
        1.0 / (n_exp - 3) + 1.0 / (n_out - 3)
    )
    p_val = float(2.0 * stats.norm.sf(abs(z_diff)))
    return {
        "r2_exposure": r2_exp,
        "r2_outcome": r2_out,
        "correct_causal_direction": bool(r2_exp > r2_out),
        "steiger_z": float(z_diff),
        "steiger_pval": p_val,
        "n_exp": int(n_exp),
        "n_out": int(n_out),
    }


def mr_presso_outlier_test(
    df_harm: pd.DataFrame,
    n_sim: int = 500,
    outlier_alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Verbanck et al. (2018) MR-PRESSO global pleiotropy & per-SNP outlier test with corrected IVW."""
    bx = df_harm["beta_exp"].to_numpy(dtype=float)
    sex = df_harm["se_exp"].to_numpy(dtype=float)
    by = df_harm["beta_out"].to_numpy(dtype=float)
    sey = df_harm["se_out"].to_numpy(dtype=float)
    snps = df_harm["snp"].astype(str).tolist()
    k = len(bx)
    if k < 4:
        return {
            "status": "skipped_too_few_snps",
            "rss_obs": np.nan,
            "global_p": np.nan,
            "outliers": [],
            "outlier_table": pd.DataFrame(),
            "corrected_ivw": None,
        }

    w = 1.0 / (sey ** 2)
    b_ivw_full = float(np.sum(w * bx * by) / np.sum(w * bx ** 2))

    # Leave-one-out IVW slopes & per-SNP residuals (vectorized over k)
    num_all = float(np.sum(w * bx * by))
    den_all = float(np.sum(w * bx ** 2))
    b_loo = (num_all - w * bx * by) / np.maximum(den_all - w * bx ** 2, 1e-18)
    obs_res2 = w * (by - b_loo * bx) ** 2
    rss_obs = float(np.sum(obs_res2))

    # Auto-scale simulation count so Bonferroni per-SNP P = k / (eff_n_sim + 1) can always reach outlier_alpha
    min_required = int(math.ceil(k / max(outlier_alpha, 1e-4))) * 4 + 200
    eff_n_sim = max(int(n_sim), min_required)

    # Vectorized parametric null simulation: (eff_n_sim, k)
    rng = np.random.default_rng(seed + 101)
    bx_s = rng.normal(bx[None, :], sex[None, :], size=(eff_n_sim, k))
    by_s = rng.normal(b_ivw_full * bx_s, sey[None, :], size=(eff_n_sim, k))
    w_row = w[None, :]
    num_s = np.sum(w_row * bx_s * by_s, axis=1, keepdims=True)
    den_s = np.sum(w_row * bx_s ** 2, axis=1, keepdims=True)
    b_loo_s = (num_s - w_row * bx_s * by_s) / np.maximum(den_s - w_row * bx_s ** 2, 1e-18)
    sim_res2 = w_row * (by_s - b_loo_s * bx_s) ** 2
    rss_sim = np.sum(sim_res2, axis=1)

    global_p = float((np.sum(rss_sim >= rss_obs) + 1) / (eff_n_sim + 1))
    raw_snp_p = (np.sum(sim_res2 >= obs_res2[None, :], axis=0) + 1.0) / (eff_n_sim + 1.0)
    bonf_snp_p = np.minimum(1.0, raw_snp_p * k)

    outlier_df = pd.DataFrame(
        {
            "snp": snps,
            "rss_contrib": obs_res2,
            "raw_p": raw_snp_p,
            "bonferroni_p": bonf_snp_p,
            "is_outlier": (global_p < outlier_alpha) & (bonf_snp_p < outlier_alpha),
        }
    ).sort_values("rss_contrib", ascending=False).reset_index(drop=True)

    outliers = outlier_df.loc[outlier_df["is_outlier"], "snp"].tolist()
    corrected_ivw: dict[str, Any] | None = None
    if outliers and (k - len(outliers)) >= 3:
        keep = ~df_harm["snp"].astype(str).isin(outliers).to_numpy()
        bx_c, by_c, sey_c = bx[keep], by[keep], sey[keep]
        w_c = (bx_c ** 2) / (sey_c ** 2)
        wald_c = by_c / bx_c
        b_c = float(np.sum(w_c * wald_c) / np.sum(w_c))
        q_c = float(np.sum(w_c * (wald_c - b_c) ** 2))
        se_c = math.sqrt(1.0 / np.sum(w_c)) * math.sqrt(max(1.0, q_c / (len(bx_c) - 1)))
        p_c = float(2.0 * stats.norm.sf(abs(b_c / se_c)))
        corrected_ivw = {
            "nsnp": int(len(bx_c)),
            "beta": b_c,
            "se": float(se_c),
            "ci_low": float(b_c - 1.96 * se_c),
            "ci_high": float(b_c + 1.96 * se_c),
            "p_val": p_c,
        }

    return {
        "status": "ok",
        "rss_obs": rss_obs,
        "global_p": global_p,
        "outliers": outliers,
        "outlier_table": outlier_df,
        "corrected_ivw": corrected_ivw,
    }


def run_two_sample_mr(
    df_harm: pd.DataFrame,
    n_boot: int = 400,
    n_presso_sim: int = 400,
    n_exp: int | None = None,
    n_out: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full Two-Sample MR suite: IVW (MRE & FE), Weighted Median, Weighted Mode, MR-Egger (+I²_GX), Q, LOO, PRESSO & Steiger."""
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
    eg_scale = math.sqrt(max(1.0, float(eg_mod.mse_resid)))
    eg_int_se = (
        float(eg_mod.bse[0] / math.sqrt(float(eg_mod.mse_resid)) * eg_scale)
        if eg_mod.mse_resid > 0
        else float(eg_mod.bse[0])
    )
    eg_slope_se = (
        float(eg_mod.bse[1] / math.sqrt(float(eg_mod.mse_resid)) * eg_scale)
        if eg_mod.mse_resid > 0
        else float(eg_mod.bse[1])
    )
    eg_int_p = float(2.0 * stats.t.sf(abs(eg_int / eg_int_se), df=k - 2))
    eg_slope_p = float(2.0 * stats.t.sf(abs(eg_slope / eg_slope_se), df=k - 2))

    # MR-Egger I²_GX (Bowden 2016 NOME strength check)
    w_gx = 1.0 / (sex ** 2)
    mean_gx = float(np.sum(w_gx * bx) / np.sum(w_gx))
    q_gx = float(np.sum(w_gx * (bx - mean_gx) ** 2))
    i2_gx = max(0.0, (q_gx - (k - 1)) / q_gx) if q_gx > 0 else 0.0

    # 3. Weighted Median & Weighted Mode (shared parametric bootstrap draws)
    b_wm = _weighted_median_estimate(wald_b, w_ivw)
    b_wmode = _weighted_mode_estimate(wald_b, wald_se)
    rng = np.random.default_rng(seed)
    boot_wm = np.empty(n_boot, dtype=float)
    boot_mode = np.empty(n_boot, dtype=float)
    bx_boot_mat = rng.normal(bx[None, :], sex[None, :], size=(n_boot, k))
    by_boot_mat = rng.normal(by[None, :], sey[None, :], size=(n_boot, k))
    for bi in range(n_boot):
        bx_b = bx_boot_mat[bi]
        by_b = by_boot_mat[bi]
        safe = np.abs(bx_b) > 1e-8
        r_b = by_b[safe] / bx_b[safe]
        w_b = (bx_b[safe] ** 2) / (sey[safe] ** 2)
        se_b = sey[safe] / np.abs(bx_b[safe])
        boot_wm[bi] = _weighted_median_estimate(r_b, w_b)
        boot_mode[bi] = _weighted_mode_estimate(r_b, se_b)
    se_wm = float(np.std(boot_wm, ddof=1))
    p_wm = float(2.0 * stats.norm.sf(abs(b_wm / se_wm))) if se_wm > 0 else np.nan
    se_wmode = float(np.std(boot_mode, ddof=1))
    p_wmode = float(2.0 * stats.t.sf(abs(b_wmode / se_wmode), df=k - 1)) if se_wmode > 0 else np.nan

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
            _row("Weighted Mode", b_wmode, se_wmode, p_wmode),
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

    # 5. MR-PRESSO Outlier Pleiotropy Audit & Optional Steiger Directionality
    presso = mr_presso_outlier_test(df_harm, n_sim=n_presso_sim, seed=seed)
    steiger = (
        steiger_directionality_test(df_harm, n_exp=n_exp, n_out=n_out)
        if (n_exp is not None and n_out is not None)
        else None
    )

    return {
        "methods": methods_df,
        "heterogeneity": {"Q": Q_ivw, "Q_df": df_q, "Q_p": Q_p, "I2_pct": I2},
        "pleiotropy": {
            "egger_intercept": eg_int,
            "egger_intercept_se": eg_int_se,
            "egger_intercept_p": eg_int_p,
            "pleiotropy_flag": bool(eg_int_p < 0.05),
            "i2_gx": float(i2_gx),
            "nome_warning": bool(i2_gx < 0.9),
        },
        "presso": presso,
        "steiger": steiger,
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
    if "Weighted Mode" in mdf.index:
        b_mode = float(mdf.loc["Weighted Mode", "beta"])
        ax.plot(x_line, b_mode * x_line, color="#6D597A", lw=1.6, linestyle=":", label=f"Weighted Mode (β={b_mode:+.2f})")
    ax.plot(x_line, int_eg + b_eg * x_line, color=PALETTE["amber"], lw=1.7, linestyle="--", label=f"MR-Egger (int P={pleio['egger_intercept_p']:.2f})")
    ax.axhline(0, color="#CBD5E1", lw=0.8)
    ax.set_xlabel(f"SNP Effect on {exposure_name} (β)")
    ax.set_ylabel(f"SNP Effect on {outcome_name} (β)")
    ax.set_title("A. Two-Sample MR Scatter & Causal Slopes", loc="left")
    ax.legend(loc="upper left", fontsize=7.6)
    ax.grid(linestyle=":", alpha=0.35)

    # Panel B: Single-SNP Forest Plot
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

    # Panel D: Leave-One-Out Sensitivity Forest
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

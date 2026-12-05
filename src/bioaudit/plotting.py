"""Publication-grade 300 DPI plotting suite (Nature / Okabe-Ito clean editorial style)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.metrics import roc_curve

PALETTE = {
    "navy": "#1B365D",
    "crimson": "#C0392B",
    "teal": "#008080",
    "amber": "#D97706",
    "slate": "#475569",
    "light_gray": "#E2E8F0",
    "mid_gray": "#94A3B8",
}


def apply_publication_style() -> None:
    """Configure crisp, publication-grade matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_ancova_meta_comparison(
    rows: list[dict[str, Any]],
    title: str,
    out_path: str | Path,
) -> Path:
    """Forest plot comparing standardized ANCOVA / Meta β_z across genes & adjustment tiers."""
    apply_publication_style()
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.6, max(3.6, 0.55 * len(df) + 1.2)))

    y_pos = np.arange(len(df))[::-1]
    ax.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.0, zorder=1)

    for idx, (_, r) in enumerate(df.iterrows()):
        y = y_pos[idx]
        sig = np.isfinite(r["p_val"]) and r["p_val"] < 0.05
        color = PALETTE["crimson"] if (sig and r["beta"] > 0) else (
            PALETTE["teal"] if (sig and r["beta"] < 0) else PALETTE["slate"]
        )
        marker = "D" if r.get("is_pooled", False) else "o"
        ms = 7.5 if r.get("is_pooled", False) else 6.0
        ax.errorbar(
            r["beta"],
            y,
            xerr=[[r["beta"] - r["ci_low"]], [r["ci_high"] - r["beta"]]],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=3,
            markersize=ms,
            zorder=3,
        )
        p_txt = f"P={r['p_val']:.2e}" if r["p_val"] < 0.001 else f"P={r['p_val']:.3f}"
        ax.text(
            max(df["ci_high"].max(), 0.5) + 0.08,
            y,
            f"{r['beta']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]  {p_txt}",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#1E293B",
            fontweight="bold" if r.get("is_pooled", False) else "normal",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["label"].tolist())
    ax.set_xlabel("Standardized Effect (β_z, 95% CI)")
    ax.set_title(title, pad=10, loc="left")
    x_min = min(df["ci_low"].min() - 0.15, -0.5)
    x_max = max(df["ci_high"].max(), 0.5) + 1.35
    ax.set_xlim(x_min, x_max)
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_ml_evaluation_panel(
    y_true: np.ndarray,
    ml_result: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """3-panel anti-leakage ML evaluation figure: OOF ROC, Calibration Curve, and DCA Net Benefit."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    colors = [PALETTE["crimson"], PALETTE["navy"], PALETTE["teal"], PALETTE["amber"], PALETTE["slate"]]
    summary = ml_result["summary"]
    top_models = summary["model"].tolist()[:5]

    # Panel A: OOF ROC
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.0)
    for i, m in enumerate(top_models):
        prob = ml_result["oof_probs"][m]
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc_v = float(summary.loc[summary["model"] == m, "oof_roc_auc"].iloc[0])
        ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=1.8, label=f"{m} ({auc_v:.3f})")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("A. Nested-CV Out-of-Fold ROC", loc="left")
    ax.legend(loc="lower right", fontsize=7.6)

    # Panel B: Calibration Curve
    ax = axes[1]
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.0, label="Ideal")
    for i, m in enumerate(top_models[:3]):
        cal = ml_result["calibration"][m]
        brier = float(summary.loc[summary["model"] == m, "oof_brier"].iloc[0])
        ax.plot(
            cal["pred_prob"],
            cal["obs_freq"],
            "o-",
            color=colors[i % len(colors)],
            linewidth=1.6,
            markersize=4.5,
            label=f"{m} (Brier={brier:.3f})",
        )
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Event Frequency")
    ax.set_title("B. Calibration Curve", loc="left")
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel C: Decision Curve Analysis (DCA)
    ax = axes[2]
    best_m = ml_result["best_model"]
    dca_best = ml_result["dca"][best_m]
    ax.plot(dca_best["threshold"], dca_best["net_benefit_none"], "-", color="#64748B", linewidth=1.1, label="Treat None")
    ax.plot(dca_best["threshold"], dca_best["net_benefit_all"], "--", color="#94A3B8", linewidth=1.2, label="Treat All")
    for i, m in enumerate(top_models[:3]):
        dca = ml_result["dca"][m]
        ax.plot(
            dca["threshold"],
            dca["net_benefit_model"],
            color=colors[i % len(colors)],
            linewidth=1.8,
            label=m,
        )
    max_nb = max(float(dca_best["net_benefit_model"].max()), float(dca_best["net_benefit_all"].max()))
    ax.set_ylim(-0.08, max(0.45, max_nb * 1.12))
    ax.set_xlabel("High-Risk Threshold Probability")
    ax.set_ylabel("Clinical Net Benefit")
    ax.set_title("C. Decision Curve Analysis (DCA)", loc="left")
    dca_leg_loc = "lower left" if float(dca_best["net_benefit_model"].iloc[-1]) > 0.35 else "upper right"
    ax.legend(loc=dca_leg_loc, fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_lr_bubble(lr_df: pd.DataFrame, out_path: str | Path, top_n: int = 12) -> Path:
    """Bubble plot of top single-cell ligand-receptor communication axes."""
    apply_publication_style()
    sub = lr_df.head(top_n).copy()
    sub["axis"] = sub["source"] + " → " + sub["target"]
    sub["pair"] = sub["ligand"] + " – " + sub["receptor"]
    sub["neg_log10_p"] = -np.log10(np.clip(sub["p_val"].values, 1e-4, 1.0))

    fig, ax = plt.subplots(figsize=(8.2, max(3.6, 0.42 * len(sub) + 1.2)))
    y_pos = np.arange(len(sub))[::-1]
    sc = ax.scatter(
        sub["lr_score"],
        y_pos,
        s=45 + sub["neg_log10_p"] * 65,
        c=sub["lr_score"],
        cmap="viridis",
        edgecolors="#1E293B",
        linewidth=0.7,
        zorder=3,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{a}  ({p})" for a, p in zip(sub["axis"], sub["pair"], strict=True)])
    ax.set_xlabel("Mean Ligand–Receptor Expression Score")
    ax.set_title("Top Single-Cell Ligand–Receptor Communication Axes", loc="left", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, aspect=22)
    cbar.set_label("Mean LR Score (size = -log10 P)", fontsize=8.5)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_tme_drug_lollipop(
    tme_corr_df: pd.DataFrame,
    drug_corr_df: pd.DataFrame,
    target_name: str,
    out_path: str | Path,
) -> Path:
    """Side-by-side lollipop chart for TME lineage & drug IC50 Spearman correlations."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for ax, df, col_lbl, title in [
        (axes[0], tme_corr_df.sort_values("spearman_r"), "tme_feature", f"A. {target_name} vs. TME Lineages"),
        (axes[1], drug_corr_df.sort_values("spearman_r"), "drug", f"B. {target_name} vs. Predicted Drug IC50"),
    ]:
        y_pos = np.arange(len(df))
        ax.axvline(0.0, color="#64748B", linestyle="--", linewidth=0.9)
        for i, (_, r) in enumerate(df.iterrows()):
            color = PALETTE["crimson"] if r["spearman_r"] > 0 else PALETTE["teal"]
            ax.hlines(i, 0, r["spearman_r"], color=color, linewidth=1.8, alpha=0.8)
            ax.plot(r["spearman_r"], i, "o", color=color, markersize=6.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df[col_lbl].tolist())
        ax.set_xlabel("Spearman ρ")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", linestyle=":", alpha=0.4)

    fig.tight_layout(w_pad=3.0)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_km_publication(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    target_col: str,
    out_path: str | Path,
    title: str | None = None,
    quantile_cut: float = 0.5,
    time_unit: str = "Months",
    rmst_diff: dict[str, Any] | None = None,
) -> Path:
    """Publication Kaplan-Meier survival curve with 95% CI shading, Log-rank P, and aligned Numbers-at-Risk table."""
    apply_publication_style()
    sub = df[[time_col, event_col, target_col]].dropna().copy()
    sub = sub[sub[time_col] > 0]
    cutoff = float(sub[target_col].quantile(quantile_cut))
    high = sub[sub[target_col] >= cutoff]
    low = sub[sub[target_col] < cutoff]

    km_h = KaplanMeierFitter().fit(high[time_col], high[event_col], label=f"High {target_col} (n={len(high)})")
    km_l = KaplanMeierFitter().fit(low[time_col], low[event_col], label=f"Low {target_col} (n={len(low)})")
    lr = logrank_test(high[time_col], low[time_col], high[event_col], low[event_col])

    fig = plt.figure(figsize=(7.0, 5.8))
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[3.6, 1.0], hspace=0.22)
    ax = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1], sharex=ax)

    km_h.plot_survival_function(ax=ax, color=PALETTE["crimson"], lw=2.0, ci_alpha=0.16, show_censors=True, censor_styles={"ms": 4, "marker": "|"})
    km_l.plot_survival_function(ax=ax, color=PALETTE["navy"], lw=2.0, ci_alpha=0.16, show_censors=True, censor_styles={"ms": 4, "marker": "|"})

    p_txt = f"Log-rank P = {lr.p_value:.2e}" if lr.p_value < 0.001 else f"Log-rank P = {lr.p_value:.4f}"
    med_h = km_h.median_survival_time_
    med_l = km_l.median_survival_time_
    m_h_s = f"{med_h:.1f}" if np.isfinite(med_h) else "NR"
    m_l_s = f"{med_l:.1f}" if np.isfinite(med_l) else "NR"
    anno = f"{p_txt}\nMedian: High={m_h_s}, Low={m_l_s} {time_unit}"
    if rmst_diff is not None and np.isfinite(rmst_diff.get("rmst_diff", np.nan)):
        anno += f"\nΔRMST(τ={rmst_diff['tau']:.0f}): {rmst_diff['rmst_diff']:+.1f} (P={rmst_diff['p_val']:.3g})"
    ax.text(
        0.03, 0.07, anno, transform=ax.transAxes, fontsize=8.3, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("Survival Probability")
    ax.set_xlabel("")
    ax.set_title(title or f"Kaplan-Meier Survival Stratified by {target_col}", loc="left", pad=10)
    ax.grid(linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8.5)

    # Aligned Numbers-at-Risk table with visible clean rounded time ticks on KM panel
    max_t = float(sub[time_col].max())
    raw_step = max_t / 5.0
    nice_step = max(1.0, round(raw_step / 5.0) * 5.0) if raw_step >= 5.0 else max(0.5, round(raw_step, 1))
    ticks = np.arange(0.0, max_t + 0.25 * nice_step, nice_step)
    if len(ticks) > 7:
        ticks = np.linspace(0.0, max_t, 6)
    ax.set_xlim(-0.03 * max_t, max(max_t * 1.04, float(ticks[-1]) * 1.03))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.0f}" if abs(t - round(t)) < 1e-6 else f"{t:.1f}" for t in ticks], fontsize=8.5)
    ax.tick_params(axis="x", which="both", bottom=True, labelbottom=True)

    ax_tbl.set_xlim(ax.get_xlim())
    ax_tbl.set_ylim(-0.6, 1.75)
    ax_tbl.axis("off")
    ax_tbl.text(-0.065 * max_t, 1.38, "Number at risk", ha="right", va="center", fontsize=8.2, fontweight="bold", color="#334155")
    for row_y, (lbl, grp, col) in enumerate([(f"Low {target_col}", low, PALETTE["navy"]), (f"High {target_col}", high, PALETTE["crimson"])]):
        ax_tbl.text(-0.065 * max_t, row_y * 0.65, lbl, ha="right", va="center", fontsize=8.0, fontweight="bold", color=col)
        for tk in ticks:
            n_at_risk = int(np.sum(grp[time_col].to_numpy() >= tk))
            ax_tbl.text(tk, row_y * 0.65, str(n_at_risk), ha="center", va="center", fontsize=8.1, color="#1E293B")
    ax_tbl.text(0.5, -0.52, f"Time ({time_unit})", transform=ax_tbl.transAxes, ha="center", va="center", fontsize=9.2, color="#1E293B")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_volcano_publication(
    de_df: pd.DataFrame,
    out_path: str | Path,
    gene_col: str = "gene",
    fc_col: str = "logFC",
    p_col: str = "adj.P.Val",
    fc_thresh: float = 1.0,
    p_thresh: float = 0.05,
    highlight_genes: Sequence[str] = (),
    top_n_labels: int = 10,
    title: str = "Differential Expression Volcano Plot",
) -> Path:
    """Publication volcano plot with Up/Down/NS coloring, threshold guides, and top/highlighted gene labels."""
    apply_publication_style()
    df = de_df[[gene_col, fc_col, p_col]].dropna().copy()
    df["_neg_log10_p"] = -np.log10(np.clip(df[p_col].to_numpy(dtype=float), 1e-300, 1.0))
    fc = df[fc_col].to_numpy(dtype=float)
    pv = df[p_col].to_numpy(dtype=float)

    up_m = (fc >= fc_thresh) & (pv < p_thresh)
    dn_m = (fc <= -fc_thresh) & (pv < p_thresh)
    ns_m = ~(up_m | dn_m)

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.scatter(df.loc[ns_m, fc_col], df.loc[ns_m, "_neg_log10_p"], s=14, color="#CBD5E1", alpha=0.65, edgecolors="none", label=f"NS ({int(ns_m.sum())})")
    ax.scatter(df.loc[dn_m, fc_col], df.loc[dn_m, "_neg_log10_p"], s=20, color=PALETTE["teal"], alpha=0.82, edgecolors="none", label=f"Down ({int(dn_m.sum())})")
    ax.scatter(df.loc[up_m, fc_col], df.loc[up_m, "_neg_log10_p"], s=20, color=PALETTE["crimson"], alpha=0.82, edgecolors="none", label=f"Up ({int(up_m.sum())})")

    ax.axvline(fc_thresh, color="#64748B", linestyle="--", lw=0.9)
    ax.axvline(-fc_thresh, color="#64748B", linestyle="--", lw=0.9)
    ax.axhline(-np.log10(p_thresh), color="#64748B", linestyle="--", lw=0.9)

    # Balanced top Up + Down gene labels + highlighted target genes with 2D repulsion (zero overlap)
    hl_set = set(highlight_genes)
    half_n = max(2, top_n_labels // 2)
    up_top = (
        df.loc[up_m]
        .assign(_rs=lambda d: d["_neg_log10_p"] * np.abs(d[fc_col]))
        .sort_values("_rs", ascending=False)[gene_col]
        .head(half_n)
        .tolist()
    )
    dn_top = (
        df.loc[dn_m]
        .assign(_rs=lambda d: d["_neg_log10_p"] * np.abs(d[fc_col]))
        .sort_values("_rs", ascending=False)[gene_col]
        .head(half_n)
        .tolist()
    )
    label_genes = list(dict.fromkeys([g for g in hl_set if g in set(df[gene_col])] + up_top + dn_top))
    lbl_df = df[df[gene_col].isin(label_genes)].drop_duplicates(subset=[gene_col]).reset_index(drop=True)

    x_min, x_max = float(df[fc_col].min()), float(df[fc_col].max())
    y_max = float(df["_neg_log10_p"].max())
    x_span = max(x_max - x_min, 1.0)
    y_span = max(y_max, 1.0)
    ax.set_xlim(x_min - 0.08 * x_span, x_max + 0.10 * x_span)
    ax.set_ylim(-0.04 * y_span, y_max * 1.14)

    if not lbl_df.empty:
        # Iterative 2D label repulsion in normalized plot coordinates
        pts_x = lbl_df[fc_col].to_numpy(dtype=float)
        pts_y = lbl_df["_neg_log10_p"].to_numpy(dtype=float)
        pos_x = pts_x + np.where(pts_x >= 0, 0.03 * x_span, -0.03 * x_span)
        pos_y = pts_y + 0.035 * y_span
        min_dx = 0.115 * x_span
        min_dy = 0.060 * y_span
        for _ in range(45):
            moved = False
            for i in range(len(pos_x)):
                for j in range(i + 1, len(pos_x)):
                    dx = pos_x[i] - pos_x[j]
                    dy = pos_y[i] - pos_y[j]
                    if abs(dx) < min_dx and abs(dy) < min_dy:
                        push_y = 0.52 * (min_dy - abs(dy)) * (1.0 if dy >= 0 else -1.0)
                        push_x = 0.28 * (min_dx - abs(dx)) * (1.0 if dx >= 0 else -1.0)
                        pos_y[i] += push_y
                        pos_y[j] -= push_y
                        pos_x[i] += push_x
                        pos_x[j] -= push_x
                        moved = True
            pos_x = np.clip(pos_x, x_min - 0.02 * x_span, x_max + 0.04 * x_span)
            pos_y = np.clip(pos_y, 0.02 * y_span, y_max * 1.09)
            if not moved:
                break

        for idx, (_, r) in enumerate(lbl_df.iterrows()):
            g_name = str(r[gene_col])
            is_hl = g_name in hl_set
            ax.annotate(
                g_name,
                xy=(float(pts_x[idx]), float(pts_y[idx])),
                xytext=(float(pos_x[idx]), float(pos_y[idx])),
                ha="center",
                va="center",
                fontsize=7.8 if is_hl else 7.1,
                fontweight="bold" if is_hl else "normal",
                color=PALETTE["navy"] if is_hl else "#1E293B",
                bbox=dict(
                    boxstyle="round,pad=0.16",
                    facecolor="#FFFFFF",
                    edgecolor=PALETTE["navy"] if is_hl else "#CBD5E1",
                    lw=0.9 if is_hl else 0.5,
                    alpha=0.92,
                ),
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65, shrinkA=2, shrinkB=2),
                zorder=6 if is_hl else 5,
            )

    ax.set_xlabel(f"Log2 Fold Change ({fc_col})")
    ax.set_ylabel(f"-log10 ({p_col})")
    ax.set_title(title, loc="left", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.3, frameon=False)
    ax.grid(linestyle=":", alpha=0.35)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out

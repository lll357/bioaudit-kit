"""Publication-grade 300 DPI plotting suite (Nature / Okabe-Ito clean editorial style)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
    ax.set_ylim(-0.08, max(0.45, float(dca_best["net_benefit_model"].max()) + 0.08))
    ax.set_xlabel("High-Risk Threshold Probability")
    ax.set_ylabel("Clinical Net Benefit")
    ax.set_title("C. Decision Curve Analysis (DCA)", loc="left")
    ax.legend(loc="upper right", fontsize=7.6)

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

"""Functional enrichment, ssGSEA, pre-ranked GSEA, and ULM pathway/TF activity inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


CURATED_ONCOLOGY_GENESETS: dict[str, list[str]] = {
    "HALLMARK_ESTROGEN_RESPONSE_EARLY": [
        "ESR1", "PGR", "TFF1", "GREB1", "XBP1", "FOXA1", "GATA3", "CA12", "MYB", "AGR2",
    ],
    "HALLMARK_E2F_TARGETS": [
        "MKI67", "CDC7", "TOP2A", "CDK1", "CCNB1", "CCNE1", "PCNA", "MCM2", "MCM6", "BIRC5",
    ],
    "HALLMARK_G2M_CHECKPOINT": [
        "CDK1", "CCNB1", "AURKA", "AURKB", "PLK1", "BUB1", "CENPF", "UBE2C", "TPX2", "NUSAP1",
    ],
    "HALLMARK_EMT": [
        "VIM", "ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "FN1", "COL1A1", "COL3A1", "MMP2",
    ],
    "HALLMARK_INTERFERON_GAMMA": [
        "STAT1", "CXCL9", "CXCL10", "IDO1", "HLA-DRA", "IFNG", "GBP1", "IRF1", "TAP1", "B2M",
    ],
    "HALLMARK_ADIPOGENESIS": [
        "FABP4", "ADIPOQ", "PLIN1", "PPARG", "LPL", "CD36", "LIPE", "CIDEC", "LEP", "ADIPSIN",
    ],
    "HALLMARK_ANGIOGENESIS": [
        "PECAM1", "CDH5", "VWF", "KDR", "FLT1", "ANGPT2", "ENG", "TIE1", "TEK", "MCAM",
    ],
}

CURATED_TF_REGULONS: list[tuple[str, str, float]] = [
    # (source_tf, target_gene, weight)
    ("ESR1", "PGR", 1.0), ("ESR1", "TFF1", 1.0), ("ESR1", "GREB1", 1.0), ("ESR1", "XBP1", 0.8),
    ("ESR1", "FOXA1", 0.7), ("ESR1", "VIM", -0.8), ("ESR1", "ZEB1", -0.8),
    ("E2F1", "MKI67", 1.0), ("E2F1", "CDC7", 1.0), ("E2F1", "TOP2A", 1.0), ("E2F1", "CDK1", 1.0),
    ("E2F1", "CCNE1", 0.9), ("E2F1", "MCM2", 0.9), ("E2F1", "PCNA", 0.9),
    ("ZEB1", "VIM", 1.0), ("ZEB1", "FN1", 0.9), ("ZEB1", "COL1A1", 0.8), ("ZEB1", "CDH1", -1.0),
    ("ZEB1", "EPCAM", -1.0), ("ZEB1", "ESR1", -0.7),
    ("STAT1", "CXCL9", 1.0), ("STAT1", "CXCL10", 1.0), ("STAT1", "IRF1", 1.0), ("STAT1", "IDO1", 0.9),
    ("STAT1", "HLA-DRA", 0.8), ("STAT1", "GBP1", 0.9),
    ("PPARG", "FABP4", 1.0), ("PPARG", "ADIPOQ", 1.0), ("PPARG", "PLIN1", 1.0), ("PPARG", "LPL", 0.9),
]


def load_gmt(path: str | Path) -> dict[str, list[str]]:
    """Parse a standard MSigDB GMT file into {geneset_name: [genes]}."""
    sets: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(parts) >= 3:
            sets[parts[0]] = parts[2:]
    return sets


def ssgsea_score(
    expr: pd.DataFrame,
    gene_sets: dict[str, list[str]] | None = None,
    alpha: float = 0.25,
    min_genes: int = 3,
    normalize: bool = True,
) -> pd.DataFrame:
    """Compute vectorized Barbie et al. (2009) ssGSEA scores (gene_sets x samples).

    Parameters
    ----------
    expr : pd.DataFrame
        Expression matrix indexed by gene symbols, columns = samples.
    """
    gsets = gene_sets or CURATED_ONCOLOGY_GENESETS
    genes = pd.Index(expr.index.astype(str))
    n_genes = len(genes)
    if n_genes < min_genes:
        raise ValueError("Expression matrix has too few genes for ssGSEA.")

    vals = expr.to_numpy(dtype=float)
    n_samples = vals.shape[1]
    # Rank descending per sample (1 .. n_genes) -> rank weights n_genes .. 1
    order = np.argsort(-vals, axis=0)
    ranks_desc = np.empty_like(vals)
    col_idx = np.arange(n_samples)[None, :]
    ranks_desc[order, col_idx] = np.arange(n_genes, 0, -1)[:, None]
    weights = np.power(ranks_desc, alpha)

    scores: dict[str, np.ndarray] = {}
    for gs_name, members in gsets.items():
        in_set = genes.isin(members)
        n_hit = int(in_set.sum())
        if n_hit < min_genes or n_hit >= n_genes:
            continue
        # Sort indicator along descending expression order for each sample
        in_sorted = in_set[order]  # shape: (n_genes, n_samples)
        w_sorted = np.take_along_axis(weights, order, axis=0)

        hit_w = np.where(in_sorted, w_sorted, 0.0)
        hit_denom = np.sum(hit_w, axis=0)
        hit_denom = np.where(hit_denom == 0, 1.0, hit_denom)
        p_hit = np.cumsum(hit_w, axis=0) / hit_denom[None, :]

        miss = np.where(in_sorted, 0.0, 1.0)
        p_miss = np.cumsum(miss, axis=0) / float(n_genes - n_hit)
        es = np.sum(p_hit - p_miss, axis=0)
        scores[gs_name] = es

    df_scores = pd.DataFrame(scores, index=expr.columns).T
    if normalize and not df_scores.empty:
        span = float(df_scores.values.max() - df_scores.values.min())
        if span > 0:
            df_scores = df_scores / span
    return df_scores


def preranked_gsea(
    gene_stats: pd.Series,
    gene_sets: dict[str, list[str]] | None = None,
    n_perm: int = 500,
    weight: float = 1.0,
    min_genes: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministic Subramanian et al. (2005) Pre-ranked GSEA (offline & CI-safe)."""
    gsets = gene_sets or CURATED_ONCOLOGY_GENESETS
    ranked = gene_stats.dropna().sort_values(ascending=False)
    genes = ranked.index.astype(str).to_numpy()
    metrics = ranked.to_numpy(dtype=float)
    abs_w = np.power(np.abs(metrics), weight)
    n_total = len(genes)
    rng = np.random.default_rng(seed)

    def _calc_es(hit_mask: np.ndarray) -> tuple[float, int]:
        n_hit = int(hit_mask.sum())
        n_miss = n_total - n_hit
        hw = np.where(hit_mask, abs_w, 0.0)
        denom = float(hw.sum())
        if denom <= 0:
            return 0.0, 0
        running = np.cumsum(hw / denom - (~hit_mask).astype(float) / n_miss)
        max_idx = int(np.argmax(np.abs(running)))
        return float(running[max_idx]), max_idx

    rows: list[dict[str, Any]] = []
    for gs_name, members in gsets.items():
        member_set = set(members)
        hit_mask = np.array([g in member_set for g in genes], dtype=bool)
        n_hit = int(hit_mask.sum())
        if n_hit < min_genes or n_hit >= n_total:
            continue
        es, peak_idx = _calc_es(hit_mask)
        if es >= 0:
            lead = genes[: peak_idx + 1][hit_mask[: peak_idx + 1]]
        else:
            lead = genes[peak_idx:][hit_mask[peak_idx:]]

        # Gene-label permutation null
        null_es = np.empty(n_perm, dtype=float)
        for p_i in range(n_perm):
            perm_idx = rng.choice(n_total, size=n_hit, replace=False)
            pm = np.zeros(n_total, dtype=bool)
            pm[perm_idx] = True
            null_es[p_i], _ = _calc_es(pm)

        if es >= 0:
            pos_null = null_es[null_es >= 0]
            mean_pos = float(np.mean(pos_null)) if len(pos_null) > 0 and np.mean(pos_null) > 0 else 1.0
            nes = es / mean_pos
            pval = float((np.sum(null_es >= es) + 1) / (n_perm + 1))
        else:
            neg_null = null_es[null_es <= 0]
            mean_neg = float(np.mean(np.abs(neg_null))) if len(neg_null) > 0 and np.mean(np.abs(neg_null)) > 0 else 1.0
            nes = es / mean_neg
            pval = float((np.sum(null_es <= es) + 1) / (n_perm + 1))

        rows.append(
            {
                "pathway": gs_name,
                "n_genes": n_hit,
                "es": es,
                "nes": float(nes),
                "p_val": pval,
                "leading_edge": ";".join(lead[:10]),
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_bh"] = multipletests(out["p_val"].values, method="fdr_bh")[1]
        out = out.sort_values("p_val").reset_index(drop=True)
    return out


def ulm_activity(
    expr: pd.DataFrame,
    network: pd.DataFrame | None = None,
    min_targets: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Univariate Linear Model (decoupler-equivalent) for TF/PROGENy activity inference.

    Returns (t_scores_df, p_values_df) shaped (sources x samples).
    """
    if network is None:
        net = pd.DataFrame(CURATED_TF_REGULONS, columns=["source", "target", "weight"])
    else:
        net = network[["source", "target", "weight"]].copy()

    common_genes = expr.index.intersection(net["target"].unique())
    if len(common_genes) < min_targets:
        raise ValueError("Too few overlapping target genes between expression matrix and regulon network.")

    Y = expr.loc[common_genes].to_numpy(dtype=float)  # (n_genes, n_samples)
    # Row-center per sample for ULM across genes
    Y_c = Y - np.mean(Y, axis=0, keepdims=True)
    n_genes = Y.shape[0]
    df_resid = n_genes - 2
    if df_resid < 2:
        raise ValueError("Not enough genes for ULM residual degrees of freedom.")

    sources = sorted(net["source"].unique())
    gene_to_idx = {g: i for i, g in enumerate(common_genes)}
    t_mat: dict[str, np.ndarray] = {}
    p_mat: dict[str, np.ndarray] = {}

    for src in sources:
        sub = net[(net["source"] == src) & (net["target"].isin(gene_to_idx))]
        if len(sub) < min_targets:
            continue
        x = np.zeros(n_genes, dtype=float)
        for _, row in sub.iterrows():
            x[gene_to_idx[row["target"]]] = float(row["weight"])
        x_c = x - np.mean(x)
        sxx = float(np.dot(x_c, x_c))
        if sxx <= 0:
            continue
        beta = (x_c @ Y_c) / sxx  # shape (n_samples,)
        resid = Y_c - np.outer(x_c, beta)
        s2 = np.sum(resid ** 2, axis=0) / df_resid
        se = np.sqrt(np.maximum(s2 / sxx, 1e-18))
        t_val = beta / se
        p_val = 2.0 * stats.t.sf(np.abs(t_val), df=df_resid)
        t_mat[src] = t_val
        p_mat[src] = p_val

    t_df = pd.DataFrame(t_mat, index=expr.columns).T
    p_df = pd.DataFrame(p_mat, index=expr.columns).T
    return t_df, p_df

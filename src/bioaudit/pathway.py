"""Functional enrichment, tie-aware ssGSEA, exact O(k log k) Pre-ranked GSEA, and vectorized ULM TF activity."""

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
    """Compute vectorized Barbie et al. (2009) ssGSEA scores with average tie ranks (aligned with GSVA::ssgseaParam)."""
    gsets = gene_sets or CURATED_ONCOLOGY_GENESETS
    genes = pd.Index(expr.index.astype(str))
    n_genes = len(genes)
    if n_genes < min_genes:
        raise ValueError("Expression matrix has too few genes for ssGSEA.")

    vals = expr.to_numpy(dtype=float)
    # Ascending average ranks (1 .. n_genes; highest expression -> rank n_genes), matching GSVA
    ranks_asc = stats.rankdata(vals, axis=0, method="average")
    weights = np.power(ranks_asc, alpha)
    order = np.argsort(-vals, axis=0, kind="mergesort")
    w_sorted_all = np.take_along_axis(weights, order, axis=0)

    scores: dict[str, np.ndarray] = {}
    for gs_name, members in gsets.items():
        in_set = genes.isin(members)
        n_hit = int(in_set.sum())
        if n_hit < min_genes or n_hit >= n_genes:
            continue
        in_sorted = in_set[order]
        hit_w = np.where(in_sorted, w_sorted_all, 0.0)
        hit_denom = np.sum(hit_w, axis=0)
        hit_denom = np.where(hit_denom == 0, 1.0, hit_denom)
        p_hit = np.cumsum(hit_w, axis=0) / hit_denom[None, :]

        miss = np.where(in_sorted, 0.0, 1.0)
        p_miss = np.cumsum(miss, axis=0) / float(n_genes - n_hit)
        scores[gs_name] = np.sum(p_hit - p_miss, axis=0)

    df_scores = pd.DataFrame(scores, index=expr.columns).T
    if normalize and not df_scores.empty:
        span = float(df_scores.values.max() - df_scores.values.min())
        if span > 0:
            df_scores = df_scores / span
    return df_scores


def _sparse_gsea_es_batch(pos_sorted: np.ndarray, abs_w: np.ndarray, n_total: int) -> np.ndarray:
    """Exact Subramanian (2005) ES for a batch of sorted hit index arrays in O(B * n_hit) without O(n_total) cumsum.

    Parameters
    ----------
    pos_sorted : np.ndarray of shape (B, n_hit)
        Sorted 0-based hit positions for each permutation.
    abs_w : np.ndarray of shape (n_total,)
        |metric|^weight for all ranked genes.
    """
    n_hit = pos_sorted.shape[1]
    n_miss = float(n_total - n_hit)
    hit_w = abs_w[pos_sorted]  # (B, n_hit)
    denom = np.sum(hit_w, axis=1, keepdims=True)
    safe_denom = np.where(denom > 0, denom, 1.0)
    p_hit_inc = hit_w / safe_denom
    p_hit = np.cumsum(p_hit_inc, axis=1)

    # Number of misses strictly preceding each hit position pos_sorted[:, j] is pos_sorted[:, j] - j
    j_idx = np.arange(n_hit, dtype=float)[None, :]
    p_miss = (pos_sorted - j_idx) / n_miss

    top = p_hit - p_miss
    bot = (p_hit - p_hit_inc) - p_miss

    max_top = np.max(top, axis=1)
    min_bot = np.min(bot, axis=1)
    es = np.where(np.abs(max_top) >= np.abs(min_bot), max_top, min_bot)
    return np.where(denom.ravel() > 0, es, 0.0)


def _sample_hit_positions_batch(
    rng: np.random.Generator,
    n_total: int,
    n_hit: int,
    batch_size: int,
) -> np.ndarray:
    """Sample `batch_size` sorted without-replacement hit position rows of length `n_hit` from `0..n_total-1`."""
    if n_total <= 4096:
        # Fast exact without-replacement sampling via argpartition
        keys = rng.random((batch_size, n_total))
        idx = np.argpartition(keys, n_hit, axis=1)[:, :n_hit]
        idx.sort(axis=1)
        return idx
    # Memory-safe O(batch_size * n_hit log n_hit) sampling for transcriptome-scale gene lists (>20k genes)
    out = np.empty((batch_size, n_hit), dtype=np.int64)
    for b in range(batch_size):
        row = rng.choice(n_total, size=n_hit, replace=False)
        row.sort()
        out[b] = row
    return out


def preranked_gsea(
    gene_stats: pd.Series,
    gene_sets: dict[str, list[str]] | None = None,
    n_perm: int = 500,
    weight: float = 1.0,
    min_genes: int = 3,
    seed: int = 42,
    backend: str = "auto",
) -> pd.DataFrame:
    """Fast exact Subramanian et al. (2005) Pre-ranked GSEA with O(k log k) vectorized null & size caching.

    Set `backend="gseapy"` (or `"auto"` when `gseapy` is installed and `n_total >= 1500`) to route
    to the optional gseapy Rust/C backend while keeping identical output schema.
    """
    gsets = gene_sets or CURATED_ONCOLOGY_GENESETS
    ranked = gene_stats.dropna().sort_values(ascending=False)
    n_total = len(ranked)

    if backend == "gseapy" or (backend == "auto" and n_total >= 1500):
        try:
            import gseapy as gp

            rnk_df = ranked.reset_index()
            rnk_df.columns = ["gene", "score"]
            pre = gp.prerank(
                rnk=rnk_df,
                gene_sets=gsets,
                min_size=min_genes,
                max_size=max(5000, n_total),
                permutation_num=n_perm,
                weighted_score_type=weight,
                seed=seed,
                outdir=None,
                verbose=False,
            )
            res = pre.res2d.rename(
                columns={
                    "Term": "pathway",
                    "ES": "es",
                    "NES": "nes",
                    "NOM p-val": "p_val",
                    "FDR q-val": "fdr_bh",
                    "Lead_genes": "leading_edge",
                }
            )
            if "Tag %" in res.columns:
                res["n_genes"] = res["Tag %"].astype(str).str.split("/").str[1].astype(int)
            else:
                res["n_genes"] = [len(set(gsets.get(t, [])) & set(ranked.index)) for t in res["pathway"]]
            cols = ["pathway", "n_genes", "es", "nes", "p_val", "fdr_bh", "leading_edge"]
            return res[cols].sort_values("p_val").reset_index(drop=True)
        except ImportError:
            if backend == "gseapy":
                raise

    genes = ranked.index.astype(str).to_numpy()
    metrics = ranked.to_numpy(dtype=float)
    abs_w = np.power(np.abs(metrics), weight)
    gene_to_pos = {g: i for i, g in enumerate(genes)}
    rng = np.random.default_rng(seed)

    # Cache permutation null ES distributions by gene-set size n_hit (huge speedup for GMT collections)
    null_cache: dict[int, np.ndarray] = {}

    def _get_null_es(n_hit: int) -> np.ndarray:
        if n_hit not in null_cache:
            null_es = np.empty(n_perm, dtype=float)
            cursor = 0
            while cursor < n_perm:
                bs = min(128, n_perm - cursor)
                pos_b = _sample_hit_positions_batch(rng, n_total, n_hit, bs)
                null_es[cursor : cursor + bs] = _sparse_gsea_es_batch(pos_b, abs_w, n_total)
                cursor += bs
            null_cache[n_hit] = null_es
        return null_cache[n_hit]

    rows: list[dict[str, Any]] = []
    for gs_name, members in gsets.items():
        pos_list = sorted({gene_to_pos[g] for g in members if g in gene_to_pos})
        n_hit = len(pos_list)
        if n_hit < min_genes or n_hit >= n_total:
            continue

        pos_arr = np.asarray(pos_list, dtype=np.int64)
        hit_w = abs_w[pos_arr]
        denom = float(np.sum(hit_w))
        if denom <= 0:
            es = 0.0
            lead = np.array([], dtype=str)
        else:
            n_miss = float(n_total - n_hit)
            p_hit_inc = hit_w / denom
            p_hit = np.cumsum(p_hit_inc)
            p_miss = (pos_arr - np.arange(n_hit, dtype=float)) / n_miss
            top = p_hit - p_miss
            bot = (p_hit - p_hit_inc) - p_miss
            i_top = int(np.argmax(top))
            i_bot = int(np.argmin(bot))
            if abs(float(top[i_top])) >= abs(float(bot[i_bot])):
                es = float(top[i_top])
                lead = genes[pos_arr[: i_top + 1]]
            else:
                es = float(bot[i_bot])
                lead = genes[pos_arr[i_bot:]]

        null_es = _get_null_es(n_hit)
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
    backend: str = "auto",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vectorized Univariate Linear Model (decoupler-equivalent) for TF/PROGENy activity inference.

    Returns (t_scores_df, p_values_df) shaped (sources x samples).
    """
    if network is None:
        net = pd.DataFrame(CURATED_TF_REGULONS, columns=["source", "target", "weight"])
    else:
        net = network[["source", "target", "weight"]].copy()

    if backend == "decoupler":
        import decoupler as dc

        acts, pvals = dc.run_ulm(
            mat=expr.T, net=net, source="source", target="target", weight="weight", min_n=min_targets, verbose=False
        )
        return acts.T, pvals.T

    common_genes = expr.index.intersection(net["target"].unique())
    if len(common_genes) < min_targets:
        raise ValueError("Too few overlapping target genes between expression matrix and regulon network.")

    Y = expr.loc[common_genes].to_numpy(dtype=float)  # (n_genes, n_samples)
    Y_c = Y - np.mean(Y, axis=0, keepdims=True)
    syy = np.sum(Y_c ** 2, axis=0)  # (n_samples,)
    n_genes = Y.shape[0]
    df_resid = n_genes - 2
    if df_resid < 2:
        raise ValueError("Not enough genes for ULM residual degrees of freedom.")

    gene_to_idx = {g: i for i, g in enumerate(common_genes)}
    net_sub = net[net["target"].isin(gene_to_idx)].copy()
    counts = net_sub.groupby("source")["target"].nunique()
    valid_sources = sorted(counts[counts >= min_targets].index.tolist())
    if not valid_sources:
        return pd.DataFrame(index=[], columns=expr.columns), pd.DataFrame(index=[], columns=expr.columns)

    src_to_idx = {s: i for i, s in enumerate(valid_sources)}
    W = np.zeros((n_genes, len(valid_sources)), dtype=float)
    r_idx = net_sub["target"].map(gene_to_idx).to_numpy(dtype=int)
    c_idx = net_sub["source"].map(src_to_idx)
    valid_edge = c_idx.notna().to_numpy()
    W[r_idx[valid_edge], c_idx[valid_edge].to_numpy(dtype=int)] = net_sub.loc[valid_edge, "weight"].to_numpy(dtype=float)

    W_c = W - np.mean(W, axis=0, keepdims=True)
    sxx = np.sum(W_c ** 2, axis=0)  # (n_sources,)
    keep_s = sxx > 0
    W_c = W_c[:, keep_s]
    sxx = sxx[keep_s]
    kept_sources = [s for s, flag in zip(valid_sources, keep_s, strict=True) if flag]

    # Single BLAS matrix multiply computes all (sources x samples) OLS t-statistics simultaneously!
    sxy = W_c.T @ Y_c  # (n_sources, n_samples)
    r_denom = np.sqrt(np.maximum(sxx[:, None] * syy[None, :], 1e-30))
    r_mat = np.clip(sxy / r_denom, -0.999999999, 0.999999999)
    t_mat = r_mat * np.sqrt(df_resid / np.maximum(1.0 - r_mat ** 2, 1e-18))
    p_mat = 2.0 * stats.t.sf(np.abs(t_mat), df=df_resid)

    t_df = pd.DataFrame(t_mat, index=kept_sources, columns=expr.columns)
    p_df = pd.DataFrame(p_mat, index=kept_sources, columns=expr.columns)
    return t_df, p_df

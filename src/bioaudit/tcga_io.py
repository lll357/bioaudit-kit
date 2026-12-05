"""TCGA Pan-Cancer Atlas (UCSC Xena) zero-dependency client & 33-cancer Pan-Cancer Audit Engine."""

from __future__ import annotations

import json
import math
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .clinical_stats import hedges_g_unpaired, random_effects_meta
from .datasets import get_cache_dir
from .plotting import PALETTE, apply_publication_style
from .provenance import ProvenanceTracker
from .reporting import build_executive_briefing

XENA_PANCAN_HUB = "https://pancanatlas.xenahubs.net/data/"
XENA_EXPR_DATASET = "EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena"
XENA_SURV_DATASET = "Survival_SupplementalTable_S1_20171025_xena_sp"
XENA_PHENO_DATASET = "TCGA_phenotype_denseDataOnlyDownload.tsv"

PANCAN_TME_MARKERS: tuple[str, ...] = (
    "MKI67",
    "EPCAM",
    "CD8A",
    "PDCD1",
    "CD274",
    "CTLA4",
    "FOXP3",
    "CD163",
    "COL1A1",
    "PECAM1",
    "FABP4",
)


def _xena_query(query: str, hub: str = XENA_PANCAN_HUB, timeout: int = 45) -> Any:
    """Execute a raw UCSC Xena Hub POST query and return parsed JSON."""
    req = urllib.request.Request(
        hub,
        data=query.encode("utf-8"),
        headers={"Content-Type": "text/plain", "User-Agent": "bioaudit-kit/0.6.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _xena_dataset_samples(dataset: str, hub: str = XENA_PANCAN_HUB) -> list[str]:
    q = (
        f'(map :value (query {{:select [:value] :from [:dataset] '
        f':join [:field [:= :dataset.id :dataset_id] :code [:= :field.id :field_id]] '
        f':where [:and [:= :dataset.name "{dataset}"] [:= :field.name "sampleID"]] '
        f':order [[:ordering :asc]]}}))'
    )
    return [str(x) for x in _xena_query(q, hub=hub)]


def _xena_field_codes(dataset: str, field_name: str, hub: str = XENA_PANCAN_HUB) -> list[str]:
    q = (
        f'(map :value (query {{:select [:value] :from [:dataset] '
        f':join [:field [:= :dataset.id :dataset_id] :code [:= :field.id :field_id]] '
        f':where [:and [:= :dataset.name "{dataset}"] [:= :field.name "{field_name}"]] '
        f':order [[:ordering :asc]]}}))'
    )
    return [str(x) for x in _xena_query(q, hub=hub)]


def _xena_fetch_columns(
    dataset: str,
    columns: Sequence[str],
    samples: Sequence[str],
    hub: str = XENA_PANCAN_HUB,
    chunk_size: int = 2500,
) -> list[list[Any]]:
    """Fetch matrix columns across samples in HTTP-safe chunks."""
    n_cols = len(columns)
    accum: list[list[Any]] = [[] for _ in range(n_cols)]
    cols_json = json.dumps(list(columns))
    for start in range(0, len(samples), chunk_size):
        chunk = list(samples[start : start + chunk_size])
        q = f'(fetch [{{:table "{dataset}" :columns {cols_json} :samples {json.dumps(chunk)}}}])'
        res = _xena_query(q, hub=hub)
        if not isinstance(res, list) or len(res) != n_cols:
            raise RuntimeError(f"Unexpected Xena fetch response for {dataset} columns {columns}")
        for ci in range(n_cols):
            accum[ci].extend(res[ci])
    return accum


def _decode_xena_coded(raw_vals: Sequence[Any], codes: Sequence[str]) -> list[str | None]:
    n_codes = len(codes)
    null_tokens = {"", "nan", "na", "null", "none", "[not available]", "[not applicable]"}
    out: list[str | None] = []
    for v in raw_vals:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            out.append(None)
        elif isinstance(v, str) and v.strip().lower() in null_tokens:
            out.append(None)
        elif isinstance(v, (int, float)) and 0 <= int(v) < n_codes:
            decoded = str(codes[int(v)]).strip()
            out.append(None if decoded.lower() in null_tokens else decoded)
        else:
            s = str(v).strip()
            out.append(None if s.lower() in null_tokens else s)
    return out


def fetch_tcga_pancancer_clinical(
    cache_dir: str | Path | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch & locally cache the 11,060-sample TCGA PanCanAtlas clinical + CDR survival table from UCSC Xena."""
    cdir = get_cache_dir("tcga_xena", custom_dir=cache_dir)
    cache_file = cdir / "tcga_pancan_clinical_v1.csv.gz"
    if cache_file.exists() and not force_refresh and cache_file.stat().st_size > 10_000:
        return pd.read_csv(cache_file, low_memory=False)

    samples = _xena_dataset_samples(XENA_EXPR_DATASET)

    surv_cols = [
        "_PATIENT",
        "cancer type abbreviation",
        "age_at_initial_pathologic_diagnosis",
        "gender",
        "ajcc_pathologic_tumor_stage",
        "Redaction",
        "OS",
        "OS.time",
        "PFI",
        "PFI.time",
        "DFI",
        "DFI.time",
        "DSS",
        "DSS.time",
    ]
    surv_raw = _xena_fetch_columns(XENA_SURV_DATASET, surv_cols, samples)
    coded_surv = {"_PATIENT", "cancer type abbreviation", "gender", "ajcc_pathologic_tumor_stage", "Redaction"}
    data: dict[str, Any] = {"sample_id": samples}
    for col, vals in zip(surv_cols, surv_raw, strict=True):
        if col in coded_surv:
            codes = _xena_field_codes(XENA_SURV_DATASET, col)
            data[col] = _decode_xena_coded(vals, codes) if codes else vals
        else:
            data[col] = pd.to_numeric(vals, errors="coerce")

    pheno_cols = ["sample_type", "sample_type_id"]
    pheno_raw = _xena_fetch_columns(XENA_PHENO_DATASET, pheno_cols, samples)
    for col, vals in zip(pheno_cols, pheno_raw, strict=True):
        codes = _xena_field_codes(XENA_PHENO_DATASET, col)
        data[col] = _decode_xena_coded(vals, codes) if codes else vals

    df = pd.DataFrame(data).rename(
        columns={
            "_PATIENT": "patient_id",
            "cancer type abbreviation": "cancer_type",
            "age_at_initial_pathologic_diagnosis": "age",
            "ajcc_pathologic_tumor_stage": "stage",
        }
    )
    # Derive clean barcode sample_type_code (01=Primary Tumor, 11=Solid Tissue Normal)
    df["barcode_type"] = df["sample_id"].astype(str).str.split("-").str[-1].str[:2]
    df["sample_group"] = np.where(
        df["barcode_type"] == "11",
        "Normal",
        np.where(df["barcode_type"].isin(["01", "03", "09"]), "Primary_Tumor", "Other_Tumor"),
    )
    # Derive StageHigh (Stage III/IV = 1, Stage I/II = 0)
    st_u = df["stage"].fillna("").astype(str).str.upper()
    df["stage_high"] = np.where(
        st_u.str.contains("STAGE III|STAGE IV"),
        1.0,
        np.where(st_u.str.contains("STAGE I|STAGE II"), 0.0, np.nan),
    )

    tmp = cdir / ".tcga_pancan_clinical_v1.csv.gz.part"
    df.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(cache_file)
    return df


def fetch_tcga_pancancer_genes(
    genes: Sequence[str],
    cache_dir: str | Path | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch & cache TCGA PanCanAtlas batch-corrected log2 gene expression (samples x genes) via UCSC Xena."""
    cdir = get_cache_dir("tcga_xena/genes", custom_dir=cache_dir)
    uniq_genes = list(dict.fromkeys([g.strip() for g in genes if g.strip()]))

    to_fetch: list[str] = []
    loaded_series: dict[str, pd.Series] = {}
    for g in uniq_genes:
        g_file = cdir / f"{g}.csv.gz"
        if g_file.exists() and not force_refresh and g_file.stat().st_size > 200:
            gdf = pd.read_csv(g_file)
            loaded_series[g] = gdf.set_index("sample_id")[g]
        else:
            to_fetch.append(g)

    if to_fetch:
        samples = _xena_dataset_samples(XENA_EXPR_DATASET)
        fetched = _xena_fetch_columns(XENA_EXPR_DATASET, to_fetch, samples)
        for g, vals in zip(to_fetch, fetched, strict=True):
            num_vals = pd.to_numeric(vals, errors="coerce")
            s = pd.Series(num_vals, index=samples, name=g, dtype=float)
            loaded_series[g] = s
            g_file = cdir / f"{g}.csv.gz"
            tmp = cdir / f".{g}.csv.gz.part"
            s.reset_index().rename(columns={"index": "sample_id"}).to_csv(tmp, index=False, compression="gzip")
            tmp.replace(g_file)

    expr_df = pd.concat([loaded_series[g] for g in uniq_genes], axis=1)
    expr_df.index.name = "sample_id"
    return expr_df


def plot_pancancer_tumor_vs_normal(
    merged_df: pd.DataFrame,
    de_df: pd.DataFrame,
    target_gene: str,
    out_path: str | Path,
) -> Path:
    """Publication Pan-Cancer Tumor vs. Normal grouped box/point plot across evaluable TCGA cancer types."""
    apply_publication_style()
    show_cancers = de_df.sort_values("hedges_g", ascending=False)["cancer_type"].tolist()
    n_c = len(show_cancers)
    fig, ax = plt.subplots(figsize=(max(9.5, 0.56 * n_c + 2.2), 5.0))

    sub = merged_df[merged_df["cancer_type"].isin(show_cancers) & merged_df["sample_group"].isin(["Primary_Tumor", "Normal"])]
    positions_t = np.arange(n_c) - 0.17
    positions_n = np.arange(n_c) + 0.17

    t_data = [sub.loc[(sub["cancer_type"] == c) & (sub["sample_group"] == "Primary_Tumor"), target_gene].dropna().to_numpy() for c in show_cancers]
    n_data = [sub.loc[(sub["cancer_type"] == c) & (sub["sample_group"] == "Normal"), target_gene].dropna().to_numpy() for c in show_cancers]

    bp_t = ax.boxplot(
        t_data, positions=positions_t, widths=0.28, patch_artist=True, showfliers=False,
        medianprops=dict(color="#FFFFFF", lw=1.3),
        boxprops=dict(facecolor=PALETTE["crimson"], edgecolor=PALETTE["crimson"], alpha=0.82),
        whiskerprops=dict(color=PALETTE["crimson"], lw=0.9),
        capprops=dict(color=PALETTE["crimson"], lw=0.9),
    )
    bp_n = ax.boxplot(
        n_data, positions=positions_n, widths=0.28, patch_artist=True, showfliers=False,
        medianprops=dict(color="#FFFFFF", lw=1.3),
        boxprops=dict(facecolor=PALETTE["teal"], edgecolor=PALETTE["teal"], alpha=0.82),
        whiskerprops=dict(color=PALETTE["teal"], lw=0.9),
        capprops=dict(color=PALETTE["teal"], lw=0.9),
    )

    fdr_map = de_df.set_index("cancer_type")["fdr_bh"].to_dict()
    y_top = float(sub[target_gene].quantile(0.995))
    y_bot = float(sub[target_gene].quantile(0.005))
    span = max(y_top - y_bot, 1.0)

    def _upper_whisker(arr: np.ndarray) -> float:
        if len(arr) == 0:
            return y_bot
        q1, q3 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
        hi = q3 + 1.5 * (q3 - q1)
        in_fence = arr[arr <= hi]
        return float(np.max(in_fence)) if len(in_fence) else float(np.max(arr))

    top_star_y = y_top
    for i, c in enumerate(show_cancers):
        q = float(fdr_map.get(c, 1.0))
        stars = "***" if q < 0.001 else ("**" if q < 0.01 else ("*" if q < 0.05 else ""))
        if stars:
            local_max = max(_upper_whisker(t_data[i]), _upper_whisker(n_data[i]))
            star_y = local_max + 0.03 * span
            top_star_y = max(top_star_y, star_y)
            ax.text(i, star_y, stars, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")

    ax.set_xticks(np.arange(n_c))
    ax.set_xticklabels(show_cancers, rotation=45, ha="right", fontsize=8.3, fontweight="bold")
    ax.set_ylim(y_bot - 0.08 * span, top_star_y + 0.12 * span)
    ax.set_ylabel(f"{target_gene} Expression (log2 norm)")
    ax.set_title(f"Pan-Cancer Tumor vs. Normal Expression — {target_gene} (TCGA PanCanAtlas)", loc="left", pad=12)
    ax.legend([bp_t["boxes"][0], bp_n["boxes"][0]], ["Primary Tumor", "Solid Tissue Normal"], loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pancancer_cox_forest(
    cox_df: pd.DataFrame,
    meta_cox: dict[str, Any] | None,
    target_gene: str,
    endpoint: str,
    out_path: str | Path,
) -> Path:
    """Publication Pan-Cancer Cox Hazard Ratio Forest Plot across TCGA cancers + REML pooled diamond."""
    apply_publication_style()
    df = cox_df.sort_values("hr", ascending=False).reset_index(drop=True)
    n_rows = len(df) + (1 if meta_cox else 0)
    fig, ax = plt.subplots(figsize=(8.6, max(4.2, 0.34 * n_rows + 1.4)))

    y_pos = np.arange(n_rows)[::-1]
    ax.axvline(1.0, color="#64748B", linestyle="--", lw=1.0, zorder=1)

    labels: list[str] = []
    for idx, (_, r) in enumerate(df.iterrows()):
        y = y_pos[idx]
        sig = np.isfinite(r["p_val"]) and r["p_val"] < 0.05
        col = PALETTE["crimson"] if (sig and r["hr"] > 1.0) else (PALETTE["teal"] if (sig and r["hr"] < 1.0) else PALETTE["slate"])
        hr_v = float(r["hr"])
        cl = max(0.05, float(r["ci_low"]))
        ch = min(20.0, float(r["ci_high"]))
        ax.errorbar(
            hr_v, y, xerr=[[max(0.0, hr_v - cl)], [max(0.0, ch - hr_v)]],
            fmt="o", color=col, ecolor=col, elinewidth=1.2, capsize=2.5, markersize=5.0, zorder=3,
        )
        p_txt = f"P={r['p_val']:.1e}" if r["p_val"] < 0.001 else f"P={r['p_val']:.3f}"
        labels.append(f"{r['cancer_type']} (n={int(r['n'])}, ev={int(r['events'])})")
        ax.text(
            1.02, y, f"{hr_v:.2f} [{cl:.2f}, {ch:.2f}]  {p_txt}",
            transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.6, color="#1E293B",
        )

    if meta_cox:
        y = y_pos[-1]
        m_hr = math.exp(meta_cox["pooled_effect"])
        m_cl = math.exp(meta_cox["ci_low"])
        m_ch = math.exp(meta_cox["ci_high"])
        m_col = PALETTE["crimson"] if (meta_cox["p_val"] < 0.05 and m_hr > 1.0) else (
            PALETTE["teal"] if (meta_cox["p_val"] < 0.05 and m_hr < 1.0) else PALETTE["navy"]
        )
        ax.axhline(y + 0.55, color="#CBD5E1", lw=0.9)
        ax.errorbar(
            m_hr, y, xerr=[[max(0.0, m_hr - m_cl)], [max(0.0, m_ch - m_hr)]],
            fmt="D", color=m_col, ecolor=m_col, elinewidth=1.8, capsize=3.0, markersize=7.0, zorder=4,
        )
        mp_txt = f"P={meta_cox['p_val']:.1e}" if meta_cox["p_val"] < 0.001 else f"P={meta_cox['p_val']:.3f}"
        labels.append(f"Pan-Cancer REML (I²={meta_cox['I2']:.0f}%)")
        ax.text(
            1.02, y, f"{m_hr:.2f} [{m_cl:.2f}, {m_ch:.2f}]  {mp_txt}",
            transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.8, fontweight="bold", color="#0F172A",
        )

    ax.set_xscale("log")
    from matplotlib.ticker import FormatStrFormatter

    ax.set_xticks([0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2g"))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_xlabel(f"Hazard Ratio per 1-SD {target_gene} ({endpoint}, log scale)")
    ax.set_title(f"Pan-Cancer Univariate Cox Prognostic Audit — {target_gene} ({endpoint})", loc="left", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.4)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pancancer_tme_heatmap(
    corr_r_df: pd.DataFrame,
    corr_fdr_df: pd.DataFrame,
    target_gene: str,
    out_path: str | Path,
) -> Path:
    """Publication Pan-Cancer Target x TME/Checkpoint/Proliferation diverging Spearman heatmap with FDR stars."""
    apply_publication_style()
    n_c, n_m = corr_r_df.shape
    fig, ax = plt.subplots(figsize=(max(7.6, 0.58 * n_m + 2.2), max(5.2, 0.28 * n_c + 1.8)))

    im = ax.imshow(corr_r_df.to_numpy(dtype=float), cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    for i in range(n_c):
        for j in range(n_m):
            q = float(corr_fdr_df.iloc[i, j])
            r_v = float(corr_r_df.iloc[i, j])
            stars = "***" if q < 0.001 else ("**" if q < 0.01 else ("*" if q < 0.05 else ""))
            if stars:
                txt_col = "#FFFFFF" if abs(r_v) > 0.45 else "#0F172A"
                ax.text(j, i, stars, ha="center", va="center", fontsize=7.8, fontweight="bold", color=txt_col)

    ax.set_xticks(np.arange(n_m))
    ax.set_xticklabels(corr_r_df.columns.tolist(), rotation=40, ha="right", fontsize=8.3, fontweight="bold")
    ax.set_yticks(np.arange(n_c))
    ax.set_yticklabels(corr_r_df.index.tolist(), fontsize=7.8)
    ax.set_title(f"Pan-Cancer {target_gene} vs. TME, Checkpoints & Proliferation (Spearman ρ)", loc="left", pad=12)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.78)
    cbar.set_label("Spearman ρ (* q<0.05, ** q<0.01, *** q<0.001)", fontsize=8.2)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def run_tcga_pancancer_audit(
    target_gene: str,
    out_dir: str | Path,
    endpoint: str = "OS",
    cancer_types: Sequence[str] | None = None,
    tme_markers: Sequence[str] = PANCAN_TME_MARKERS,
    include_tme_heatmap: bool = True,
    df_merged: pd.DataFrame | None = None,
    cache_dir: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full 33-cancer TCGA PanCanAtlas audit: Tumor vs Normal, Pan-Cancer Cox + REML Meta, TME Heatmap & HTML/DOCX."""
    ep = endpoint.strip().upper()
    if ep not in ("OS", "PFI", "DFI", "DSS"):
        raise ValueError(f"Unsupported TCGA survival endpoint '{endpoint}'. Use OS, PFI, DFI, or DSS.")

    out = Path(out_dir)
    tbl_dir = out / "01_tables"
    fig_dir = out / "02_figures"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    tracker = ProvenanceTracker(study_name=f"TCGA_PanCancer_Audit_{target_gene}_{ep}", seed=seed)

    if df_merged is None:
        clin = fetch_tcga_pancancer_clinical(cache_dir=cache_dir)
        genes_needed = [target_gene] + ([g for g in tme_markers if g != target_gene] if include_tme_heatmap else [])
        expr = fetch_tcga_pancancer_genes(genes_needed, cache_dir=cache_dir)
        merged = pd.merge(clin, expr.reset_index(), on="sample_id", how="inner")
    else:
        merged = df_merged.copy()

    n_raw = len(merged)
    if "Redaction" in merged.columns:
        keep_non_red = merged["Redaction"].fillna("").astype(str).str.lower() != "redacted"
        merged = merged.loc[keep_non_red].copy()
        tracker.log_prisma_step("Exclude Redacted TCGA Samples", n_raw, len(merged), "Removed Redaction == 'Redacted'")

    if cancer_types:
        wanted = {c.strip().upper() for c in cancer_types}
        merged = merged[merged["cancer_type"].astype(str).str.upper().isin(wanted)].copy()

    ct_str = merged["cancer_type"].fillna("").astype(str).str.strip()
    valid_ct = ct_str.ne("") & (~ct_str.str.lower().isin({"nan", "na", "none", "null"}))
    merged = merged.loc[valid_ct & merged[target_gene].notna()].copy()
    merged["cancer_type"] = merged["cancer_type"].astype(str).str.strip()
    all_cancers = sorted(merged["cancer_type"].unique().tolist())

    # 1. Tumor vs. Normal Differential Expression across cancers with >=5 tumors and >=3 normals
    de_rows: list[dict[str, Any]] = []
    for ct in all_cancers:
        sub = merged[merged["cancer_type"] == ct]
        tv = sub.loc[sub["sample_group"] == "Primary_Tumor", target_gene].dropna().to_numpy(dtype=float)
        nv = sub.loc[sub["sample_group"] == "Normal", target_gene].dropna().to_numpy(dtype=float)
        if len(tv) >= 5 and len(nv) >= 3:
            g_info = hedges_g_unpaired(tv, nv)
            mw_p = float(stats.mannwhitneyu(tv, nv).pvalue)
            de_rows.append(
                {
                    "cancer_type": ct,
                    "n_tumor": int(len(tv)),
                    "n_normal": int(len(nv)),
                    "tumor_mean": float(np.mean(tv)),
                    "normal_mean": float(np.mean(nv)),
                    "logFC": float(np.mean(tv) - np.mean(nv)),
                    "hedges_g": g_info["g"],
                    "ci_low": g_info["ci_low"],
                    "ci_high": g_info["ci_high"],
                    "mw_p": mw_p,
                }
            )
    de_df = pd.DataFrame(de_rows)
    if not de_df.empty:
        de_df["fdr_bh"] = multipletests(de_df["mw_p"].values, method="fdr_bh")[1]
        de_df = de_df.sort_values("mw_p").reset_index(drop=True)
        de_df.to_csv(tbl_dir / "pancancer_tumor_vs_normal.csv", index=False)

    # 2. Pan-Cancer Primary Tumor Cox Survival (deduplicated per patient_id)
    time_col = f"{ep}.time"
    ev_col = ep
    cox_rows: list[dict[str, Any]] = []
    prim = merged[merged["sample_group"] == "Primary_Tumor"].copy()
    if "patient_id" in prim.columns:
        prim = prim.drop_duplicates(subset=["cancer_type", "patient_id"], keep="first")

    if time_col in prim.columns and ev_col in prim.columns:
        for ct in all_cancers:
            sub = prim.loc[prim["cancer_type"] == ct, [time_col, ev_col, target_gene]].dropna().copy()
            sub = sub[sub[time_col] > 0]
            if len(sub) < 25 or int(sub[ev_col].sum()) < 10:
                continue
            sd = float(sub[target_gene].std(ddof=1))
            if sd <= 1e-8:
                continue
            sub["_z"] = (sub[target_gene] - sub[target_gene].mean()) / sd
            sub["_t_mo"] = sub[time_col] / 30.4375
            cph = CoxPHFitter(penalizer=0.01)
            cph.fit(sub[["_t_mo", ev_col, "_z"]], duration_col="_t_mo", event_col=ev_col)
            beta = float(cph.params_["_z"])
            se = float(cph.standard_errors_["_z"])
            hr = math.exp(beta)
            cil, cih = np.exp(cph.confidence_intervals_.loc["_z"].values)
            pv = float(cph.summary.loc["_z", "p"])
            cox_rows.append(
                {
                    "cancer_type": ct,
                    "endpoint": ep,
                    "n": int(len(sub)),
                    "events": int(sub[ev_col].sum()),
                    "log_hr": beta,
                    "se": se,
                    "hr": hr,
                    "ci_low": float(cil),
                    "ci_high": float(cih),
                    "p_val": pv,
                    "concordance": float(cph.concordance_index_),
                }
            )
    cox_df = pd.DataFrame(cox_rows)
    meta_cox: dict[str, Any] | None = None
    if not cox_df.empty:
        cox_df["fdr_bh"] = multipletests(cox_df["p_val"].values, method="fdr_bh")[1]
        cox_df = cox_df.sort_values("p_val").reset_index(drop=True)
        cox_df.to_csv(tbl_dir / f"pancancer_cox_{ep}.csv", index=False)
        meta_cox = random_effects_meta(
            cox_df["log_hr"].to_numpy(dtype=float),
            cox_df["se"].to_numpy(dtype=float),
            cox_df["cancer_type"].tolist(),
            method="reml",
        )

    # 3. Pan-Cancer Target vs TME / Checkpoint / Proliferation Correlation Matrix
    avail_markers = [m for m in tme_markers if m in prim.columns and m != target_gene]
    corr_r_df = pd.DataFrame()
    corr_fdr_df = pd.DataFrame()
    if include_tme_heatmap and avail_markers:
        r_rows: dict[str, dict[str, float]] = {}
        p_rows: dict[str, dict[str, float]] = {}
        for ct in all_cancers:
            sub = prim[prim["cancer_type"] == ct]
            if len(sub) < 15:
                continue
            y = sub[target_gene].to_numpy(dtype=float)
            r_map: dict[str, float] = {}
            p_map: dict[str, float] = {}
            for mk in avail_markers:
                x = sub[mk].to_numpy(dtype=float)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() >= 12 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
                    rv, pv = stats.spearmanr(y[ok], x[ok])
                    r_map[mk] = float(rv)
                    p_map[mk] = float(pv)
                else:
                    r_map[mk] = 0.0
                    p_map[mk] = 1.0
            r_rows[ct] = r_map
            p_rows[ct] = p_map
        if r_rows:
            corr_r_df = pd.DataFrame.from_dict(r_rows, orient="index")[avail_markers]
            raw_p = pd.DataFrame.from_dict(p_rows, orient="index")[avail_markers]
            flat_fdr = multipletests(raw_p.to_numpy().ravel(), method="fdr_bh")[1].reshape(raw_p.shape)
            corr_fdr_df = pd.DataFrame(flat_fdr, index=raw_p.index, columns=raw_p.columns)
            corr_r_df.to_csv(tbl_dir / "pancancer_tme_spearman_r.csv")
            corr_fdr_df.to_csv(tbl_dir / "pancancer_tme_spearman_fdr.csv")

    # 4. Generate 300 DPI Pan-Cancer Publication Figures
    figures: list[tuple[str, Path]] = []
    if not de_df.empty:
        f1 = plot_pancancer_tumor_vs_normal(merged, de_df, target_gene, fig_dir / "fig1_pancancer_tumor_vs_normal.png")
        figures.append(("Figure 1. Pan-Cancer Tumor vs. Normal Expression (TCGA)", f1))
    if not cox_df.empty:
        f2 = plot_pancancer_cox_forest(cox_df, meta_cox, target_gene, ep, fig_dir / f"fig2_pancancer_cox_{ep}_forest.png")
        figures.append((f"Figure 2. Pan-Cancer Univariate Cox HR Forest Plot ({ep})", f2))
    if not corr_r_df.empty:
        f3 = plot_pancancer_tme_heatmap(corr_r_df, corr_fdr_df, target_gene, fig_dir / "fig3_pancancer_tme_heatmap.png")
        figures.append(("Figure 3. Pan-Cancer TME, Immune Checkpoints & Proliferation Correlation Heatmap", f3))

    summary = {
        "target": target_gene,
        "endpoint": ep,
        "n_samples_total": int(len(merged)),
        "n_cancers_evaluated": len(all_cancers),
        "n_cancers_tumor_vs_normal": int(len(de_df)),
        "n_cancers_up_fdr05": int(((de_df["logFC"] > 0) & (de_df["fdr_bh"] < 0.05)).sum()) if not de_df.empty else 0,
        "n_cancers_down_fdr05": int(((de_df["logFC"] < 0) & (de_df["fdr_bh"] < 0.05)).sum()) if not de_df.empty else 0,
        "n_cancers_cox": int(len(cox_df)),
        "pancancer_meta_hr": round(math.exp(meta_cox["pooled_effect"]), 3) if meta_cox else None,
        "pancancer_meta_p": float(meta_cox["p_val"]) if meta_cox else None,
        "pancancer_meta_i2": round(float(meta_cox["I2"]), 1) if meta_cox else None,
    }
    (out / "pancancer_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    tracker.log_params("tcga_pancancer", summary)
    tracker.save_json(out / "provenance.json")
    tracker.save_methods_draft(out / "METHODS_DRAFT.md")

    tables: dict[str, pd.DataFrame] = {}
    if not de_df.empty:
        tables["1. Pan-Cancer Tumor vs. Normal Differential Expression"] = de_df
    if not cox_df.empty:
        tables[f"2. Pan-Cancer Cox Proportional Hazards ({ep})"] = cox_df
    build_executive_briefing(
        study_title=f"TCGA Pan-Cancer Multi-Dimensional Audit — {target_gene} ({ep})",
        verdicts=[],
        summary_tables=tables,
        figure_paths=figures,
        out_md=out / "AUDIT_REPORT.md",
        out_docx=out / "AUDIT_REPORT.docx",
        out_html=out / "AUDIT_REPORT.html",
        provenance=tracker.to_dict(),
    )
    return {
        "summary": summary,
        "tumor_vs_normal": de_df,
        "cox": cox_df,
        "meta_cox": meta_cox,
        "tme_corr_r": corr_r_df,
        "tme_corr_fdr": corr_fdr_df,
    }

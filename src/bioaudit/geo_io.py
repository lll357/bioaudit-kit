"""Real NCBI GEO series_matrix parser, GPL platform annotation loader, and transparent probe collapse."""

from __future__ import annotations

import gzip
import io
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _open_text_maybe_gz(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("rt", encoding="utf-8", errors="replace")


def _strip_quotes(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].strip()
    return s


def _clean_char_key(raw: str) -> str:
    k = re.sub(r"[^a-zA-Z0-9]+", "_", raw.strip().lower()).strip("_")
    return k or "field"


def parse_geo_series_matrix(path: str | Path, metadata_only: bool = False) -> dict[str, Any]:
    """Parse an NCBI GEO `*_series_matrix.txt(.gz)` file into probe expression & structured phenotype tables.

    Robustly handles ragged/shifted `!Sample_characteristics_ch1` rows by parsing `key: value`
    pairs cell-by-cell per sample rather than assuming fixed row-to-field alignment.
    When `metadata_only=True`, stops right after the expression table header for instant Gate-0 inspection.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"GEO series matrix not found: {src}")

    series_id = ""
    series_title = ""
    platform_id = ""
    sample_ids: list[str] = []
    sample_titles: list[str] = []
    sample_sources: list[str] = []
    sample_platforms: list[str] = []
    char_rows: list[list[str]] = []

    table_lines: list[str] = []
    in_table = False

    with _open_text_maybe_gz(src) as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if in_table:
                if line.startswith("!series_matrix_table_end"):
                    in_table = False
                    break
                if line:
                    table_lines.append(line)
                continue

            if line.startswith("!series_matrix_table_begin"):
                if metadata_only:
                    hdr_line = fh.readline().rstrip("\r\n")
                    if hdr_line and not sample_ids:
                        hdr_parts = [_strip_quotes(x) for x in hdr_line.split("\t")]
                        if len(hdr_parts) > 1:
                            sample_ids = hdr_parts[1:]
                    break
                in_table = True
                continue
            if not line.startswith("!"):
                continue

            parts = line.split("\t")
            tag = parts[0].strip()
            vals = [_strip_quotes(x) for x in parts[1:]]

            if tag == "!Series_geo_accession" and vals:
                series_id = vals[0]
            elif tag == "!Series_title" and vals:
                series_title = vals[0]
            elif tag == "!Series_platform_id" and vals:
                platform_id = vals[0]
            elif tag == "!Sample_geo_accession":
                sample_ids = vals
            elif tag == "!Sample_title":
                sample_titles = vals
            elif tag == "!Sample_source_name_ch1":
                sample_sources = vals
            elif tag == "!Sample_platform_id":
                sample_platforms = vals
            elif tag == "!Sample_characteristics_ch1":
                char_rows.append(vals)

    if metadata_only:
        expr_df = pd.DataFrame(columns=sample_ids)
    else:
        if not table_lines:
            raise ValueError(f"No expression table found inside GEO series matrix: {src}")

        expr_df = pd.read_csv(
            io.StringIO("\n".join(table_lines)),
            sep="\t",
            index_col=0,
            quotechar='"',
            low_memory=False,
        )
        expr_df.index = expr_df.index.astype(str).map(_strip_quotes)
        expr_df.columns = expr_df.columns.astype(str).map(_strip_quotes)
        expr_df = expr_df.apply(pd.to_numeric, errors="coerce")

    n_samples = len(sample_ids) if sample_ids else expr_df.shape[1]
    if not sample_ids:
        sample_ids = list(expr_df.columns)

    pheno_data: dict[str, list[Any]] = {"sample_id": sample_ids}
    if len(sample_titles) == n_samples:
        pheno_data["title"] = sample_titles
    if len(sample_sources) == n_samples:
        pheno_data["source_name"] = sample_sources
    if len(sample_platforms) == n_samples:
        pheno_data["platform_id"] = sample_platforms
        if not platform_id and sample_platforms:
            platform_id = sample_platforms[0]

    # Cell-wise key: value parsing handles shifted/ragged GEO characteristics cleanly
    char_cols: dict[str, list[str | None]] = {}
    for row_i, row_vals in enumerate(char_rows):
        for s_i in range(min(n_samples, len(row_vals))):
            cell = row_vals[s_i].strip()
            if not cell:
                continue
            if ":" in cell:
                k_raw, v_raw = cell.split(":", 1)
                col_name = f"char_{_clean_char_key(k_raw)}"
                v_clean = v_raw.strip()
            else:
                col_name = f"char_raw_{row_i + 1}"
                v_clean = cell
            if col_name not in char_cols:
                char_cols[col_name] = [None] * n_samples
            prev = char_cols[col_name][s_i]
            char_cols[col_name][s_i] = v_clean if prev is None else f"{prev}; {v_clean}"

    for col_name, col_vals in sorted(char_cols.items()):
        pheno_data[col_name] = col_vals

    pheno_df = pd.DataFrame(pheno_data)
    return {
        "series_id": series_id or src.stem,
        "platform_id": platform_id,
        "title": series_title,
        "expr_probes": expr_df,
        "pheno": pheno_df,
    }


def _extract_symbol_from_gene_assignment(raw: str) -> str:
    """Extract clean symbol from Affymetrix HuGene `gene_assignment` (`NM_000125 // ESR1 // ...`)."""
    s = raw.strip()
    if not s or s == "---":
        return ""
    if "//" in s:
        # Multiple entries separated by ///
        syms: list[str] = []
        for entry in s.split("///"):
            toks = [t.strip() for t in entry.split("//")]
            if len(toks) >= 2 and toks[1] and toks[1] != "---":
                if toks[1] not in syms:
                    syms.append(toks[1])
        return " /// ".join(syms)
    return s


def parse_gpl_annotation(
    path: str | Path,
    id_col: str | None = None,
    symbol_col: str | None = None,
) -> dict[str, str]:
    """Parse an NCBI GPL annotation table (`.annot.gz`, `.soft.gz`, `.txt`, `.tsv`, `.csv`) -> `{probe_id: gene_symbol}`."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"GPL annotation file not found: {src}")

    header_line: str | None = None
    data_lines: list[str] = []
    in_platform_tbl = False
    is_soft_or_annot = False

    with _open_text_maybe_gz(src) as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if line.startswith("!platform_table_begin"):
                in_platform_tbl = True
                is_soft_or_annot = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if is_soft_or_annot:
                if not in_platform_tbl:
                    continue
                if header_line is None:
                    header_line = line
                elif line:
                    data_lines.append(line)
                continue

            if not line or line.startswith(("#", "!", "^")):
                continue
            if header_line is None:
                header_line = line
            else:
                data_lines.append(line)

    if header_line is None:
        raise ValueError(f"Could not find table header in GPL annotation file: {src}")

    sep = "," if (src.suffix.lower() == ".csv" and "\t" not in header_line) else "\t"
    cols = [_strip_quotes(c) for c in header_line.split(sep)]

    # Resolve probe ID column
    if id_col is not None:
        if id_col not in cols:
            raise KeyError(f"Explicit id_col '{id_col}' not in GPL columns: {cols[:15]}")
        id_idx = cols.index(id_col)
    else:
        id_idx = 0
        for cand in ("ID", "ID_REF", "Probe Set ID", "PROBE_ID", "probe_id"):
            if cand in cols:
                id_idx = cols.index(cand)
                break

    # Resolve gene symbol column
    if symbol_col is not None:
        if symbol_col not in cols:
            raise KeyError(f"Explicit symbol_col '{symbol_col}' not in GPL columns: {cols[:15]}")
        sym_idx = cols.index(symbol_col)
        sym_name = symbol_col
    else:
        sym_idx = -1
        sym_name = ""
        lower_map = {c.lower(): i for i, c in enumerate(cols)}
        for cand in (
            "gene symbol",
            "gene_symbol",
            "symbol",
            "hgnc_symbol",
            "ilmn_gene",
            "gene_assignment",
            "orf",
        ):
            if cand in lower_map:
                sym_idx = lower_map[cand]
                sym_name = cols[sym_idx]
                break
        if sym_idx < 0:
            raise KeyError(f"Could not auto-detect gene symbol column in GPL {src.name}. Columns: {cols[:20]}")

    is_gene_assign = "gene_assignment" in sym_name.lower()
    mapping: dict[str, str] = {}
    min_needed = max(id_idx, sym_idx) + 1
    for ln in data_lines:
        toks = ln.split(sep)
        if len(toks) < min_needed:
            continue
        pid = _strip_quotes(toks[id_idx])
        sym = _strip_quotes(toks[sym_idx])
        if is_gene_assign:
            sym = _extract_symbol_from_gene_assignment(sym)
        if pid and sym and sym not in ("---", "NA", "nan", "NULL"):
            mapping[pid] = sym
    return mapping


def fetch_gpl_annotation(
    gpl_id: str,
    cache_dir: str | Path | None = None,
    timeout: int = 60,
) -> Path:
    """Download and cache an official NCBI GEO GPL annotation file (`*.annot.gz` or `*.soft.gz`)."""
    gid = gpl_id.strip().upper()
    if not re.match(r"^GPL\d+$", gid):
        raise ValueError(f"Invalid GEO platform accession: '{gpl_id}'")

    base_cache = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(os.environ.get("BIOAUDIT_CACHE_DIR", Path.home() / ".cache" / "bioaudit")) / "gpl"
    )
    base_cache.mkdir(parents=True, exist_ok=True)

    for ext in (".annot.gz", "_family.soft.gz"):
        existing = base_cache / f"{gid}{ext}"
        if existing.exists() and existing.stat().st_size > 1000:
            return existing

    num = gid[3:]
    prefix = f"GPL{num[:-3]}nnn" if len(num) > 3 else "GPLnnn"
    urls = [
        (f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{prefix}/{gid}/annot/{gid}.annot.gz", f"{gid}.annot.gz"),
        (f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{prefix}/{gid}/soft/{gid}_family.soft.gz", f"{gid}_family.soft.gz"),
    ]
    last_err: Exception | None = None
    for url, fname in urls:
        dest = base_cache / fname
        tmp_dest = base_cache / f".{fname}.part"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bioaudit-kit/0.5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                tmp_dest.write_bytes(resp.read())
            tmp_dest.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            if tmp_dest.exists():
                tmp_dest.unlink(missing_ok=True)
            continue
    raise RuntimeError(f"Failed to download NCBI GPL annotation for {gid}: {last_err}")


def collapse_probes_to_genes(
    expr_probes: pd.DataFrame,
    probe_to_gene: dict[str, str] | pd.Series,
    method: str = "max_iqr",
    drop_multimapped: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Collapse a probe-level expression matrix (probes x samples) to unique gene symbols with full audit QC.

    Parameters
    ----------
    method : {"max_iqr", "max_mean", "max_var", "median"}
        `"max_iqr"` (default) picks the single probe with highest sample-wise IQR per gene (WGCNA/limma standard).
    drop_multimapped : bool
        If True (recommended), discards ambiguous multi-gene probes containing `///`, `;`, or `,`.
    """
    m = method.lower()
    if m not in ("max_iqr", "max_mean", "max_var", "median"):
        raise ValueError(f"Unsupported probe collapse method '{method}'. Use max_iqr, max_mean, max_var, or median.")

    p2g = probe_to_gene.to_dict() if isinstance(probe_to_gene, pd.Series) else dict(probe_to_gene)
    n_probes_in = int(len(expr_probes))
    n_unmapped = 0
    n_multimapped = 0

    kept_probes: list[str] = []
    kept_genes: list[str] = []
    for pid in expr_probes.index.astype(str):
        raw_sym = str(p2g.get(pid, "")).strip()
        if not raw_sym or raw_sym in ("---", "NA", "nan", "None"):
            n_unmapped += 1
            continue
        is_multi = ("///" in raw_sym) or (";" in raw_sym) or ("," in raw_sym)
        if is_multi:
            if drop_multimapped:
                n_multimapped += 1
                continue
            raw_sym = re.split(r"///|;|,", raw_sym)[0].strip()
        if not raw_sym:
            n_unmapped += 1
            continue
        kept_probes.append(pid)
        kept_genes.append(raw_sym)

    if not kept_probes:
        raise ValueError("Zero probes mapped cleanly to gene symbols after filtering.")

    sub = expr_probes.loc[kept_probes].copy()
    arr = sub.to_numpy(dtype=float)

    selected_probes: dict[str, str] = {}
    if m == "median":
        sub["_gene"] = kept_genes
        collapsed = sub.groupby("_gene", sort=True).median()
        collapsed.index.name = "gene"
    else:
        if m == "max_iqr":
            q75 = np.nanpercentile(arr, 75, axis=1)
            q25 = np.nanpercentile(arr, 25, axis=1)
            scores = q75 - q25
        elif m == "max_mean":
            scores = np.nanmean(arr, axis=1)
        else:
            scores = np.nanvar(arr, axis=1, ddof=1)
        scores = np.where(np.isfinite(scores), scores, -np.inf)

        meta_df = pd.DataFrame({"probe": kept_probes, "gene": kept_genes, "score": scores})
        best_rows = meta_df.sort_values("score", ascending=False).drop_duplicates(subset=["gene"], keep="first")
        best_rows = best_rows.sort_values("gene").reset_index(drop=True)

        selected_probes = dict(zip(best_rows["gene"], best_rows["probe"], strict=True))
        collapsed = expr_probes.loc[best_rows["probe"].tolist()].copy()
        collapsed.index = pd.Index(best_rows["gene"].tolist(), name="gene")

    qc = {
        "method": m,
        "drop_multimapped": bool(drop_multimapped),
        "n_probes_in": n_probes_in,
        "n_unmapped_dropped": n_unmapped,
        "n_multimapped_dropped": n_multimapped,
        "n_probes_mapped": len(kept_probes),
        "n_genes_out": int(len(collapsed)),
        "selected_probes_sample": dict(list(selected_probes.items())[:25]),
        "selected_probes": selected_probes,
    }
    return collapsed, qc

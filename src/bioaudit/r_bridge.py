"""Python <-> R Dual-Stack Bridge with cross-OS Rscript discovery and sessionInfo logging."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd


def find_rscript(explicit_path: str | Path | None = None) -> Path | None:
    """Locate Rscript binary via explicit arg -> BIOAUDIT_RSCRIPT -> PATH -> standard installs."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_r = os.environ.get("BIOAUDIT_RSCRIPT")
    if env_r:
        candidates.append(Path(env_r))
    which_r = shutil.which("Rscript")
    if which_r:
        candidates.append(Path(which_r))

    # Standard OS install roots (no user-specific hardcoded paths)
    for root in (Path("C:/Program Files/R"), Path("C:/Program Files (x86)/R")):
        if root.exists():
            for p in sorted(root.glob("R-*/bin/x64/Rscript.exe"), reverse=True):
                candidates.append(p)
            for p in sorted(root.glob("R-*/bin/Rscript.exe"), reverse=True):
                candidates.append(p)

    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def get_r_environment_info(rscript: str | Path | None = None) -> dict[str, Any]:
    """Inspect R version and availability of key bioinformatics packages."""
    rbin = find_rscript(rscript)
    if rbin is None:
        return {"available": False, "rscript": None, "r_version": None, "packages": {}}

    r_code = (
        "pkgs <- c('limma','edgeR','DESeq2','Seurat','CellChat','GSVA','clusterProfiler',"
        "'fgsea','survival','survminer','lme4','oncoPredict','ComplexHeatmap','jsonlite');"
        "ip <- installed.packages();"
        "found <- list();"
        "for (p in pkgs) { if (p %in% rownames(ip)) found[[p]] <- as.character(ip[p, 'Version']) };"
        "cat(jsonlite::toJSON(list(r_version=R.version.string, packages=found), auto_unbox=TRUE))"
    )
    res = subprocess.run(
        [str(rbin), "--vanilla", "-e", r_code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if res.returncode != 0:
        return {
            "available": True,
            "rscript": str(rbin),
            "r_version": "unknown",
            "packages": {},
            "stderr": res.stderr.strip(),
        }
    try:
        payload = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        payload = {"r_version": "unknown", "packages": {}}
    return {
        "available": True,
        "rscript": str(rbin),
        "r_version": payload.get("r_version"),
        "packages": payload.get("packages", {}),
    }


def _repo_r_dir() -> Path:
    """Locate bundled r/ scripts relative to package or repository root."""
    pkg_root = Path(__file__).resolve().parents[2]
    r_dir = pkg_root / "r"
    if r_dir.exists():
        return r_dir
    raise FileNotFoundError(f"Bundled R scripts directory not found at {r_dir}")


def run_r_limma_gsva(
    expr_genes_by_samples: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    case_label: str,
    ctrl_label: str,
    out_dir: str | Path,
    pair_col: str | None = None,
    gene_sets: dict[str, list[str]] | None = None,
    rscript: str | Path | None = None,
) -> dict[str, Any]:
    """Execute native R limma (+ optional GSVA/ssGSEA) via subprocess and return tables + sessionInfo."""
    rbin = find_rscript(rscript)
    if rbin is None:
        raise RuntimeError(
            "Rscript not found. Set BIOAUDIT_RSCRIPT or add Rscript to PATH to run the R dual-stack bridge."
        )

    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    expr_csv = work / "_r_in_expr.csv"
    meta_csv = work / "_r_in_meta.csv"
    cfg_json = work / "_r_in_cfg.json"

    expr_genes_by_samples.to_csv(expr_csv, index=True)
    meta_df.to_csv(meta_csv, index=False)
    cfg = {
        "expr_csv": str(expr_csv),
        "meta_csv": str(meta_csv),
        "out_dir": str(work),
        "group_col": group_col,
        "case_label": str(case_label),
        "ctrl_label": str(ctrl_label),
        "pair_col": pair_col or "",
        "gene_sets": gene_sets or {},
    }
    cfg_json.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    script_path = _repo_r_dir() / "run_limma_gsva.R"
    proc = subprocess.run(
        [str(rbin), "--vanilla", str(script_path), str(cfg_json)],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"R limma/GSVA failed (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}")

    limma_path = work / "r_limma_results.csv"
    gsva_path = work / "r_gsva_scores.csv"
    sess_path = work / "r_session_info.json"

    return {
        "limma": pd.read_csv(limma_path) if limma_path.exists() else pd.DataFrame(),
        "gsva": pd.read_csv(gsva_path, index_col=0) if gsva_path.exists() else pd.DataFrame(),
        "session_info": json.loads(sess_path.read_text(encoding="utf-8")) if sess_path.exists() else {},
        "stdout": proc.stdout,
    }

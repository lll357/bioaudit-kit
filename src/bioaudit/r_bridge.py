"""Python <-> R Dual-Stack Bridge with Windows Registry + cross-OS discovery and 4 native R workflows."""

from __future__ import annotations

import importlib.resources
import json
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pandas as pd


def _discover_windows_registry_r() -> list[Path]:
    """Query official Windows R-core registry keys (no user-specific hardcoded paths)."""
    if sys.platform != "win32":
        return []
    found: list[Path] = []
    try:
        import winreg

        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            for subkey in (r"SOFTWARE\R-core\R", r"SOFTWARE\R-core\R64", r"SOFTWARE\R-core\R32"):
                try:
                    with winreg.OpenKey(hive, subkey) as key:
                        install_path, _ = winreg.QueryValueEx(key, "InstallPath")
                        root = Path(str(install_path))
                        for rel in ("bin/x64/Rscript.exe", "bin/Rscript.exe"):
                            cand = root / rel
                            if cand.exists():
                                found.append(cand)
                except OSError:
                    continue
    except Exception:
        return []
    return found


def find_rscript(explicit_path: str | Path | None = None) -> Path | None:
    """Locate Rscript via explicit arg -> BIOAUDIT_RSCRIPT -> R_HOME -> PATH -> Win Registry -> OS roots."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_r = os.environ.get("BIOAUDIT_RSCRIPT")
    if env_r:
        candidates.append(Path(env_r))
    r_home = os.environ.get("R_HOME")
    if r_home:
        rh = Path(r_home)
        candidates.extend([rh / "bin/x64/Rscript.exe", rh / "bin/Rscript.exe", rh / "bin/Rscript"])
    which_r = shutil.which("Rscript")
    if which_r:
        candidates.append(Path(which_r))

    # Official Windows Registry lookup (finds R installed on any drive, e.g. D:\...)
    candidates.extend(_discover_windows_registry_r())

    # Standard OS install roots
    if sys.platform == "win32":
        for root in (Path("C:/Program Files/R"), Path("C:/Program Files (x86)/R")):
            if root.exists():
                for p in sorted(root.glob("R-*/bin/x64/Rscript.exe"), reverse=True):
                    candidates.append(p)
                for p in sorted(root.glob("R-*/bin/Rscript.exe"), reverse=True):
                    candidates.append(p)
    else:
        for p in (
            Path("/usr/local/bin/Rscript"),
            Path("/usr/bin/Rscript"),
            Path("/opt/homebrew/bin/Rscript"),
            Path("/Library/Frameworks/R.framework/Resources/bin/Rscript"),
        ):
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
        "'fgsea','survival','survminer','lme4','oncoPredict','TwoSampleMR','ComplexHeatmap','pROC','jsonlite');"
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


def _resolve_r_script(script_name: str, stack: ExitStack) -> Path:
    """Resolve bundled R script safely in both wheel/installed packages and editable source checkouts."""
    try:
        res_ref = importlib.resources.files("bioaudit.r_scripts").joinpath(script_name)
        if res_ref.is_file():
            return Path(stack.enter_context(importlib.resources.as_file(res_ref)))
    except Exception:
        pass
    pkg_root = Path(__file__).resolve().parents[2]
    fallback = pkg_root / "r" / script_name
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Bundled R script '{script_name}' not found in package or repository r/ directory.")


def _run_r_script_json(
    script_name: str,
    cfg: dict[str, Any],
    work: Path,
    rscript: str | Path | None = None,
    timeout: int = 240,
) -> subprocess.CompletedProcess[str]:
    rbin = find_rscript(rscript)
    if rbin is None:
        raise RuntimeError(
            "Rscript not found. Set BIOAUDIT_RSCRIPT, R_HOME, or add Rscript to PATH to run the R dual-stack bridge."
        )
    work.mkdir(parents=True, exist_ok=True)
    cfg_json = work / f"_r_in_{Path(script_name).stem}.json"
    cfg_json.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    with ExitStack() as stack:
        script_path = _resolve_r_script(script_name, stack)
        proc = subprocess.run(
            [str(rbin), "--vanilla", str(script_path), str(cfg_json)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"R script {script_name} failed (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return proc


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
    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    expr_csv = work / "_r_in_expr.csv"
    meta_csv = work / "_r_in_meta.csv"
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
    proc = _run_r_script_json("run_limma_gsva.R", cfg, work, rscript=rscript, timeout=180)

    limma_path = work / "r_limma_results.csv"
    gsva_path = work / "r_gsva_scores.csv"
    sess_path = work / "r_session_info.json"
    return {
        "limma": pd.read_csv(limma_path) if limma_path.exists() else pd.DataFrame(),
        "gsva": pd.read_csv(gsva_path, index_col=0) if gsva_path.exists() else pd.DataFrame(),
        "session_info": json.loads(sess_path.read_text(encoding="utf-8")) if sess_path.exists() else {},
        "stdout": proc.stdout,
    }


def run_r_twosamplemr(
    df_harm: pd.DataFrame,
    exposure_name: str,
    outcome_name: str,
    out_dir: str | Path,
    rscript: str | Path | None = None,
) -> dict[str, Any]:
    """Execute native R TwoSampleMR bridge (gracefully reports unavailable if TwoSampleMR is absent)."""
    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    harm_csv = work / "_r_in_mr_harm.csv"
    r_df = pd.DataFrame(
        {
            "SNP": df_harm["snp"].astype(str),
            "beta.exposure": df_harm["beta_exp"].astype(float),
            "se.exposure": df_harm["se_exp"].astype(float),
            "beta.outcome": df_harm["beta_out"].astype(float),
            "se.outcome": df_harm["se_out"].astype(float),
        }
    )
    r_df.to_csv(harm_csv, index=False)

    cfg = {
        "harmonized_csv": str(harm_csv),
        "exposure_name": exposure_name,
        "outcome_name": outcome_name,
        "out_dir": str(work),
    }
    proc = _run_r_script_json("run_twosamplemr_bridge.R", cfg, work, rscript=rscript, timeout=180)

    status_path = work / "r_mr_status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        return {"available": bool(status.get("available", False)), "status": status, "stdout": proc.stdout}

    return {
        "available": True,
        "results": pd.read_csv(work / "r_mr_results.csv") if (work / "r_mr_results.csv").exists() else pd.DataFrame(),
        "heterogeneity": pd.read_csv(work / "r_mr_heterogeneity.csv") if (work / "r_mr_heterogeneity.csv").exists() else pd.DataFrame(),
        "pleiotropy": pd.read_csv(work / "r_mr_pleiotropy.csv") if (work / "r_mr_pleiotropy.csv").exists() else pd.DataFrame(),
        "loo": pd.read_csv(work / "r_mr_loo.csv") if (work / "r_mr_loo.csv").exists() else pd.DataFrame(),
        "stdout": proc.stdout,
    }


def run_r_oncopredict(
    train_expr: pd.DataFrame,
    train_ic50: pd.DataFrame,
    test_expr: pd.DataFrame,
    out_dir: str | Path,
    rscript: str | Path | None = None,
) -> dict[str, Any]:
    """Execute native R oncoPredict bridge (gracefully reports unavailable if oncoPredict is absent)."""
    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    tr_expr_csv = work / "_r_in_train_expr.csv"
    tr_ic50_csv = work / "_r_in_train_ic50.csv"
    te_expr_csv = work / "_r_in_test_expr.csv"
    train_expr.to_csv(tr_expr_csv, index=True)
    train_ic50.to_csv(tr_ic50_csv, index=True)
    test_expr.to_csv(te_expr_csv, index=True)

    cfg = {
        "train_expr_csv": str(tr_expr_csv),
        "train_ic50_csv": str(tr_ic50_csv),
        "test_expr_csv": str(te_expr_csv),
        "out_dir": str(work),
    }
    proc = _run_r_script_json("run_oncopredict_bridge.R", cfg, work, rscript=rscript, timeout=300)

    status_path = work / "r_oncopredict_status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        return {"available": bool(status.get("available", False)), "status": status, "stdout": proc.stdout}

    pred_csv = work / "calcPhenotype_Output" / "DrugPredictions.csv"
    return {
        "available": True,
        "predictions": pd.read_csv(pred_csv, index_col=0) if pred_csv.exists() else pd.DataFrame(),
        "stdout": proc.stdout,
    }


def run_r_seurat_cellchat(
    expr_genes_by_cells: pd.DataFrame,
    meta_cells: pd.DataFrame,
    celltype_col: str,
    out_dir: str | Path,
    run_cellchat: bool = True,
    rscript: str | Path | None = None,
) -> dict[str, Any]:
    """Execute native R Seurat FindAllMarkers + optional CellChat bridge."""
    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    expr_csv = work / "_r_in_sc_expr.csv"
    meta_csv = work / "_r_in_sc_meta.csv"
    expr_genes_by_cells.to_csv(expr_csv, index=True)
    meta_cells.to_csv(meta_csv, index=True)

    cfg = {
        "expr_csv": str(expr_csv),
        "meta_csv": str(meta_csv),
        "celltype_col": celltype_col,
        "run_cellchat": bool(run_cellchat),
        "out_dir": str(work),
    }
    proc = _run_r_script_json("run_seurat_cellchat.R", cfg, work, rscript=rscript, timeout=300)

    markers_path = work / "r_seurat_markers.csv"
    cc_path = work / "r_cellchat_net.csv"
    sess_path = work / "r_scrna_session.json"
    return {
        "markers": pd.read_csv(markers_path) if markers_path.exists() else pd.DataFrame(),
        "cellchat": pd.read_csv(cc_path) if cc_path.exists() else pd.DataFrame(),
        "session_info": json.loads(sess_path.read_text(encoding="utf-8")) if sess_path.exists() else {},
        "stdout": proc.stdout,
    }

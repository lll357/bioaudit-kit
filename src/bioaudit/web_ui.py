"""Local interactive Web Workbench (`bioaudit ui`) for bioaudit-kit.

Zero extra mandatory dependencies (uses Python stdlib ThreadingHTTPServer +
isolated `python -m bioaudit.cli` subprocess workers so matplotlib, R bridges,
and Vina docking execute cleanly with live streaming logs and full CLI
reproducibility).
"""

from __future__ import annotations

import base64
import csv
import datetime as dt
import importlib.metadata
import io
import json
import mimetypes
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pandas as pd

from .datasets import get_cache_dir
from .docking import find_vina_binary
from .geo_io import parse_geo_series_matrix
from .r_bridge import get_r_environment_info

try:
    __version__ = importlib.metadata.version("bioaudit-kit")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.7.0"

MAX_UPLOAD_BYTES = 120 * 1024 * 1024  # 120 MiB local safety limit
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _sanitize_filename(name: str) -> str:
    base = Path(name).name.strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or f"upload_{uuid.uuid4().hex[:8]}.dat"


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path | None:
    """Resolve `rel_path` strictly inside `base_dir`; return None on traversal or absolute path."""
    if not rel_path or "\x00" in rel_path:
        return None
    norm = rel_path.replace("\\", "/")
    if norm.startswith("/") or norm.startswith("~"):
        return None
    parts = [p for p in norm.split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts) or ":" in parts[0]:
        return None
    if Path(rel_path).is_absolute():
        return None
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / Path(*parts)).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError:
        return None
    return candidate


def _inspect_local_file(file_path: str | Path, file_type: str = "auto") -> dict[str, Any]:
    """Gate-0 schema inspector for local GEO series_matrix or CSV/TSV files."""
    path = Path(file_path).expanduser()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    low_name = path.name.lower()
    detected = file_type.lower()
    if detected == "auto":
        if "series_matrix" in low_name or low_name.endswith(".txt.gz") or low_name.endswith(".txt"):
            detected = "geo"
        else:
            detected = "csv"

    if detected == "geo":
        parsed = parse_geo_series_matrix(path, metadata_only=True)
        pheno: pd.DataFrame = parsed["pheno"]
        cols: dict[str, dict[str, Any]] = {}
        for col in pheno.columns:
            if col == "sample_id":
                continue
            vc = pheno[col].astype(str).value_counts(dropna=False)
            cols[col] = {
                "n_unique": int(vc.shape[0]),
                "top_values": {str(k): int(v) for k, v in vc.head(12).items()},
            }
        return {
            "file_type": "geo",
            "path": str(path.resolve()),
            "series_id": parsed["series_id"],
            "platform_id": parsed["platform_id"],
            "title": parsed["title"],
            "n_samples": int(len(pheno)),
            "columns": cols,
        }

    sep = "\t" if low_name.endswith((".tsv", ".tsv.gz", ".txt")) else ","
    df = pd.read_csv(path, sep=sep, nrows=5000)
    cols_csv: dict[str, dict[str, Any]] = {}
    for col in df.columns[:60]:
        vc = df[col].dropna().astype(str).value_counts()
        cols_csv[str(col)] = {
            "n_unique": int(vc.shape[0]),
            "dtype": str(df[col].dtype),
            "top_values": {str(k): int(v) for k, v in vc.head(12).items()},
        }
    return {
        "file_type": "csv",
        "path": str(path.resolve()),
        "n_rows_sampled": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "columns": cols_csv,
        "first_col_preview": [str(x) for x in df.iloc[:15, 0].tolist()] if df.shape[1] > 0 else [],
    }


def _build_cli_command(mode: str, params: dict[str, Any], job_dir: Path) -> list[str]:
    """Translate a validated Web UI run payload into exact reproducible `bioaudit.cli` argv."""
    cmd = [sys.executable, "-m", "bioaudit.cli"]
    m = mode.strip().lower()

    def _req(key: str) -> str:
        val = str(params.get(key, "")).strip()
        if not val:
            raise ValueError(f"Missing required parameter: '{key}'")
        return val

    def _opt(key: str) -> str:
        return str(params.get(key, "") or "").strip()

    def _flag(key: str) -> bool:
        val = params.get(key, False)
        if isinstance(val, str):
            return val.strip().lower() in {"1", "true", "yes", "on"}
        return bool(val)

    seed = str(int(params.get("seed", 42) or 42))

    if m == "demo":
        cmd += ["demo", "--out", str(job_dir), "--seed", seed]
        meta_method = _opt("meta_method") or "reml"
        cmd += ["--meta-method", meta_method]
        if _flag("run_r"):
            cmd.append("--run-r")
        return cmd

    if m == "geo_audit":
        cmd += [
            "geo-audit",
            "--matrix",
            _req("matrix"),
            "--target",
            _req("target"),
            "--group-col",
            _req("group_col"),
            "--case",
            _req("case"),
            "--ctrl",
            _req("ctrl"),
            "--collapse-method",
            _opt("collapse_method") or "max_iqr",
            "--deconv-method",
            _opt("deconv_method") or "nnls",
            "--out",
            str(job_dir),
            "--seed",
            seed,
        ]
        if _opt("gpl"):
            cmd += ["--gpl", _opt("gpl")]
        elif _flag("auto_gpl"):
            cmd.append("--auto-gpl")
        if _opt("time_col") and _opt("event_col"):
            cmd += ["--time-col", _opt("time_col"), "--event-col", _opt("event_col")]
        if _opt("time_divisor"):
            cmd += ["--time-divisor", _opt("time_divisor")]
        if _opt("survival_covariates"):
            cmd += ["--survival-covariates", _opt("survival_covariates")]
        if _opt("filter_col") and _opt("filter_vals"):
            cmd += ["--filter-col", _opt("filter_col"), "--filter-vals", _opt("filter_vals")]
        if _flag("run_ml"):
            cmd.append("--run-ml")
        if _flag("run_r"):
            cmd.append("--run-r")
        return cmd

    if m == "audit_csv":
        cmd += [
            "audit-csv",
            "--expr",
            _req("expr"),
            "--meta",
            _req("meta"),
            "--target",
            _req("target"),
            "--sample-col",
            _opt("sample_col") or "sample_id",
            "--group-col",
            _req("group_col"),
            "--case",
            _req("case"),
            "--ctrl",
            _req("ctrl"),
            "--out",
            str(job_dir),
            "--seed",
            seed,
        ]
        if _opt("pair_col"):
            cmd += ["--pair-col", _opt("pair_col")]
        if _opt("lineage_cols"):
            cmd += ["--lineage-cols", _opt("lineage_cols")]
        if _flag("run_ml"):
            cmd.append("--run-ml")
        if _flag("run_r"):
            cmd.append("--run-r")
        return cmd

    if m == "tcga_pancancer":
        cmd += [
            "tcga-pancancer",
            "--target",
            _req("target"),
            "--endpoint",
            _opt("endpoint") or "OS",
            "--out",
            str(job_dir),
            "--seed",
            seed,
        ]
        if _opt("cancers"):
            cmd += ["--cancers", _opt("cancers")]
        if _opt("cache_dir"):
            cmd += ["--cache-dir", _opt("cache_dir")]
        if not _flag("include_tme_heatmap") and "include_tme_heatmap" in params:
            cmd.append("--no-tme-heatmap")
        return cmd

    if m == "mr":
        cmd += [
            "mr",
            "--exposure-name",
            _opt("exposure_name") or "Exposure",
            "--outcome-name",
            _opt("outcome_name") or "Outcome",
            "--min-f",
            str(float(params.get("min_f", 10.0) or 10.0)),
            "--n-boot",
            str(int(params.get("n_boot", 400) or 400)),
            "--out",
            str(job_dir),
            "--seed",
            seed,
        ]
        if _opt("input"):
            cmd += ["--input", _opt("input")]
        elif _opt("exposure") and _opt("outcome"):
            cmd += ["--exposure", _opt("exposure"), "--outcome", _opt("outcome")]
        else:
            raise ValueError("MR requires either 'input' CSV or both 'exposure' and 'outcome' CSVs.")
        if _opt("n_exp"):
            cmd += ["--n-exp", str(int(params["n_exp"]))]
        if _opt("n_out"):
            cmd += ["--n-out", str(int(params["n_out"]))]
        return cmd

    if m == "dock":
        cmd += [
            "dock",
            "--pdb",
            _req("pdb"),
            "--ligand",
            _req("ligand"),
            "--exhaustiveness",
            str(int(params.get("exhaustiveness", 8) or 8)),
            "--n-poses",
            str(int(params.get("n_poses", 5) or 5)),
            "--title",
            _opt("title") or "Protein-Ligand Complex",
            "--out",
            str(job_dir),
            "--seed",
            seed,
        ]
        if _opt("cocrystal_resname"):
            cmd += ["--cocrystal-resname", _opt("cocrystal_resname")]
        if _opt("chain"):
            cmd += ["--chain", _opt("chain")]
        if _opt("center"):
            cmd += ["--center", _opt("center")]
        if _opt("size"):
            cmd += ["--size", _opt("size")]
        if _flag("pymol"):
            cmd.append("--pymol")
        return cmd

    if m == "meta_geo":
        cfg_path_str = _opt("config")
        yaml_text = str(params.get("yaml_text") or "").strip()
        if not cfg_path_str and yaml_text:
            cfg_file = job_dir / "meta_geo_config.yaml"
            job_dir.mkdir(parents=True, exist_ok=True)
            cfg_file.write_text(yaml_text, encoding="utf-8")
            cfg_path_str = str(cfg_file)
        if not cfg_path_str:
            raise ValueError("meta_geo requires either a 'config' YAML path or inline 'yaml_text'.")
        cmd += ["meta-geo", "--config", cfg_path_str, "--out", str(job_dir), "--seed", seed]
        if _opt("target"):
            cmd += ["--target", _opt("target")]
        if _opt("meta_method"):
            cmd += ["--meta-method", _opt("meta_method")]
        if _flag("hksj"):
            cmd.append("--hksj")
        return cmd

    raise ValueError(
        f"Unsupported workflow mode '{mode}'. Supported: demo, geo_audit, audit_csv, tcga_pancancer, mr, dock, meta_geo."
    )


def _scan_job_artifacts(job_dir: Path) -> dict[str, Any]:
    """Discover generated PNG figures, CSV tables, and report deliverables inside `job_dir`."""
    figures: list[dict[str, str]] = []
    tables: list[dict[str, str]] = []
    reports: list[dict[str, str]] = []

    if not job_dir.exists():
        return {"figures": figures, "tables": tables, "reports": reports}

    priority = {
        "audit_report.html": 0,
        "audit_report.docx": 1,
        "audit_report.md": 2,
        "methods_draft.md": 3,
        "provenance.json": 4,
    }
    for p in sorted(job_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(job_dir).as_posix()
        low = p.name.lower()
        if low == "job_meta.json":
            continue
        if low.endswith((".png", ".jpg", ".jpeg", ".svg")):
            figures.append({"name": p.name, "relpath": rel})
        elif low.endswith(".csv"):
            tables.append({"name": p.name, "relpath": rel})
        elif low.endswith((".html", ".docx", ".md", ".json", ".yaml")):
            reports.append({"name": p.name, "relpath": rel})
    reports.sort(key=lambda item: (priority.get(item["name"].lower(), 50), item["relpath"]))
    return {"figures": figures, "tables": tables, "reports": reports}


class BioAuditWorkbench:
    """Thread-safe job & artifact manager powering the local `bioaudit ui` server."""

    def __init__(self, workspace_dir: str | Path) -> None:
        self.workspace_dir = Path(workspace_dir).expanduser().resolve()
        self.jobs_root = self.workspace_dir / "jobs"
        self.uploads_root = self.workspace_dir / "_uploads"
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.uploads_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._env_cache: dict[str, Any] | None = None
        self._load_existing_jobs()

    def _load_existing_jobs(self) -> None:
        """Reload previously persisted jobs from `workspace_dir/jobs/*/job_meta.json`."""
        for meta_path in sorted(self.jobs_root.glob("*/job_meta.json")):
            try:
                rec = json.loads(meta_path.read_text(encoding="utf-8"))
                jid = str(rec.get("job_id") or meta_path.parent.name)
                if rec.get("status") in {"queued", "running"}:
                    rec["status"] = "interrupted"
                rec["output_dir"] = str(meta_path.parent.resolve())
                rec["artifacts"] = _scan_job_artifacts(meta_path.parent)
                self._jobs[jid] = rec
            except Exception:
                continue

    def _persist_job_meta(self, job_rec: dict[str, Any]) -> None:
        try:
            meta_file = Path(job_rec["output_dir"]) / "job_meta.json"
            payload = {k: v for k, v in job_rec.items() if k != "artifacts"}
            meta_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def get_env_status(self, refresh: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._env_cache is not None and not refresh:
                return dict(self._env_cache)
        r_info = get_r_environment_info()
        vina_bin = find_vina_binary()
        opt_pkgs: dict[str, bool] = {}
        for pkg in ("rdkit", "meeko", "pymol", "xgboost", "shap", "gseapy", "anndata"):
            try:
                __import__(pkg)
                opt_pkgs[pkg] = True
            except Exception:
                opt_pkgs[pkg] = False
        payload = {
            "bioaudit_version": __version__,
            "python_version": sys.version.split()[0],
            "python_executable": sys.executable,
            "r_available": bool(r_info.get("available")),
            "r_version": r_info.get("r_version"),
            "rscript": str(r_info["rscript"]) if r_info.get("rscript") else None,
            "r_packages": r_info.get("packages", {}),
            "vina_available": bool(vina_bin),
            "vina_binary": str(vina_bin) if vina_bin else None,
            "optional_packages": opt_pkgs,
            "cache_dir": str(get_cache_dir()),
            "workspace_dir": str(self.workspace_dir),
        }
        with self._lock:
            self._env_cache = payload
        return dict(payload)

    def save_upload(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit.")
        safe = _sanitize_filename(filename)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = self.uploads_root / f"{stamp}_{safe}"
        dest.write_bytes(raw_bytes)
        return {"filename": dest.name, "path": str(dest.resolve()), "size_bytes": len(raw_bytes)}

    def submit_job(self, mode: str, params: dict[str, Any]) -> dict[str, Any]:
        job_id = f"{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job_dir = (self.jobs_root / job_id).resolve()
        job_dir.mkdir(parents=True, exist_ok=True)
        cmd = _build_cli_command(mode, params, job_dir)

        display_cmd = "bioaudit " + " ".join(shlex.quote(c) for c in cmd[3:])
        label = str(params.get("target") or params.get("pdb") or params.get("exposure_name") or mode)
        job_rec: dict[str, Any] = {
            "job_id": job_id,
            "mode": mode,
            "label": label,
            "status": "queued",
            "created_at": _utc_now_iso(),
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": 0.0,
            "exit_code": None,
            "cli_command": display_cmd,
            "output_dir": str(job_dir),
            "logs": "",
            "summary": None,
            "artifacts": {"figures": [], "tables": [], "reports": []},
        }
        with self._lock:
            self._jobs[job_id] = job_rec
        self._persist_job_meta(job_rec)

        worker = threading.Thread(
            target=self._run_job_subprocess,
            args=(job_id, cmd, job_dir),
            daemon=True,
        )
        worker.start()
        return self.get_job(job_id) or job_rec

    def _run_job_subprocess(self, job_id: str, cmd: list[str], job_dir: Path) -> None:
        t0 = time.monotonic()
        with self._lock:
            self._jobs[job_id]["status"] = "running"
            self._jobs[job_id]["started_at"] = _utc_now_iso()

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["MPLBACKEND"] = "Agg"

        log_chunks: list[str] = []
        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                bufsize=1,
            )
            with self._lock:
                self._procs[job_id] = proc

            assert proc.stdout is not None
            for line in proc.stdout:
                log_chunks.append(line)
                joined = "".join(log_chunks[-400:])
                with self._lock:
                    self._jobs[job_id]["logs"] = joined
                    self._jobs[job_id]["elapsed_sec"] = round(time.monotonic() - t0, 2)

            rc = proc.wait()
            full_log = "".join(log_chunks)
            parsed_summary = self._extract_tail_json(full_log)
            artifacts = _scan_job_artifacts(job_dir)

            with self._lock:
                was_cancelled = self._jobs[job_id]["status"] == "cancelled"
                self._jobs[job_id]["exit_code"] = rc
                self._jobs[job_id]["elapsed_sec"] = round(time.monotonic() - t0, 2)
                self._jobs[job_id]["finished_at"] = _utc_now_iso()
                self._jobs[job_id]["logs"] = full_log[-25000:]
                self._jobs[job_id]["summary"] = parsed_summary
                self._jobs[job_id]["artifacts"] = artifacts
                if not was_cancelled:
                    self._jobs[job_id]["status"] = "completed" if rc == 0 else "failed"
                snap_for_disk = dict(self._jobs[job_id])
            self._persist_job_meta(snap_for_disk)
        except Exception as exc:
            with self._lock:
                self._jobs[job_id]["status"] = "failed"
                self._jobs[job_id]["finished_at"] = _utc_now_iso()
                self._jobs[job_id]["elapsed_sec"] = round(time.monotonic() - t0, 2)
                self._jobs[job_id]["logs"] = "".join(log_chunks) + f"\n[Workbench Error] {exc}\n"
                snap_for_disk = dict(self._jobs[job_id])
            self._persist_job_meta(snap_for_disk)
        finally:
            with self._lock:
                self._procs.pop(job_id, None)

    @staticmethod
    def _extract_tail_json(log_text: str) -> dict[str, Any] | None:
        stripped = log_text.strip()
        if not stripped.endswith("}"):
            return None
        brace_idx = stripped.rfind("\n{")
        candidate = stripped[brace_idx + 1 :] if brace_idx != -1 else stripped
        if not candidate.startswith("{"):
            return None
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            proc = self._procs.get(job_id)
            if job is None:
                return None
            if proc is not None and proc.poll() is None:
                job["status"] = "cancelled"
                try:
                    proc.terminate()
                except Exception:
                    pass
        return self.get_job(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            items = [
                {
                    "job_id": j["job_id"],
                    "mode": j["mode"],
                    "label": j["label"],
                    "status": j["status"],
                    "created_at": j["created_at"],
                    "elapsed_sec": j["elapsed_sec"],
                    "n_figures": len(j["artifacts"]["figures"]),
                    "n_tables": len(j["artifacts"]["tables"]),
                }
                for j in self._jobs.values()
            ]
        return sorted(items, key=lambda x: x["created_at"], reverse=True)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            snap = dict(job)
            snap["artifacts"] = {k: list(v) for k, v in job["artifacts"].items()}
        return snap

    def resolve_job_file(self, job_id: str, relpath: str) -> tuple[int, Path | None]:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return HTTPStatus.NOT_FOUND, None
        job_dir = Path(job["output_dir"])
        resolved = _safe_resolve_under(job_dir, relpath)
        if resolved is None:
            return HTTPStatus.FORBIDDEN, None
        if not resolved.exists() or not resolved.is_file():
            return HTTPStatus.NOT_FOUND, None
        return HTTPStatus.OK, resolved

    def shutdown_all(self) -> None:
        with self._lock:
            procs = list(self._procs.values())
        for proc in procs:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass


WORKBENCH_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>bioaudit-kit Workbench</title>
<style>
  :root {
    --bg: #f4f6f9;
    --surface: #ffffff;
    --surface-alt: #f8fafc;
    --ink: #0f172a;
    --muted: #475569;
    --line: #dbe3ee;
    --accent: #1d4ed8;
    --accent-dark: #1e3a8a;
    --ok: #0f766e;
    --ok-bg: #ecfdf5;
    --warn: #b45309;
    --warn-bg: #fffbeb;
    --err: #b91c1c;
    --err-bg: #fef2f2;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); font-size: 14px; line-height: 1.5; }
  header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #1e3a5f 100%);
    color: #fff; padding: 14px 24px; display: flex; align-items: center; justify-content: space-between;
    border-bottom: 3px solid #2563eb; position: sticky; top: 0; z-index: 20;
  }
  .brand { display: flex; align-items: baseline; gap: 10px; }
  .brand h1 { margin: 0; font-size: 18px; letter-spacing: 0.2px; }
  .brand .ver { background: rgba(59,130,246,0.28); border: 1px solid rgba(147,197,253,0.45); color: #dbeafe; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-family: var(--mono); }
  .env-pills { display: flex; gap: 8px; flex-wrap: wrap; }
  .pill { font-size: 11px; padding: 4px 10px; border-radius: 999px; font-family: var(--mono); background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.2); }
  .pill.ok { background: rgba(16,185,129,0.2); border-color: rgba(110,231,183,0.5); color: #d1fae5; }
  .pill.off { background: rgba(148,163,184,0.16); color: #cbd5e1; }

  .layout { display: grid; grid-template-columns: 270px 1fr; min-height: calc(100vh - 58px); }
  aside { background: var(--surface); border-right: 1px solid var(--line); padding: 16px; display: flex; flex-direction: column; gap: 18px; }
  .nav-title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); font-weight: 700; margin-bottom: 6px; }
  .mode-btn {
    width: 100%; text-align: left; padding: 9px 12px; border: 1px solid transparent; border-radius: 8px;
    background: transparent; color: var(--ink); cursor: pointer; font-weight: 600; font-size: 13px;
    display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;
  }
  .mode-btn:hover { background: var(--surface-alt); border-color: var(--line); }
  .mode-btn.active { background: #eff6ff; border-color: #93c5fd; color: var(--accent-dark); }
  .mode-tag { font-size: 10px; font-family: var(--mono); color: var(--muted); }

  .jobs-list { display: flex; flex-direction: column; gap: 6px; max-height: 45vh; overflow-y: auto; }
  .job-item {
    border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; cursor: pointer; background: var(--surface-alt);
    transition: border-color 0.12s;
  }
  .job-item:hover, .job-item.active { border-color: var(--accent); background: #eff6ff; }
  .job-row { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .job-label { font-weight: 600; font-size: 12.5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .badge { font-size: 10px; padding: 2px 7px; border-radius: 999px; font-weight: 700; text-transform: uppercase; }
  .badge.completed { background: var(--ok-bg); color: var(--ok); }
  .badge.running, .badge.queued { background: #dbeafe; color: var(--accent-dark); }
  .badge.failed, .badge.cancelled { background: var(--err-bg); color: var(--err); }
  .job-meta { font-size: 11px; color: var(--muted); font-family: var(--mono); margin-top: 2px; }

  main { padding: 20px 26px; display: flex; flex-direction: column; gap: 18px; max-width: 1320px; width: 100%; }
  .card { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 18px 20px; box-shadow: 0 1px 2px rgba(15,23,42,0.03); }
  .card h2 { margin: 0 0 4px 0; font-size: 16px; }
  .sub { color: var(--muted); font-size: 12.5px; margin: 0 0 14px 0; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px 16px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px 14px; }
  .field { display: flex; flex-direction: column; gap: 4px; }
  .field label { font-size: 12px; font-weight: 600; color: #334155; }
  input[type=text], input[type=number], select, textarea {
    border: 1px solid #cbd5e1; border-radius: 7px; padding: 7px 10px; font-size: 13px;
    font-family: inherit; background: #fff; color: var(--ink); width: 100%;
  }
  textarea { font-family: var(--mono); font-size: 12px; min-height: 120px; }
  input:focus, select:focus, textarea:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37,99,235,0.12); }
  .input-row { display: flex; gap: 8px; align-items: center; }
  .checks { display: flex; gap: 18px; flex-wrap: wrap; align-items: center; margin-top: 8px; }
  .checks label { display: flex; align-items: center; gap: 6px; font-size: 13px; cursor: pointer; }

  .btn {
    border: 1px solid transparent; border-radius: 8px; padding: 8px 14px; font-weight: 600; font-size: 13px;
    cursor: pointer; display: inline-flex; align-items: center; gap: 6px;
  }
  .btn-primary { background: var(--accent); color: #fff; }
  .btn-primary:hover { background: var(--accent-dark); }
  .btn-secondary { background: var(--surface-alt); color: var(--ink); border-color: var(--line); }
  .btn-secondary:hover { background: #e2e8f0; }
  .btn-danger { background: var(--err-bg); color: var(--err); border-color: #fecaca; }
  .actions { display: flex; gap: 10px; align-items: center; margin-top: 14px; flex-wrap: wrap; }

  .gate0-box {
    background: #f8fafc; border: 1px dashed #94a3b8; border-radius: 10px; padding: 12px 14px; margin-bottom: 14px;
  }
  .gate0-summary { margin-top: 8px; font-size: 12px; color: var(--muted); }
  .col-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; max-height: 120px; overflow-y: auto; }
  .chip { background: #fff; border: 1px solid var(--line); border-radius: 6px; padding: 3px 8px; font-size: 11.5px; font-family: var(--mono); }

  .tabs { display: flex; gap: 6px; border-bottom: 1px solid var(--line); margin-bottom: 14px; }
  .tab { padding: 7px 14px; cursor: pointer; border-bottom: 2px solid transparent; font-weight: 600; color: var(--muted); font-size: 13px; background: none; border-top: 0; border-left: 0; border-right: 0; }
  .tab.active { color: var(--accent); border-bottom-color: var(--accent); }

  .cli-bar {
    background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 8px; font-family: var(--mono);
    font-size: 12px; display: flex; justify-content: space-between; align-items: center; gap: 12px; overflow-x: auto;
  }
  .log-box {
    background: #0b1120; color: #cbd5e1; font-family: var(--mono); font-size: 12px; padding: 12px;
    border-radius: 8px; max-height: 320px; overflow-y: auto; white-space: pre-wrap; word-break: break-word; margin-top: 10px;
  }
  .gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 14px; }
  .fig-card { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; background: #fff; }
  .fig-card img { width: 100%; display: block; cursor: zoom-in; background: #fff; }
  .fig-cap { padding: 8px 12px; font-size: 12px; font-family: var(--mono); border-top: 1px solid var(--line); display: flex; justify-content: space-between; }

  .kpi-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-top: 12px; }
  .kpi { background: var(--surface-alt); border: 1px solid var(--line); border-radius: 9px; padding: 9px 12px; }
  .kpi .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .v { font-size: 15px; font-weight: 700; font-family: var(--mono); color: var(--ink); margin-top: 2px; word-break: break-word; }

  .dl-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  iframe.report-frame { width: 100%; height: 640px; border: 1px solid var(--line); border-radius: 8px; background: #fff; }

  .table-wrap { overflow-x: auto; max-height: 440px; border: 1px solid var(--line); border-radius: 8px; margin-top: 10px; }
  table { border-collapse: collapse; width: 100%; font-size: 12px; }
  th, td { border-bottom: 1px solid var(--line); padding: 6px 10px; text-align: left; white-space: nowrap; }
  th { background: #f1f5f9; position: sticky; top: 0; font-weight: 700; }

  .lightbox {
    position: fixed; inset: 0; background: rgba(15,23,42,0.88); display: none; align-items: center; justify-content: center; z-index: 100; padding: 24px;
  }
  .lightbox.open { display: flex; }
  .lightbox img { max-width: 95vw; max-height: 92vh; border-radius: 8px; background: #fff; }
  .hidden { display: none !important; }
  .msg-err { color: var(--err); background: var(--err-bg); border: 1px solid #fecaca; padding: 8px 12px; border-radius: 8px; font-size: 12.5px; margin-top: 10px; }
  @media (max-width: 920px) { .layout { grid-template-columns: 1fr; } .grid-2, .grid-3 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>bioaudit-kit Workbench</h1>
    <span class="ver" id="ver-badge">v0.7.0</span>
  </div>
  <div class="env-pills" id="env-pills">
    <span class="pill">Checking environment...</span>
  </div>
</header>

<div class="layout">
  <aside>
    <div>
      <div class="nav-title">Audit Workflows</div>
      <button class="mode-btn active" data-mode="geo_audit">GEO Series Audit <span class="mode-tag">Gate 0-6</span></button>
      <button class="mode-btn" data-mode="tcga_pancancer">TCGA Pan-Cancer <span class="mode-tag">33 Cancers</span></button>
      <button class="mode-btn" data-mode="audit_csv">CSV Matrix Audit <span class="mode-tag">Paired/Bulk</span></button>
      <button class="mode-btn" data-mode="meta_geo">Multi-GEO Meta <span class="mode-tag">REML+HKSJ</span></button>
      <button class="mode-btn" data-mode="mr">Mendelian Rand. <span class="mode-tag">2-Sample</span></button>
      <button class="mode-btn" data-mode="dock">Vina Docking <span class="mode-tag">Meeko 3D</span></button>
      <button class="mode-btn" data-mode="demo">Synthetic Demo <span class="mode-tag">Full Stack</span></button>
    </div>
    <div>
      <div class="nav-title">Run History</div>
      <div class="jobs-list" id="jobs-list">
        <div style="color:var(--muted);font-size:12px;">No runs submitted yet.</div>
      </div>
    </div>
  </aside>

  <main>
    <section class="card" id="config-card">
      <h2 id="mode-title">GEO Series Audit</h2>
      <p class="sub" id="mode-desc">Parse NCBI GEO series_matrix, inspect exact Gate-0 phenotype columns, collapse probes, run DE/Volcano, NNLS/SVR TME deconvolution, optional KM/RMST/Stepwise Cox survival, and export HTML + DOCX.</p>

      <!-- Gate-0 Inspector (shown for geo_audit & audit_csv) -->
      <div class="gate0-box" id="gate0-panel">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
          <strong>Gate-0 Metadata &amp; Column Inspector</strong>
          <div style="display:flex;gap:8px;align-items:center;">
            <input type="file" id="upload-input" style="font-size:12px;max-width:240px;" />
            <button type="button" class="btn btn-secondary" id="btn-upload">Upload File</button>
            <button type="button" class="btn btn-secondary" id="btn-inspect">Inspect Columns</button>
          </div>
        </div>
        <div class="gate0-summary" id="gate0-summary">Provide a local GEO series_matrix (.txt.gz) or metadata CSV path (or upload one) and click Inspect Columns to populate exact dropdowns without typos.</div>
        <div class="col-chips" id="gate0-chips"></div>
      </div>

      <form id="run-form"></form>
      <div class="actions">
        <button type="button" class="btn btn-primary" id="btn-launch">Launch Audited Run</button>
        <span id="submit-status" style="font-size:12.5px;color:var(--muted);"></span>
      </div>
      <div id="form-error" class="msg-err hidden"></div>
    </section>

    <section class="card hidden" id="result-card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px;">
        <div>
          <h2 id="res-title" style="display:inline-block;margin-right:8px;">Run Result</h2>
          <span class="badge" id="res-badge">running</span>
          <span id="res-elapsed" style="font-size:12px;color:var(--muted);margin-left:8px;font-family:var(--mono);"></span>
        </div>
        <div style="display:flex;gap:8px;">
          <button type="button" class="btn btn-danger hidden" id="btn-cancel">Cancel Run</button>
          <button type="button" class="btn btn-secondary" id="btn-copy-cli">Copy CLI Command</button>
        </div>
      </div>
      <div class="cli-bar"><code id="res-cli"></code></div>
      <div class="kpi-strip hidden" id="kpi-strip"></div>

      <div class="tabs" style="margin-top:14px;">
        <button type="button" class="tab active" data-tab="figures">Figures (<span id="cnt-fig">0</span>)</button>
        <button type="button" class="tab" data-tab="report">Report &amp; Exports</button>
        <button type="button" class="tab" data-tab="tables">Tables (<span id="cnt-tbl">0</span>)</button>
        <button type="button" class="tab" data-tab="logs">Live Logs &amp; Summary</button>
      </div>

      <div id="pane-figures"><div class="gallery" id="fig-gallery"></div></div>
      <div id="pane-report" class="hidden">
        <div class="dl-row" id="dl-links"></div>
        <iframe id="report-frame" class="report-frame hidden" title="Interactive Audit Dashboard"></iframe>
      </div>
      <div id="pane-tables" class="hidden">
        <div class="dl-row" id="tbl-buttons"></div>
        <div id="tbl-viewer" class="table-wrap hidden"></div>
      </div>
      <div id="pane-logs" class="hidden">
        <pre class="log-box" id="log-box"></pre>
      </div>
    </section>
  </main>
</div>

<div class="lightbox" id="lightbox"><img id="lightbox-img" alt="Zoomed Figure" /></div>

<script>
const MODES = {
  geo_audit: {
    title: "GEO Series Audit (Real series_matrix.txt.gz)",
    desc: "Gate-0 exact phenotype inspection, transparent probe-to-gene collapse, whole-transcriptome DE + Volcano, NNLS/SVR bulk TME deconvolution, optional KM/RMST/Stepwise Cox survival, and HTML+DOCX reporting.",
    gate0: "matrix",
    fields: [
      { id: "matrix", label: "GEO series_matrix Path (.txt / .txt.gz)", req: true, placeholder: "D:/.../GSE42568_series_matrix.txt.gz" },
      { id: "gpl", label: "Local GPL Annotation Path (optional)", placeholder: "Leave blank to use --auto-gpl or gene-level matrix" },
      { id: "target", label: "Target Gene Symbol", req: true, value: "CDC7" },
      { id: "group_col", label: "Group Column (Gate 0)", req: true, dynamicCol: true, placeholder: "e.g. char_tissue" },
      { id: "case", label: "Case Label", req: true, dynamicValOf: "group_col", placeholder: "e.g. breast cancer" },
      { id: "ctrl", label: "Control Label", req: true, dynamicValOf: "group_col", placeholder: "e.g. normal breast" },
      { id: "time_col", label: "Survival Time Column (optional)", dynamicCol: true, placeholder: "e.g. char_relapse_free_survival_time_days" },
      { id: "event_col", label: "Survival Event 0/1 Column (optional)", dynamicCol: true, placeholder: "e.g. char_relapse_free_survival_event" },
      { id: "survival_covariates", label: "Survival Covariates CSV (optional)", placeholder: "e.g. char_age,char_grade" },
      { id: "filter_col", label: "Survival Subset Filter Column (optional)", dynamicCol: true, placeholder: "e.g. char_er_status" },
      { id: "filter_vals", label: "Allowed Filter Values (comma-separated)", placeholder: "e.g. 1" },
      { id: "collapse_method", label: "Probe Collapse Method", type: "select", options: ["max_iqr", "max_mean", "max_var", "median"], value: "max_iqr" },
      { id: "deconv_method", label: "TME Deconvolution Solver", type: "select", options: ["nnls", "svr"], value: "nnls" },
      { id: "seed", label: "Seed", type: "number", value: 42 },
    ],
    checks: [
      { id: "auto_gpl", label: "Auto-download NCBI GPL annotation if local GPL omitted", checked: false },
      { id: "run_ml", label: "Run anti-leakage Nested-CV ML benchmark", checked: false },
      { id: "run_r", label: "Run native R limma + GSVA dual-stack", checked: false },
    ],
  },
  tcga_pancancer: {
    title: "TCGA PanCanAtlas 33-Cancer Audit (Live / Cached UCSC Xena)",
    desc: "Direct Pan-Cancer Tumor vs. Normal boxplot, 33-cancer Univariate Cox HR Forest + REML Meta-Analysis, and 33x11 TME/Checkpoint/MKI67 Spearman heatmap.",
    gate0: null,
    fields: [
      { id: "target", label: "Target Gene Symbol", req: true, value: "CDC7" },
      { id: "endpoint", label: "Survival Endpoint (TCGA CDR)", type: "select", options: ["OS", "PFI", "DFI", "DSS"], value: "OS" },
      { id: "cancers", label: "Cancer Subset (optional CSV, blank = all 33)", placeholder: "e.g. BRCA,LUAD,LIHC,KIRC" },
      { id: "cache_dir", label: "Custom Cache Directory (optional)", placeholder: "Defaults to BIOAUDIT_CACHE_DIR" },
      { id: "seed", label: "Seed", type: "number", value: 42 },
    ],
    checks: [
      { id: "include_tme_heatmap", label: "Generate 33x11 TME / Checkpoint / MKI67 Spearman heatmap", checked: true },
    ],
  },
  audit_csv: {
    title: "Real CSV Matrix Audit (Bulk or Paired Pre/Post)",
    desc: "Audit expression CSV (genes x samples) + sample metadata CSV with Gates 0-6, optional paired patient lineage-residual control, ML benchmark, and R dual-stack.",
    gate0: "meta",
    fields: [
      { id: "expr", label: "Expression CSV Path (rows=genes, cols=samples)", req: true, placeholder: "path/to/expr.csv" },
      { id: "meta", label: "Metadata CSV Path", req: true, placeholder: "path/to/meta.csv" },
      { id: "target", label: "Target Gene Symbol", req: true, value: "CDC7" },
      { id: "sample_col", label: "Sample ID Column", value: "sample_id", dynamicCol: true },
      { id: "group_col", label: "Group Column", req: true, dynamicCol: true, placeholder: "e.g. group" },
      { id: "case", label: "Case / Post Label", req: true, dynamicValOf: "group_col", placeholder: "e.g. Tumor" },
      { id: "ctrl", label: "Control / Pre Label", req: true, dynamicValOf: "group_col", placeholder: "e.g. Normal" },
      { id: "pair_col", label: "Pair / Patient ID Column (optional)", dynamicCol: true, placeholder: "Leave blank for unpaired" },
      { id: "lineage_cols", label: "Tissue Lineage Markers CSV", value: "FABP4,PECAM1,EPCAM,COL1A1" },
      { id: "seed", label: "Seed", type: "number", value: 42 },
    ],
    checks: [
      { id: "run_ml", label: "Run anti-leakage Nested-CV ML benchmark", checked: false },
      { id: "run_r", label: "Run native R limma + GSVA dual-stack", checked: false },
    ],
  },
  meta_geo: {
    title: "Multi-Cohort GEO/CSV Meta-Analysis (REML + HKSJ)",
    desc: "Strict duplicate/shared-GSM blocker, paired tissue-residual check, positive-control meta, REML/PM/DL + HKSJ Forest plot, and 4-tier verdict.",
    gate0: null,
    fields: [
      { id: "config", label: "Multi-Cohort YAML Config Path (or paste YAML below)", placeholder: "path/to/cohorts.yaml" },
      { id: "target", label: "Target Gene Override (optional)", placeholder: "Override YAML target" },
      { id: "meta_method", label: "Tau^2 Estimator", type: "select", options: ["reml", "pm", "dl"], value: "reml" },
      { id: "seed", label: "Seed", type: "number", value: 42 },
      { id: "yaml_text", label: "Or Inline YAML Specification", type: "textarea", placeholder: "target: CDC7\ncohorts:\n  - cohort_id: GSE_A\n    expr_csv: ...\n    meta_csv: ...\n    group_col: group\n    case: Case\n    ctrl: Ctrl" },
    ],
    checks: [
      { id: "hksj", label: "Use HKSJ t-adjusted CI & P as primary", checked: false },
    ],
  },
  mr: {
    title: "Two-Sample Mendelian Randomization",
    desc: "Allele/strand/palindromic harmonization, IVW, MR-Egger (with I^2_GX), Weighted Median, Weighted Mode, Steiger directionality, and auto-scaled MR-PRESSO.",
    gate0: null,
    fields: [
      { id: "input", label: "Pre-Merged Instruments CSV (or use Exposure + Outcome below)", placeholder: "path/to/mr_merged.csv" },
      { id: "exposure", label: "Exposure GWAS CSV (optional pair)", placeholder: "path/to/exposure_gwas.csv" },
      { id: "outcome", label: "Outcome GWAS CSV (optional pair)", placeholder: "path/to/outcome_gwas.csv" },
      { id: "exposure_name", label: "Exposure Name", value: "Exposure" },
      { id: "outcome_name", label: "Outcome Name", value: "Outcome" },
      { id: "min_f", label: "Minimum F-statistic", type: "number", value: 10 },
      { id: "n_boot", label: "Bootstrap / MR-PRESSO Sims", type: "number", value: 400 },
      { id: "n_exp", label: "Exposure GWAS N (Steiger, optional)", type: "number", placeholder: "e.g. 50000" },
      { id: "n_out", label: "Outcome GWAS N (Steiger, optional)", type: "number", placeholder: "e.g. 50000" },
      { id: "seed", label: "Seed", type: "number", value: 42 },
    ],
    checks: [],
  },
  dock: {
    title: "AutoDock Vina + Meeko Molecular Docking",
    desc: "Physiological pH 7.4 OpenBabel + RDKit/Meeko PDBQT prep, co-crystal Redocking RMSD (< 2.0 A gate), chemistry-typed H-bond/salt-bridge/hydrophobic profiling.",
    gate0: null,
    fields: [
      { id: "pdb", label: "Receptor PDB Path or 4-char RCSB ID", req: true, placeholder: "e.g. 3ERT" },
      { id: "ligand", label: "Ligand SDF/MOL2/PDB Path or PubChem CID/Name", req: true, placeholder: "e.g. 4-Hydroxytamoxifen or CID" },
      { id: "cocrystal_resname", label: "Co-crystal Resname (auto-box + RMSD)", placeholder: "e.g. OHT" },
      { id: "chain", label: "Receptor Chain (optional)", placeholder: "e.g. A" },
      { id: "exhaustiveness", label: "Vina Exhaustiveness", type: "number", value: 8 },
      { id: "n_poses", label: "Number of Poses", type: "number", value: 5 },
      { id: "title", label: "Complex Title", value: "Protein-Ligand Complex" },
      { id: "seed", label: "Seed", type: "number", value: 42 },
    ],
    checks: [
      { id: "pymol", label: "Render headless 3D PyMOL panel (if pymol installed)", checked: false },
    ],
  },
  demo: {
    title: "Deterministic Multi-Omics Synthetic Demo",
    desc: "Run the full self-contained synthetic pipeline (Gates 0-6, ANCOVA/Meta, Stepwise Cox, ML Nested-CV + DeLong, scRNA Pseudobulk, MR, HTML+DOCX).",
    gate0: null,
    fields: [
      { id: "meta_method", label: "Meta Tau^2 Estimator", type: "select", options: ["reml", "pm", "dl"], value: "reml" },
      { id: "seed", label: "Deterministic Seed", type: "number", value: 42 },
    ],
    checks: [
      { id: "run_r", label: "Also execute native R limma + GSVA bridge", checked: false },
    ],
  },
};

let currentMode = "geo_audit";
let inspectedCols = {};
let activeJobId = null;
let pollTimer = null;

function escHtml(v) {
  return String(v ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

async function loadEnv() {
  try {
    const env = await api("/api/env");
    document.getElementById("ver-badge").textContent = "v" + env.bioaudit_version;
    const pills = [
      `<span class="pill ok">Python ${env.python_version}</span>`,
      `<span class="pill ${env.r_available ? "ok" : "off"}">R Dual-Stack: ${env.r_available ? "ON" : "OFF"}</span>`,
      `<span class="pill ${env.vina_available ? "ok" : "off"}">Vina: ${env.vina_available ? "ON" : "OFF"}</span>`,
      `<span class="pill ${env.optional_packages.rdkit ? "ok" : "off"}">RDKit: ${env.optional_packages.rdkit ? "ON" : "OFF"}</span>`,
    ];
    document.getElementById("env-pills").innerHTML = pills.join("");
  } catch (e) {
    document.getElementById("env-pills").innerHTML = `<span class="pill">Env check failed</span>`;
  }
}

function renderForm() {
  const cfg = MODES[currentMode];
  document.getElementById("mode-title").textContent = cfg.title;
  document.getElementById("mode-desc").textContent = cfg.desc;
  document.getElementById("gate0-panel").classList.toggle("hidden", !cfg.gate0);
  document.getElementById("form-error").classList.add("hidden");
  inspectedCols = {};
  document.getElementById("gate0-chips").innerHTML = "";

  const form = document.getElementById("run-form");
  const grid = document.createElement("div");
  grid.className = "grid-2";

  for (const f of cfg.fields) {
    const wrap = document.createElement("div");
    wrap.className = "field";
    if (f.type === "textarea") wrap.style.gridColumn = "1 / -1";
    const lbl = document.createElement("label");
    lbl.htmlFor = "f_" + f.id;
    lbl.textContent = f.label + (f.req ? " *" : "");
    wrap.appendChild(lbl);

    let el;
    if (f.type === "select") {
      el = document.createElement("select");
      for (const opt of f.options) {
        const o = document.createElement("option");
        o.value = opt; o.textContent = opt;
        if (opt === f.value) o.selected = true;
        el.appendChild(o);
      }
    } else if (f.type === "textarea") {
      el = document.createElement("textarea");
      el.placeholder = f.placeholder || "";
    } else {
      el = document.createElement("input");
      el.type = f.type || "text";
      el.placeholder = f.placeholder || "";
      if (f.value !== undefined) el.value = f.value;
      if (f.dynamicCol || f.dynamicValOf) {
        const dlId = "dl_" + f.id;
        el.setAttribute("list", dlId);
        const dl = document.createElement("datalist");
        dl.id = dlId;
        wrap.appendChild(dl);
      }
    }
    el.id = "f_" + f.id;
    el.dataset.fieldId = f.id;
    wrap.appendChild(el);
    grid.appendChild(wrap);
  }
  form.innerHTML = "";
  form.appendChild(grid);

  if (cfg.checks && cfg.checks.length) {
    const ch = document.createElement("div");
    ch.className = "checks";
    for (const c of cfg.checks) {
      const l = document.createElement("label");
      const cb = document.createElement("input");
      cb.type = "checkbox"; cb.id = "f_" + c.id; cb.checked = !!c.checked;
      l.appendChild(cb);
      l.appendChild(document.createTextNode(c.label));
      ch.appendChild(l);
    }
    form.appendChild(ch);
  }

  // Bind group_col change to refresh Case/Ctrl value datalists
  const grpEl = document.getElementById("f_group_col");
  if (grpEl) {
    grpEl.addEventListener("input", () => populateValueSuggestions("group_col", grpEl.value));
  }
}

function populateValueSuggestions(colFieldId, colName) {
  const info = inspectedCols[colName];
  const cfg = MODES[currentMode];
  for (const f of cfg.fields) {
    if (f.dynamicValOf === colFieldId) {
      const dl = document.getElementById("dl_" + f.id);
      if (!dl) continue;
      dl.innerHTML = "";
      if (info && info.top_values) {
        for (const [val, cnt] of Object.entries(info.top_values)) {
          const opt = document.createElement("option");
          opt.value = val;
          opt.label = `${val} (n=${cnt})`;
          dl.appendChild(opt);
        }
      }
    }
  }
}

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentMode = btn.dataset.mode;
    renderForm();
  });
});

document.getElementById("btn-upload").addEventListener("click", async () => {
  const input = document.getElementById("upload-input");
  const file = input.files && input.files[0];
  if (!file) { alert("Choose a file first."); return; }
  const summary = document.getElementById("gate0-summary");
  summary.textContent = `Uploading ${file.name}...`;
  try {
    const buf = await file.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let binary = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
    }
    const resp = await api("/api/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, content_base64: btoa(binary) }),
    });
    const targetField = MODES[currentMode].gate0;
    if (targetField) {
      const el = document.getElementById("f_" + targetField);
      if (el) el.value = resp.path;
    }
    summary.textContent = `Uploaded to ${resp.path} (${(resp.size_bytes / 1024).toFixed(1)} KiB). Click "Inspect Columns" next.`;
  } catch (e) {
    summary.textContent = "Upload failed: " + e.message;
  }
});

document.getElementById("btn-inspect").addEventListener("click", async () => {
  const targetField = MODES[currentMode].gate0;
  const pathVal = targetField ? (document.getElementById("f_" + targetField)?.value || "").trim() : "";
  const summary = document.getElementById("gate0-summary");
  if (!pathVal) { summary.textContent = "Enter or upload a file path first."; return; }
  summary.textContent = "Inspecting Gate-0 schema...";
  try {
    const res = await api("/api/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: pathVal, file_type: currentMode === "geo_audit" ? "geo" : "csv" }),
    });
    inspectedCols = res.columns || {};
    const colNames = Object.keys(inspectedCols);
    if (res.file_type === "geo") {
      summary.textContent = `Gate-0 OK: ${res.series_id} (${res.platform_id}) | ${res.n_samples} samples | ${colNames.length} phenotype columns detected.`;
    } else {
      summary.textContent = `Gate-0 OK: CSV with ${res.n_cols} columns (${res.n_rows_sampled} rows scanned).`;
    }
    const chips = document.getElementById("gate0-chips");
    chips.innerHTML = colNames.map((c) => {
      const top = Object.entries(inspectedCols[c].top_values || {}).slice(0, 3).map(([k, v]) => `${k}:${v}`).join(", ");
      return `<span class="chip" title="${escHtml(top)}">${escHtml(c)} (${inspectedCols[c].n_unique})</span>`;
    }).join("");
    for (const f of MODES[currentMode].fields) {
      if (f.dynamicCol) {
        const dl = document.getElementById("dl_" + f.id);
        if (dl) {
          dl.innerHTML = colNames.map((c) => `<option value="${escHtml(c)}"></option>`).join("");
        }
      }
    }
    const grpVal = document.getElementById("f_group_col")?.value;
    if (grpVal) populateValueSuggestions("group_col", grpVal);
  } catch (e) {
    summary.textContent = "Inspection failed: " + e.message;
  }
});

document.getElementById("btn-launch").addEventListener("click", async () => {
  const errBox = document.getElementById("form-error");
  errBox.classList.add("hidden");
  const cfg = MODES[currentMode];
  const params = {};
  for (const f of cfg.fields) {
    const el = document.getElementById("f_" + f.id);
    if (!el) continue;
    const val = el.value.trim();
    if (val !== "") params[f.id] = val;
  }
  for (const c of cfg.checks || []) {
    const el = document.getElementById("f_" + c.id);
    if (el) params[c.id] = !!el.checked;
  }
  document.getElementById("submit-status").textContent = "Submitting job...";
  try {
    const job = await api("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: currentMode, params }),
    });
    document.getElementById("submit-status").textContent = `Launched job ${job.job_id}`;
    selectJob(job.job_id);
    refreshJobsList();
  } catch (e) {
    document.getElementById("submit-status").textContent = "";
    errBox.textContent = e.message;
    errBox.classList.remove("hidden");
  }
});

async function refreshJobsList() {
  const data = await api("/api/jobs");
  const list = document.getElementById("jobs-list");
  if (!data.jobs.length) {
    list.innerHTML = `<div style="color:var(--muted);font-size:12px;">No runs submitted yet.</div>`;
    return;
  }
  list.innerHTML = data.jobs.map((j) => `
    <div class="job-item ${j.job_id === activeJobId ? "active" : ""}" data-job="${escHtml(j.job_id)}">
      <div class="job-row">
        <span class="job-label">${escHtml(j.mode)}: ${escHtml(j.label)}</span>
        <span class="badge ${escHtml(j.status)}">${escHtml(j.status)}</span>
      </div>
      <div class="job-meta">${escHtml(j.job_id)} | ${j.elapsed_sec}s | ${j.n_figures} figs</div>
    </div>
  `).join("");
  list.querySelectorAll(".job-item").forEach((el) => {
    el.addEventListener("click", () => selectJob(el.dataset.job));
  });
}

function setActiveTab(tabName) {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x.dataset.tab === tabName));
  ["figures", "report", "tables", "logs"].forEach((p) => {
    document.getElementById("pane-" + p).classList.toggle("hidden", p !== tabName);
  });
}

function renderSummaryKpis(summary) {
  const strip = document.getElementById("kpi-strip");
  if (!summary || typeof summary !== "object") {
    strip.classList.add("hidden");
    strip.innerHTML = "";
    return;
  }
  const entries = Object.entries(summary)
    .filter(([, v]) => v !== null && v !== undefined && typeof v !== "object")
    .slice(0, 8);
  if (!entries.length) {
    strip.classList.add("hidden");
    return;
  }
  strip.innerHTML = entries.map(([k, v]) => {
    const val = typeof v === "number" ? (Math.abs(v) > 0 && Math.abs(v) < 1e-3 ? v.toExponential(2) : Number(v.toFixed(4))) : v;
    return `<div class="kpi"><div class="k">${escHtml(k)}</div><div class="v">${escHtml(val)}</div></div>`;
  }).join("");
  strip.classList.remove("hidden");
}

function selectJob(jobId) {
  activeJobId = jobId;
  document.getElementById("result-card").classList.remove("hidden");
  document.getElementById("kpi-strip").classList.add("hidden");
  setActiveTab("logs");
  if (pollTimer) clearInterval(pollTimer);
  fetchJobDetail();
  pollTimer = setInterval(fetchJobDetail, 1200);
}

async function fetchJobDetail() {
  if (!activeJobId) return;
  try {
    const job = await api("/api/jobs/" + encodeURIComponent(activeJobId));
    document.getElementById("res-title").textContent = `${job.mode} — ${job.label}`;
    const badge = document.getElementById("res-badge");
    badge.textContent = job.status;
    badge.className = "badge " + job.status;
    document.getElementById("res-elapsed").textContent = `${job.elapsed_sec}s`;
    document.getElementById("res-cli").textContent = job.cli_command;
    document.getElementById("btn-cancel").classList.toggle("hidden", !["running", "queued"].includes(job.status));

    const logs = job.logs || "(waiting for stdout...)";
    const summaryText = job.summary ? "\n\n--- Parsed Summary JSON ---\n" + JSON.stringify(job.summary, null, 2) : "";
    document.getElementById("log-box").textContent = logs + summaryText;

    const figs = job.artifacts.figures || [];
    const tbls = job.artifacts.tables || [];
    const reps = job.artifacts.reports || [];
    document.getElementById("cnt-fig").textContent = figs.length;
    document.getElementById("cnt-tbl").textContent = tbls.length;

    if (["completed", "failed", "cancelled"].includes(job.status)) {
      if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
      renderSummaryKpis(job.summary);
      renderJobArtifacts(job, figs, tbls, reps);
      if (job.status === "completed" && figs.length) setActiveTab("figures");
      refreshJobsList();
    }
  } catch (e) {
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  }
}

function renderJobArtifacts(job, figs, tbls, reps) {
  const gal = document.getElementById("fig-gallery");
  gal.innerHTML = figs.length ? figs.map((f) => {
    const u = `/api/files/${encodeURIComponent(job.job_id)}/${f.relpath}`;
    return `<div class="fig-card"><img src="${escHtml(u)}" alt="${escHtml(f.name)}" data-zoom="${escHtml(u)}" /><div class="fig-cap"><span>${escHtml(f.name)}</span><a href="${escHtml(u)}" download="${escHtml(f.name)}">Download</a></div></div>`;
  }).join("") : `<div style="color:var(--muted);">No figures generated for this run.</div>`;
  gal.querySelectorAll("img[data-zoom]").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.dataset.zoom));
  });

  const dl = document.getElementById("dl-links");
  dl.innerHTML = reps.map((r) => {
    const u = `/api/files/${encodeURIComponent(job.job_id)}/${r.relpath}`;
    return `<a class="btn btn-secondary" href="${escHtml(u)}" download="${escHtml(r.name)}" style="text-decoration:none;">Download ${escHtml(r.name)}</a>`;
  }).join("");

  const htmlRep = reps.find((r) => r.name.toLowerCase().endsWith(".html"));
  const frame = document.getElementById("report-frame");
  if (htmlRep) {
    frame.src = `/api/files/${encodeURIComponent(job.job_id)}/${htmlRep.relpath}`;
    frame.classList.remove("hidden");
  } else {
    frame.classList.add("hidden");
  }

  const tb = document.getElementById("tbl-buttons");
  tb.innerHTML = tbls.map((t) => `<button type="button" class="btn btn-secondary" data-jid="${escHtml(job.job_id)}" data-rel="${escHtml(t.relpath)}">${escHtml(t.name)}</button>`).join("");
  tb.querySelectorAll("button[data-rel]").forEach((b) => {
    b.addEventListener("click", () => loadTable(b.dataset.jid, b.dataset.rel));
  });
  document.getElementById("tbl-viewer").classList.add("hidden");
  if (tbls.length) loadTable(job.job_id, tbls[0].relpath);
}

async function loadTable(jobId, relpath) {
  const viewer = document.getElementById("tbl-viewer");
  viewer.classList.remove("hidden");
  viewer.innerHTML = `<div style="padding:10px;color:var(--muted);">Loading ${escHtml(relpath)}...</div>`;
  try {
    const data = await api(`/api/table/${encodeURIComponent(jobId)}/${relpath}`);
    const head = "<tr>" + data.columns.map((c) => `<th>${escHtml(c)}</th>`).join("") + "</tr>";
    const body = data.rows.map((r) => "<tr>" + r.map((v) => `<td>${escHtml(v)}</td>`).join("") + "</tr>").join("");
    viewer.innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
  } catch (e) {
    viewer.innerHTML = `<div style="padding:10px;color:var(--err);">${escHtml(e.message)}</div>`;
  }
}

function openLightbox(url) {
  document.getElementById("lightbox-img").src = url;
  document.getElementById("lightbox").classList.add("open");
}
document.getElementById("lightbox").addEventListener("click", () => {
  document.getElementById("lightbox").classList.remove("open");
});

document.querySelectorAll(".tab").forEach((t) => {
  t.addEventListener("click", () => setActiveTab(t.dataset.tab));
});

document.getElementById("btn-cancel").addEventListener("click", async () => {
  if (!activeJobId) return;
  await api("/api/jobs/" + encodeURIComponent(activeJobId) + "/cancel", { method: "POST" });
  fetchJobDetail();
});

document.getElementById("btn-copy-cli").addEventListener("click", () => {
  const txt = document.getElementById("res-cli").textContent;
  const btn = document.getElementById("btn-copy-cli");
  if (navigator.clipboard) navigator.clipboard.writeText(txt);
  const old = btn.textContent;
  btn.textContent = "Copied!";
  setTimeout(() => { btn.textContent = old; }, 1400);
});

renderForm();
loadEnv();
refreshJobsList();
</script>
</body>
</html>
"""


def _make_handler(workbench: BioAuditWorkbench) -> type[BaseHTTPRequestHandler]:
    class WorkbenchHandler(BaseHTTPRequestHandler):
        server_version = f"BioAuditWorkbench/{__version__}"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            if length > MAX_UPLOAD_BYTES * 2:
                raise ValueError("Request body exceeds maximum allowed size.")
            raw = self.rfile.read(length)
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("Expected JSON object payload.")
            return obj

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self._send_bytes(WORKBENCH_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/api/health":
                self._send_json(
                    {
                        "status": "ok",
                        "version": __version__,
                        "workspace": str(workbench.workspace_dir),
                    }
                )
                return

            if path == "/api/env":
                refresh = qs.get("refresh", ["0"])[0] in {"1", "true"}
                self._send_json(workbench.get_env_status(refresh=refresh))
                return

            if path == "/api/jobs":
                self._send_json({"jobs": workbench.list_jobs()})
                return

            if path.startswith("/api/jobs/"):
                job_id = urllib.parse.unquote(path[len("/api/jobs/") :]).strip("/")
                job = workbench.get_job(job_id)
                if job is None:
                    self._send_json({"error": f"Job not found: {job_id}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(job)
                return

            if path.startswith("/api/files/"):
                rest = urllib.parse.unquote(path[len("/api/files/") :])
                parts = rest.split("/", 1)
                if len(parts) != 2:
                    self._send_json({"error": "Invalid file URL"}, HTTPStatus.BAD_REQUEST)
                    return
                job_id, relpath = parts
                code, fpath = workbench.resolve_job_file(job_id, relpath)
                if code != HTTPStatus.OK or fpath is None:
                    self._send_json({"error": "File access denied or not found"}, code)
                    return
                ctype, _ = mimetypes.guess_type(str(fpath))
                self._send_bytes(fpath.read_bytes(), ctype or "application/octet-stream")
                return

            if path.startswith("/api/table/"):
                rest = urllib.parse.unquote(path[len("/api/table/") :])
                parts = rest.split("/", 1)
                if len(parts) != 2:
                    self._send_json({"error": "Invalid table URL"}, HTTPStatus.BAD_REQUEST)
                    return
                job_id, relpath = parts
                code, fpath = workbench.resolve_job_file(job_id, relpath)
                if code != HTTPStatus.OK or fpath is None:
                    self._send_json({"error": "Table access denied or not found"}, code)
                    return
                try:
                    text = fpath.read_text(encoding="utf-8", errors="replace")
                    reader = csv.reader(io.StringIO(text))
                    columns = next(reader, [])
                    rows: list[list[str]] = []
                    total = 0
                    for row in reader:
                        total += 1
                        if len(rows) < 200:
                            rows.append(row)
                    self._send_json({"columns": columns, "rows": rows, "total_rows": total})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            try:
                if path == "/api/upload":
                    body = self._read_json_body()
                    fname = str(body.get("filename") or "")
                    b64 = str(body.get("content_base64") or "")
                    if not fname or not b64:
                        self._send_json({"error": "filename and content_base64 are required"}, HTTPStatus.BAD_REQUEST)
                        return
                    raw = base64.b64decode(b64.encode("ascii"))
                    res = workbench.save_upload(fname, raw)
                    self._send_json(res, HTTPStatus.CREATED)
                    return

                if path == "/api/inspect":
                    body = self._read_json_body()
                    fpath = str(body.get("path") or "").strip()
                    ftype = str(body.get("file_type") or "auto")
                    if not fpath:
                        self._send_json({"error": "path is required"}, HTTPStatus.BAD_REQUEST)
                        return
                    res = _inspect_local_file(fpath, file_type=ftype)
                    self._send_json(res)
                    return

                if path == "/api/run":
                    body = self._read_json_body()
                    mode = str(body.get("mode") or "").strip()
                    params = body.get("params") or {}
                    if not mode or not isinstance(params, dict):
                        self._send_json({"error": "mode and params object are required"}, HTTPStatus.BAD_REQUEST)
                        return
                    job = workbench.submit_job(mode, params)
                    self._send_json(job, HTTPStatus.ACCEPTED)
                    return

                if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                    job_id = urllib.parse.unquote(path[len("/api/jobs/") : -len("/cancel")]).strip("/")
                    job = workbench.cancel_job(job_id)
                    if job is None:
                        self._send_json({"error": f"Job not found: {job_id}"}, HTTPStatus.NOT_FOUND)
                        return
                    self._send_json(job)
                    return

                self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": f"Internal server error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return WorkbenchHandler


def create_workbench_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    workspace_dir: str | Path = "./bioaudit_workbench",
) -> tuple[ThreadingHTTPServer, BioAuditWorkbench]:
    """Instantiate a local threaded HTTP workbench server (supports `port=0` for tests)."""
    workbench = BioAuditWorkbench(workspace_dir=workspace_dir)
    handler_cls = _make_handler(workbench)
    server = ThreadingHTTPServer((host, int(port)), handler_cls)
    return server, workbench


def launch_workbench(
    host: str = "127.0.0.1",
    port: int = 8765,
    workspace_dir: str | Path = "./bioaudit_workbench",
    open_browser: bool = False,
) -> int:
    """Start the interactive local `bioaudit ui` server until Ctrl+C."""
    server, workbench = create_workbench_server(host=host, port=port, workspace_dir=workspace_dir)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    print(f"bioaudit-kit v{__version__} Web Workbench running at {url}")
    print(f"Workspace directory: {workbench.workspace_dir}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nShutting down bioaudit-kit Web Workbench...")
    finally:
        workbench.shutdown_all()
        server.server_close()
    return 0

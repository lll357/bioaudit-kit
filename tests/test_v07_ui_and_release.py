"""v0.7.0 tests: interactive Web Workbench (`bioaudit ui`), security, persistence & release CI."""

from __future__ import annotations

import base64
import gzip
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bioaudit import __version__
from bioaudit.web_ui import BioAuditWorkbench, _safe_resolve_under, create_workbench_server


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(body)
        except Exception:
            return err.code, {"raw": body}


def test_web_workbench_end_to_end_http_and_security(tmp_path: Path) -> None:
    """Exercise real loopback HTTP server: HTML UI, env check, upload, Gate-0 inspect, live job run, artifacts, path traversal guard & restart persistence."""
    server, wb = create_workbench_server(host="127.0.0.1", port=0, workspace_dir=tmp_path / "wb")
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    try:
        # 1. Root SPA HTML & health & env endpoints
        with urllib.request.urlopen(f"{base}/", timeout=10) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "bioaudit-kit Workbench" in html
            assert "Gate-0 Metadata" in html

        code, health = _http_json(f"{base}/api/health")
        assert code == 200 and health["status"] == "ok" and health["version"] == __version__

        code, env = _http_json(f"{base}/api/env")
        assert code == 200 and "python_version" in env and "r_available" in env

        # 2. Upload a real gzipped synthetic GEO series_matrix via /api/upload and inspect via /api/inspect
        lines = [
            "!Series_geo_accession\t\"GSE99001\"",
            "!Series_title\t\"Workbench Gate-0 Test\"",
            "!Series_platform_id\t\"GPL_TEST\"",
            "!Sample_geo_accession\t\"GSM1\"\t\"GSM2\"\t\"GSM3\"\t\"GSM4\"",
            "!Sample_characteristics_ch1\t\"tissue: Tumor\"\t\"tissue: Tumor\"\t\"tissue: Normal\"\t\"tissue: Normal\"",
            "!series_matrix_table_begin",
            "\"ID_REF\"\t\"GSM1\"\t\"GSM2\"\t\"GSM3\"\t\"GSM4\"",
            "\"CDC7\"\t8.1\t8.4\t5.1\t5.3",
            "\"MKI67\"\t7.9\t8.2\t4.8\t5.0",
            "!series_matrix_table_end",
        ]
        gz_bytes = gzip.compress("\n".join(lines).encode("utf-8"))
        code, up = _http_json(
            f"{base}/api/upload",
            method="POST",
            payload={
                "filename": "GSE99001_series_matrix.txt.gz",
                "content_base64": base64.b64encode(gz_bytes).decode("ascii"),
            },
        )
        assert code == 201 and Path(up["path"]).exists()

        code, insp = _http_json(
            f"{base}/api/inspect",
            method="POST",
            payload={"path": up["path"], "file_type": "geo"},
        )
        assert code == 200
        assert insp["series_id"] == "GSE99001"
        assert insp["n_samples"] == 4
        assert insp["columns"]["char_tissue"]["top_values"] == {"Tumor": 2, "Normal": 2}

        # 3. Create synthetic MR CSV and run a live `mr` workflow job through /api/run
        rng = np.random.default_rng(7)
        n_snp = 20
        bx = rng.uniform(0.05, 0.14, n_snp)
        se_x = rng.uniform(0.008, 0.014, n_snp)
        se_y = rng.uniform(0.012, 0.020, n_snp)
        by = 0.45 * bx + rng.normal(0.0, se_y)
        mr_csv = tmp_path / "mr_wb_input.csv"
        pd.DataFrame(
            {
                "snp": [f"rs{i}" for i in range(1, n_snp + 1)],
                "beta_exp": bx,
                "se_exp": se_x,
                "beta_out": by,
                "se_out": se_y,
            }
        ).to_csv(mr_csv, index=False)

        code, job = _http_json(
            f"{base}/api/run",
            method="POST",
            payload={
                "mode": "mr",
                "params": {
                    "input": str(mr_csv),
                    "exposure_name": "TestExp",
                    "outcome_name": "TestOut",
                    "n_boot": 100,
                    "seed": 42,
                },
            },
        )
        assert code == 202
        job_id = job["job_id"]
        assert "bioaudit mr" in job["cli_command"]

        # Poll until completion (should take ~2-5s)
        deadline = time.monotonic() + 45.0
        final_job = job
        while time.monotonic() < deadline:
            code, final_job = _http_json(f"{base}/api/jobs/{job_id}")
            assert code == 200
            if final_job["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.25)

        assert final_job["status"] == "completed", final_job.get("logs", "")
        assert final_job["exit_code"] == 0
        assert len(final_job["artifacts"]["figures"]) >= 1
        assert len(final_job["artifacts"]["tables"]) >= 1
        assert all(r["name"] != "job_meta.json" for r in final_job["artifacts"]["reports"])

        # 4. Fetch generated PNG figure & CSV table preview
        fig_rel = final_job["artifacts"]["figures"][0]["relpath"]
        with urllib.request.urlopen(f"{base}/api/files/{job_id}/{fig_rel}", timeout=10) as fresp:
            assert fresp.status == 200
            png_bytes = fresp.read()
            assert png_bytes.startswith(b"\x89PNG")

        tbl_rel = final_job["artifacts"]["tables"][0]["relpath"]
        code, tbl_data = _http_json(f"{base}/api/table/{job_id}/{tbl_rel}")
        assert code == 200 and len(tbl_data["columns"]) >= 3 and tbl_data["total_rows"] >= 1

        # 5. Path-traversal protection must strictly block escaping job_dir
        assert _safe_resolve_under(Path(final_job["output_dir"]), "../secret.txt") is None
        assert _safe_resolve_under(Path(final_job["output_dir"]), "/etc/passwd") is None
        assert _safe_resolve_under(Path(final_job["output_dir"]), "C:/Windows/win.ini") is None
        code, _ = _http_json(f"{base}/api/files/{job_id}/..%2F..%2Fpyproject.toml")
        assert code == 403

        # 6. Restart persistence: new BioAuditWorkbench instance reloads completed job from disk
        wb_reloaded = BioAuditWorkbench(tmp_path / "wb")
        jobs_after_restart = wb_reloaded.list_jobs()
        assert any(j["job_id"] == job_id and j["status"] == "completed" for j in jobs_after_restart)
    finally:
        server.shutdown()
        wb.shutdown_all()
        server.server_close()
        t.join(timeout=5)


def test_release_and_ci_workflows_valid_yaml() -> None:
    """Validate GitHub Actions CI & Release/PyPI workflow YAML schemas and triggers."""
    repo_root = Path(__file__).resolve().parents[1]
    rel_path = repo_root / ".github" / "workflows" / "release.yml"
    ci_path = repo_root / ".github" / "workflows" / "ci.yml"
    assert rel_path.exists() and ci_path.exists()

    rel_cfg = yaml.safe_load(rel_path.read_text(encoding="utf-8"))
    # PyYAML 1.1 parses bare `on:` as boolean True
    triggers = rel_cfg.get("on", rel_cfg.get(True, {}))
    assert "v*" in triggers["push"]["tags"]
    assert "build-and-verify" in rel_cfg["jobs"]
    assert "github-release" in rel_cfg["jobs"]
    assert "publish-pypi" in rel_cfg["jobs"]
    assert "ENABLE_PYPI_PUBLISH" in rel_cfg["jobs"]["publish-pypi"]["if"]

    ci_cfg = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert "test" in ci_cfg["jobs"]

"""Reproducibility provenance logging and automatic SCI Methods drafting."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

KEY_PACKAGES = [
    "bioaudit-kit",
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "scikit-learn",
    "lifelines",
    "matplotlib",
    "seaborn",
    "PyYAML",
    "scanpy",
    "anndata",
    "pydeseq2",
    "gseapy",
    "decoupler",
    "shap",
    "xgboost",
    "rdkit",
    "meeko",
    "openbabel-wheel",
    "pymol-open-source",
]


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA256 digest of a file without loading it all into memory."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_git_commit(cwd: str | Path | None = None) -> str | None:
    """Return current git HEAD SHA if inside a git repository, else None."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        return None
    return None


def collect_python_packages(names: list[str] | None = None) -> dict[str, str]:
    """Return installed versions for key scientific Python packages."""
    targets = names or KEY_PACKAGES
    versions: dict[str, str] = {}
    for pkg in targets:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


class ProvenanceTracker:
    """Tracks inputs, parameters, PRISMA counts, R/Python environments, and drafts Methods."""

    def __init__(
        self,
        study_name: str,
        seed: int = 42,
        repo_dir: str | Path | None = None,
    ) -> None:
        self.study_name = study_name
        self.seed = seed
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.git_commit = get_git_commit(repo_dir)
        self.inputs: dict[str, dict[str, Any]] = {}
        self.parameters: dict[str, Any] = {"seed": seed}
        self.prisma: list[dict[str, Any]] = []
        self.modules_used: list[str] = []
        self.r_session: dict[str, Any] | None = None
        self.notes: list[str] = []

    def register_input(self, label: str, path: str | Path) -> str:
        p = Path(path)
        digest = sha256_file(p)
        self.inputs[label] = {
            "path": str(p.name),
            "size_bytes": p.stat().st_size,
            "sha256": digest,
        }
        return digest

    def log_params(self, section: str, params: dict[str, Any]) -> None:
        self.parameters[section] = params
        if section not in self.modules_used:
            self.modules_used.append(section)

    def log_prisma_step(
        self,
        stage: str,
        n_before: int,
        n_after: int,
        reason: str = "",
    ) -> None:
        self.prisma.append(
            {
                "stage": stage,
                "n_before": int(n_before),
                "n_after": int(n_after),
                "n_excluded": int(n_before - n_after),
                "reason": reason,
            }
        )

    def log_r_session(self, info: dict[str, Any]) -> None:
        self.r_session = info
        if "r_dual_stack" not in self.modules_used:
            self.modules_used.append("r_dual_stack")

    def add_note(self, text: str) -> None:
        self.notes.append(text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_name": self.study_name,
            "started_at_utc": self.started_at,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": self.seed,
            "git_commit": self.git_commit,
            "runtime": {
                "python_version": sys.version.split()[0],
                "platform": platform.platform(),
                "packages": collect_python_packages(),
                "r_session": self.r_session,
            },
            "modules_used": self.modules_used,
            "inputs": self.inputs,
            "parameters": self.parameters,
            "prisma": self.prisma,
            "notes": self.notes,
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    def render_methods_draft(self) -> str:
        """Auto-generate a clean, reviewer-ready SCI Statistical Methods draft."""
        pkgs = collect_python_packages()
        py_ver = sys.version.split()[0]
        lines = [
            f"# Statistical & Computational Methods Draft — {self.study_name}",
            "",
            "> Auto-generated by `bioaudit-kit` from logged run provenance. Verify cohort-specific clinical definitions before manuscript submission.",
            "",
            "## Computational Environment & Reproducibility",
            (
                f"All computational analyses were performed in Python {py_ver} "
                f"(NumPy {pkgs.get('numpy', 'N/A')}, pandas {pkgs.get('pandas', 'N/A')}, "
                f"SciPy {pkgs.get('scipy', 'N/A')}, statsmodels {pkgs.get('statsmodels', 'N/A')}, "
                f"scikit-learn {pkgs.get('scikit-learn', 'N/A')}, lifelines {pkgs.get('lifelines', 'N/A')}) "
                f"with deterministic random seed `{self.seed}`."
            ),
        ]
        if self.r_session:
            r_ver = self.r_session.get("r_version", "R")
            r_pkgs = self.r_session.get("packages", {})
            pkg_str = ", ".join(f"{k} ({v})" for k, v in r_pkgs.items())
            lines.append(
                f"Companion R differential expression and signature enrichment analyses were executed in {r_ver}"
                + (f" using {pkg_str}." if pkg_str else ".")
            )
        lines.append("")

        if self.prisma:
            lines.append("## Cohort Screening & Sample Quality Control (PRISMA Audit)")
            for step in self.prisma:
                lines.append(
                    f"- **{step['stage']}**: {step['n_before']} → {step['n_after']} "
                    f"(excluded {step['n_excluded']}; {step['reason']})."
                )
            lines.append("")

        lines.extend(
            [
                "## Confounder-Controlled Statistical Analysis",
                (
                    "Expression matrices were audited for scale consistency (log2 vs. linear vs. two-channel ratio) "
                    "and duplicate cohort overlap prior to statistical inference. For paired pre-/post-treatment comparisons, "
                    "non-parametric Wilcoxon signed-rank tests were paired with ordinary least squares (OLS) tissue-composition "
                    "adjustment (`ΔTarget ~ 1 + ΔFABP4 + ΔPECAM1 + ΔEPCAM + ΔCOL1A1`) to distinguish intrinsic transcriptional "
                    "regulation from tumor-shrinkage stromal/adipose drift, alongside Leave-One-Out (LOO) sensitivity checks."
                ),
                "",
                (
                    "Responder vs. non-responder differences were evaluated across baseline (Q1, Mann-Whitney U and ROC-AUC), "
                    "on-treatment (Q2, Hedges' g), and dynamic change (Q3) dimensions, followed by a standardized 4-tier "
                    "ANCOVA ladder (`M1 Base` with HC3 heteroskedasticity-robust SE and rank-ANCOVA, `M2 +Subtype/Proliferation`, "
                    "`M3 +TissueComposition`, `M4 Full`) enforcing residual degrees of freedom `df >= 5`. Multi-timepoint cohorts "
                    "were modeled via linear mixed-effects models (`Expr_z ~ Time * Group + (1 | Patient)`). Cross-cohort synthesis "
                    "used REML/Paule-Mandel/DerSimonian-Laird random-effects meta-analysis reporting `I²`, Cochran's `Q`, "
                    "Hartung-Knapp-Sidik-Jonkman (HKSJ) intervals, 95% prediction intervals, LOO influence, and Egger's "
                    "asymmetry test, calibrated against pharmacodynamic positive controls."
                ),
                "",
            ]
        )

        if "ml_benchmark" in self.modules_used:
            lines.extend(
                [
                    "## Anti-Leakage Machine Learning & Clinical Utility",
                    (
                        "Predictive models were benchmarked under strict nested cross-validation in which imputation, "
                        "feature scaling, and feature selection were fit exclusively inside training folds to prevent data leakage. "
                        "Discrimination (ROC-AUC, PR-AUC), probabilistic calibration (Brier score and calibration curve), "
                        "and clinical net benefit (Decision Curve Analysis, DCA) were evaluated on out-of-fold predictions."
                    ),
                    "",
                ]
            )

        if "scrna" in self.modules_used:
            lines.extend(
                [
                    "## Single-Cell Pseudobulk & Downstream Mechanisms",
                    (
                        "Single-cell expression profiles were aggregated to donor-by-cell-type pseudobulk summaries to avoid "
                        "cell-level pseudoreplication, audited for ambient RNA leakage, and multiplicity-adjusted via Benjamini-Hochberg "
                        "FDR (`q < 0.05`). Cell-cell ligand-receptor communication was scored by permutation specificity testing, "
                        "supplemented by transcriptional stemness/pseudotime ordering and sliding-window copy-number proxy profiling."
                    ),
                    "",
                ]
            )

        if "pathway" in self.modules_used or "tme_drug" in self.modules_used:
            lines.extend(
                [
                    "## Pathway, Transcription Factor, TME & Drug Sensitivity Profiling",
                    (
                        "Pathway enrichment was quantified via single-sample signature scoring (ssGSEA/GSVA) and pre-ranked GSEA, "
                        "while pathway and transcription factor activities were estimated by univariate linear modeling (ULM). "
                        "Tumor microenvironment composition was deconvolved across immune, stromal, endothelial, and adipocyte "
                        "lineages, and drug IC50 sensitivity was inferred via ridge regression trained on reference pharmacogenomic profiles."
                    ),
                    "",
                ]
            )

        lines.append(
            "All statistical tests were two-sided with significance defined at `P < 0.05` (or BH-FDR `q < 0.05` where multiple testing applied)."
        )
        return "\n".join(lines) + "\n"

    def save_methods_draft(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.render_methods_draft(), encoding="utf-8")
        return out

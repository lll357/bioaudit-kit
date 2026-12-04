# bioaudit-kit

[![CI](https://github.com/lll357/bioaudit-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/lll357/bioaudit-kit/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![R Dual-Stack](https://img.shields.io/badge/R-4.x%20Dual--Stack-276DC3?logo=r&logoColor=white)](r/R_packages.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Reviewer-grade, reproducible Python + R multi-omics & clinical biostatistics audit engine.**

> *Suspect first, conclude last.* `bioaudit-kit` turns senior bioinformatics audit gates into a modular, zero-hardcoded-path, CI-verified analysis engine—preventing confirmation bias, tissue-shrinkage false positives, pseudoreplication, and machine-learning data leakage.

---

## Core Capabilities

| Layer | Module | What It Does |
| :--- | :--- | :--- |
| **Provenance & Methods** | `bioaudit.provenance` | Logs input SHA256 hashes, Python/R package versions, git SHA, random seed, PRISMA counts → `provenance.json` + auto-drafted SCI `METHODS_DRAFT.md` |
| **Hard Audit Gates (0–3, 6)** | `bioaudit.gates` | Exact clinical column whitelisting, matrix scale diagnostics, duplicate cohort blocking, pharmacodynamic positive controls, honest 4-tier verdict |
| **Clinical Biostatistics (Gate 4)** | `bioaudit.clinical_stats` | Paired tissue-composition OLS residuals (`FABP4/PECAM1/EPCAM/COL1A1`), Leave-One-Out (LOO), standardized 4-tier ANCOVA ladder (`M1–M4` with HC3, Rank-ANCOVA & `df >= 5` guard), longitudinal LMM, DerSimonian-Laird Random-Effects Meta (`I²`, LOO, Egger), 4-tier stepwise Cox PH |
| **Pathway & TF Activity** | `bioaudit.pathway` | Vectorized ssGSEA / Z-score signatures, deterministic Pre-ranked GSEA (`gseapy` + offline fallback), ULM pathway & transcription factor activity inference (`decoupler`-aligned) |
| **TME & Drug Sensitivity** | `bioaudit.tme_drug` | ESTIMATE-style Immune/Stromal/Purity + 10-lineage TME scoring, checkpoint exhaustion audit, Geeleher/oncoPredict-style Ridge IC50 drug sensitivity predictor |
| **Single-Cell & Mechanism Trio** | `bioaudit.scrna` | Donor-level pseudobulk + ambient RNA QC + BH-FDR, ligand-receptor cell-cell communication (LIANA-style permutation test), CytoTRACE-like stemness & diffusion pseudotime, sliding-window malignant CNV proxy |
| **Anti-Leakage ML Benchmark** | `bioaudit.ml_benchmark` | Strict **Nested Cross-Validation** (all scaling & feature selection fit inside training folds), multi-model diagnostic & survival benchmark, ROC/PR-AUC, Brier, Calibration Curve, Decision Curve Analysis (DCA), permutation importance |
| **Mendelian Randomization** | `bioaudit.mendelian` | Weak-instrument $F > 10$ & palindromic QC, IVW (Multiplicative RE / FE), MR-Egger (+ pleiotropy intercept), Weighted Median, Cochran's $Q$, LOO + 4-panel MR figure & R `TwoSampleMR` bridge |
| **Multi-Omics Intersections** | `bioaudit.intersections` | Exact exclusive overlaps, pairwise Jaccard & Fisher P, publication UpSet dot-matrix, 3-layer cubic Bezier Sankey (Target → Pathway → Drug), jewel-tone Venn |
| **Molecular Docking & 3D** | `bioaudit.docking` | RCSB PDB / PubChem auto-fetch, OpenBabel PDBQT prep (Unicode-path safe), AutoDock Vina 1.2 docking, heavy-atom H-bond/hydrophobic profiling, headless PyMOL 3D ray-tracing + 2D contact schematic |
| **R Dual-Stack Bridge** | `bioaudit.r_bridge` + `r/` | Auto-discovers `Rscript` across OSes; runs native R `limma` + `GSVA`, `Seurat`/`CellChat` bridge, and `oncoPredict` bridge with full `sessionInfo()` logging |
| **Publication Plots & Reports** | `bioaudit.plotting`, `bioaudit.reporting` | 300 DPI Nature/Okabe-Ito figures (Forest, ANCOVA ladder, ROC+Calibration+DCA, LR bubble, TME heatmap) + structured Markdown/Word (`.docx`) reports |

---

## Architecture

```mermaid
flowchart LR
    CFG["YAML Config + Input Data"] --> G["Gates 0-3\nProvenance & QC"]
    G --> CS["Clinical Stats\nANCOVA / LMM / Meta / Cox"]
    G --> PW["Pathway & TF\nssGSEA / GSEA / ULM"]
    G --> TME["TME & Drug\nImmune + Ridge IC50"]
    G --> SC["scRNA Trio\nPseudobulk / LR / CNV / Stemness"]
    G --> ML["Anti-Leakage ML\nNested CV + DCA + Calibration"]
    G --> RB["R Dual-Stack\nlimma / GSVA / Seurat / CellChat"]
    CS & PW & TME & SC & ML & RB --> OUT["300 DPI Figures +\nprovenance.json +\nMETHODS_DRAFT.md + DOCX"]
```

---

## Quick Start

### 1. Install (Python)
```bash
# Editable install (recommended with uv or pip)
pip install -e ".[dev]"

# With optional bioinformatics extras
pip install -e ".[all]"
```

### 2. Verify Python + R Environment
```bash
bioaudit env-check
```

### 3. Run the End-to-End Public Reproducible Demo
Generates a deterministic synthetic multi-cohort benchmark (paired pre/post cohorts with a true driver gene + a tissue-shrinkage false-positive bystander + pharmacodynamic positive control, plus survival, scRNA-seq, and drug response panels) and outputs all tables, 300 DPI figures, `provenance.json`, `METHODS_DRAFT.md`, and a Word briefing:

```bash
bioaudit demo --out ./demo_output --seed 42
```

### 4. Run Directly on Real Expression + Metadata CSVs
```bash
bioaudit audit-csv \
  --expr ./expr_genes_by_samples.csv \
  --meta ./clinical_meta.csv \
  --target MKI67 \
  --sample-col sample_id \
  --group-col response_group \
  --case Resistant \
  --ctrl Sensitive \
  --out ./my_audit \
  --run-ml
```

### 5. Python API Cookbook
```python
from bioaudit.clinical_stats import audit_response_ancova_ladder, random_effects_meta
from bioaudit.pathway import ssgsea_score, ulm_activity
from bioaudit.tme_drug import score_tme_microenvironment, predict_drug_sensitivity_ridge
from bioaudit.scrna import audit_donor_pseudobulk, audit_ligand_receptor_comm
from bioaudit.ml_benchmark import run_nested_cv_classification_benchmark

# 1. Standardized 4-tier ANCOVA ladder (M1 Base -> M4 Full)
anc = audit_response_ancova_ladder(
    df_cohort, before_col="GENE_Before", after_col="GENE_After", is_nr_col="is_NR",
    subtype_prolif_cols=("MKI67_Before", "ESR1_Before"),
    tissue_delta_cols=("d_FABP4", "d_PECAM1", "d_EPCAM", "d_COL1A1"),
)

# 2. Pathway (ssGSEA) & TF Activity (ULM) + TME & Drug IC50
ss_scores = ssgsea_score(expr_genes_by_samples)
tf_t, tf_p = ulm_activity(expr_genes_by_samples)
tme_scores = score_tme_microenvironment(expr_genes_by_samples)
pred_ic50, qc = predict_drug_sensitivity_ridge(gdsc_expr, gdsc_ic50, expr_genes_by_samples)

# 3. Anti-Leakage Nested-CV ML Benchmark (ROC, Calibration, DCA)
ml_res = run_nested_cv_classification_benchmark(X_samples_by_genes, y_binary, outer_folds=5, inner_folds=3)
```

### 6. Real Public GEO Cohort Benchmark Notebook (`GSE42568`)
Browse the fully executed, real-data Jupyter Notebook with embedded tables and 300 DPI figures directly on GitHub:
- **[`notebooks/01_real_geo_benchmark_GSE42568.ipynb`](notebooks/01_real_geo_benchmark_GSE42568.ipynb)** — Real Affymetrix `GPL570` breast cancer cohort (`n = 121`: 104 tumors + 17 normal) demonstrating official probe collapse, Gate 0/2 audits, adipocyte/endothelial tissue-composition confounding (`FABP4`/`PECAM1` vs. `EPCAM`/`MKI67`), `ssGSEA` + `ULM` TF activity, 10-lineage TME deconvolution, 4-tier stepwise Cox RFS, and anti-leakage Nested-CV `ER+` vs. `ER-` classification (ROC, Calibration & DCA).

### 7. Zero-Setup Reproducible Docker Container (Python + R Dual-Stack)
```bash
# Build the Python 3.11 + R 4.4.1 (limma + GSVA) reproducible image
docker build -t bioaudit-kit:0.2.0 .

# Verify both Python and R environments inside the container
docker run --rm bioaudit-kit:0.2.0 env-check

# Run full Python + R dual-stack demo and export reports/figures to host
docker run --rm -v "$PWD/demo_out:/work/out" bioaudit-kit:0.2.0 demo --out /work/out --run-r
```

### 8. Run Automated Tests & Linter
```bash
ruff check src tests
pytest -v
```

---

## Example Outputs (Synthetic Public Benchmark)

![Standardized 4-Tier ANCOVA Meta-Analysis](docs/assets/fig1_ancova_meta_forest.png)

![Anti-Leakage Nested-CV ROC, Calibration and DCA](docs/assets/fig4_ml_roc_cal_dca.png)

![Two-Sample Mendelian Randomization 4-Panel Suite](docs/assets/fig5_mr_four_panel.png)

![AutoDock Vina + PyMOL 3D Ray-Traced Molecular Docking (ESR1 + 4-OHT)](docs/assets/fig6_docking_3ert_multipanel.png)

---

## Dual-Repository Best Practice (Privacy by Design)

To keep unpublished lab targets confidential while maintaining full reproducibility:
1. **Public Engine Repo (`bioaudit-kit`)**: Holds reusable statistical/multi-omics code, R bridges, unit tests, CI, and synthetic/textbook demos only.
2. **Private Study Config Repo (separate private repo)**: Holds study-specific YAML configs, cohort registries, and thin runner scripts pointing to `bioaudit-kit` + local data cache via `BIOAUDIT_CACHE_DIR`.

---

## License

MIT License.

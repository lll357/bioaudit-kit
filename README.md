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
| **GEO Ingestion & Multi-Cohort Meta** | `bioaudit.geo_io`, `bioaudit.meta_geo`, `bioaudit.datasets` | Ragged-safe NCBI GEO `series_matrix.txt(.gz)` parser, GPL annotation loader/cacher, transparent multi-mapped probe collapse (`max_iqr`), integrated **GEO survival (KM + RMST + 4-tier Cox + PH)**, and **Gate 0–6 multi-cohort GEO Meta engine** (`bioaudit meta-geo`) with positive controls & Forest + HTML reports |
| **TCGA Pan-Cancer Direct Engine** | `bioaudit.tcga_io` | Zero-dependency UCSC Xena PanCanAtlas client (**11,040 samples across all 33 TCGA cancers** with local cache, Redaction exclusion & patient deduplication), 33-cancer Tumor vs. Normal boxplot, Pan-Cancer Cox HR Forest + REML Meta (`OS`/`PFI`/`DFI`/`DSS`), and 33×11 TME/Checkpoint/MKI67 Spearman heatmap |
| **Clinical Biostatistics (Gate 4)** | `bioaudit.clinical_stats` | Paired tissue-composition OLS residuals (`FABP4/PECAM1/EPCAM/COL1A1`), Leave-One-Out (LOO), standardized 4-tier ANCOVA ladder (`M1–M4` with HC3, exact t-CI, Rank-ANCOVA & `df >= 5` guard), longitudinal LMM, Random-Effects Meta (**REML / Paule-Mandel / DL + HKSJ + 95% Prediction Interval**, `I²`, LOO, Egger), 4-tier stepwise Cox PH (**with Schoenfeld PH test**), **Greenwood RMST difference** (cross-verified `< 1e-6` vs R `survival`), and **Batch-PCA confounding audit** |
| **Pathway & TF Activity** | `bioaudit.pathway` | Tie-aware vectorized ssGSEA (aligned with R `GSVA`, `r > 0.995`), exact `O(k log k)` vectorized Pre-ranked GSEA (`gseapy` auto-route + offline engine), single-BLAS ULM pathway & TF activity inference (`decoupler`-aligned) |
| **TME Deconvolution & Drug IC50** | `bioaudit.tme_drug` | ESTIMATE-style Immune/Stromal/Purity + 10-lineage TME scoring, **linear-space NNLS (EPIC-style) & Nu-SVR (CIBERSORT-style) bulk deconvolution** with permutation P-values, Geeleher/oncoPredict-style Ridge IC50 predictor |
| **Single-Cell & Mechanism Trio** | `bioaudit.scrna` | Native `AnnData` + `scipy.sparse` support; donor pseudobulk (`PyDESeq2` auto-route + OLS-HC3 fallback) & ambient RNA QC, geometric LR permutation communication, CytoTRACE-like stemness & true **Haghverdi (2016) Diffusion / Geodesic Pseudotime**, **chromosome-bounded** sliding-window CNV proxy |
| **Anti-Leakage ML Benchmark** | `bioaudit.ml_benchmark` | Strict **Fold-Cached Nested Cross-Validation** (zero leakage, 40× fewer redundant preprocessing fits), exact **DeLong ROC-AUC 95% CI & two-model Z-test** (cross-verified `< 1e-7` vs R `pROC`), multi-model diagnostic (with optional `XGBoost`/`SHAP`) & survival CV with bootstrap C-index CI, Calibration & DCA |
| **Mendelian Randomization** | `bioaudit.mendelian` | True two-sample GWAS allele/strand harmonization (`harmonize_two_sample_gwas`), weak-instrument `F > 10` & palindromic EAF QC, IVW (MRE/FE), Weighted Median, **Weighted Mode**, MR-Egger (+ `I²_GX` NOME check), **MR-PRESSO** outlier detection & corrected IVW, **Steiger** directionality test + 4-panel figure & R `TwoSampleMR` bridge |
| **Multi-Omics Intersections** | `bioaudit.intersections` | Exact exclusive overlaps, pairwise Jaccard & Fisher P, publication UpSet dot-matrix, 3-layer cubic Bezier Sankey (Target → Pathway → Drug), jewel-tone Venn |
| **Molecular Docking & 3D** | `bioaudit.docking` | RCSB PDB / PubChem auto-fetch, physiological pH 7.4 **Meeko + RDKit** ligand PDBQT prep (Unicode-path safe), AutoDock Vina 1.2 docking, **in-place symmetry-corrected Redocking RMSD (`< 2.0 Å` gate)**, geometry-typed H-bond/Salt Bridge/π–π/Halogen/Hydrophobic profiling, headless PyMOL 3D ray-tracing + 2D contact schematic |
| **R Dual-Stack Bridge** | `bioaudit.r_bridge` + `bioaudit.r_scripts` | Wheel/Docker-safe `importlib.resources` bundled R scripts; cross-OS + Windows Registry `Rscript` auto-discovery; complete Python wrappers for native R `limma` + `GSVA`, `TwoSampleMR`, `oncoPredict`, and `Seurat`/`CellChat` with `sessionInfo()` logging |
| **Publication Plots & Dashboards** | `bioaudit.plotting`, `bioaudit.reporting` | 300 DPI Nature/Okabe-Ito figures (Forest, ANCOVA ladder, **KM + At-Risk + RMST**, **2D-repulsed Volcano**, ROC+Calibration+DCA, LR bubble, TME lollipop) + synchronized Markdown, Word (`.docx`), and **self-contained base64 HTML audit dashboard** |
| **Interactive Web Workbench** | `bioaudit.web_ui` (`bioaudit ui`) | Zero-extra-dependency offline local Web Workbench (`127.0.0.1:8765`) with drag-and-drop file upload, **Gate-0 live column/value inspector**, isolated CLI subprocess runner with exact reproducible command copy, live logs, 300 DPI lightbox gallery, inline CSV table viewer & HTML/DOCX downloads |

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

### 4. Interactive Local Web Workbench (`bioaudit ui`)
Launch the zero-extra-dependency local browser workbench (Gate-0 column dropdown inspector, live logs, 300 DPI figure lightbox, interactive CSV table explorer, and HTML/DOCX exports):
```bash
bioaudit ui --host 127.0.0.1 --port 8765 --workspace ./bioaudit_workbench --open
```

### 5. YAML-Driven Pipeline & Real-Data CLI Commands
```bash
# Inspect exact GEO phenotype columns first (Gate 0 helper), then run full real GEO + Survival audit -> MD + DOCX + HTML
bioaudit geo-audit --matrix ./GSE42568_series_matrix.txt.gz --inspect-only
bioaudit geo-audit --matrix ./GSE42568_series_matrix.txt.gz --auto-gpl \
  --target CDC7 --group-col char_tissue --case "breast cancer" --ctrl "normal breast" \
  --time-col char_relapse_free_survival_time_days --event-col char_relapse_free_survival_event \
  --survival-covariates char_age,char_grade,char_lymph_node_status --filter-col char_er_status --filter-vals 1 \
  --deconv-method nnls --run-ml --run-r --out ./gse42568_audit

# Multi-cohort GEO/CSV REML+HKSJ Meta-Analysis with Gate 1 overlap guard & positive controls
bioaudit meta-geo --config ./my_cohorts_meta.yaml --out ./meta_geo_out

# Live / cached 33-cancer TCGA PanCanAtlas audit via UCSC Xena (Tumor vs Normal + Cox Forest + TME Heatmap)
bioaudit tcga-pancancer --target CDC7 --endpoint OS --out ./tcga_cdc7_out

# Run a single- or multi-stage YAML-configured audit workflow (`mode: pipeline`)
bioaudit run examples/demo_config.yaml --out ./yaml_demo_out

# Audit real expression + metadata CSVs (add --pair-col patient_id for paired pre/post + tissue residual check)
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

# Two-Sample Mendelian Randomization (harmonization + IVW/Egger/WM/Mode + MR-PRESSO + Steiger + 4-panel PNG)
bioaudit mr --exposure ./exp_gwas.csv --outcome ./out_gwas.csv \
  --exposure-name Exposure --outcome-name Outcome --n-exp 50000 --n-out 50000 --out ./mr_out

# AutoDock Vina Molecular Docking + Meeko/RDKit prep + Co-Crystal Redocking RMSD + PyMOL 3D
bioaudit dock --pdb 3ERT --ligand 449459 --cocrystal-resname OHT --chain A --pymol \
  --title "ESR1 (3ERT) + 4-Hydroxytamoxifen" --out ./dock_out
```

### 6. Python API Cookbook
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

### 7. Real Public GEO Cohort Benchmark Notebook (`GSE42568`)
Browse the fully executed, real-data Jupyter Notebook with embedded tables and 300 DPI figures directly on GitHub:
- **[`notebooks/01_real_geo_benchmark_GSE42568.ipynb`](notebooks/01_real_geo_benchmark_GSE42568.ipynb)** — Real Affymetrix `GPL570` breast cancer cohort (`n = 121`: 104 tumors + 17 normal) demonstrating official probe collapse, Gate 0/2 audits, adipocyte/endothelial tissue-composition confounding (`FABP4`/`PECAM1` vs. `EPCAM`/`MKI67`), `ssGSEA` + `ULM` TF activity, 10-lineage TME deconvolution, 4-tier stepwise Cox RFS, and anti-leakage Nested-CV `ER+` vs. `ER-` classification (ROC, Calibration & DCA).

### 8. Zero-Setup Reproducible Docker Container (Python + R Dual-Stack)
```bash
# Build the Python 3.11 + R 4.4.1 (limma + GSVA) reproducible image
docker build -t bioaudit-kit:0.7.0 .

# Verify both Python and R environments inside the container
docker run --rm bioaudit-kit:0.7.0 env-check

# Run full Python + R dual-stack demo and export reports/figures to host
docker run --rm -v "$PWD/demo_out:/work/out" bioaudit-kit:0.7.0 demo --out /work/out --run-r

# Launch the interactive Web Workbench from Docker (bind 0.0.0.0 inside container)
docker run --rm -p 8765:8765 -v "$PWD/workbench:/work/ui" bioaudit-kit:0.7.0 ui --host 0.0.0.0 --port 8765 --workspace /work/ui
```

### 9. Run Automated Tests & Linter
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

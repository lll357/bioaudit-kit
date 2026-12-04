# bioaudit-kit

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

### 4. Run Automated Tests
```bash
pytest -v
```

---

## Example Outputs (Synthetic Public Benchmark)

![Standardized 4-Tier ANCOVA Meta-Analysis](docs/assets/fig1_ancova_meta_forest.png)

![Anti-Leakage Nested-CV ROC, Calibration and DCA](docs/assets/fig4_ml_roc_cal_dca.png)

---

## Dual-Repository Best Practice (Privacy by Design)

To keep unpublished lab targets confidential while maintaining full reproducibility:
1. **Public Engine Repo (`bioaudit-kit`)**: Holds reusable statistical/multi-omics code, R bridges, unit tests, CI, and synthetic/textbook demos only.
2. **Private Study Config Repo (separate private repo)**: Holds study-specific YAML configs, cohort registries, and thin runner scripts pointing to `bioaudit-kit` + local data cache via `BIOAUDIT_CACHE_DIR`.

---

## License

MIT License.

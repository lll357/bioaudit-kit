"""Deterministic synthetic multi-omics oncology benchmark generator for demos & CI tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .pathway import CURATED_ONCOLOGY_GENESETS, CURATED_TF_REGULONS
from .scrna import CURATED_LR_PAIRS
from .tme_drug import IMMUNE_CHECKPOINTS, TME_LINEAGE_SIGNATURES


def generate_paired_response_cohorts(
    n_cohorts: int = 3,
    n_per_cohort: int = 60,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate paired pre-/post-treatment cohorts containing:
    - DRIVER_GENE: genuine on-treatment resistance driver (higher residual in NR, survives M1-M4)
    - BYSTANDER_GENE: stromal/adipose drift bystander (tracks FABP4/PECAM1, collapses after adjustment)
    - MKI67 & PGR: pharmacodynamic positive controls
    """
    rng = np.random.default_rng(seed)
    cohorts: dict[str, pd.DataFrame] = {}

    for c_i in range(n_cohorts):
        cid = f"SYN_COHORT_{c_i + 1}"
        n = n_per_cohort
        is_nr = rng.binomial(1, 0.35, size=n)

        # Latent baseline proliferation & ER status
        esr1_b = rng.normal(9.5, 0.8, size=n)
        mki67_b = rng.normal(7.2 + 0.4 * is_nr, 0.9, size=n)
        pgr_b = rng.normal(8.0 - 0.6 * is_nr, 1.0, size=n)

        # Tumor shrinkage induces stromal/adipose drift (stronger in responders!)
        shrinkage = rng.normal(0.9 - 0.5 * is_nr, 0.45, size=n)
        d_fabp4 = 1.2 * shrinkage + rng.normal(0, 0.35, size=n)
        d_pecam1 = 0.8 * shrinkage + rng.normal(0, 0.25, size=n)
        d_epcam = -0.9 * shrinkage + rng.normal(0, 0.30, size=n)
        d_col1a1 = 0.7 * shrinkage + rng.normal(0, 0.30, size=n)

        # Positive controls
        mki67_a = mki67_b - 1.4 * (1 - is_nr) - 0.2 * is_nr + rng.normal(0, 0.45, size=n)
        pgr_a = pgr_b - 1.5 + rng.normal(0, 0.5, size=n)

        # True Driver: drops in responders, stays elevated in non-responders independently of tissue drift
        drv_b = rng.normal(6.5 + 0.35 * is_nr + 0.25 * (mki67_b - 7.2), 0.75, size=n)
        drv_a = drv_b - 0.85 * (1 - is_nr) + 0.15 * is_nr + rng.normal(0, 0.42, size=n)

        # Confounded Bystander: rises in bulk purely due to adipose/endothelial drift
        bys_b = rng.normal(6.0, 0.8, size=n)
        bys_a = bys_b + 0.55 * d_fabp4 + 0.35 * d_pecam1 - 0.25 * d_epcam + rng.normal(0, 0.35, size=n)

        cohorts[cid] = pd.DataFrame(
            {
                "patient_id": [f"{cid}_P{i:03d}" for i in range(n)],
                "is_NR": is_nr,
                "ESR1_Before": esr1_b,
                "MKI67_Before": mki67_b,
                "MKI67_After": mki67_a,
                "PGR_Before": pgr_b,
                "PGR_After": pgr_a,
                "DRIVER_Before": drv_b,
                "DRIVER_After": drv_a,
                "BYSTANDER_Before": bys_b,
                "BYSTANDER_After": bys_a,
                "d_FABP4": d_fabp4,
                "d_PECAM1": d_pecam1,
                "d_EPCAM": d_epcam,
                "d_COL1A1": d_col1a1,
                "d_DRIVER": drv_a - drv_b,
                "d_BYSTANDER": bys_a - bys_b,
                "d_MKI67": mki67_a - mki67_b,
                "d_PGR": pgr_a - pgr_b,
            }
        )
    return cohorts


def generate_longitudinal_cohort(n_patients: int = 40, seed: int = 42) -> pd.DataFrame:
    """Generate 3-timepoint longitudinal cohort (D0, D14, D90) for LMM testing."""
    rng = np.random.default_rng(seed + 7)
    rows = []
    for i in range(n_patients):
        pid = f"LP_{i:03d}"
        is_nr = int(rng.binomial(1, 0.38))
        re = rng.normal(0, 0.7)
        for t_idx, t_lbl in enumerate(["0_D0", "1_D14", "2_D90"]):
            drv = 6.5 + re - 0.55 * t_idx * (1 - is_nr) + 0.25 * t_idx * is_nr + rng.normal(0, 0.35)
            bys = 6.0 + re + 0.20 * t_idx + rng.normal(0, 0.45)
            rows.append(
                {
                    "patient_id": pid,
                    "timepoint": t_lbl,
                    "is_NR": is_nr,
                    "DRIVER": drv,
                    "BYSTANDER": bys,
                }
            )
    return pd.DataFrame(rows)


def generate_survival_cohort(n_patients: int = 240, seed: int = 42) -> pd.DataFrame:
    """Generate clinical survival cohort with stage, grade, subtype, MKI67, and tissue markers."""
    rng = np.random.default_rng(seed + 13)
    age = rng.normal(58, 11, size=n_patients)
    stage_high = rng.binomial(1, 0.35, size=n_patients)
    lum_b = rng.binomial(1, 0.42, size=n_patients)
    esr1 = rng.normal(9.5 - 0.5 * lum_b, 0.9, size=n_patients)
    mki67 = rng.normal(7.0 + 1.1 * lum_b, 0.85, size=n_patients)
    fabp4 = rng.normal(6.5 - 0.7 * stage_high, 1.0, size=n_patients)
    pecam1 = rng.normal(7.0 - 0.5 * stage_high, 0.8, size=n_patients)
    epcam = rng.normal(9.0 + 0.4 * stage_high, 0.8, size=n_patients)
    ptprc = rng.normal(7.2, 0.9, size=n_patients)

    driver = rng.normal(6.5 + 0.5 * lum_b, 0.9, size=n_patients)
    # Bystander is purely driven by adipose/endothelial content (protective raw HR that vanishes!)
    bystander = 0.7 * fabp4 + 0.5 * pecam1 - 0.4 * lum_b + rng.normal(0, 0.6, size=n_patients)

    # True log-hazard driven by stage, lum_b, MKI67, and DRIVER (not BYSTANDER)
    lin_pred = (
        0.55 * ((driver - driver.mean()) / driver.std())
        + 0.45 * ((mki67 - mki67.mean()) / mki67.std())
        + 0.75 * stage_high
        + 0.40 * lum_b
        - 0.30 * ((fabp4 - fabp4.mean()) / fabp4.std())
    )
    baseline_rate = 0.012 * np.exp(lin_pred)
    raw_time = rng.exponential(1.0 / baseline_rate)
    censor_time = rng.uniform(24.0, 96.0, size=n_patients)
    obs_time = np.minimum(raw_time, censor_time)
    event = (raw_time <= censor_time).astype(int)

    return pd.DataFrame(
        {
            "patient_id": [f"SURV_{i:03d}" for i in range(n_patients)],
            "time_months": np.round(obs_time, 2),
            "event": event,
            "Age": np.round(age, 1),
            "StageHigh": stage_high,
            "LumB": lum_b,
            "ESR1": esr1,
            "MKI67": mki67,
            "FABP4": fabp4,
            "PECAM1": pecam1,
            "EPCAM": epcam,
            "PTPRC": ptprc,
            "DRIVER": driver,
            "BYSTANDER": bystander,
        }
    )


def generate_bulk_omics_and_gdsc(
    n_samples: int = 80,
    n_celllines: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate bulk expression matrix (genes x samples), metadata, and synthetic GDSC panel."""
    rng = np.random.default_rng(seed + 29)
    all_genes = sorted(
        {
            g
            for gs in list(CURATED_ONCOLOGY_GENESETS.values()) + list(TME_LINEAGE_SIGNATURES.values())
            for g in gs
        }
        | {t for _, t, _ in CURATED_TF_REGULONS}
        | set(IMMUNE_CHECKPOINTS)
        | {"DRIVER", "BYSTANDER"}
    )
    # Pad to ~140 genes with neutral background genes
    bg_genes = [f"BG_GENE_{i:03d}" for i in range(45)]
    genes = all_genes + bg_genes
    sample_ids = [f"S_{i:03d}" for i in range(n_samples)]

    is_nr = rng.binomial(1, 0.40, size=n_samples)
    prolif_lat = rng.normal(0.9 * is_nr - 0.4, 0.8, size=n_samples)
    stroma_lat = rng.normal(-0.5 * is_nr + 0.3, 0.8, size=n_samples)
    immune_lat = rng.normal(0.0, 0.9, size=n_samples)

    mat = rng.normal(6.5, 0.65, size=(len(genes), n_samples))
    g2i = {g: i for i, g in enumerate(genes)}

    for g in CURATED_ONCOLOGY_GENESETS["HALLMARK_E2F_TARGETS"] + CURATED_ONCOLOGY_GENESETS["HALLMARK_G2M_CHECKPOINT"]:
        mat[g2i[g]] += 1.2 * prolif_lat
    for g in CURATED_ONCOLOGY_GENESETS["HALLMARK_ESTROGEN_RESPONSE_EARLY"]:
        mat[g2i[g]] -= 0.7 * prolif_lat
    for g in CURATED_ONCOLOGY_GENESETS["HALLMARK_ADIPOGENESIS"] + TME_LINEAGE_SIGNATURES["CAF_Stromal"] + TME_LINEAGE_SIGNATURES["Endothelial"]:
        if g in g2i:
            mat[g2i[g]] += 1.1 * stroma_lat
    for g in CURATED_ONCOLOGY_GENESETS["HALLMARK_INTERFERON_GAMMA"] + TME_LINEAGE_SIGNATURES["CD8_T"]:
        if g in g2i:
            mat[g2i[g]] += 1.1 * immune_lat

    mat[g2i["DRIVER"]] = 6.5 + 1.35 * prolif_lat + 0.4 * is_nr + rng.normal(0, 0.35, size=n_samples)
    mat[g2i["BYSTANDER"]] = 6.2 + 1.3 * stroma_lat + rng.normal(0, 0.35, size=n_samples)

    expr_df = pd.DataFrame(mat, index=genes, columns=sample_ids)
    meta_df = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "response_group": np.where(is_nr == 1, "Resistant", "Sensitive"),
            "is_NR": is_nr,
        }
    )

    # Synthetic GDSC pharmacogenomic training set
    cl_ids = [f"CL_{i:03d}" for i in range(n_celllines)]
    cl_prolif = rng.normal(0, 1.0, size=n_celllines)
    cl_stroma = rng.normal(0, 1.0, size=n_celllines)
    cl_mat = rng.normal(6.5, 0.7, size=(len(genes), n_celllines))
    for g in CURATED_ONCOLOGY_GENESETS["HALLMARK_E2F_TARGETS"]:
        cl_mat[g2i[g]] += 1.2 * cl_prolif
    for g in CURATED_ONCOLOGY_GENESETS["HALLMARK_ADIPOGENESIS"]:
        cl_mat[g2i[g]] += 1.1 * cl_stroma
    cl_mat[g2i["DRIVER"]] = 6.5 + 1.4 * cl_prolif + rng.normal(0, 0.3, size=n_celllines)
    cl_expr = pd.DataFrame(cl_mat, index=genes, columns=cl_ids)

    # Drug IC50: CDC7i/CDK4/6i/Paclitaxel inversely linked to prolif; Tamoxifen positively linked (resistant)
    cl_ic50 = pd.DataFrame(
        {
            "CellCycle_Inhibitor_A": -1.2 * cl_prolif + rng.normal(0, 0.45, size=n_celllines),
            "Paclitaxel": -0.85 * cl_prolif + rng.normal(0, 0.55, size=n_celllines),
            "Endocrine_Agent_B": 0.95 * cl_prolif + rng.normal(0, 0.50, size=n_celllines),
            "Control_Compound_C": rng.normal(0, 0.80, size=n_celllines),
        },
        index=cl_ids,
    )

    return {
        "expr": expr_df,
        "meta": meta_df,
        "gdsc_expr": cl_expr,
        "gdsc_ic50": cl_ic50,
    }


def generate_scrna_dataset(n_cells: int = 320, seed: int = 42) -> dict[str, Any]:
    """Generate synthetic single-cell dataset with donors, 4 cell types, LR signals & CNV block."""
    rng = np.random.default_rng(seed + 53)
    lr_genes = sorted({g for lig, rec, _ in CURATED_LR_PAIRS for g in (lig, rec)})
    chr_genes = [f"CHR1_{i:02d}" for i in range(25)] + [f"CHR8_{i:02d}" for i in range(25)]
    genes = ["DRIVER", "BYSTANDER", "ESR1", "EPCAM", "FABP4", "PECAM1"] + [
        g for g in lr_genes if g not in {"DRIVER", "BYSTANDER", "ESR1", "EPCAM", "FABP4", "PECAM1"}
    ] + chr_genes

    donors = [f"D{i:02d}" for i in range(1, 9)]  # D01-D04 Ctrl (R), D05-D08 Case (NR)
    cts = ["Epithelial_Tumor", "CAF", "Endothelial", "T_cell"]
    cell_ids = [f"CELL_{i:04d}" for i in range(n_cells)]

    donor_arr = np.array([donors[i % len(donors)] for i in range(n_cells)])
    group_arr = np.where(np.isin(donor_arr, donors[4:]), "NR", "R")
    ct_arr = rng.choice(cts, size=n_cells, p=[0.40, 0.20, 0.20, 0.20])

    # Base sparse-like log-expression
    X = np.maximum(0.0, rng.normal(0.35, 0.45, size=(n_cells, len(genes))))
    g2i = {g: i for i, g in enumerate(genes)}

    epi_m = ct_arr == "Epithelial_Tumor"
    caf_m = ct_arr == "CAF"
    endo_m = ct_arr == "Endothelial"
    t_m = ct_arr == "T_cell"
    nr_m = group_arr == "NR"

    # Lineage expression & biological contrasts
    X[epi_m, g2i["EPCAM"]] += rng.normal(2.5, 0.4, size=epi_m.sum())
    X[epi_m, g2i["ESR1"]] += rng.normal(1.8, 0.4, size=epi_m.sum())
    # DRIVER upregulated specifically in NR epithelial tumor cells
    X[epi_m & nr_m, g2i["DRIVER"]] += rng.normal(1.6, 0.35, size=(epi_m & nr_m).sum())
    X[epi_m & (~nr_m), g2i["DRIVER"]] += rng.normal(0.4, 0.30, size=(epi_m & (~nr_m)).sum())
    # BYSTANDER restricted mainly to Endothelial/CAF, NOT altered in cancer cells
    X[endo_m, g2i["BYSTANDER"]] += rng.normal(2.2, 0.4, size=endo_m.sum())
    X[caf_m, g2i["BYSTANDER"]] += rng.normal(1.4, 0.4, size=caf_m.sum())

    # Strong LR axes: CAF COL1A1 -> Epithelial ITGB1; Epithelial VEGFA -> Endothelial KDR
    X[caf_m, g2i["COL1A1"]] += rng.normal(2.6, 0.4, size=caf_m.sum())
    X[epi_m, g2i["ITGB1"]] += rng.normal(2.0, 0.4, size=epi_m.sum())
    X[epi_m, g2i["VEGFA"]] += rng.normal(2.3, 0.4, size=epi_m.sum())
    X[endo_m, g2i["KDR"]] += rng.normal(2.4, 0.4, size=endo_m.sum())
    X[t_m, g2i["CXCR4"]] += rng.normal(2.0, 0.4, size=t_m.sum())
    X[caf_m, g2i["CXCL12"]] += rng.normal(2.1, 0.4, size=caf_m.sum())

    # Chromosome 8 amplification block specifically in Epithelial_Tumor cells
    chr8_idx = [g2i[f"CHR8_{i:02d}"] for i in range(25)]
    X[np.ix_(epi_m, chr8_idx)] += rng.normal(1.4, 0.25, size=(epi_m.sum(), len(chr8_idx)))

    expr_df = pd.DataFrame(X, index=cell_ids, columns=genes)
    meta_df = pd.DataFrame(
        {
            "donor": donor_arr,
            "group": group_arr,
            "celltype": ct_arr,
            "DRIVER": expr_df["DRIVER"].values,
            "BYSTANDER": expr_df["BYSTANDER"].values,
            "ESR1": expr_df["ESR1"].values,
        },
        index=cell_ids,
    )
    gene_chrom_map = {g: g.split("_")[0] for g in chr_genes}
    return {
        "expr_cells": expr_df,
        "meta_cells": meta_df,
        "genomic_order": chr_genes,
        "gene_chrom_map": gene_chrom_map,
    }

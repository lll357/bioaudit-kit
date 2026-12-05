"""Curated multi-omics reference signatures (Hallmarks, TF regulons, LR pairs, TME basis) & SHA256 cache hub."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

EXTENDED_ONCOLOGY_GENESETS: dict[str, list[str]] = {
    "HALLMARK_ESTROGEN_RESPONSE_EARLY": [
        "ESR1", "PGR", "TFF1", "GREB1", "XBP1", "FOXA1", "GATA3", "CA12", "MYB", "AGR2", "SLC7A2", "CCND1",
    ],
    "HALLMARK_ESTROGEN_RESPONSE_LATE": [
        "ESR1", "PGR", "TFF1", "TFF3", "SUSD3", "NRIP1", "IGFBP4", "SERPINA3", "MAPT", "STC2", "SCUBE2", "BCL2",
    ],
    "HALLMARK_E2F_TARGETS": [
        "MKI67", "CDC7", "TOP2A", "CDK1", "CCNB1", "CCNE1", "PCNA", "MCM2", "MCM6", "BIRC5", "RRM2", "TYMS",
    ],
    "HALLMARK_G2M_CHECKPOINT": [
        "CDK1", "CCNB1", "AURKA", "AURKB", "PLK1", "BUB1", "CENPF", "UBE2C", "TPX2", "NUSAP1", "CDC20", "KIF2C",
    ],
    "HALLMARK_MYC_TARGETS_V1": [
        "MYC", "NPM1", "HSPD1", "NCL", "CDK4", "ODC1", "LDHA", "EIF4E", "SRM", "PCNA", "MCM4", "NOP56",
    ],
    "HALLMARK_EMT": [
        "VIM", "ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "FN1", "COL1A1", "COL3A1", "MMP2", "POSTN", "SPARC",
    ],
    "HALLMARK_INTERFERON_GAMMA": [
        "STAT1", "CXCL9", "CXCL10", "IDO1", "HLA-DRA", "IFNG", "GBP1", "IRF1", "TAP1", "B2M", "CD274", "CXCL11",
    ],
    "HALLMARK_INFLAMMATORY_RESPONSE": [
        "IL1B", "IL6", "CXCL8", "CCL2", "CCL5", "PTGS2", "NFKB1", "TNFAIP3", "ICAM1", "TLR2", "CD14", "C3AR1",
    ],
    "HALLMARK_ADIPOGENESIS": [
        "FABP4", "ADIPOQ", "PLIN1", "PPARG", "LPL", "CD36", "LIPE", "CIDEC", "LEP", "ADIPSIN", "GPD1", "DGAT2",
    ],
    "HALLMARK_ANGIOGENESIS": [
        "PECAM1", "CDH5", "VWF", "KDR", "FLT1", "ANGPT2", "ENG", "TIE1", "TEK", "MCAM", "VEGFA", "CLDN5",
    ],
    "HALLMARK_HYPOXIA": [
        "HIF1A", "VEGFA", "LDHA", "SLC2A1", "CA9", "BNIP3", "PDK1", "PGK1", "ENO1", "ALDOA", "ADM", "NDRG1",
    ],
    "HALLMARK_PI3K_AKT_MTOR": [
        "PIK3CA", "AKT1", "MTOR", "RPS6KB1", "EIF4EBP1", "TSC2", "PTEN", "GSK3B", "PDPK1", "RPTOR", "MAPK1", "CDK2",
    ],
    "HALLMARK_DNA_REPAIR": [
        "BRCA1", "BRCA2", "RAD51", "PARP1", "ATM", "ATR", "CHEK1", "CHEK2", "XRCC1", "MSH2", "MLH1", "FANCD2",
    ],
    "HALLMARK_APOPTOSIS": [
        "BAX", "BAK1", "CASP3", "CASP8", "CASP9", "BCL2", "MCL1", "FAS", "TNFRSF10B", "BID", "PMAIP1", "BBC3",
    ],
    "HALLMARK_OXIDATIVE_PHOSPHORYLATION": [
        "NDUFA1", "NDUFB8", "SDHB", "UQCRC2", "COX4I1", "COX5A", "ATP5F1A", "ATP5F1B", "CS", "IDH2", "MDH2", "VDAC1",
    ],
}

EXTENDED_TF_REGULONS: list[tuple[str, str, float]] = [
    ("ESR1", "PGR", 1.0), ("ESR1", "TFF1", 1.0), ("ESR1", "GREB1", 1.0), ("ESR1", "XBP1", 0.8),
    ("ESR1", "FOXA1", 0.7), ("ESR1", "CA12", 0.8), ("ESR1", "VIM", -0.8), ("ESR1", "ZEB1", -0.8),
    ("FOXA1", "ESR1", 0.9), ("FOXA1", "GATA3", 0.9), ("FOXA1", "TFF1", 0.8), ("FOXA1", "AGR2", 0.8),
    ("FOXA1", "MLPH", 0.8), ("FOXA1", "VIM", -0.7),
    ("GATA3", "ESR1", 0.9), ("GATA3", "FOXA1", 0.9), ("GATA3", "XBP1", 0.8), ("GATA3", "CA12", 0.8),
    ("GATA3", "CDH1", 0.7), ("GATA3", "SNAI1", -0.7),
    ("E2F1", "MKI67", 1.0), ("E2F1", "CDC7", 1.0), ("E2F1", "TOP2A", 1.0), ("E2F1", "CDK1", 1.0),
    ("E2F1", "CCNE1", 0.9), ("E2F1", "MCM2", 0.9), ("E2F1", "PCNA", 0.9), ("E2F1", "RRM2", 0.9),
    ("MYC", "NPM1", 1.0), ("MYC", "CDK4", 1.0), ("MYC", "LDHA", 0.9), ("MYC", "ODC1", 1.0),
    ("MYC", "NCL", 0.8), ("MYC", "CDKN1A", -0.8),
    ("TP53", "CDKN1A", 1.0), ("TP53", "BAX", 0.9), ("TP53", "MDM2", 1.0), ("TP53", "GADD45A", 0.9),
    ("TP53", "BBC3", 0.9), ("TP53", "BIRC5", -0.8),
    ("ZEB1", "VIM", 1.0), ("ZEB1", "FN1", 0.9), ("ZEB1", "COL1A1", 0.8), ("ZEB1", "CDH1", -1.0),
    ("ZEB1", "EPCAM", -1.0), ("ZEB1", "ESR1", -0.7),
    ("STAT1", "CXCL9", 1.0), ("STAT1", "CXCL10", 1.0), ("STAT1", "IRF1", 1.0), ("STAT1", "IDO1", 0.9),
    ("STAT1", "HLA-DRA", 0.8), ("STAT1", "GBP1", 0.9), ("STAT1", "CD274", 0.8),
    ("HIF1A", "VEGFA", 1.0), ("HIF1A", "SLC2A1", 1.0), ("HIF1A", "LDHA", 0.9), ("HIF1A", "CA9", 1.0),
    ("HIF1A", "PDK1", 0.9), ("HIF1A", "BNIP3", 0.8),
    ("PPARG", "FABP4", 1.0), ("PPARG", "ADIPOQ", 1.0), ("PPARG", "PLIN1", 1.0), ("PPARG", "LPL", 0.9),
    ("PPARG", "CD36", 0.9), ("PPARG", "LIPE", 0.8),
]

EXTENDED_LR_PAIRS: list[tuple[str, str, str]] = [
    ("COL1A1", "ITGB1", "COLLAGEN"), ("COL1A2", "ITGB1", "COLLAGEN"), ("COL3A1", "DDR1", "COLLAGEN"),
    ("FN1", "ITGB1", "FN1"), ("FN1", "CD44", "FN1"), ("SPP1", "CD44", "SPP1"),
    ("VEGFA", "KDR", "VEGF"), ("VEGFA", "FLT1", "VEGF"), ("ANGPT2", "TEK", "ANGPT"),
    ("CXCL12", "CXCR4", "CXCL"), ("CXCL9", "CXCR3", "CXCL"), ("CXCL10", "CXCR3", "CXCL"),
    ("CCL5", "CCR5", "CCL"), ("CCL2", "CCR2", "CCL"),
    ("TGFB1", "TGFBR1", "TGFb"), ("TGFB1", "TGFBR2", "TGFb"),
    ("CD274", "PDCD1", "PD-L1"), ("CD86", "CTLA4", "CD86"), ("LGALS9", "HAVCR2", "GALECTIN"),
    ("ADIPOQ", "ADIPOR1", "ADIPONECTIN"), ("LEP", "LEPR", "LEPTIN"),
    ("MDK", "NCL", "MK"), ("MIF", "CD74", "MIF"), ("IGF1", "IGF1R", "IGF"), ("AREG", "EGFR", "EGF"),
]


def build_default_tme_signature_matrix() -> pd.DataFrame:
    """Build a canonical non-negative linear-scale signature basis matrix (genes x 10 cell types) for NNLS/SVR deconvolution."""
    lineage_markers: dict[str, list[str]] = {
        "CD8_T": ["CD8A", "CD8B", "GZMA", "GZMB", "PRF1", "NKG7"],
        "Treg": ["FOXP3", "IL2RA", "CTLA4", "TIGIT", "IKZF2"],
        "NK_cell": ["GNLY", "KLRD1", "KLRK1", "NCAM1", "NCR1"],
        "B_cell": ["MS4A1", "CD79A", "CD79B", "CD19", "BANK1"],
        "Macrophage_M1": ["CD80", "CD86", "NOS2", "CXCL9", "CXCL10", "IL1B"],
        "Macrophage_M2": ["CD163", "MRC1", "MSR1", "TGFB1", "IL10", "ARG1"],
        "CAF_Stromal": ["COL1A1", "COL1A2", "COL3A1", "FAP", "ACTA2", "PDGFRB", "LUM", "DCN"],
        "Endothelial": ["PECAM1", "CDH5", "VWF", "KDR", "ENG", "CLDN5"],
        "Adipocyte": ["FABP4", "ADIPOQ", "PLIN1", "LPL", "PPARG", "CIDEC"],
        "Epithelial_Tumor": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "ESR1"],
    }
    celltypes = list(lineage_markers.keys())
    all_genes = sorted({g for gl in lineage_markers.values() for g in gl})
    mat = np.full((len(all_genes), len(celltypes)), 1.0, dtype=float)
    g2i = {g: i for i, g in enumerate(all_genes)}
    for c_i, ct in enumerate(celltypes):
        for g in lineage_markers[ct]:
            mat[g2i[g], c_i] = 100.0
    return pd.DataFrame(mat, index=all_genes, columns=celltypes)


def get_cache_dir(subdir: str = "", custom_dir: str | Path | None = None) -> Path:
    """Return writable bioaudit cache directory honoring `BIOAUDIT_CACHE_DIR`."""
    root = (
        Path(custom_dir)
        if custom_dir is not None
        else Path(os.environ.get("BIOAUDIT_CACHE_DIR", Path.home() / ".cache" / "bioaudit"))
    )
    target = root / subdir if subdir else root
    target.mkdir(parents=True, exist_ok=True)
    return target


def cached_download(
    url: str,
    filename: str,
    subdir: str = "references",
    cache_dir: str | Path | None = None,
    expected_sha256: str | None = None,
    timeout: int = 60,
) -> Path:
    """Atomically download and cache a reference file with optional SHA256 integrity verification."""
    dest_dir = get_cache_dir(subdir=subdir, custom_dir=cache_dir)
    dest = dest_dir / filename
    if not dest.exists() or dest.stat().st_size == 0:
        tmp = dest_dir / f".{filename}.part"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bioaudit-kit/0.5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                tmp.write_bytes(resp.read())
            tmp.replace(dest)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    if expected_sha256 is not None:
        h = hashlib.sha256(dest.read_bytes()).hexdigest()
        if h.lower() != expected_sha256.lower():
            dest.unlink(missing_ok=True)
            raise ValueError(f"SHA256 mismatch for {filename}: expected {expected_sha256}, got {h}")
    return dest

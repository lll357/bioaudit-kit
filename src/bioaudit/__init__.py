"""bioaudit-kit: Reviewer-grade reproducible Python + R multi-omics audit engine."""

__version__ = "0.7.0"

from .clinical_stats import (
    audit_batch_pca_association,
    audit_km_logrank,
    audit_longitudinal_lmm,
    audit_loo_sensitivity,
    audit_paired_confounders,
    audit_response_ancova_ladder,
    audit_rmst_difference,
    audit_stepwise_cox,
    hedges_g_paired,
    hedges_g_unpaired,
    random_effects_meta,
)
from .gates import (
    assign_four_tier_verdict,
    audit_matrix_scale,
    audit_metadata_columns,
    audit_positive_controls,
    block_duplicate_cohorts,
)
from .geo_io import (
    collapse_probes_to_genes,
    fetch_gpl_annotation,
    parse_geo_series_matrix,
    parse_gpl_annotation,
)
from .mendelian import (
    harmonize_mr_instruments,
    harmonize_two_sample_gwas,
    mr_presso_outlier_test,
    run_two_sample_mr,
    steiger_directionality_test,
)
from .meta_geo import run_multi_geo_meta
from .ml_benchmark import delong_roc_ci, delong_roc_test
from .provenance import ProvenanceTracker
from .reporting import build_executive_briefing, build_html_audit_dashboard
from .tcga_io import (
    fetch_tcga_pancancer_clinical,
    fetch_tcga_pancancer_genes,
    run_tcga_pancancer_audit,
)
from .tme_drug import deconvolve_bulk_tme
from .web_ui import BioAuditWorkbench, create_workbench_server, launch_workbench

__all__ = [
    "__version__",
    "ProvenanceTracker",
    "audit_metadata_columns",
    "audit_matrix_scale",
    "block_duplicate_cohorts",
    "audit_positive_controls",
    "assign_four_tier_verdict",
    "hedges_g_paired",
    "hedges_g_unpaired",
    "audit_paired_confounders",
    "audit_loo_sensitivity",
    "audit_response_ancova_ladder",
    "audit_longitudinal_lmm",
    "random_effects_meta",
    "audit_stepwise_cox",
    "audit_km_logrank",
    "audit_rmst_difference",
    "audit_batch_pca_association",
    "parse_geo_series_matrix",
    "parse_gpl_annotation",
    "fetch_gpl_annotation",
    "collapse_probes_to_genes",
    "deconvolve_bulk_tme",
    "harmonize_mr_instruments",
    "harmonize_two_sample_gwas",
    "run_two_sample_mr",
    "steiger_directionality_test",
    "mr_presso_outlier_test",
    "delong_roc_ci",
    "delong_roc_test",
    "run_multi_geo_meta",
    "fetch_tcga_pancancer_clinical",
    "fetch_tcga_pancancer_genes",
    "run_tcga_pancancer_audit",
    "build_executive_briefing",
    "build_html_audit_dashboard",
    "BioAuditWorkbench",
    "create_workbench_server",
    "launch_workbench",
]

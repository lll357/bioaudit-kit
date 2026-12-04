"""bioaudit-kit: Reviewer-grade reproducible Python + R multi-omics audit engine."""

from .provenance import ProvenanceTracker
from .gates import (
    audit_metadata_columns,
    audit_matrix_scale,
    block_duplicate_cohorts,
    audit_positive_controls,
    assign_four_tier_verdict,
)
from .clinical_stats import (
    hedges_g_paired,
    hedges_g_unpaired,
    audit_paired_confounders,
    audit_loo_sensitivity,
    audit_response_ancova_ladder,
    audit_longitudinal_lmm,
    random_effects_meta,
    audit_stepwise_cox,
    audit_km_logrank,
)

__version__ = "0.1.0"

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
]

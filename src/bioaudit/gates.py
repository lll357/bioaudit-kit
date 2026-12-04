"""Hard audit gates (Gates 0-3 and Gate 6) enforcing senior bioinformatician rigor."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


KNOWN_COHORT_OVERLAPS: dict[str, set[str]] = {
    "GSE126870": {"GSE105777"},
    "GSE105777": {"GSE126870"},
    "GSE5462": {"GSE20181"},
    "GSE20181": {"GSE5462"},
}


def audit_metadata_columns(df: pd.DataFrame, exact_cols: list[str]) -> dict[str, dict[Any, int]]:
    """Gate 0: Verify exact presence of whitelisted clinical columns (blocks fuzzy matching)."""
    missing = [c for c in exact_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Gate 0 HARD STOP — missing exact metadata columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )
    summary: dict[str, dict[Any, int]] = {}
    for col in exact_cols:
        vc = df[col].value_counts(dropna=False).head(12)
        summary[col] = {str(k): int(v) for k, v in vc.items()}
    return summary


def block_duplicate_cohorts(
    cohort_ids: list[str],
    custom_overlaps: dict[str, set[str]] | None = None,
    sample_id_map: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Gate 1: Detect exact duplicates, known reanalysis mirrors, and shared sample IDs."""
    overlap_db = {k: set(v) for k, v in KNOWN_COHORT_OVERLAPS.items()}
    if custom_overlaps:
        for k, v in custom_overlaps.items():
            overlap_db.setdefault(k, set()).update(v)

    seen: set[str] = set()
    conflicts: list[dict[str, Any]] = []
    for cid in cohort_ids:
        if cid in seen:
            conflicts.append({"type": "exact_duplicate", "cohort_a": cid, "cohort_b": cid})
        for prev in seen:
            if prev in overlap_db.get(cid, set()) or cid in overlap_db.get(prev, set()):
                conflicts.append(
                    {"type": "known_reanalysis_overlap", "cohort_a": prev, "cohort_b": cid}
                )
        seen.add(cid)

    if sample_id_map:
        keys = list(sample_id_map.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                shared = sample_id_map[keys[i]].intersection(sample_id_map[keys[j]])
                if shared:
                    conflicts.append(
                        {
                            "type": "shared_sample_ids",
                            "cohort_a": keys[i],
                            "cohort_b": keys[j],
                            "n_shared": len(shared),
                            "examples": sorted(list(shared))[:5],
                        }
                    )

    return {
        "passed": len(conflicts) == 0,
        "n_cohorts": len(cohort_ids),
        "conflicts": conflicts,
    }


def audit_matrix_scale(values: np.ndarray | pd.DataFrame) -> dict[str, Any]:
    """Gate 2: Diagnose expression matrix scale without mutating input data."""
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"status": "hard_stop_empty_matrix", "n_finite": 0}
    vmin = float(np.min(arr))
    vmed = float(np.median(arr))
    vmax = float(np.max(arr))
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))

    if vmax > 50.0 and vmin >= 0.0:
        status = "linear_needs_log2"
    elif vmin < -1.0 and abs(vmed) < 1.5 and vmax < 15.0:
        status = "two_channel_log2_ratio"
    elif vmin <= -1.0:
        status = "hard_stop_neg_values"
    elif iqr > 6.0:
        status = "hard_stop_scale_mismatch"
    else:
        status = "already_log2"

    return {
        "status": status,
        "hard_stop": status.startswith("hard_stop"),
        "n_finite": int(arr.size),
        "min": vmin,
        "median": vmed,
        "iqr": iqr,
        "max": vmax,
    }


def audit_positive_controls(
    control_effects: dict[str, dict[str, float]],
    expected_directions: dict[str, int],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Gate 3: Verify pharmacodynamic positive controls moved in the expected direction.

    Parameters
    ----------
    control_effects : dict
        Mapping gene -> {"effect": float, "p_val": float}.
    expected_directions : dict
        Mapping gene -> +1 (expected increase) or -1 (expected decrease).
    """
    details: dict[str, dict[str, Any]] = {}
    n_checked = 0
    n_passed = 0
    for gene, expected_sign in expected_directions.items():
        if gene not in control_effects:
            details[gene] = {"status": "missing", "passed": False}
            continue
        n_checked += 1
        eff = float(control_effects[gene]["effect"])
        pval = float(control_effects[gene]["p_val"])
        same_dir = (eff * expected_sign) > 0
        sig = np.isfinite(pval) and pval < alpha
        ok = bool(same_dir and sig)
        if ok:
            n_passed += 1
        details[gene] = {
            "effect": eff,
            "p_val": pval,
            "expected_sign": int(expected_sign),
            "direction_match": same_dir,
            "significant": sig,
            "passed": ok,
        }
    return {
        "passed": n_checked > 0 and n_passed == n_checked,
        "n_checked": n_checked,
        "n_passed": n_passed,
        "details": details,
    }


def assign_four_tier_verdict(
    expected_direction: int,
    raw_effect: float,
    raw_p: float,
    adjusted_effect: float,
    adjusted_p: float,
    tissue_r2: float | None = None,
    cancer_cell_supported: bool = True,
    context_stratum_sig: bool = False,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Gate 6: Assign an honest, non-confirmation-biased 4-tier verdict."""
    raw_same = (raw_effect * expected_direction) > 0
    adj_same = (adjusted_effect * expected_direction) > 0
    raw_sig = np.isfinite(raw_p) and raw_p < alpha
    adj_sig = np.isfinite(adjusted_p) and adjusted_p < alpha

    if adj_sig and not adj_same:
        tier = "Tier 4 (Contradicted)"
        rationale = "Adjusted clinical/biological direction significantly opposes the hypothesis."
    elif adj_sig and adj_same and cancer_cell_supported:
        tier = "Tier 1 (Independent Driver)"
        rationale = "Directionally consistent signal survives confounder adjustment with cancer-cell support."
    elif context_stratum_sig and cancer_cell_supported:
        tier = "Tier 2 (Context-Specific / Druggable Target)"
        rationale = "Attenuated in broad bulk analysis but supported in a defined biological/clinical stratum and cancer cells."
    elif raw_sig and not adj_sig:
        tier = "Tier 3 (Confounded Bystander)"
        r2_note = f" (tissue-composition R²={tissue_r2:.2f})" if tissue_r2 is not None and np.isfinite(tissue_r2) else ""
        rationale = f"Raw signal collapses after confounder/tissue adjustment{r2_note}."
    elif raw_sig and not raw_same:
        tier = "Tier 4 (Contradicted)"
        rationale = "Raw effect significantly opposes the hypothesized direction."
    else:
        tier = "Tier 3 (Null / Unconfirmed)"
        rationale = "No reproducible effect detected across raw or confounder-adjusted models."

    return {
        "tier": tier,
        "rationale": rationale,
        "raw_effect": float(raw_effect),
        "raw_p": float(raw_p),
        "adjusted_effect": float(adjusted_effect),
        "adjusted_p": float(adjusted_p),
        "tissue_r2": float(tissue_r2) if tissue_r2 is not None and np.isfinite(tissue_r2) else None,
        "cancer_cell_supported": bool(cancer_cell_supported),
    }

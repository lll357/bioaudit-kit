"""Unit tests for Mendelian Randomization, Multi-Omics Intersections, and Molecular Docking."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bioaudit.docking import (
    plot_docking_2d_and_summary,
    profile_binding_interactions,
    split_pdb_receptor_and_ligand,
)
from bioaudit.intersections import (
    compute_set_intersections,
    plot_sankey_three_layer,
    plot_upset_publication,
    plot_venn_publication,
)
from bioaudit.mendelian import (
    generate_synthetic_mr_instruments,
    harmonize_mr_instruments,
    plot_mr_four_panel,
    run_two_sample_mr,
)


def test_two_sample_mr_pipeline_and_plot(tmp_path: Path):
    raw = generate_synthetic_mr_instruments(n_snps=24, causal_beta=0.38, seed=42)
    # Inject 1 weak SNP (F < 10) and 1 ambiguous palindromic SNP to verify QC gates
    extra = pd.DataFrame(
        [
            {"snp": "rs_weak", "effect_allele": "A", "other_allele": "G", "eaf": 0.25, "beta_exp": 0.02, "se_exp": 0.05, "beta_out": 0.01, "se_out": 0.03},
            {"snp": "rs_palin", "effect_allele": "A", "other_allele": "T", "eaf": 0.50, "beta_exp": 0.25, "se_exp": 0.03, "beta_out": 0.10, "se_out": 0.03},
        ]
    )
    harm, qc = harmonize_mr_instruments(pd.concat([raw, extra], ignore_index=True))
    assert qc["n_weak_f_dropped"] == 1
    assert qc["n_palindromic_dropped"] == 1
    assert qc["n_retained"] == 24

    res = run_two_sample_mr(harm, n_boot=150, seed=42)
    ivw = res["methods"].set_index("method").loc["IVW (Multiplicative RE)"]
    assert ivw["beta"] > 0.20
    assert ivw["p_val"] < 1e-4
    assert res["pleiotropy"]["pleiotropy_flag"] is False
    assert len(res["loo"]) == 24

    fig = plot_mr_four_panel(res, "Exposure_X", "Outcome_Y", tmp_path / "mr_4panel.png")
    assert fig.exists() and fig.stat().st_size > 20_000


def test_intersections_upset_sankey_and_venn(tmp_path: Path):
    sets = {
        "Set_A": [f"G{i}" for i in range(1, 50)],
        "Set_B": [f"G{i}" for i in range(1, 35)] + [f"B{i}" for i in range(1, 15)],
        "Set_C": [f"G{i}" for i in range(1, 20)] + [f"C{i}" for i in range(1, 15)],
        "Set_D": [f"G{i}" for i in range(1, 12)] + [f"D{i}" for i in range(1, 10)],
    }
    ov = compute_set_intersections(sets)
    assert len(ov["core_all_shared"]) == 11
    assert not ov["pairwise_overlap"].empty

    f_up = plot_upset_publication(sets, tmp_path / "upset.png")
    f_vn = plot_venn_publication({k: sets[k] for k in ("Set_A", "Set_B", "Set_C")}, tmp_path / "venn.png")
    assert f_up.exists() and f_up.stat().st_size > 15_000
    assert f_vn.exists() and f_vn.stat().st_size > 10_000

    sk_df = pd.DataFrame(
        [
            ("ESR1", "Estrogen", "Fulvestrant", 5.0),
            ("MKI67", "CellCycle", "CDK4/6i", 4.0),
            ("TOP2A", "CellCycle", "Paclitaxel", 3.5),
            ("PGR", "Estrogen", "Letrozole", 3.0),
        ],
        columns=["Gene", "Pathway", "Drug", "Weight"],
    )
    f_sk = plot_sankey_three_layer(sk_df, "Gene", "Pathway", "Drug", "Weight", tmp_path / "sankey.png")
    assert f_sk.exists() and f_sk.stat().st_size > 15_000


def test_docking_pdb_split_interaction_profiling_and_2d_plot(tmp_path: Path):
    mini_pdb = tmp_path / "mini_complex.pdb"
    mini_pdb.write_text(
        "\n".join(
            [
                "ATOM      1  OE2 GLU A 353      10.000  10.000  10.000  1.00 20.00           O",
                "ATOM      2  NH2 ARG A 394      14.500  10.000  10.000  1.00 20.00           N",
                "ATOM      3  CB  LEU A 387      12.000  13.400  10.000  1.00 20.00           C",
                "HETATM    4  O1  OHT A 600      12.700  10.000  10.000  1.00 20.00           O",
                "HETATM    5  C1  OHT A 600      12.000  10.000  10.000  1.00 20.00           C",
                "END",
            ]
        ),
        encoding="utf-8",
    )
    sp = split_pdb_receptor_and_ligand(mini_pdb, ligand_resname="OHT", chain_id="A", out_dir=tmp_path / "split")
    assert sp["n_protein_atoms"] == 3
    assert sp["n_ligand_atoms"] == 2
    assert sp["box_center"] is not None

    inter = profile_binding_interactions(sp["receptor_pdb"], sp["cocrystal_ligand_pdb"])
    assert "Hydrogen_Bond" in set(inter["interaction"])
    assert "Hydrophobic" in set(inter["interaction"])

    mock_dock = {
        "best_affinity_kcal_mol": -9.85,
        "poses": pd.DataFrame(
            [
                {"mode": 1, "affinity_kcal_mol": -9.85, "rmsd_lb": 0.0, "rmsd_ub": 0.0},
                {"mode": 2, "affinity_kcal_mol": -8.70, "rmsd_lb": 2.1, "rmsd_ub": 4.5},
            ]
        ),
    }
    fig = plot_docking_2d_and_summary(mock_dock, inter, "Mini Complex Test", tmp_path / "dock_2d.png")
    assert fig.exists() and fig.stat().st_size > 15_000

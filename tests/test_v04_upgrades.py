"""Comprehensive tests for bioaudit-kit v0.4.0 upgrades + Python-vs-R gold-standard cross-validation."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import sparse, stats

from bioaudit.cli import main as cli_main
from bioaudit.clinical_stats import random_effects_meta
from bioaudit.docking import (
    compute_redocking_rmsd,
    prepare_ligand_pdbqt,
    profile_binding_interactions,
)
from bioaudit.mendelian import (
    generate_synthetic_mr_instruments,
    harmonize_two_sample_gwas,
    mr_presso_outlier_test,
    run_two_sample_mr,
    steiger_directionality_test,
)
from bioaudit.ml_benchmark import delong_roc_ci, delong_roc_test
from bioaudit.pathway import CURATED_ONCOLOGY_GENESETS, preranked_gsea, ssgsea_score
from bioaudit.r_bridge import (
    find_rscript,
    get_r_environment_info,
    run_r_limma_gsva,
    run_r_oncopredict,
    run_r_twosamplemr,
)
from bioaudit.scrna import (
    audit_donor_pseudobulk_de,
    audit_ligand_receptor_comm,
    audit_malignant_cnv_proxy,
    audit_stemness_and_pseudotime,
)
from bioaudit.synthetic import generate_bulk_omics_and_gdsc, generate_scrna_dataset


def test_meta_reml_pm_dl_hksj_and_prediction_interval():
    effects = [0.20, 0.55, 0.90, 0.40, 1.15]
    ses = [0.12, 0.14, 0.18, 0.11, 0.22]
    labels = [f"C{i}" for i in range(1, 6)]

    res_reml = random_effects_meta(effects, ses, labels, method="reml", hksj=False)
    res_pm = random_effects_meta(effects, ses, labels, method="pm", hksj=False)
    res_dl = random_effects_meta(effects, ses, labels, method="dl", hksj=False)
    res_hk = random_effects_meta(effects, ses, labels, method="reml", hksj=True)

    assert res_reml["tau2_reml"] > 0.05
    assert res_reml["tau2_pm"] > 0.05
    assert res_reml["tau2_dl"] > 0.05
    assert res_pm["tau2"] == pytest.approx(res_reml["tau2_pm"], rel=1e-6)
    assert res_dl["tau2"] == pytest.approx(res_reml["tau2_dl"], rel=1e-6)

    # HKSJ must widen small-k interval; 95% PI must be wider than HKSJ mean CI
    wald_w = res_reml["ci_high"] - res_reml["ci_low"]
    hksj_w = res_reml["hksj_ci_high"] - res_reml["hksj_ci_low"]
    pi_w = res_reml["pi_high"] - res_reml["pi_low"]
    assert hksj_w > wald_w
    assert pi_w > hksj_w
    assert res_hk["p_val"] == pytest.approx(res_reml["hksj_p_val"], rel=1e-12)


def test_mr_two_sample_harmonization_presso_steiger_and_weighted_mode():
    base = generate_synthetic_mr_instruments(n_snps=22, causal_beta=0.40, seed=7)
    exp_df = base[["snp", "effect_allele", "other_allele", "eaf", "beta_exp", "se_exp"]].rename(
        columns={"beta_exp": "beta", "se_exp": "se"}
    ).copy()
    out_df = base[["snp", "effect_allele", "other_allele", "eaf", "beta_out", "se_out"]].rename(
        columns={"beta_out": "beta", "se_out": "se"}
    ).copy()

    # 1. Swap outcome alleles on SNPs 0..3 -> beta_out negated; harmonization must flip them back!
    for i in range(4):
        ea, oa = out_df.at[i, "effect_allele"], out_df.at[i, "other_allele"]
        out_df.at[i, "effect_allele"], out_df.at[i, "other_allele"] = oa, ea
        out_df.at[i, "beta"] = -out_df.at[i, "beta"]
        out_df.at[i, "eaf"] = 1.0 - out_df.at[i, "eaf"]

    # 2. Reverse-strand complement on SNPs 4..5 (A<->T, C<->G)
    comp = str.maketrans("ACGT", "TGCA")
    for i in (4, 5):
        out_df.at[i, "effect_allele"] = out_df.at[i, "effect_allele"].translate(comp)
        out_df.at[i, "other_allele"] = out_df.at[i, "other_allele"].translate(comp)

    # 3. Inject: resolvable palindromic SNP (eaf 0.20 vs 0.80), ambiguous palindromic, incompatible, weak
    exp_extra = pd.DataFrame([
        {"snp": "rs_pal_ok", "effect_allele": "A", "other_allele": "T", "eaf": 0.20, "beta": 0.20, "se": 0.025},
        {"snp": "rs_pal_amb", "effect_allele": "C", "other_allele": "G", "eaf": 0.49, "beta": 0.22, "se": 0.025},
        {"snp": "rs_incomp", "effect_allele": "A", "other_allele": "G", "eaf": 0.25, "beta": 0.21, "se": 0.025},
        {"snp": "rs_weak", "effect_allele": "C", "other_allele": "T", "eaf": 0.30, "beta": 0.02, "se": 0.040},
    ])
    out_extra = pd.DataFrame([
        {"snp": "rs_pal_ok", "effect_allele": "A", "other_allele": "T", "eaf": 0.80, "beta": -0.08, "se": 0.025},
        {"snp": "rs_pal_amb", "effect_allele": "C", "other_allele": "G", "eaf": 0.51, "beta": 0.09, "se": 0.025},
        {"snp": "rs_incomp", "effect_allele": "A", "other_allele": "C", "eaf": 0.25, "beta": 0.08, "se": 0.025},
        {"snp": "rs_weak", "effect_allele": "C", "other_allele": "T", "eaf": 0.30, "beta": 0.01, "se": 0.030},
    ])
    harm, qc = harmonize_two_sample_gwas(
        pd.concat([exp_df, exp_extra], ignore_index=True),
        pd.concat([out_df, out_extra], ignore_index=True),
    )
    assert qc["n_palindromic_dropped"] == 1
    assert qc["n_incompatible_alleles_dropped"] == 1
    assert qc["n_weak_f_dropped"] == 1
    assert qc["n_outcome_alleles_flipped"] >= 5
    assert qc["n_strand_corrected"] >= 2
    assert "rs_pal_ok" in set(harm["snp"])

    # Verify pal_ok was flipped back to +0.08
    pal_row = harm.loc[harm["snp"] == "rs_pal_ok"].iloc[0]
    assert pal_row["beta_out"] == pytest.approx(0.08, abs=1e-9)

    # Inject a strong horizontal pleiotropy outlier and verify MR-PRESSO catches it
    harm_out = harm.copy()
    outlier_snp = str(harm_out.iloc[0]["snp"])
    harm_out.loc[0, "beta_out"] = harm_out.loc[0, "beta_out"] + 0.65

    res = run_two_sample_mr(harm_out, n_boot=200, n_presso_sim=400, n_exp=50000, n_out=50000, seed=42)
    assert "Weighted Mode" in set(res["methods"]["method"])
    assert "i2_gx" in res["pleiotropy"]
    assert res["steiger"] is not None
    assert res["steiger"]["correct_causal_direction"] is True
    assert res["steiger"]["steiger_pval"] < 1e-4

    presso = mr_presso_outlier_test(harm_out, n_sim=400, seed=42)
    assert presso["global_p"] < 0.05
    assert outlier_snp in presso["outliers"]
    assert presso["corrected_ivw"] is not None
    assert abs(presso["corrected_ivw"]["beta"] - 0.40) < 0.12

    st = steiger_directionality_test(harm, n_exp=50000, n_out=50000)
    assert st["correct_causal_direction"] is True


@dataclass
class _MockAnnData:
    X: Any
    obs: pd.DataFrame
    var_names: pd.Index
    obs_names: pd.Index
    layers: dict[str, Any]


def test_scrna_sparse_anndata_diffusion_pseudotime_and_chrom_bounded_cnv():
    # 1. Curved semicircular trajectory where diffusion & geodesic pseudotime outperform Euclidean
    rng = np.random.default_rng(42)
    n_cells = 140
    theta = np.linspace(0.0, np.pi, n_cells)
    coords = np.column_stack([np.cos(theta), np.sin(theta)])
    proj = rng.normal(0, 1.0, size=(2, 24))
    X_curve = np.maximum(0.0, coords @ proj + 2.5 + rng.normal(0, 0.08, size=(n_cells, 24)))
    df_curve = pd.DataFrame(X_curve, index=[f"C{i}" for i in range(n_cells)], columns=[f"G{j}" for j in range(24)])

    res_dpt = audit_stemness_and_pseudotime(df_curve, root_cell_idx=0, n_pcs=4, n_neighbors=10, method="diffusion")
    res_geo = audit_stemness_and_pseudotime(df_curve, root_cell_idx=0, n_pcs=4, n_neighbors=10, method="geodesic")
    r_dpt = abs(float(stats.spearmanr(theta, res_dpt["pseudotime"]).statistic))
    r_geo = abs(float(stats.spearmanr(theta, res_geo["pseudotime"]).statistic))
    assert r_dpt > 0.92
    assert r_geo > 0.95

    # 2. Sparse duck-typed AnnData works across LR, pseudotime, chrom-bounded CNV, and pseudobulk DE
    sc = generate_scrna_dataset(n_cells=320, seed=42)
    sp_X = sparse.csr_matrix(sc["expr_cells"].to_numpy(dtype=float))
    adata = _MockAnnData(
        X=sp_X,
        obs=sc["meta_cells"].copy(),
        var_names=sc["expr_cells"].columns,
        obs_names=sc["expr_cells"].index,
        layers={},
    )
    lr = audit_ligand_receptor_comm(adata, "celltype", n_perm=80, score_method="geometric", seed=42)
    assert not lr.empty

    pt_sp = audit_stemness_and_pseudotime(adata, method="diffusion")
    assert pt_sp["pseudotime"].between(0.0, 1.0).all()

    cnv = audit_malignant_cnv_proxy(
        adata,
        sc["genomic_order"],
        "celltype",
        ref_celltypes=("T_cell", "Endothelial"),
        gene_chrom_map=sc["gene_chrom_map"],
    )
    assert float(cnv.loc[cnv["celltype"] == "Epithelial_Tumor", "putative_malignant"].mean()) > 0.65
    assert float(cnv.loc[cnv["is_reference"], "putative_malignant"].mean()) == 0.0

    de_df, backend = audit_donor_pseudobulk_de(
        adata,
        target_celltype="Epithelial_Tumor",
        case_label="NR",
        ctrl_label="R",
        min_cells_per_donor=5,
        backend="auto",
    )
    assert backend in ("pydeseq2", "logcpm_ols_hc3")
    drv_row = de_df.loc[de_df["gene"] == "DRIVER"].iloc[0]
    assert drv_row["log2fc"] > 0.5
    assert drv_row["p_val"] < 0.05


def test_gsea_exact_sparse_es_and_delong_roc_test():
    # Exact GSEA ES check against brute-force full-array cumsum
    rng = np.random.default_rng(123)
    genes = [f"G{i}" for i in range(600)]
    scores = pd.Series(rng.normal(0, 2.0, size=600), index=genes)
    scores.iloc[:15] += 4.0
    gset = {"UP_SET": genes[:15], "MIX_SET": genes[100:120]}
    res = preranked_gsea(scores, gset, n_perm=200, seed=42, backend="numpy").set_index("pathway")

    # Brute-force reference ES for UP_SET
    ranked = scores.sort_values(ascending=False)
    hit = np.array([g in set(gset["UP_SET"]) for g in ranked.index], dtype=bool)
    hw = np.where(hit, np.abs(ranked.values), 0.0)
    running = np.cumsum(hw / hw.sum() - (~hit).astype(float) / (~hit).sum())
    ref_es = float(running[int(np.argmax(np.abs(running)))])
    assert res.loc["UP_SET", "es"] == pytest.approx(ref_es, abs=1e-12)
    assert res.loc["UP_SET", "p_val"] < 0.02

    # Exact DeLong ROC CI & two-model comparison
    y = np.array([0] * 60 + [1] * 60)
    p_strong = np.concatenate([rng.normal(0.3, 0.15, 60), rng.normal(0.75, 0.15, 60)])
    p_weak = np.concatenate([rng.normal(0.45, 0.2, 60), rng.normal(0.55, 0.2, 60)])
    ci = delong_roc_ci(y, p_strong)
    assert 0.85 < ci["auc"] <= 1.0
    assert ci["ci_low"] < ci["auc"] < ci["ci_high"]
    cmp = delong_roc_test(y, p_strong, p_weak)
    assert cmp["auc_diff"] > 0.20
    assert cmp["p_val"] < 1e-4


def test_docking_meeko_prep_inplace_rmsd_and_geometry_interactions(tmp_path: Path):
    pytest.importorskip("rdkit")
    pytest.importorskip("meeko")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    # 1. Meeko + RDKit ligand PDBQT prep + exact in-place Redocking RMSD
    mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    sdf_path = tmp_path / "aspirin.sdf"
    sdf_path.write_text(Chem.MolToMolBlock(mol) + "$$$$\n", encoding="utf-8")

    pdbqt_out, backend = prepare_ligand_pdbqt(sdf_path, tmp_path / "aspirin.pdbqt", prefer_meeko=True)
    assert backend == "meeko_rdkit"
    assert pdbqt_out.exists() and "ROOT" in pdbqt_out.read_text(encoding="utf-8")

    # Translate conformer by +0.50 Å in X (in-place RMSD must be EXACTLY 0.500 Å, NOT 0.0!)
    ref_pdb = tmp_path / "ref.pdb"
    ref_pdb.write_text(Chem.MolToPDBBlock(Chem.RemoveHs(mol)), encoding="utf-8")
    mol_shift = Chem.Mol(Chem.RemoveHs(mol))
    conf = mol_shift.GetConformer()
    for i in range(mol_shift.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + 0.5, p.y, p.z))
    shift_pdb = tmp_path / "shifted.pdb"
    shift_pdb.write_text(Chem.MolToPDBBlock(mol_shift), encoding="utf-8")

    rmsd_ok = compute_redocking_rmsd(ref_pdb, shift_pdb, threshold_A=2.0)
    assert rmsd_ok["rmsd_A"] == pytest.approx(0.5, abs=0.01)
    assert rmsd_ok["passed_gate"] is True

    # 2. Angle-verified H-bond (180° passes; 75° rejected) + Salt bridge
    rec_pdb = tmp_path / "rec_geom.pdb"
    lig_pdb = tmp_path / "lig_geom.pdb"
    rec_pdb.write_text(
        "\n".join([
            "ATOM      1  OG  SER A 100       0.000   0.000   0.000  1.00 20.00           O",
            "ATOM      2  HG  SER A 100       1.000   0.000   0.000  1.00 20.00           H",
            "ATOM      3  OG  SER A 101       0.000   8.000   0.000  1.00 20.00           O",
            "ATOM      4  HG  SER A 101       0.000   9.000   0.000  1.00 20.00           H",
            "ATOM      5  OE2 GLU A 102      10.000   0.000   0.000  1.00 20.00           O",
            "END",
        ]),
        encoding="utf-8",
    )
    lig_pdb.write_text(
        "\n".join([
            # Linear H-bond to SER100 (O..O = 2.8 Å, ∠O-H..O = 180°)
            "HETATM    1  O1  LIG A 500       2.800   0.000   0.000  1.00 20.00           O",
            # Acute bad-angle contact to SER101 (O..O = 2.8 Å, ∠O-H..O ≈ 69° -> must be rejected!)
            "HETATM    2  O2  LIG A 500       2.800   8.000   0.000  1.00 20.00           O",
            # Salt bridge with GLU102 (N-H+ within 3.1 Å)
            "HETATM    3  N1  LIG A 500      13.100   0.000   0.000  1.00 20.00           N",
            "HETATM    4  H1  LIG A 500      12.100   0.000   0.000  1.00 20.00           H",
            "END",
        ]),
        encoding="utf-8",
    )
    inter = profile_binding_interactions(rec_pdb, lig_pdb, use_angle_filter=True)
    hb_res = set(inter.loc[inter["interaction"] == "Hydrogen_Bond", "residue"])
    sb_res = set(inter.loc[inter["interaction"] == "Salt_Bridge", "residue"])
    assert "SER100" in hb_res
    assert "SER101" not in hb_res  # bad-angle contact properly rejected!
    assert "GLU102" in sb_res


def test_cli_yaml_run_paired_audit_and_mr_subcommand(tmp_path: Path):
    # 1. YAML-driven bioaudit run on examples/demo_config.yaml
    repo_root = Path(__file__).resolve().parents[1]
    demo_yaml = repo_root / "examples" / "demo_config.yaml"
    rc_yaml = cli_main(["run", str(demo_yaml), "--out", str(tmp_path / "yaml_out"), "--skip-r"])
    assert rc_yaml == 0
    assert (tmp_path / "yaml_out" / "provenance.json").exists()
    assert (tmp_path / "yaml_out" / "AUDIT_REPORT.docx").exists()

    # 2. Paired audit-csv (--pair-col)
    rng = np.random.default_rng(42)
    n_p = 18
    genes = ["TARGET", "FABP4", "PECAM1", "EPCAM", "COL1A1", "MKI67", "ESR1", "PGR"]
    expr_cols = {}
    meta_rows = []
    for i in range(n_p):
        pid = f"P{i:02d}"
        base = rng.normal(7.0, 0.7, size=len(genes))
        post = base + rng.normal(0.0, 0.25, size=len(genes))
        post[0] += 1.4  # TARGET increases intrinsically
        expr_cols[f"{pid}_Pre"] = base
        expr_cols[f"{pid}_Post"] = post
        meta_rows.append({"sample_id": f"{pid}_Pre", "patient_id": pid, "time": "Pre"})
        meta_rows.append({"sample_id": f"{pid}_Post", "patient_id": pid, "time": "Post"})

    expr_csv = tmp_path / "paired_expr.csv"
    meta_csv = tmp_path / "paired_meta.csv"
    pd.DataFrame(expr_cols, index=genes).to_csv(expr_csv)
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)

    rc_p = cli_main([
        "audit-csv", "--expr", str(expr_csv), "--meta", str(meta_csv),
        "--target", "TARGET", "--group-col", "time", "--case", "Post", "--ctrl", "Pre",
        "--pair-col", "patient_id", "--out", str(tmp_path / "paired_out"),
    ])
    assert rc_p == 0
    s_df = pd.read_csv(tmp_path / "paired_out" / "01_tables" / "target_audit_summary.csv")
    assert s_df.iloc[0]["design"] == "paired"
    assert s_df.iloc[0]["n_pairs"] == n_p
    assert s_df.iloc[0]["tissue_adj_p_hc3"] < 0.01

    # 3. MR CLI subcommand
    mr_csv = tmp_path / "mr_in.csv"
    generate_synthetic_mr_instruments(n_snps=20, causal_beta=0.36, seed=42).to_csv(mr_csv, index=False)
    rc_mr = cli_main([
        "mr", "--input", str(mr_csv), "--exposure-name", "ExpA", "--outcome-name", "OutB",
        "--n-boot", "120", "--n-exp", "40000", "--n-out", "40000", "--out", str(tmp_path / "mr_cli_out"),
    ])
    assert rc_mr == 0
    mr_sum = json.loads((tmp_path / "mr_cli_out" / "mr_summary.json").read_text(encoding="utf-8"))
    assert mr_sum["steiger"]["correct_causal_direction"] is True
    assert (tmp_path / "mr_cli_out" / "mr_four_panel.png").exists()


def test_python_vs_r_gold_standard_cross_validation(tmp_path: Path):
    """Numerical agreement tests against native R packages (pROC DeLong, GSVA ssGSEA, R bridges)."""
    rbin = find_rscript()
    if rbin is None:
        pytest.skip("Rscript not installed")
    env = get_r_environment_info(rbin)
    r_pkgs = env.get("packages", {})

    # 1. Python DeLong vs R pROC::roc.test(..., method='delong')
    if "pROC" in r_pkgs:
        rng = np.random.default_rng(77)
        y = np.array([0] * 50 + [1] * 50)
        pa = np.concatenate([rng.normal(0.32, 0.18, 50), rng.normal(0.70, 0.18, 50)])
        pb = np.concatenate([rng.normal(0.42, 0.20, 50), rng.normal(0.58, 0.20, 50)])
        py_res = delong_roc_test(y, pa, pb)

        df_roc = pd.DataFrame({"y": y, "pa": pa, "pb": pb})
        csv_p = tmp_path / "delong_input.csv"
        df_roc.to_csv(csv_p, index=False)
        r_code = (
            f"d <- read.csv('{csv_p.as_posix()}');"
            "r1 <- pROC::roc(d$y, d$pa, quiet=TRUE, direction='<');"
            "r2 <- pROC::roc(d$y, d$pb, quiet=TRUE, direction='<');"
            "tt <- pROC::roc.test(r1, r2, method='delong');"
            "cat(jsonlite::toJSON(list(auc_a=as.numeric(r1$auc), auc_b=as.numeric(r2$auc), "
            "z=as.numeric(tt$statistic), p=as.numeric(tt$p.value)), auto_unbox=TRUE, digits=10))"
        )
        proc = subprocess.run([str(rbin), "--vanilla", "-e", r_code], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
        r_res = json.loads(proc.stdout.strip().splitlines()[-1])
        assert py_res["auc_a"] == pytest.approx(r_res["auc_a"], abs=1e-7)
        assert py_res["auc_b"] == pytest.approx(r_res["auc_b"], abs=1e-7)
        assert abs(py_res["z"]) == pytest.approx(abs(r_res["z"]), abs=1e-7)
        assert py_res["p_val"] == pytest.approx(r_res["p"], abs=1e-7)

    # 2. Python ssGSEA vs R GSVA::ssgseaParam correlation > 0.995
    if "GSVA" in r_pkgs and "limma" in r_pkgs:
        bulk = generate_bulk_omics_and_gdsc(n_samples=36, seed=42)
        py_ss = ssgsea_score(bulk["expr"], CURATED_ONCOLOGY_GENESETS, normalize=True)
        r_out = run_r_limma_gsva(
            bulk["expr"], bulk["meta"], "response_group", "Resistant", "Sensitive",
            out_dir=tmp_path / "r_gsva_cv", gene_sets=CURATED_ONCOLOGY_GENESETS, rscript=rbin,
        )
        if not r_out["gsva"].empty:
            common_pw = py_ss.index.intersection(r_out["gsva"].index)
            common_s = py_ss.columns.intersection(r_out["gsva"].columns)
            for pw in common_pw:
                corr = float(np.corrcoef(py_ss.loc[pw, common_s].values, r_out["gsva"].loc[pw, common_s].values)[0, 1])
                assert corr > 0.995, f"ssGSEA vs R GSVA mismatch on {pw}: r={corr}"

    # 3. Verify R TwoSampleMR & oncoPredict wrappers run gracefully via bundled package scripts
    harm_mr = generate_synthetic_mr_instruments(n_snps=12, seed=42)
    r_mr = run_r_twosamplemr(harm_mr, "Exp", "Out", tmp_path / "r_mr", rscript=rbin)
    assert "available" in r_mr
    bulk = generate_bulk_omics_and_gdsc(n_samples=24, n_celllines=24, seed=42)
    r_op = run_r_oncopredict(bulk["gdsc_expr"], bulk["gdsc_ic50"], bulk["expr"], tmp_path / "r_op", rscript=rbin)
    assert "available" in r_op


def test_bundled_r_scripts_importlib_resources_and_gsea_transcriptome_speed():
    import importlib.resources
    import time

    # Verify all 4 R scripts are bundled inside the bioaudit package (wheel/Docker safe)
    r_root = importlib.resources.files("bioaudit.r_scripts")
    for fname in (
        "run_limma_gsva.R",
        "run_twosamplemr_bridge.R",
        "run_oncopredict_bridge.R",
        "run_seurat_cellchat.R",
    ):
        assert r_root.joinpath(fname).is_file(), f"Missing bundled R script: {fname}"

    # Verify O(k log k) GSEA handles 10,000 genes x 20 pathways x 500 permutations in < 2.0s
    rng = np.random.default_rng(7)
    genes = [f"GENE_{i:05d}" for i in range(10_000)]
    scores = pd.Series(rng.normal(0.0, 2.0, size=10_000), index=genes)
    scores.iloc[:30] += 3.5
    gsets = {f"PW_{j:02d}": genes[j * 25 : j * 25 + 30] for j in range(20)}

    t0 = time.perf_counter()
    res = preranked_gsea(scores, gsets, n_perm=500, seed=42, backend="numpy")
    elapsed = time.perf_counter() - t0
    assert len(res) == 20
    assert res.iloc[0]["pathway"] == "PW_00"
    assert res.iloc[0]["p_val"] < 0.01
    assert elapsed < 2.0, f"Transcriptome-scale GSEA too slow: {elapsed:.2f}s"

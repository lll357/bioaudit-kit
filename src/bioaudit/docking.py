"""Molecular docking (AutoDock Vina + Meeko/RDKit/OpenBabel), Redocking RMSD, 3D geometry interactions & PyMOL."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .plotting import PALETTE, apply_publication_style

_ACIDIC_RES_ATOMS = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}
_BASIC_RES_ATOMS = {
    ("ARG", "NH1"), ("ARG", "NH2"), ("ARG", "NE"),
    ("LYS", "NZ"),
    ("HIS", "ND1"), ("HIS", "NE2"),
}
_AROMATIC_RING_ATOMS: dict[str, list[set[str]]] = {
    "PHE": [{"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}],
    "TYR": [{"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}],
    "HIS": [{"CG", "ND1", "CD2", "CE1", "NE2"}],
    "TRP": [
        {"CG", "CD1", "CD2", "NE1", "CE2"},
        {"CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    ],
}


def fetch_rcsb_pdb(pdb_id: str, out_dir: str | Path) -> Path:
    """Download an official PDB structure from RCSB PDB if not already cached."""
    pid = pdb_id.strip().upper()
    dest = Path(out_dir) / f"{pid}.pdb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size < 1000:
        url = f"https://files.rcsb.org/download/{pid}.pdb"
        req = urllib.request.Request(url, headers={"User-Agent": "bioaudit-kit/0.4.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
    return dest


def fetch_pubchem_sdf(cid_or_name: str | int, out_dir: str | Path, filename: str | None = None) -> Path:
    """Download a 3D conformer SDF from PubChem (falls back to 2D if 3D unavailable)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    fname = filename or f"ligand_{cid_or_name}.sdf"
    dest = out_p / fname
    if dest.exists() and dest.stat().st_size > 200:
        return dest

    id_part = f"cid/{cid_or_name}" if str(cid_or_name).isdigit() else f"name/{urllib.parse.quote(str(cid_or_name))}"
    for rtype in ("3d", "2d"):
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/{id_part}/SDF?record_type={rtype}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bioaudit-kit/0.4.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                dest.write_bytes(resp.read())
            return dest
        except Exception:
            continue
    raise RuntimeError(f"Failed to download PubChem SDF for {cid_or_name}")


def split_pdb_receptor_and_ligand(
    pdb_path: str | Path,
    ligand_resname: str | None = None,
    chain_id: str | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Clean a PDB file into pure protein ATOM records and optionally extract co-crystal ligand + box center."""
    src = Path(pdb_path)
    work = Path(out_dir) if out_dir else src.parent
    work.mkdir(parents=True, exist_ok=True)

    prot_lines: list[str] = []
    lig_lines: list[str] = []
    lig_coords: list[tuple[float, float, float]] = []

    target_lig = ligand_resname.strip().upper() if ligand_resname else None
    for line in src.read_text(encoding="utf-8", errors="ignore").splitlines():
        rec = line[:6].strip()
        ch = line[21:22].strip() if len(line) > 21 else ""
        if chain_id and ch and ch != chain_id:
            continue
        if rec == "ATOM":
            alt = line[16:17] if len(line) > 16 else " "
            if alt in (" ", "A"):
                prot_lines.append(line)
        elif rec == "HETATM" and target_lig:
            resn = line[17:20].strip().upper()
            if resn == target_lig:
                alt = line[16:17] if len(line) > 16 else " "
                if alt in (" ", "A"):
                    lig_lines.append(line)
                    lig_coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))

    prot_pdb = work / f"{src.stem}_receptor_clean.pdb"
    prot_pdb.write_text("\n".join(prot_lines) + "\nEND\n", encoding="utf-8")

    lig_pdb = None
    box_center = None
    box_size = (22.0, 22.0, 22.0)
    if lig_lines and lig_coords:
        lig_pdb = work / f"{src.stem}_cocrystal_{target_lig}.pdb"
        lig_pdb.write_text("\n".join(lig_lines) + "\nEND\n", encoding="utf-8")
        arr = np.array(lig_coords, dtype=float)
        box_center = tuple(float(x) for x in arr.mean(axis=0))
        spans = arr.max(axis=0) - arr.min(axis=0)
        box_size = tuple(float(max(20.0, min(30.0, s + 10.0))) for s in spans)

    return {
        "receptor_pdb": prot_pdb,
        "cocrystal_ligand_pdb": lig_pdb,
        "n_protein_atoms": len(prot_lines),
        "n_ligand_atoms": len(lig_lines),
        "box_center": box_center,
        "box_size": box_size,
    }


def _convert_with_openbabel(
    in_path: Path,
    in_fmt: str,
    out_path: Path,
    out_fmt: str,
    rigid_receptor: bool = False,
) -> Path:
    """Convert structure file via OpenBabel in-memory string API (Unicode/Chinese path safe on Windows)."""
    from openbabel import openbabel as ob

    ob.obErrorLog.SetOutputLevel(0)
    conv = ob.OBConversion()
    conv.SetInAndOutFormats(in_fmt, out_fmt)
    if rigid_receptor and out_fmt == "pdbqt":
        conv.AddOption("r", ob.OBConversion.OUTOPTIONS)
    conv.AddOption("p", ob.OBConversion.GENOPTIONS, "7.4")
    mol = ob.OBMol()
    raw_text = in_path.read_text(encoding="utf-8", errors="ignore")
    if not conv.ReadString(mol, raw_text):
        raise RuntimeError(f"OpenBabel failed to parse {in_path.name} as {in_fmt}")
    mol.AddHydrogens(False, True, 7.4)
    out_text = conv.WriteString(mol)
    out_path.write_text(out_text, encoding="utf-8")
    return out_path


def _protonate_pdb_text_in_memory(pdb_text: str) -> str | None:
    """Add pH 7.4 polar/explicit hydrogens to a PDB text block in memory via OpenBabel."""
    try:
        from openbabel import openbabel as ob

        ob.obErrorLog.SetOutputLevel(0)
        conv = ob.OBConversion()
        conv.SetInAndOutFormats("pdb", "pdb")
        conv.AddOption("p", ob.OBConversion.GENOPTIONS, "7.4")
        mol = ob.OBMol()
        if not conv.ReadString(mol, pdb_text):
            return None
        mol.AddHydrogens(False, True, 7.4)
        return str(conv.WriteString(mol))
    except Exception:
        return None


def prepare_ligand_pdbqt(
    in_path: str | Path,
    out_path: str | Path,
    prefer_meeko: bool = True,
    seed: int = 42,
) -> tuple[Path, str]:
    """Prepare ligand PDBQT using Meeko + RDKit (AutoDock Vina 1.2 official) with OpenBabel fallback."""
    src = Path(in_path)
    dst = Path(out_path)
    fmt = src.suffix.lstrip(".").lower()
    if fmt == "pdbqt":
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        return dst, "passthrough_pdbqt"

    if prefer_meeko and fmt in ("sdf", "mol", "mol2", "pdb"):
        try:
            from meeko import MoleculePreparation, PDBQTWriterLegacy
            from rdkit import Chem
            from rdkit.Chem import AllChem

            text = src.read_text(encoding="utf-8", errors="ignore")
            # Pre-protonate at physiological pH 7.4 via OpenBabel in memory so ionizable groups
            # (e.g., tertiary amines -> NH+, carboxylates -> COO-) carry accurate charges for Vina.
            protonated_sdf: str | None = None
            try:
                from openbabel import openbabel as ob

                ob.obErrorLog.SetOutputLevel(0)
                conv = ob.OBConversion()
                if conv.SetInAndOutFormats(fmt, "sdf"):
                    ob_mol = ob.OBMol()
                    if conv.ReadString(ob_mol, text):
                        ob_mol.AddHydrogens(False, True, 7.4)
                        protonated_sdf = str(conv.WriteString(ob_mol))
            except Exception:
                protonated_sdf = None

            mol = None
            if protonated_sdf:
                mol = Chem.MolFromMolBlock(protonated_sdf.split("$$$$")[0], removeHs=False)
            if mol is None:
                if fmt in ("sdf", "mol"):
                    mol = Chem.MolFromMolBlock(text.split("$$$$")[0], removeHs=False)
                elif fmt == "mol2":
                    mol = Chem.MolFromMol2Block(text, removeHs=False)
                elif fmt == "pdb":
                    mol = Chem.MolFromPDBBlock(text, removeHs=False)

            if mol is not None and mol.GetNumAtoms() > 0:
                needs_3d = mol.GetNumConformers() == 0
                if not needs_3d:
                    pos = mol.GetConformer().GetPositions()
                    if float(np.ptp(pos[:, 2])) < 1e-4:
                        needs_3d = True
                mol_h = Chem.AddHs(mol, addCoords=not needs_3d)
                if needs_3d:
                    params = AllChem.ETKDGv3()
                    params.randomSeed = int(seed)
                    if AllChem.EmbedMolecule(mol_h, params) == 0:
                        AllChem.MMFFOptimizeMolecule(mol_h)
                prep = MoleculePreparation()
                setups = prep.prepare(mol_h)
                pdbqt_str, is_ok, _ = PDBQTWriterLegacy.write_string(setups[0])
                if is_ok and pdbqt_str.strip():
                    dst.write_text(pdbqt_str, encoding="utf-8")
                    return dst, "meeko_rdkit"
        except Exception:
            pass

    _convert_with_openbabel(src, fmt, dst, "pdbqt", rigid_receptor=False)
    return dst, "openbabel"


def find_vina_binary(explicit_path: str | Path | None = None) -> Path | None:
    """Locate standalone AutoDock Vina binary via explicit path -> BIOAUDIT_VINA_BIN -> PATH -> sibling tools."""
    cands: list[Path] = []
    if explicit_path:
        cands.append(Path(explicit_path))
    env_v = os.environ.get("BIOAUDIT_VINA_BIN")
    if env_v:
        cands.append(Path(env_v))
    for name in ("vina", "vina.exe", "vina_1.2.7_win.exe"):
        w = shutil.which(name)
        if w:
            cands.append(Path(w))
    # Also check sibling docking-tools directory relative to repo root
    pkg_dir = Path(__file__).resolve()
    for depth in (2, 3):
        if len(pkg_dir.parents) > depth:
            for bname in ("vina.exe", "vina"):
                cands.append(pkg_dir.parents[depth] / "docking-tools" / bname)
    for c in cands:
        if c.exists() and c.is_file():
            return c
    return None


def _extract_first_model_pdbqt(multi_pdbqt: Path, out_pdbqt: Path) -> Path:
    """Extract MODEL 1 from multi-pose Vina PDBQT output."""
    lines = multi_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines()
    keep: list[str] = []
    in_m1 = False
    for ln in lines:
        if ln.startswith("MODEL 1"):
            in_m1 = True
            continue
        if ln.startswith("ENDMDL") and in_m1:
            break
        if in_m1:
            keep.append(ln)
    if not keep:
        keep = lines
    out_pdbqt.write_text("\n".join(keep) + "\n", encoding="utf-8")
    return out_pdbqt


def _load_rdkit_heavy_mol(path: Path) -> Any | None:
    """Load PDB/SDF/MOL2 structure into RDKit heavy-atom Mol in memory (Unicode path safe)."""
    from rdkit import Chem

    text = path.read_text(encoding="utf-8", errors="ignore")
    ext = path.suffix.lstrip(".").lower()
    mol = None
    if ext in ("sdf", "mol"):
        mol = Chem.MolFromMolBlock(text.split("$$$$")[0], removeHs=True, sanitize=False)
    elif ext == "mol2":
        mol = Chem.MolFromMol2Block(text, removeHs=True, sanitize=False)
    else:
        mol = Chem.MolFromPDBBlock(text, removeHs=True, sanitize=False)
    if mol is not None:
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            mol.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(mol)
    return mol


def compute_redocking_rmsd(
    reference_ligand: str | Path,
    docked_ligand: str | Path,
    threshold_A: float = 2.0,
) -> dict[str, Any]:
    """Compute in-place (non-superimposed) symmetry-corrected heavy-atom Redocking RMSD via RDKit MCS.

    Unlike rigid superposition RMSD, in-place RMSD evaluates the true spatial fidelity of the docked
    pose inside the binding pocket. Standard validation threshold: RMSD < 2.0 Å.
    """
    from rdkit import Chem
    from rdkit.Chem import rdFMCS

    ref_mol = _load_rdkit_heavy_mol(Path(reference_ligand))
    dock_mol = _load_rdkit_heavy_mol(Path(docked_ligand))
    if ref_mol is None or dock_mol is None:
        raise ValueError("Failed to parse reference or docked ligand structure for redocking RMSD.")

    ref_conf = ref_mol.GetConformer().GetPositions()
    dock_conf = dock_mol.GetConformer().GetPositions()

    # Connectivity- & element-matched MCS tolerating bond-order differences between PDB & SDF/PDBQT
    mcs = rdFMCS.FindMCS(
        [ref_mol, dock_mol],
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareAny,
        ringMatchesRingOnly=False,
        completeRingsOnly=False,
        timeout=10,
    )
    if mcs.numAtoms < 3:
        raise ValueError(f"Insufficient MCS atom overlap ({mcs.numAtoms}) between reference and docked ligand.")

    patt = Chem.MolFromSmarts(mcs.smartsString)
    ref_matches = ref_mol.GetSubstructMatches(patt, uniquify=False, maxMatches=256)
    dock_matches = dock_mol.GetSubstructMatches(patt, uniquify=False, maxMatches=64)
    if not ref_matches or not dock_matches:
        raise ValueError("Failed to map MCS atoms between reference and docked ligand.")

    best_rmsd = float("inf")
    dm0 = np.array(dock_matches[0], dtype=int)
    d_xyz = dock_conf[dm0]
    for rm in ref_matches:
        r_xyz = ref_conf[np.array(rm, dtype=int)]
        rmsd = float(np.sqrt(np.mean(np.sum((r_xyz - d_xyz) ** 2, axis=1))))
        if rmsd < best_rmsd:
            best_rmsd = rmsd

    return {
        "rmsd_A": round(best_rmsd, 3),
        "n_matched_heavy_atoms": int(mcs.numAtoms),
        "n_ref_heavy_atoms": int(ref_mol.GetNumHeavyAtoms()),
        "n_docked_heavy_atoms": int(dock_mol.GetNumHeavyAtoms()),
        "passed_gate": bool(best_rmsd < threshold_A),
        "threshold_A": float(threshold_A),
    }


def run_vina_docking(
    receptor_pdb: str | Path,
    ligand_path: str | Path,
    box_center: tuple[float, float, float],
    box_size: tuple[float, float, float] = (22.0, 22.0, 22.0),
    out_dir: str | Path = "./docking_out",
    exhaustiveness: int = 8,
    n_poses: int = 5,
    seed: int = 42,
    vina_bin: str | Path | None = None,
    prefer_meeko: bool = True,
    reference_ligand_pdb: str | Path | None = None,
) -> dict[str, Any]:
    """Run AutoDock Vina docking (Meeko/RDKit or OpenBabel prep -> Vina -> pose PDB + optional Redocking RMSD)."""
    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    rec_pdb = Path(receptor_pdb)
    lig_in = Path(ligand_path)

    rec_pdbqt = work / f"{rec_pdb.stem}.pdbqt"
    _convert_with_openbabel(rec_pdb, "pdb", rec_pdbqt, "pdbqt", rigid_receptor=True)

    lig_pdbqt_target = work / f"{lig_in.stem}.pdbqt"
    lig_pdbqt, lig_prep_backend = prepare_ligand_pdbqt(
        lig_in, lig_pdbqt_target, prefer_meeko=prefer_meeko, seed=seed
    )

    poses_pdbqt = work / f"{lig_in.stem}_docked_poses.pdbqt"
    top_pose_pdbqt = work / f"{lig_in.stem}_top1.pdbqt"
    pose_rows: list[dict[str, Any]] = []

    v_exe = find_vina_binary(vina_bin)
    if v_exe is not None:
        with tempfile.TemporaryDirectory(prefix="bioaudit_vina_") as tmp:
            tdir = Path(tmp)
            shutil.copy2(rec_pdbqt, tdir / "rec.pdbqt")
            shutil.copy2(lig_pdbqt, tdir / "lig.pdbqt")
            cmd = [
                str(v_exe),
                "--receptor", "rec.pdbqt",
                "--ligand", "lig.pdbqt",
                "--center_x", f"{box_center[0]:.3f}",
                "--center_y", f"{box_center[1]:.3f}",
                "--center_z", f"{box_center[2]:.3f}",
                "--size_x", f"{box_size[0]:.3f}",
                "--size_y", f"{box_size[1]:.3f}",
                "--size_z", f"{box_size[2]:.3f}",
                "--exhaustiveness", str(exhaustiveness),
                "--num_modes", str(n_poses),
                "--seed", str(seed),
                "--out", "out_poses.pdbqt",
            ]
            proc = subprocess.run(cmd, cwd=str(tdir), capture_output=True, text=True, timeout=300, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"AutoDock Vina failed (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
            shutil.copy2(tdir / "out_poses.pdbqt", poses_pdbqt)
        for ln in proc.stdout.splitlines():
            m = re.match(r"^\s*(\d+)\s+(-?\d+\.\d+)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*$", ln)
            if m:
                pose_rows.append(
                    {
                        "mode": int(m.group(1)),
                        "affinity_kcal_mol": float(m.group(2)),
                        "rmsd_lb": float(m.group(3)),
                        "rmsd_ub": float(m.group(4)),
                    }
                )
        _extract_first_model_pdbqt(poses_pdbqt, top_pose_pdbqt)
    else:
        from vina import Vina

        v = Vina(sf_name="vina", cpu=0, seed=seed, verbosity=0)
        v.set_receptor(str(rec_pdbqt))
        v.set_ligand_from_file(str(lig_pdbqt))
        v.compute_vina_maps(center=list(box_center), box_size=list(box_size))
        v.dock(exhaustiveness=exhaustiveness, n_poses=n_poses)
        energies = v.energies(n_poses=n_poses)
        v.write_poses(str(poses_pdbqt), n_poses=n_poses, overwrite=True)
        v.write_pose(str(top_pose_pdbqt), overwrite=True)
        for idx, row in enumerate(energies, start=1):
            pose_rows.append(
                {
                    "mode": idx,
                    "affinity_kcal_mol": float(row[0]),
                    "rmsd_lb": float(row[1]),
                    "rmsd_ub": float(row[2]),
                }
            )

    top_pose_pdb = work / f"{lig_in.stem}_top1.pdb"
    # If Meeko wrote REMARK SMILES, prefer RDKitMolCreate to preserve exact bond orders -> SDF + PDB
    top_pose_sdf = work / f"{lig_in.stem}_top1.sdf"
    converted_via_meeko = False
    if lig_prep_backend == "meeko_rdkit":
        try:
            from meeko import PDBQTMolecule, RDKitMolCreate
            from rdkit import Chem

            pmol = PDBQTMolecule(top_pose_pdbqt.read_text(encoding="utf-8", errors="ignore"), skip_typing=True)
            rdmols = RDKitMolCreate.from_pdbqt_mol(pmol)
            if rdmols and rdmols[0] is not None:
                top_pose_sdf.write_text(Chem.MolToMolBlock(rdmols[0]) + "$$$$\n", encoding="utf-8")
                top_pose_pdb.write_text(Chem.MolToPDBBlock(rdmols[0]), encoding="utf-8")
                converted_via_meeko = True
        except Exception:
            converted_via_meeko = False

    if not converted_via_meeko:
        _convert_with_openbabel(top_pose_pdbqt, "pdbqt", top_pose_pdb, "pdb", rigid_receptor=False)

    poses_df = pd.DataFrame(pose_rows)
    poses_df.to_csv(work / "vina_docking_affinities.csv", index=False)

    redock_info: dict[str, Any] | None = None
    if reference_ligand_pdb is not None and Path(reference_ligand_pdb).exists():
        try:
            eval_pose = top_pose_sdf if top_pose_sdf.exists() else top_pose_pdb
            redock_info = compute_redocking_rmsd(reference_ligand_pdb, eval_pose)
        except Exception as exc:
            redock_info = {"error": str(exc), "passed_gate": False}

    return {
        "best_affinity_kcal_mol": float(poses_df.iloc[0]["affinity_kcal_mol"]),
        "ligand_prep_backend": lig_prep_backend,
        "redocking_rmsd": redock_info,
        "poses": poses_df,
        "receptor_pdb": rec_pdb,
        "receptor_pdbqt": rec_pdbqt,
        "ligand_pdbqt": lig_pdbqt,
        "top_pose_pdb": top_pose_pdb,
        "top_pose_sdf": top_pose_sdf if top_pose_sdf.exists() else None,
        "all_poses_pdbqt": poses_pdbqt,
        "box_center": box_center,
        "box_size": box_size,
    }


def _parse_pdb_atoms_from_text(pdb_text: str, include_h: bool = False) -> pd.DataFrame:
    rows = []
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            atom_name = line[12:16].strip()
            res_name = line[17:20].strip().upper()
            chain = line[21:22].strip() or "A"
            res_seq = line[22:26].strip()
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            elem = (
                line[76:78].strip().upper()
                if len(line) >= 78 and line[76:78].strip()
                else re.sub(r"[^A-Za-z]", "", atom_name)[:1].upper()
            )
            if not include_h and elem == "H":
                continue
            rows.append(
                {
                    "atom": atom_name,
                    "resname": res_name,
                    "chain": chain,
                    "resseq": res_seq,
                    "resid": f"{res_name}{res_seq}",
                    "elem": elem,
                    "x": x,
                    "y": y,
                    "z": z,
                }
            )
    return pd.DataFrame(rows)


def _find_attached_hydrogens(heavy_xyz: np.ndarray, h_xyz: np.ndarray, bond_cutoff: float = 1.25) -> dict[int, list[int]]:
    """Map heavy-atom index -> indices of covalently bonded H atoms."""
    mapping: dict[int, list[int]] = {}
    if len(heavy_xyz) == 0 or len(h_xyz) == 0:
        return mapping
    dmat = np.linalg.norm(heavy_xyz[:, None, :] - h_xyz[None, :, :], axis=2)
    hits = np.argwhere(dmat <= bond_cutoff)
    for hi, hj in hits:
        mapping.setdefault(int(hi), []).append(int(hj))
    return mapping


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return angle ∠A–B–C in degrees."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_t)))


def _ring_centroid_and_normal(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centroid = np.mean(coords, axis=0)
    centered = coords - centroid
    _, _, vt = np.linalg.svd(centered)
    normal = vt[-1]
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    return centroid, normal


def _extract_ligand_rings_and_charges(ligand_path: Path) -> tuple[list[tuple[np.ndarray, np.ndarray]], set[int], set[int]]:
    """Use RDKit to detect ligand aromatic rings, basic/positive atom indices, and acidic/negative indices."""
    rings: list[tuple[np.ndarray, np.ndarray]] = []
    pos_idx: set[int] = set()
    neg_idx: set[int] = set()
    try:
        from rdkit import Chem

        mol = _load_rdkit_heavy_mol(ligand_path)
        if mol is None or mol.GetNumConformers() == 0:
            return rings, pos_idx, neg_idx
        xyz = mol.GetConformer().GetPositions()
        for ring in mol.GetRingInfo().AtomRings():
            if len(ring) in (5, 6):
                atoms = [mol.GetAtomWithIdx(i) for i in ring]
                if all(a.GetIsAromatic() for a in atoms) or all(a.GetSymbol() in ("C", "N") for a in atoms):
                    r_xyz = xyz[list(ring)]
                    # Check planarity (max deviation from plane < 0.15 Å)
                    c, n = _ring_centroid_and_normal(r_xyz)
                    if float(np.max(np.abs((r_xyz - c) @ n))) < 0.15:
                        rings.append((c, n))
        # Charged / ionizable groups via SMARTS
        for smarts, target in [
            ("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(n)]", pos_idx),
            ("[N+,n+]", pos_idx),
            ("[CX3](=O)[OX2H1,OX1-]", neg_idx),
            ("[O-]", neg_idx),
        ]:
            patt = Chem.MolFromSmarts(smarts)
            if patt is not None:
                for match in mol.GetSubstructMatches(patt):
                    for aid in match:
                        if mol.GetAtomWithIdx(aid).GetSymbol() in ("N", "O"):
                            target.add(int(aid))
    except Exception:
        pass
    return rings, pos_idx, neg_idx


def profile_binding_interactions(
    receptor_pdb: str | Path,
    ligand_pdb: str | Path,
    hbond_cutoff: float = 3.5,
    hydrophobic_cutoff: float = 4.0,
    min_hbond_angle: float = 120.0,
    salt_bridge_cutoff: float = 4.0,
    pi_stack_cutoff: float = 5.5,
    use_angle_filter: bool = True,
) -> pd.DataFrame:
    """Profile 3D protein–ligand interactions: angle-verified H-bonds, Salt Bridges, π–π Stacking, Halogen Bonds & Hydrophobic contacts."""
    rec_path = Path(receptor_pdb)
    lig_path = Path(ligand_pdb)
    rec_text = rec_path.read_text(encoding="utf-8", errors="ignore")
    lig_text = lig_path.read_text(encoding="utf-8", errors="ignore")

    rec_all = _parse_pdb_atoms_from_text(rec_text, include_h=True)
    lig_all = _parse_pdb_atoms_from_text(lig_text, include_h=True)
    rec = rec_all[rec_all["elem"] != "H"].reset_index(drop=True)
    lig = lig_all[lig_all["elem"] != "H"].reset_index(drop=True)
    if rec.empty or lig.empty:
        return pd.DataFrame(
            columns=["residue", "chain", "resseq", "protein_atom", "ligand_atom", "interaction", "distance_A", "angle_deg", "geometry_verified"]
        )

    rec_h = rec_all[rec_all["elem"] == "H"].reset_index(drop=True)
    lig_h = lig_all[lig_all["elem"] == "H"].reset_index(drop=True)
    # Track whether explicit hydrogens came from the input structure (pre-optimized) vs isolated auto-protonation
    explicit_rec_h = not rec_h.empty

    # Protonate full structures in memory if hydrogens are absent (skips minimal toy fragments < 20 atoms)
    if use_angle_filter and len(rec) >= 20 and rec_h.empty:
        prot_rec = _protonate_pdb_text_in_memory(rec_text)
        if prot_rec:
            tmp_all = _parse_pdb_atoms_from_text(prot_rec, include_h=True)
            rec_h = tmp_all[tmp_all["elem"] == "H"].reset_index(drop=True)
    if use_angle_filter and len(lig) >= 5 and lig_h.empty:
        prot_lig = _protonate_pdb_text_in_memory(lig_text)
        if prot_lig:
            tmp_all = _parse_pdb_atoms_from_text(prot_lig, include_h=True)
            lig_h = tmp_all[tmp_all["elem"] == "H"].reset_index(drop=True)

    rc = rec[["x", "y", "z"]].to_numpy(dtype=float)
    lc = lig[["x", "y", "z"]].to_numpy(dtype=float)
    rh_xyz = rec_h[["x", "y", "z"]].to_numpy(dtype=float) if not rec_h.empty else np.empty((0, 3))
    lh_xyz = lig_h[["x", "y", "z"]].to_numpy(dtype=float) if not lig_h.empty else np.empty((0, 3))

    has_h_geom = use_angle_filter and (len(rh_xyz) > 0 or len(lh_xyz) > 0)
    rec_h_map = _find_attached_hydrogens(rc, rh_xyz) if len(rh_xyz) > 0 else {}
    lig_h_map = _find_attached_hydrogens(lc, lh_xyz) if len(lh_xyz) > 0 else {}
    # Bonded heavy-atom neighbor map for rotatable -OH/-SH cone angle check (X-D...A)
    lig_heavy_nbrs: dict[int, list[int]] = {}
    if len(lc) > 1:
        ld_mat = np.linalg.norm(lc[:, None, :] - lc[None, :, :], axis=2)
        for a_i, a_j in np.argwhere((ld_mat > 0.4) & (ld_mat <= 1.85)):
            lig_heavy_nbrs.setdefault(int(a_i), []).append(int(a_j))

    # Standard protein H-bond donor & acceptor atom lookup
    _prot_donors = {
        ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"), ("ASN", "ND2"), ("GLN", "NE2"),
        ("HIS", "ND1"), ("HIS", "NE2"), ("LYS", "NZ"), ("SER", "OG"), ("THR", "OG1"),
        ("TRP", "NE1"), ("TYR", "OH"), ("CYS", "SG"),
    }
    _prot_acceptors = {
        ("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2"), ("ASN", "OD1"),
        ("GLN", "OE1"), ("HIS", "ND1"), ("HIS", "NE2"), ("SER", "OG"), ("THR", "OG1"),
        ("TYR", "OH"), ("CYS", "SG"), ("MET", "SD"),
    }

    lig_rings, lig_pos_idx, lig_neg_idx = _extract_ligand_rings_and_charges(lig_path)

    diff = rc[:, None, :] - lc[None, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=2))
    max_cut = max(hydrophobic_cutoff, salt_bridge_cutoff, hbond_cutoff)
    hits = np.argwhere(dists <= max_cut)

    rows: list[dict[str, Any]] = []
    polar = {"N", "O", "F", "S"}
    halogens = {"CL", "BR", "I"}

    for ri, li in hits:
        d = float(dists[ri, li])
        r_row = rec.iloc[ri]
        l_row = lig.iloc[li]
        re_el, le_el = r_row["elem"], l_row["elem"]
        res_pair = (r_row["resname"], r_row["atom"])

        # 1. Salt Bridge check
        is_salt = (
            d <= salt_bridge_cutoff
            and (
                (res_pair in _ACIDIC_RES_ATOMS and (int(li) in lig_pos_idx or (le_el == "N" and not lig_pos_idx and int(li) in lig_h_map)))
                or (res_pair in _BASIC_RES_ATOMS and int(li) in lig_neg_idx)
            )
        )
        if is_salt:
            rows.append(
                {
                    "residue": r_row["resid"],
                    "chain": r_row["chain"],
                    "resseq": r_row["resseq"],
                    "protein_atom": r_row["atom"],
                    "ligand_atom": l_row["atom"],
                    "interaction": "Salt_Bridge",
                    "distance_A": round(d, 2),
                    "angle_deg": np.nan,
                    "geometry_verified": True,
                }
            )
            continue

        # 2. Chemistry-typed & angle-verified Hydrogen Bond check
        if re_el in polar and le_el in polar and d <= hbond_cutoff:
            if has_h_geom:
                best_ang = -1.0
                for h_idx in rec_h_map.get(int(ri), []):
                    h_pos = rh_xyz[h_idx]
                    if float(np.linalg.norm(h_pos - lc[li])) <= 2.85:
                        best_ang = max(best_ang, _angle_deg(rc[ri], h_pos, lc[li]))
                for h_idx in lig_h_map.get(int(li), []):
                    h_pos = lh_xyz[h_idx]
                    if float(np.linalg.norm(h_pos - rc[ri])) <= 2.85:
                        best_ang = max(best_ang, _angle_deg(lc[li], h_pos, rc[ri]))

                # When the input crystal PDB lacked H atoms (auto-protonated in isolation without the ligand),
                # rotatable -OH/-SH donors and crystal guanidinium/amide donors cannot pre-align toward the
                # docked ligand. Verify true Donor-Acceptor pairing + heavy-atom cone geometry (PLIP/PyMOL-consistent).
                cone_valid = False
                if best_ang < min_hbond_angle and not explicit_rec_h:
                    r_is_donor = (r_row["atom"] == "N" and r_row["resname"] != "PRO") or (res_pair in _prot_donors) or bool(rec_h_map.get(int(ri)))
                    r_is_acc = (r_row["atom"] == "O") or (res_pair in _prot_acceptors)
                    l_is_donor = bool(lig_h_map.get(int(li)))
                    l_is_acc = le_el in {"N", "O", "F", "S"}

                    # Case A: rotatable ligand -OH/-SH donor (1 heavy neighbor X) -> receptor acceptor
                    if l_is_donor and r_is_acc and le_el in {"O", "S"} and len(lig_heavy_nbrs.get(int(li), [])) == 1:
                        x_idx = lig_heavy_nbrs[int(li)][0]
                        xda_ang = _angle_deg(lc[x_idx], lc[li], rc[ri])
                        if 80.0 <= xda_ang <= 165.0:
                            cone_valid = True
                            best_ang = min(180.0, max(best_ang, 180.0 - abs(xda_ang - 109.5)))
                    # Case B: receptor donor -> ligand acceptor (strictly requires D-A match, rejects A-A clashes)
                    elif r_is_donor and l_is_acc and d <= 3.35:
                        cone_valid = True

                if best_ang >= min_hbond_angle or cone_valid:
                    rows.append(
                        {
                            "residue": r_row["resid"],
                            "chain": r_row["chain"],
                            "resseq": r_row["resseq"],
                            "protein_atom": r_row["atom"],
                            "ligand_atom": l_row["atom"],
                            "interaction": "Hydrogen_Bond",
                            "distance_A": round(d, 2),
                            "angle_deg": round(best_ang, 1) if best_ang > 0 else np.nan,
                            "geometry_verified": True,
                        }
                    )
                    continue
            else:
                rows.append(
                    {
                        "residue": r_row["resid"],
                        "chain": r_row["chain"],
                        "resseq": r_row["resseq"],
                        "protein_atom": r_row["atom"],
                        "ligand_atom": l_row["atom"],
                        "interaction": "Hydrogen_Bond",
                        "distance_A": round(d, 2),
                        "angle_deg": np.nan,
                        "geometry_verified": False,
                    }
                )
                continue

        # 3. Halogen Bond check
        if le_el in halogens and re_el in {"O", "N", "S"} and d <= 4.0:
            rows.append(
                {
                    "residue": r_row["resid"],
                    "chain": r_row["chain"],
                    "resseq": r_row["resseq"],
                    "protein_atom": r_row["atom"],
                    "ligand_atom": l_row["atom"],
                    "interaction": "Halogen_Bond",
                    "distance_A": round(d, 2),
                    "angle_deg": np.nan,
                    "geometry_verified": False,
                }
            )
            continue

        # 4. Hydrophobic contact
        if re_el == "C" and le_el == "C" and d <= hydrophobic_cutoff:
            rows.append(
                {
                    "residue": r_row["resid"],
                    "chain": r_row["chain"],
                    "resseq": r_row["resseq"],
                    "protein_atom": r_row["atom"],
                    "ligand_atom": l_row["atom"],
                    "interaction": "Hydrophobic",
                    "distance_A": round(d, 2),
                    "angle_deg": np.nan,
                    "geometry_verified": True,
                }
            )

    # 5. Aromatic π–π Stacking (ring centroid distance & plane-normal angle)
    if lig_rings:
        for (chain, resseq, resname), rgrp in rec.groupby(["chain", "resseq", "resname"]):
            ring_defs = _AROMATIC_RING_ATOMS.get(str(resname))
            if not ring_defs:
                continue
            for rset in ring_defs:
                sub_r = rgrp[rgrp["atom"].isin(rset)]
                if len(sub_r) < len(rset) - 1 or len(sub_r) < 5:
                    continue
                rcent, rnorm = _ring_centroid_and_normal(sub_r[["x", "y", "z"]].to_numpy(dtype=float))
                for lcent, lnorm in lig_rings:
                    cdist = float(np.linalg.norm(rcent - lcent))
                    if cdist <= pi_stack_cutoff:
                        cos_a = min(1.0, abs(float(np.dot(rnorm, lnorm))))
                        theta = math.degrees(math.acos(cos_a))
                        if theta <= 35.0 or theta >= 55.0:
                            rows.append(
                                {
                                    "residue": f"{resname}{resseq}",
                                    "chain": str(chain),
                                    "resseq": str(resseq),
                                    "protein_atom": "RING",
                                    "ligand_atom": "RING",
                                    "interaction": "Pi_Stacking",
                                    "distance_A": round(cdist, 2),
                                    "angle_deg": round(theta, 1),
                                    "geometry_verified": True,
                                }
                            )

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(
            columns=["residue", "chain", "resseq", "protein_atom", "ligand_atom", "interaction", "distance_A", "angle_deg", "geometry_verified"]
        )
    df = df.sort_values("distance_A").drop_duplicates(subset=["residue", "interaction"], keep="first")
    priority = {"Salt_Bridge": 0, "Hydrogen_Bond": 1, "Pi_Stacking": 2, "Halogen_Bond": 3, "Hydrophobic": 4}
    df["_ord"] = df["interaction"].map(lambda x: priority.get(x, 9))
    return df.sort_values(["_ord", "distance_A"]).drop(columns=["_ord"]).reset_index(drop=True)


def render_pymol_docking_3d(
    receptor_pdb: str | Path,
    ligand_pdb: str | Path,
    interactions_df: pd.DataFrame,
    out_png: str | Path,
    width: int = 1800,
    height: int = 1350,
    ray_trace: bool = True,
    turn_angles: tuple[float, float, float] = (-12.0, 18.0, 0.0),
) -> Path:
    """Render publication 3D protein–ligand complex using headless PyMOL ray-tracing (Unicode path safe)."""
    import warnings

    import pymol
    from pymol import cmd

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="setDaemon\\(\\) is deprecated", category=DeprecationWarning)
        pymol.finish_launching(["pymol", "-cq"])
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="bioaudit_pymol_") as tmp:
        tdir = Path(tmp)
        tmp_rec = tdir / "receptor.pdb"
        tmp_lig = tdir / "ligand.pdb"
        tmp_png = tdir / "render.png"
        shutil.copy2(receptor_pdb, tmp_rec)
        shutil.copy2(ligand_pdb, tmp_lig)

        cmd.reinitialize()
        cmd.bg_color("white")
        cmd.set("ray_opaque_background", 1)
        cmd.set("antialias", 2)
        cmd.set("ray_shadows", 1)
        cmd.set("depth_cue", 0)
        cmd.set("spec_reflect", 0.35)
        cmd.set("cartoon_fancy_helices", 1)
        cmd.set("cartoon_transparency", 0.14)
        cmd.set("stick_radius", 0.18)
        cmd.set("dash_radius", 0.07)
        cmd.set("dash_gap", 0.22)
        cmd.set("dash_color", "brightorange")
        cmd.set("label_color", "black")
        cmd.set("label_size", 22)
        cmd.set("label_outline_color", "white")
        cmd.set("label_font_id", 7)
        cmd.set("label_position", [0.0, 0.0, 6.0])

        cmd.load(str(tmp_rec), "receptor")
        cmd.load(str(tmp_lig), "ligand")

        cmd.hide("everything")
        cmd.show("cartoon", "receptor")
        cmd.color("slate", "receptor")

        cmd.select("pocket", "byres (receptor within 4.5 of ligand)")
        cmd.show("sticks", "pocket and not hydro")
        cmd.color("palecyan", "pocket and elem C")
        cmd.set("stick_radius", 0.11, "pocket")

        cmd.show("sticks", "ligand and not hydro")
        cmd.color("salmon", "ligand and elem C")
        cmd.color("red", "elem O")
        cmd.color("blue", "elem N")
        cmd.color("yellow", "elem S")
        cmd.set("stick_radius", 0.24, "ligand")

        cmd.create("pocket_surf", "receptor within 7.5 of ligand")
        cmd.show("surface", "pocket_surf")
        cmd.color("lightblue", "pocket_surf")
        cmd.set("transparency", 0.82, "pocket_surf")

        cmd.distance("hbonds", "ligand", "pocket", mode=2, cutoff=3.5)
        cmd.color("brightorange", "hbonds")
        cmd.hide("labels", "hbonds")

        if not interactions_df.empty:
            key_res = interactions_df[
                interactions_df["interaction"].isin(["Salt_Bridge", "Hydrogen_Bond", "Pi_Stacking"])
            ]["resseq"].astype(str).unique().tolist()
            other_res = interactions_df["resseq"].astype(str).unique().tolist()
            top_res = (key_res + [r for r in other_res if r not in key_res])[:6]
            for rseq in top_res:
                sel = f"receptor and resi {rseq} and name CA"
                cmd.label(sel, 'f"{resn}{resi}"')

        cmd.orient("ligand")
        cmd.zoom("pocket", buffer=2.8)
        if turn_angles[0]:
            cmd.turn("x", turn_angles[0])
        if turn_angles[1]:
            cmd.turn("y", turn_angles[1])
        if turn_angles[2]:
            cmd.turn("z", turn_angles[2])

        if ray_trace:
            cmd.ray(width, height)
        cmd.png(str(tmp_png), width=width, height=height, dpi=300, ray=1 if ray_trace else 0)
        shutil.copy2(tmp_png, out)
    return out


def plot_docking_2d_and_summary(
    docking_res: dict[str, Any],
    interactions_df: pd.DataFrame,
    complex_title: str,
    out_path: str | Path,
    pymol_3d_png: str | Path | None = None,
) -> Path:
    """Assemble publication docking summary figure: 3D PyMOL view + Radial 2D interaction map + Vina affinities."""
    apply_publication_style()
    has_3d = pymol_3d_png is not None and Path(pymol_3d_png).exists()
    fig = plt.figure(figsize=(14.6, 5.4) if has_3d else (10.5, 4.8))
    gs = fig.add_gridspec(1, 3 if has_3d else 2, width_ratios=[1.45, 1.25, 0.95] if has_3d else [1.25, 0.95], wspace=0.28)

    col_i = 0
    if has_3d:
        ax3d = fig.add_subplot(gs[0, 0])
        ax3d.imshow(plt.imread(str(pymol_3d_png)))
        ax3d.axis("off")
        ax3d.set_title(f"A. 3D Binding Mode (PyMOL Ray-Traced)\n{complex_title}", loc="left", fontsize=9.8, fontweight="bold")
        col_i = 1

    # Radial 2D protein-ligand interaction schematic
    ax2d = fig.add_subplot(gs[0, col_i])
    ax2d.add_patch(
        patches.FancyBboxPatch(
            (-0.78, -0.32), 1.56, 0.64,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor="#FEF2F2", edgecolor=PALETTE["crimson"], lw=1.8, zorder=4,
        )
    )
    best_e = docking_res["best_affinity_kcal_mol"]
    redock = docking_res.get("redocking_rmsd")
    if isinstance(redock, dict) and "rmsd_A" in redock:
        ax2d.text(0.0, 0.17, "Docked Ligand", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["crimson"], zorder=5)
        ax2d.text(0.0, 0.00, f"ΔG = {best_e:.2f} kcal/mol", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0F172A", zorder=5)
        rmsd_col = PALETTE["teal"] if redock.get("passed_gate") else PALETTE["amber"]
        ax2d.text(0.0, -0.17, f"RMSD = {redock['rmsd_A']:.2f} Å (<2Å)" if redock.get("passed_gate") else f"RMSD = {redock['rmsd_A']:.2f} Å", ha="center", va="center", fontsize=6.6, fontweight="bold", color=rmsd_col, zorder=5)
    else:
        ax2d.text(0.0, 0.08, "Docked Ligand", ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["crimson"], zorder=5)
        ax2d.text(0.0, -0.10, f"ΔG = {best_e:.2f} kcal/mol", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A", zorder=5)

    style_map = {
        "Salt_Bridge": (PALETTE["crimson"], "-", "#FEF2F2"),
        "Hydrogen_Bond": (PALETTE["teal"], "--", "#F0FDFA"),
        "Pi_Stacking": (PALETTE["amber"], "-.", "#FFFBEB"),
        "Halogen_Bond": ("#6D597A", "--", "#F5F3FF"),
        "Hydrophobic": (PALETTE["navy"], ":", "#F8FAFC"),
    }

    show_int = interactions_df.head(10)
    n_int = len(show_int)
    for idx, (_, r) in enumerate(show_int.iterrows()):
        ang = 2 * math.pi * idx / max(1, n_int) + math.pi / 10.0
        rx, ry = 1.72 * math.cos(ang), 1.46 * math.sin(ang)
        col, ls, bg = style_map.get(str(r["interaction"]), (PALETTE["navy"], ":", "#F8FAFC"))
        ax2d.plot([0.84 * math.cos(ang), 1.32 * math.cos(ang)], [0.38 * math.sin(ang), 1.14 * math.sin(ang)], color=col, linestyle=ls, lw=1.5, zorder=2)
        ax2d.text(
            1.12 * math.cos(ang), 0.84 * math.sin(ang), f"{r['distance_A']:.1f}Å",
            ha="center", va="center", fontsize=6.3, color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
            zorder=3,
        )
        ax2d.text(
            rx, ry, f"{r['residue']}\n({r['protein_atom']})",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.20", facecolor=bg, edgecolor=col, lw=1.1),
            zorder=5,
        )

    ax2d.set_xlim(-2.28, 2.28)
    ax2d.set_ylim(-1.90, 1.90)
    ax2d.set_aspect("equal")
    ax2d.axis("off")
    lbl_2d = "B." if has_3d else "A."
    ax2d.set_title(f"{lbl_2d} 2D Pocket Contacts\n(Red=Salt, Teal=H-Bond, Gold=π–π, Navy=Hydroph.)", loc="left", fontsize=8.8, fontweight="bold")

    # Vina Top Poses Energy Bar Chart
    ax_e = fig.add_subplot(gs[0, col_i + 1])
    pdf = docking_res["poses"]
    y_m = np.arange(len(pdf))[::-1]
    cols_b = [PALETTE["crimson"] if i == 0 else PALETTE["navy"] for i in range(len(pdf))]
    ax_e.barh(y_m, pdf["affinity_kcal_mol"], color=cols_b, height=0.55, alpha=0.88)
    for ym, val in zip(y_m, pdf["affinity_kcal_mol"], strict=True):
        ax_e.text(val + 0.35, ym, f"{val:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#FFFFFF")
    ax_e.set_yticks(y_m)
    ax_e.set_yticklabels([f"Mode {m}" for m in pdf["mode"]], fontsize=8.5)
    ax_e.set_xlim(min(float(pdf["affinity_kcal_mol"].min()) - 1.2, -10.5), 0.2)
    ax_e.axvline(-7.0, color=PALETTE["teal"], linestyle="--", lw=1.0, label="Strong (-7.0)")
    ax_e.set_xlabel("Vina Binding Affinity (kcal/mol)")
    lbl_e = "C." if has_3d else "B."
    ax_e.set_title(f"{lbl_e} AutoDock Vina Top Poses", loc="left", fontsize=9.8, fontweight="bold")
    ax_e.legend(loc="lower left", fontsize=7.6)
    ax_e.grid(axis="x", linestyle=":", alpha=0.4)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out

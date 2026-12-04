"""Molecular docking (AutoDock Vina + OpenBabel/Meeko/RDKit), 3D interaction profiling & PyMOL ray-tracing."""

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


def fetch_rcsb_pdb(pdb_id: str, out_dir: str | Path) -> Path:
    """Download an official PDB structure from RCSB PDB if not already cached."""
    pid = pdb_id.strip().upper()
    dest = Path(out_dir) / f"{pid}.pdb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size < 1000:
        url = f"https://files.rcsb.org/download/{pid}.pdb"
        req = urllib.request.Request(url, headers={"User-Agent": "bioaudit-kit/0.3.0"})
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
            req = urllib.request.Request(url, headers={"User-Agent": "bioaudit-kit/0.3.0"})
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
            # Keep primary altLoc (' ' or 'A')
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


def _convert_with_openbabel(in_path: Path, in_fmt: str, out_path: Path, out_fmt: str, rigid_receptor: bool = False) -> Path:
    """Convert structure file via OpenBabel in-memory string API (Unicode/Chinese path safe on Windows)."""
    from openbabel import openbabel as ob

    ob.obErrorLog.SetOutputLevel(0)
    conv = ob.OBConversion()
    conv.SetInAndOutFormats(in_fmt, out_fmt)
    if rigid_receptor and out_fmt == "pdbqt":
        conv.AddOption("r", ob.OBConversion.OUTOPTIONS)  # rigid receptor (no ROOT/BRANCH)
    conv.AddOption("p", ob.OBConversion.GENOPTIONS, "7.4")  # protonate at physiological pH 7.4
    mol = ob.OBMol()
    raw_text = in_path.read_text(encoding="utf-8", errors="ignore")
    if not conv.ReadString(mol, raw_text):
        raise RuntimeError(f"OpenBabel failed to parse {in_path.name} as {in_fmt}")
    mol.AddHydrogens(False, True, 7.4)
    out_text = conv.WriteString(mol)
    out_path.write_text(out_text, encoding="utf-8")
    return out_path


def find_vina_binary(explicit_path: str | Path | None = None) -> Path | None:
    """Locate standalone AutoDock Vina binary via explicit path -> BIOAUDIT_VINA_BIN -> PATH."""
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
) -> dict[str, Any]:
    """Run real AutoDock Vina docking (OpenBabel PDBQT prep -> Vina CLI or Python API -> pose PDB + affinities)."""
    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    rec_pdb = Path(receptor_pdb)
    lig_in = Path(ligand_path)

    rec_pdbqt = work / f"{rec_pdb.stem}.pdbqt"
    _convert_with_openbabel(rec_pdb, "pdb", rec_pdbqt, "pdbqt", rigid_receptor=True)

    lig_fmt = lig_in.suffix.lstrip(".").lower()
    if lig_fmt == "pdbqt":
        lig_pdbqt = lig_in
    else:
        lig_pdbqt = work / f"{lig_in.stem}.pdbqt"
        _convert_with_openbabel(lig_in, lig_fmt, lig_pdbqt, "pdbqt", rigid_receptor=False)

    poses_pdbqt = work / f"{lig_in.stem}_docked_poses.pdbqt"
    top_pose_pdbqt = work / f"{lig_in.stem}_top1.pdbqt"
    pose_rows: list[dict[str, Any]] = []

    v_exe = find_vina_binary(vina_bin)
    if v_exe is not None:
        # Run C++ Vina binary inside a pure-ASCII tempdir with relative filenames (Unicode path safe on Windows)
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
        # Parse standard Vina table lines (supports Mode 1 integer 0 or float 0.000 RMSD)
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
    _convert_with_openbabel(top_pose_pdbqt, "pdbqt", top_pose_pdb, "pdb", rigid_receptor=False)

    poses_df = pd.DataFrame(pose_rows)
    poses_df.to_csv(work / "vina_docking_affinities.csv", index=False)

    return {
        "best_affinity_kcal_mol": float(poses_df.iloc[0]["affinity_kcal_mol"]),
        "poses": poses_df,
        "receptor_pdb": rec_pdb,
        "receptor_pdbqt": rec_pdbqt,
        "ligand_pdbqt": lig_pdbqt,
        "top_pose_pdb": top_pose_pdb,
        "all_poses_pdbqt": poses_pdbqt,
        "box_center": box_center,
        "box_size": box_size,
    }


def _parse_pdb_atoms(pdb_path: Path) -> pd.DataFrame:
    rows = []
    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            atom_name = line[12:16].strip()
            res_name = line[17:20].strip()
            chain = line[21:22].strip() or "A"
            res_seq = line[22:26].strip()
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            elem = line[76:78].strip().upper() if len(line) >= 78 and line[76:78].strip() else atom_name[0].upper()
            if elem == "H":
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


def profile_binding_interactions(
    receptor_pdb: str | Path,
    ligand_pdb: str | Path,
    hbond_cutoff: float = 3.5,
    hydrophobic_cutoff: float = 4.0,
) -> pd.DataFrame:
    """Compute exact heavy-atom protein–ligand interactions (H-bonds & hydrophobic contacts)."""
    rec = _parse_pdb_atoms(Path(receptor_pdb))
    lig = _parse_pdb_atoms(Path(ligand_pdb))
    if rec.empty or lig.empty:
        return pd.DataFrame(columns=["residue", "chain", "resseq", "protein_atom", "ligand_atom", "interaction", "distance_A"])

    rc = rec[["x", "y", "z"]].to_numpy(dtype=float)
    lc = lig[["x", "y", "z"]].to_numpy(dtype=float)
    # Pairwise Euclidean distance matrix (n_rec x n_lig)
    diff = rc[:, None, :] - lc[None, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=2))

    hits = np.argwhere(dists <= hydrophobic_cutoff)
    rows = []
    polar = {"N", "O", "F", "S"}
    for ri, li in hits:
        d = float(dists[ri, li])
        r_row = rec.iloc[ri]
        l_row = lig.iloc[li]
        re, le = r_row["elem"], l_row["elem"]
        if re in polar and le in polar and d <= hbond_cutoff:
            itype = "Hydrogen_Bond"
        elif re == "C" and le == "C" and d <= hydrophobic_cutoff:
            itype = "Hydrophobic"
        elif d <= 3.6:
            itype = "Polar_Contact"
        else:
            continue
        rows.append(
            {
                "residue": r_row["resid"],
                "chain": r_row["chain"],
                "resseq": r_row["resseq"],
                "protein_atom": r_row["atom"],
                "ligand_atom": l_row["atom"],
                "interaction": itype,
                "distance_A": round(d, 2),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Deduplicate to shortest contact per residue + interaction type
    df = df.sort_values("distance_A").drop_duplicates(subset=["residue", "interaction"], keep="first")
    return df.sort_values(["interaction", "distance_A"]).reset_index(drop=True)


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
    import pymol
    from pymol import cmd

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
            hb_res = interactions_df[interactions_df["interaction"] == "Hydrogen_Bond"]["resseq"].astype(str).unique().tolist()
            other_res = interactions_df[interactions_df["interaction"] != "Hydrogen_Bond"]["resseq"].astype(str).unique().tolist()
            top_res = (hb_res + [r for r in other_res if r not in hb_res])[:5]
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
    fig = plt.figure(figsize=(14.4, 5.4) if has_3d else (10.5, 4.8))
    gs = fig.add_gridspec(1, 3 if has_3d else 2, width_ratios=[1.45, 1.25, 0.95] if has_3d else [1.25, 0.95], wspace=0.28)

    col_i = 0
    if has_3d:
        ax3d = fig.add_subplot(gs[0, 0])
        ax3d.imshow(plt.imread(str(pymol_3d_png)))
        ax3d.axis("off")
        ax3d.set_title(f"A. 3D Binding Mode (PyMOL Ray-Traced)\n{complex_title}", loc="left", fontsize=9.8, fontweight="bold")
        col_i = 1

    # Radial 2D protein-ligand interaction schematic (LigPlot-inspired)
    ax2d = fig.add_subplot(gs[0, col_i])
    ax2d.add_patch(
        patches.FancyBboxPatch(
            (-0.56, -0.24), 1.12, 0.48,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor="#FEF2F2", edgecolor=PALETTE["crimson"], lw=1.8, zorder=4,
        )
    )
    best_e = docking_res["best_affinity_kcal_mol"]
    ax2d.text(0.0, 0.08, "Docked Ligand", ha="center", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["crimson"], zorder=5)
    ax2d.text(0.0, -0.10, f"ΔG = {best_e:.2f} kcal/mol", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A", zorder=5)

    show_int = interactions_df.head(10)
    n_int = len(show_int)
    for idx, (_, r) in enumerate(show_int.iterrows()):
        ang = 2 * math.pi * idx / max(1, n_int) + math.pi / 10.0
        rx, ry = 1.38 * math.cos(ang), 1.20 * math.sin(ang)
        is_hb = r["interaction"] == "Hydrogen_Bond"
        col = PALETTE["teal"] if is_hb else PALETTE["navy"]
        ls = "--" if is_hb else ":"
        ax2d.plot([0.52 * math.cos(ang), 1.02 * math.cos(ang)], [0.26 * math.sin(ang), 0.92 * math.sin(ang)], color=col, linestyle=ls, lw=1.5, zorder=2)
        ax2d.text(
            0.77 * math.cos(ang), 0.62 * math.sin(ang), f"{r['distance_A']:.1f}Å",
            ha="center", va="center", fontsize=6.5, color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
            zorder=3,
        )
        ax2d.text(
            rx, ry, f"{r['residue']}\n({r['protein_atom']})",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0FDFA" if is_hb else "#F8FAFC", edgecolor=col, lw=1.1),
            zorder=5,
        )

    ax2d.set_xlim(-1.88, 1.88)
    ax2d.set_ylim(-1.62, 1.62)
    ax2d.set_aspect("equal")
    ax2d.axis("off")
    lbl_2d = "B." if has_3d else "A."
    ax2d.set_title(f"{lbl_2d} 2D Pocket Contacts\n(Teal = H-Bond, Navy = Hydrophobic)", loc="left", fontsize=9.2, fontweight="bold")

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

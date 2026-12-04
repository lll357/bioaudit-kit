"""Automated Markdown & Word (.docx) executive audit report builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Zero-dependency GitHub-flavored markdown table formatter."""
    cols = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join([":---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in df.columns:
            v = row[c]
            vals.append(f"{v:.4g}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def build_executive_briefing(
    study_title: str,
    verdicts: list[dict[str, Any]],
    summary_tables: dict[str, pd.DataFrame],
    figure_paths: list[tuple[str, Path]],
    out_md: str | Path,
    out_docx: str | Path,
) -> tuple[Path, Path]:
    """Write synchronized Markdown + Word (.docx) executive briefing with embedded 300 DPI figures."""
    md_lines = [
        f"# {study_title}",
        "",
        "## 1. Executive 4-Tier Verdicts",
        "",
        "| Target | Verdict | Raw Effect (P) | Adjusted Effect (P) | Rationale |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for v in verdicts:
        md_lines.append(
            f"| `{v['target']}` | **{v['tier']}** | {v['raw_effect']:+.3f} (`P={v['raw_p']:.2e}`) | "
            f"{v['adjusted_effect']:+.3f} (`P={v['adjusted_p']:.2e}`) | {v['rationale']} |"
        )
    md_lines.append("")

    for tbl_title, df in summary_tables.items():
        md_lines.append(f"## {tbl_title}")
        md_lines.append("")
        if not df.empty:
            md_lines.append(_df_to_markdown(df.head(12)))
        else:
            md_lines.append("_No rows available._")
        md_lines.append("")

    if figure_paths:
        md_lines.append("## Figures")
        md_lines.append("")
        for cap, p in figure_paths:
            md_lines.append(f"### {cap}")
            md_lines.append(f"![{cap}]({p.name})")
            md_lines.append("")

    md_path = Path(out_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Word DOCX generation
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    h = doc.add_heading(study_title, level=0)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    doc.add_heading("1. Executive 4-Tier Verdicts", level=1)
    vtbl = doc.add_table(rows=1, cols=5)
    vtbl.style = "Light Grid Accent 1"
    headers = ["Target", "Verdict", "Raw (P)", "Adjusted (P)", "Rationale"]
    for i, text in enumerate(headers):
        vtbl.rows[0].cells[i].text = text
    for v in verdicts:
        row = vtbl.add_row().cells
        row[0].text = str(v["target"])
        row[1].text = str(v["tier"])
        row[2].text = f"{v['raw_effect']:+.3f} (P={v['raw_p']:.2e})"
        row[3].text = f"{v['adjusted_effect']:+.3f} (P={v['adjusted_p']:.2e})"
        row[4].text = str(v["rationale"])

    for tbl_title, df in summary_tables.items():
        doc.add_heading(tbl_title, level=1)
        if df.empty:
            doc.add_paragraph("No rows available.")
            continue
        show = df.head(10).copy()
        t = doc.add_table(rows=1, cols=len(show.columns))
        t.style = "Light Grid Accent 1"
        for c_i, col in enumerate(show.columns):
            t.rows[0].cells[c_i].text = str(col)
        for _, r in show.iterrows():
            cells = t.add_row().cells
            for c_i, col in enumerate(show.columns):
                val = r[col]
                if isinstance(val, float):
                    cells[c_i].text = f"{val:.4g}"
                else:
                    cells[c_i].text = str(val)

    if figure_paths:
        doc.add_heading("Figures", level=1)
        for cap, p in figure_paths:
            if p.exists():
                doc.add_paragraph(cap, style="Heading 2")
                doc.add_picture(str(p), width=Inches(6.2))

    docx_path = Path(out_docx)
    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))
    return md_path, docx_path

"""Automated Markdown, Word (.docx), and Self-Contained Interactive HTML Audit Report Builder."""

from __future__ import annotations

import base64
import html
import json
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


def _df_to_html_table(df: pd.DataFrame, max_rows: int = 15) -> str:
    if df.empty:
        return "<p class='muted'>No rows available.</p>"
    show = df.head(max_rows)
    ths = "".join(f"<th>{html.escape(str(c))}</th>" for c in show.columns)
    trs = []
    for _, r in show.iterrows():
        tds = []
        for c in show.columns:
            v = r[c]
            txt = f"{v:.4g}" if isinstance(v, float) else str(v)
            tds.append(f"<td>{html.escape(txt)}</td>")
        trs.append("<tr>" + "".join(tds) + "</tr>")
    return f"<div class='tbl-wrap'><table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"


def _tier_badge_class(tier: str) -> str:
    t = tier.lower()
    if "tier 1" in t:
        return "badge-t1"
    if "tier 2" in t:
        return "badge-t2"
    if "tier 4" in t:
        return "badge-t4"
    return "badge-t3"


def build_html_audit_dashboard(
    study_title: str,
    verdicts: list[dict[str, Any]],
    summary_tables: dict[str, pd.DataFrame],
    figure_paths: list[tuple[str, Path]],
    out_html: str | Path,
    provenance: dict[str, Any] | None = None,
) -> Path:
    """Write a zero-dependency, self-contained HTML audit dashboard with base64-embedded 300 DPI figures."""
    verdict_cards = []
    for v in verdicts:
        cls = _tier_badge_class(str(v.get("tier", "")))
        verdict_cards.append(
            f"""
            <div class="verdict-card">
              <div class="v-head">
                <span class="v-target">{html.escape(str(v.get("target", "")))}</span>
                <span class="badge {cls}">{html.escape(str(v.get("tier", "")))}</span>
              </div>
              <div class="v-metrics">
                <div><small>Raw Effect</small><strong>{v['raw_effect']:+.3f}</strong> <span>(P={v['raw_p']:.2e})</span></div>
                <div><small>Adjusted Effect</small><strong>{v['adjusted_effect']:+.3f}</strong> <span>(P={v['adjusted_p']:.2e})</span></div>
              </div>
              <p class="v-rationale">{html.escape(str(v.get("rationale", "")))}</p>
            </div>
            """
        )

    table_sections = []
    for tbl_title, df in summary_tables.items():
        table_sections.append(
            f"<section class='card'><h2>{html.escape(tbl_title)}</h2>{_df_to_html_table(df)}</section>"
        )

    fig_sections = []
    for cap, p in figure_paths:
        fp = Path(p)
        if fp.exists():
            b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
            fig_sections.append(
                f"""
                <figure class="fig-card">
                  <img src="data:image/png;base64,{b64}" alt="{html.escape(cap)}" loading="lazy" />
                  <figcaption>{html.escape(cap)}</figcaption>
                </figure>
                """
            )

    prov_block = ""
    if provenance:
        prov_pretty = html.escape(json.dumps(provenance, indent=2, ensure_ascii=False))
        prisma_items = "".join(
            f"<li><strong>{html.escape(str(s['stage']))}</strong>: {s['n_before']} → {s['n_after']} "
            f"(excluded {s['n_excluded']}; {html.escape(str(s['reason']))})</li>"
            for s in provenance.get("prisma", [])
        )
        prisma_html = f"<ul class='prisma'>{prisma_items}</ul>" if prisma_items else ""
        prov_block = f"""
        <section class="card">
          <h2>Reproducibility &amp; Provenance Audit</h2>
          {prisma_html}
          <details>
            <summary>Inspect Full Runtime Provenance JSON (Seed, SHA256, Python/R Packages)</summary>
            <pre>{prov_pretty}</pre>
          </details>
        </section>
        """

    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(study_title)}</title>
<style>
  :root {{
    --bg: #F8FAFC; --card: #FFFFFF; --ink: #0F172A; --muted: #475569;
    --line: #E2E8F0; --navy: #1B365D; --teal: #0F766E; --crimson: #B91C1C;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--ink); line-height: 1.55; }}
  header {{ background: linear-gradient(135deg, #1B365D 0%, #0F172A 100%); color: #FFF; padding: 28px 24px; }}
  header h1 {{ margin: 0 0 6px; font-size: 1.45rem; letter-spacing: -0.01em; }}
  header p {{ margin: 0; opacity: 0.85; font-size: 0.9rem; }}
  main {{ max-width: 1120px; margin: 22px auto 48px; padding: 0 18px; display: grid; gap: 18px; }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 18px 20px;
           box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
  .card h2 {{ margin: 0 0 12px; font-size: 1.08rem; color: var(--navy); border-bottom: 1px solid var(--line); padding-bottom: 8px; }}
  .verdict-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 14px; }}
  .verdict-card {{ border: 1px solid var(--line); border-radius: 8px; padding: 14px; background: #FCFDFE; }}
  .v-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }}
  .v-target {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-weight: 700; font-size: 1.02rem; }}
  .badge {{ font-size: 0.76rem; font-weight: 700; padding: 3px 9px; border-radius: 999px; }}
  .badge-t1 {{ background: #DCFCE7; color: #166534; }}
  .badge-t2 {{ background: #CCFBF1; color: #115E59; }}
  .badge-t3 {{ background: #FEF3C7; color: #92400E; }}
  .badge-t4 {{ background: #FEE2E2; color: #991B1B; }}
  .v-metrics {{ display: flex; gap: 18px; font-size: 0.88rem; margin-bottom: 8px; flex-wrap: wrap; }}
  .v-metrics small {{ display: block; color: var(--muted); font-size: 0.72rem; text-transform: uppercase; }}
  .v-rationale {{ margin: 0; font-size: 0.86rem; color: var(--muted); }}
  .tbl-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid var(--line); text-align: left; white-space: nowrap; }}
  th {{ background: #F1F5F9; color: var(--navy); font-weight: 600; }}
  tr:hover td {{ background: #F8FAFC; }}
  .fig-grid {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
  .fig-card {{ margin: 0; border: 1px solid var(--line); border-radius: 8px; padding: 12px; background: #FFF; }}
  .fig-card img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}
  .fig-card figcaption {{ margin-top: 8px; font-size: 0.86rem; font-weight: 600; color: var(--navy); }}
  details summary {{ cursor: pointer; font-weight: 600; color: var(--teal); font-size: 0.88rem; }}
  pre {{ background: #0F172A; color: #E2E8F0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 0.78rem; }}
  .prisma {{ margin: 0 0 12px; padding-left: 20px; font-size: 0.88rem; }}
  .muted {{ color: var(--muted); font-style: italic; }}
  @media print {{ header {{ background: #1B365D !important; -webkit-print-color-adjust: exact; }} .card {{ break-inside: avoid; }} }}
</style>
</head>
<body>
  <header>
    <h1>{html.escape(study_title)}</h1>
    <p>Generated by bioaudit-kit &middot; Self-contained reproducible multi-omics audit dashboard</p>
  </header>
  <main>
    {"<section class='card'><h2>1. Executive 4-Tier Verdicts</h2><div class='verdict-grid'>" + "".join(verdict_cards) + "</div></section>" if verdict_cards else ""}
    {"".join(table_sections)}
    {"<section class='card'><h2>Publication Figures (300 DPI)</h2><div class='fig-grid'>" + "".join(fig_sections) + "</div></section>" if fig_sections else ""}
    {prov_block}
  </main>
</body>
</html>
"""
    html_path = Path(out_html)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(doc_html, encoding="utf-8")
    return html_path


def build_executive_briefing(
    study_title: str,
    verdicts: list[dict[str, Any]],
    summary_tables: dict[str, pd.DataFrame],
    figure_paths: list[tuple[str, Path]],
    out_md: str | Path,
    out_docx: str | Path,
    out_html: str | Path | None = None,
    provenance: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write synchronized Markdown + Word (.docx) (+ optional self-contained HTML) executive briefing."""
    md_lines = [f"# {study_title}", ""]
    if verdicts:
        md_lines.extend(
            [
                "## 1. Executive 4-Tier Verdicts",
                "",
                "| Target | Verdict | Raw Effect (P) | Adjusted Effect (P) | Rationale |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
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

    if verdicts:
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

    if out_html is not None:
        build_html_audit_dashboard(
            study_title=study_title,
            verdicts=verdicts,
            summary_tables=summary_tables,
            figure_paths=figure_paths,
            out_html=out_html,
            provenance=provenance,
        )
    return md_path, docx_path

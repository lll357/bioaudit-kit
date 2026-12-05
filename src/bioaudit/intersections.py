"""Multi-omics intersection & flow visualizations: Publication UpSet, 3-Layer Bezier Sankey, and Venn."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .plotting import PALETTE, apply_publication_style

JEWEL_COLORS = [
    "#1B4965",
    "#E63946",
    "#2A9D8F",
    "#E9C46A",
    "#6D597A",
    "#F4A261",
    "#457B9D",
    "#264653",
]


def compute_set_intersections(
    sets_dict: dict[str, set[str] | list[str]],
    background_size: int | None = None,
) -> dict[str, Any]:
    """Compute exact exclusive intersection counts, pairwise Jaccard, and Fisher exact P-values."""
    clean_sets = {k: set(v) for k, v in sets_dict.items()}
    names = list(clean_sets.keys())
    universe = set().union(*clean_sets.values()) if clean_sets else set()
    bg_n = int(background_size) if background_size is not None else max(len(universe) * 5, 1000)

    # Exclusive membership signature per element
    combo_counts: Counter[tuple[str, ...]] = Counter()
    combo_members: dict[tuple[str, ...], list[str]] = {}
    for elem in sorted(universe):
        sig = tuple(k for k in names if elem in clean_sets[k])
        combo_counts[sig] += 1
        combo_members.setdefault(sig, []).append(elem)

    excl_rows = []
    for sig, cnt in combo_counts.most_common():
        excl_rows.append(
            {
                "sets": " & ".join(sig),
                "degree": len(sig),
                "count": int(cnt),
                "members_preview": ";".join(combo_members[sig][:10]),
            }
        )

    # Pairwise Jaccard & Fisher exact overlap
    pair_rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = clean_sets[names[i]], clean_sets[names[j]]
            inter = len(a & b)
            union = len(a | b)
            jacc = inter / union if union > 0 else 0.0
            table = [[inter, len(a - b)], [len(b - a), max(0, bg_n - union)]]
            _, fisher_p = stats.fisher_exact(table, alternative="greater")
            pair_rows.append(
                {
                    "set_a": names[i],
                    "set_b": names[j],
                    "n_a": len(a),
                    "n_b": len(b),
                    "n_overlap": inter,
                    "jaccard": float(jacc),
                    "fisher_p": float(fisher_p),
                }
            )

    return {
        "set_sizes": {k: len(v) for k, v in clean_sets.items()},
        "exclusive_intersections": pd.DataFrame(excl_rows),
        "pairwise_overlap": pd.DataFrame(pair_rows),
        "core_all_shared": sorted(set.intersection(*clean_sets.values())) if clean_sets else [],
    }


def plot_upset_publication(
    sets_dict: dict[str, set[str] | list[str]],
    out_path: str | Path,
    max_intersections: int = 12,
    title: str = "Multi-Omics Gene Set Intersections (UpSet)",
) -> Path:
    """Publication-grade UpSet plot: vertical intersection bars + connected dot matrix + set-size bars."""
    apply_publication_style()
    clean_sets = {k: set(v) for k, v in sets_dict.items()}
    # Order sets by descending size
    set_names = sorted(clean_sets.keys(), key=lambda k: len(clean_sets[k]), reverse=True)
    n_sets = len(set_names)

    # Exclusive combos
    universe = set().union(*clean_sets.values())
    combo_counts: Counter[tuple[bool, ...]] = Counter()
    for elem in universe:
        mask = tuple(elem in clean_sets[s] for s in set_names)
        combo_counts[mask] += 1
    top_combos = combo_counts.most_common(max_intersections)
    n_cols = len(top_combos)

    max_lbl_len = max((len(s) for s in set_names), default=10)
    lbl_ratio = max(1.25, min(3.0, max_lbl_len * 0.095))
    fig = plt.figure(figsize=(max(9.8, 0.56 * n_cols + 3.8 + lbl_ratio * 1.15), max(5.2, 0.54 * n_sets + 3.2)))
    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        width_ratios=[1.25, lbl_ratio, max(3.2, n_cols * 0.44)],
        height_ratios=[1.65, max(1.15, n_sets * 0.30)],
        hspace=0.06, wspace=0.08,
    )

    ax_top = fig.add_subplot(gs[0, 2])
    ax_mat = fig.add_subplot(gs[1, 2], sharex=ax_top)
    ax_lbl = fig.add_subplot(gs[1, 1], sharey=ax_mat)
    ax_left = fig.add_subplot(gs[1, 0], sharey=ax_mat)
    fig.add_subplot(gs[0, 0]).axis("off")
    fig.add_subplot(gs[0, 1]).axis("off")

    x = np.arange(n_cols)
    counts = [c for _, c in top_combos]
    degrees = [sum(m) for m, _ in top_combos]
    bar_colors = [PALETTE["crimson"] if d == n_sets else (PALETTE["teal"] if d >= 2 else PALETTE["navy"]) for d in degrees]

    bars = ax_top.bar(x, counts, width=0.58, color=bar_colors, edgecolor="none", alpha=0.92, zorder=3)
    for b, cnt in zip(bars, counts, strict=True):
        ax_top.text(
            b.get_x() + b.get_width() / 2.0, cnt + max(counts) * 0.025, str(cnt),
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E293B",
        )
    ax_top.set_ylabel("Intersection Size", fontsize=9.0, fontweight="bold")
    ax_top.set_ylim(0, max(counts) * 1.18)
    ax_top.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_top.grid(axis="y", linestyle=":", alpha=0.45)
    ax_top.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=12)

    # Dot matrix
    y_rows = np.arange(n_sets)[::-1]
    for r_i in range(n_sets):
        if r_i % 2 == 0:
            ax_mat.axhspan(y_rows[r_i] - 0.42, y_rows[r_i] + 0.42, color="#F8FAFC", zorder=0)

    for col_i, (mask, _) in enumerate(top_combos):
        active_y = [y_rows[r_i] for r_i, flag in enumerate(mask) if flag]
        inactive_y = [y_rows[r_i] for r_i, flag in enumerate(mask) if not flag]
        ax_mat.scatter([col_i] * len(inactive_y), inactive_y, s=68, color="#E2E8F0", zorder=2)
        if len(active_y) >= 2:
            ax_mat.plot([col_i, col_i], [min(active_y), max(active_y)], color="#1E293B", lw=2.0, zorder=3)
        dot_col = PALETTE["crimson"] if len(active_y) == n_sets else "#1E293B"
        ax_mat.scatter([col_i] * len(active_y), active_y, s=86, color=dot_col, zorder=4)

    ax_mat.set_xlim(-0.6, n_cols - 0.4)
    ax_mat.set_ylim(-0.6, n_sets - 0.4)
    ax_mat.set_xticks([])
    ax_mat.set_yticks(y_rows)
    ax_mat.set_yticklabels([])
    for sp in ("top", "right", "bottom", "left"):
        ax_mat.spines[sp].set_visible(False)

    # Dedicated center gutter for crisp set labels (zero overlap)
    ax_lbl.set_xlim(0, 1)
    ax_lbl.set_xticks([])
    ax_lbl.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax_lbl.spines[sp].set_visible(False)
    for r_i, sname in enumerate(set_names):
        ax_lbl.text(0.5, y_rows[r_i], sname, ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0F172A")

    # Left horizontal set-size bars
    sizes = [len(clean_sets[s]) for s in set_names]
    ax_left.barh(y_rows, sizes, height=0.56, color=JEWEL_COLORS[:n_sets], alpha=0.88)
    ax_left.invert_xaxis()
    ax_left.set_yticks([])
    ax_left.set_xlabel("Set Size", fontsize=8.8, fontweight="bold")
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["left"].set_visible(False)
    ax_left.grid(axis="x", linestyle=":", alpha=0.4)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_sankey_three_layer(
    links_df: pd.DataFrame,
    col_a: str,
    col_b: str,
    col_c: str,
    weight_col: str,
    out_path: str | Path,
    title: str = "Multi-Omics Target → Pathway → Drug Sankey Flow",
    layer_labels: tuple[str, str, str] | None = None,
) -> Path:
    """Publication 3-layer smooth cubic Bezier Sankey diagram."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    layers = [col_a, col_b, col_c]
    xs = [0.12, 0.50, 0.88]
    node_w = 0.032

    # Compute node totals & vertical layout per layer
    layout: dict[tuple[int, str], tuple[float, float, str]] = {}
    for l_idx, col in enumerate(layers):
        totals = links_df.groupby(col)[weight_col].sum().sort_values(ascending=False)
        n_nodes = len(totals)
        gap = 0.032
        avail_h = 0.80 - gap * max(0, n_nodes - 1)
        total_sum = float(totals.sum())
        cursor = 0.88
        for n_i, (node, val) in enumerate(totals.items()):
            h = avail_h * (float(val) / total_sum)
            y0 = cursor - h
            color = JEWEL_COLORS[(n_i + l_idx * 2) % len(JEWEL_COLORS)]
            layout[(l_idx, str(node))] = (y0, cursor, color)
            rect = patches.FancyBboxPatch(
                (xs[l_idx] - node_w / 2.0, y0), node_w, h,
                boxstyle="round,pad=0.002,rounding_size=0.006",
                facecolor=color, edgecolor="#FFFFFF", lw=0.9, zorder=5,
            )
            ax.add_patch(rect)
            # Label placement
            if l_idx == 0:
                ax.text(xs[l_idx] - node_w / 2.0 - 0.015, 0.5 * (y0 + cursor), str(node), ha="right", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")
            elif l_idx == 2:
                ax.text(xs[l_idx] + node_w / 2.0 + 0.015, 0.5 * (y0 + cursor), str(node), ha="left", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")
            else:
                ax.text(
                    xs[l_idx], 0.5 * (y0 + cursor), str(node), ha="center", va="center", fontsize=7.6, fontweight="bold",
                    color="#0F172A",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor=color, lw=0.8, alpha=0.92),
                    zorder=7,
                )
            cursor = y0 - gap

    # Draw smooth cubic Bezier ribbons between layer 0->1 and 1->2
    for l_from, l_to in ((0, 1), (1, 2)):
        c_from, c_to = layers[l_from], layers[l_to]
        agg = links_df.groupby([c_from, c_to])[weight_col].sum().reset_index()
        from_totals = links_df.groupby(c_from)[weight_col].sum().to_dict()
        to_totals = links_df.groupby(c_to)[weight_col].sum().to_dict()
        from_cur = {k: layout[(l_from, str(k))][1] for k in from_totals}
        to_cur = {k: layout[(l_to, str(k))][1] for k in to_totals}

        x0 = xs[l_from] + node_w / 2.0
        x1 = xs[l_to] - node_w / 2.0
        xm = 0.5 * (x0 + x1)

        for _, row in agg.iterrows():
            nf, nt, w = str(row[c_from]), str(row[c_to]), float(row[weight_col])
            fy0, fy1, fcol = layout[(l_from, nf)]
            ty0, ty1, _ = layout[(l_to, nt)]
            hf = (fy1 - fy0) * (w / float(from_totals[nf]))
            ht = (ty1 - ty0) * (w / float(to_totals[nt]))

            ya_top = from_cur[nf]
            ya_bot = ya_top - hf
            from_cur[nf] = ya_bot

            yb_top = to_cur[nt]
            yb_bot = yb_top - ht
            to_cur[nt] = yb_bot

            verts = [
                (x0, ya_top), (xm, ya_top), (xm, yb_top), (x1, yb_top),
                (x1, yb_bot), (xm, yb_bot), (xm, ya_bot), (x0, ya_bot),
                (x0, ya_top),
            ]
            codes = [
                mpath.Path.MOVETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
                mpath.Path.LINETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
                mpath.Path.CLOSEPOLY,
            ]
            ax.add_patch(patches.PathPatch(mpath.Path(verts, codes), facecolor=fcol, edgecolor="none", alpha=0.35, zorder=2))

    # Column headers
    hdrs = layer_labels or (col_a, col_b, col_c)
    for lx, htxt in zip(xs, hdrs, strict=True):
        ax.text(lx, 0.94, htxt, ha="center", va="center", fontsize=9.5, fontweight="bold", color=PALETTE["navy"])

    ax.set_xlim(-0.06, 1.08)
    ax.set_ylim(0.02, 0.99)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=8)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_venn_publication(
    sets_dict: dict[str, set[str] | list[str]],
    out_path: str | Path,
    title: str = "Shared Biomarker Intersection (Venn)",
) -> Path:
    """Clean 3-set (or 2-set) jewel-tone Venn diagram with exact exclusive region counts."""
    apply_publication_style()
    names = list(sets_dict.keys())
    if len(names) not in (2, 3):
        raise ValueError("plot_venn_publication supports 2 or 3 sets (use plot_upset_publication for >=4 sets).")
    sets = [set(sets_dict[k]) for k in names]

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    if len(names) == 2:
        centers = [(-0.55, 0.0), (0.55, 0.0)]
        r = 1.05
        cols = [PALETTE["navy"], PALETTE["crimson"]]
        for (cx, cy), col, nm, s in zip(centers, cols, names, sets, strict=True):
            ax.add_patch(patches.Circle((cx, cy), r, facecolor=col, edgecolor=col, lw=1.6, alpha=0.28))
            ax.text(cx * 1.45, 1.22, f"{nm}\n(n={len(s)})", ha="center", va="center", fontsize=9.2, fontweight="bold", color=col)
        a, b = sets
        ax.text(-0.92, 0.0, str(len(a - b)), ha="center", va="center", fontsize=11.5, fontweight="bold")
        ax.text(0.92, 0.0, str(len(b - a)), ha="center", va="center", fontsize=11.5, fontweight="bold")
        ax.text(0.0, 0.0, str(len(a & b)), ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A")
    else:
        centers = [(-0.58, 0.35), (0.58, 0.35), (0.0, -0.58)]
        r = 1.02
        cols = [PALETTE["navy"], PALETTE["crimson"], PALETTE["teal"]]
        lbl_pos = [(-1.25, 1.38), (1.25, 1.38), (0.0, -1.78)]
        for (cx, cy), (lx, ly), col, nm, s in zip(centers, lbl_pos, cols, names, sets, strict=True):
            ax.add_patch(patches.Circle((cx, cy), r, facecolor=col, edgecolor=col, lw=1.6, alpha=0.25))
            ax.text(lx, ly, f"{nm}\n(n={len(s)})", ha="center", va="center", fontsize=8.8, fontweight="bold", color=col)
        a, b, c = sets
        regions = [
            (-0.92, 0.55, len(a - b - c)),
            (0.92, 0.55, len(b - a - c)),
            (0.0, -1.05, len(c - a - b)),
            (0.0, 0.62, len((a & b) - c)),
            (-0.52, -0.22, len((a & c) - b)),
            (0.52, -0.22, len((b & c) - a)),
            (0.0, 0.06, len(a & b & c)),
        ]
        for rx, ry, cnt in regions:
            ax.text(rx, ry, str(cnt), ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0F172A")

    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-2.05, 1.75)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="center", fontsize=11, fontweight="bold", pad=8)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out

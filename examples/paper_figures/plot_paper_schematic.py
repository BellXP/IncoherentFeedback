#!/usr/bin/env python3
"""Two-Tier Mechanism Schematic (Fig. 1).

Top tier (a): Tracing and eliminating massive activations at the output
Softmax boundary (coupled AdamW basis vs. foldable HadaSmooth decoupling).
Bottom tier (b): Extrapolating across linear boundary projections via
pointwise shift invariance (Softmax MoE, Sigmoid+ALF, Causal Attention).

Renders `fig_mechanism_schematic.{pdf,png}` (exact 1:1 two-column
width 6.75 x 2.88 in, isotropic 1 du == 18.0 pt) with pure static Type 42
InterPlot typography and six programmatic overlap/stroke/font audit gates.
"""

from __future__ import annotations

import glob
import math
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Bbox
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FIG_DIR = os.path.join(SCRIPT_DIR, "figs")
FIG_BASE_DIR = os.environ.get("INCOHERE_FIG_DIR", os.environ.get("HADASMOOTH_FIG_DIR", DEFAULT_FIG_DIR))
PDF_DIR = os.environ.get("INCOHERE_PDF_DIR", os.environ.get("HADASMOOTH_PDF_DIR", FIG_BASE_DIR))
PNG_DIR = os.environ.get("INCOHERE_PNG_DIR", os.environ.get("HADASMOOTH_PNG_DIR", FIG_BASE_DIR))
STEM = "fig_mechanism_schematic"

# Semantic Palette (High-Contrast Ink & Colorblind-Safe Lanes)
BLACK = "#111111"
DARK = "#27272A"
SLATE = "#64748B"
MUTED = "#94A3B8"
DIVIDER = "#E2E8F0"
SIG_INK = "#334155"

COBALT = "#1D5FD6"
COBALT_HI = "#2563EB"
COBALT_SOFT = "#EFF6FF"
COBALT_LANE = "#F5F9FF"
COBALT_EDGE = "#93C5FD"
BADGE_BLUE = "#DBEAFE"

TEAL = "#0F766E"
TEAL_LANE = "#F2FBF9"
TEAL_CELL = "#CCFBF1"
TEAL_ROW_HI = "#99F6E4"

AMBER = "#D97706"
AMBER_DARK = "#B45309"
AMBER_SOFT = "#FFFBEB"

CRIMSON = "#DC2626"
CRIMSON_DARK = "#B91C1C"
CRIMSON_SOFT = "#FEF2F2"
CRIMSON_LANE = "#FFF8F8"

TRUNK_FILL = "#F8FAFC"
TIER_A_FILL = "#FCFDFF"
TIER_B_FILL = "#FAFAFC"
WHITE = "#FFFFFF"


def register_interplot() -> str:
    """Register pure-static InterPlot TTFs from standard lab locations."""
    env_dir = os.environ.get(
        "INCOHERE_FONT_DIR",
        os.environ.get("HADASMOOTH_FONT_DIR", os.environ.get("LAB_FONTS_DIR", "")),
    ).strip()
    raw_dirs = (
        env_dir,
        os.path.join(env_dir, "inter-plot") if env_dir else "",
        os.path.join(SCRIPT_DIR, "fonts"),
        os.path.expanduser("~/.fonts/inter-plot"),
    )
    seen: set[str] = set()
    for d in raw_dirs:
        if not d or d in seen:
            continue
        seen.add(d)
        if os.path.isdir(d):
            ttfs = sorted(glob.glob(os.path.join(d, "*.ttf")))
            if ttfs:
                for p in ttfs:
                    fm.fontManager.addfont(p)
                return "InterPlot"
    raise RuntimeError(
        "InterPlot TTFs not found in INCOHERE_FONT_DIR, HADASMOOTH_FONT_DIR, LAB_FONTS_DIR, ./fonts, or ~/.fonts/inter-plot"
    )


def apply_style() -> str:
    """Configure unhinted Type 42 InterPlot typography and upright custom mathtext."""
    fn = register_interplot()
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [fn, "Liberation Sans", "Helvetica", "Arial"],
        "text.hinting": "none",
        "mathtext.fontset": "custom",
        "mathtext.rm": fn,
        "mathtext.it": fn,
        "mathtext.bf": f"{fn}:bold",
        "mathtext.bfit": f"{fn}:bold",
        "mathtext.cal": f"{fn}:bold",
        "mathtext.fallback": "stixsans",
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
    })
    return fn


def pt_to_data_scale(ax: plt.Axes) -> tuple[float, float]:
    """Return (data_units_per_pt_x, data_units_per_pt_y) on linear axes."""
    fig = ax.figure
    fw_in, fh_in = fig.get_size_inches()
    pos = ax.get_position()
    ax_w_pt = max(fw_in * pos.width * 72.0, 1.0)
    ax_h_pt = max(fh_in * pos.height * 72.0, 1.0)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return abs(x1 - x0) / ax_w_pt, abs(y1 - y0) / ax_h_pt


def rrect(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    r_pt: float = 7.0,
    facecolor: str = WHITE,
    edgecolor: str = SLATE,
    linewidth: float = 1.2,
    linestyle: str | tuple = "-",
    zorder: float = 2.0,
) -> PathPatch:
    """Exact-bounds cubic-Bezier rounded rectangle (zero pad inflation)."""
    sx, sy = pt_to_data_scale(ax)
    rx = min(r_pt * sx, w * 0.46)
    ry = min(r_pt * sy, h * 0.46)
    if rx <= 1e-9 or ry <= 1e-9:
        rx = ry = 0.0
    k = 0.5522847498
    x0, y0, x1, y1 = x, y, x + w, y + h
    verts = [
        (x0 + rx, y0), (x1 - rx, y0),
        (x1 - rx * (1 - k), y0), (x1, y0 + ry * (1 - k)), (x1, y0 + ry),
        (x1, y1 - ry),
        (x1, y1 - ry * (1 - k)), (x1 - rx * (1 - k), y1), (x1 - rx, y1),
        (x0 + rx, y1),
        (x0 + rx * (1 - k), y1), (x0, y1 - ry * (1 - k)), (x0, y1 - ry),
        (x0, y0 + ry),
        (x0, y0 + ry * (1 - k)), (x0 + rx * (1 - k), y0), (x0 + rx, y0),
        (x0 + rx, y0),
    ]
    codes = [
        MplPath.MOVETO, MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY,
    ]
    patch = PathPatch(
        MplPath(verts, codes),
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        joinstyle="round",
        capstyle="round",
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def physical_circle(
    ax: plt.Axes,
    x: float,
    y: float,
    *,
    radius_pt: float = 1.75,
    facecolor: str = WHITE,
    edgecolor: str = WHITE,
    lw: float = 0.80,
    zorder: float = 6.0,
) -> Polygon:
    """Draw a true isotropic physical-point circle."""
    px_per_pt = ax.figure.dpi / 72.0
    c_px = np.asarray(ax.transData.transform((x, y)), dtype=float)
    angles = np.linspace(0.0, 2.0 * np.pi, 49)[:-1]
    ring_px = c_px[None, :] + (radius_pt * px_per_pt) * np.column_stack(
        [np.cos(angles), np.sin(angles)]
    )
    ring_data = ax.transData.inverted().transform(ring_px)
    poly = Polygon(
        ring_data,
        closed=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        joinstyle="round",
        zorder=zorder,
    )
    ax.add_patch(poly)
    return poly


def uno_span_bar(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y: float,
    *,
    color: str = TEAL,
    lw: float = 1.05,
    zorder: float = 3.5,
) -> None:
    """Horizontal summary span bar with crisp square end-stops."""
    sx, sy = pt_to_data_scale(ax)
    ax.plot([x0, x1], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=zorder)
    sq_w, sq_h = 1.9 * sx, 1.9 * sy
    for xc in (x0, x1):
        ax.add_patch(
            Rectangle(
                (xc - sq_w, y - sq_h),
                2.0 * sq_w,
                2.0 * sq_h,
                facecolor=color,
                edgecolor="none",
                zorder=zorder + 0.5,
            )
        )


def keynote_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str,
    lw: float = 1.25,
    head_len_pt: float = 4.1,
    head_w_pt: float = 4.5,
    ls: str | tuple = "-",
    zorder: float = 4.0,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Display-space isotropic Keynote arrow; returns shaft segments for collision audits."""
    px_per_pt = ax.figure.dpi / 72.0
    p0_px = np.asarray(ax.transData.transform((x0, y0)), dtype=float)
    p1_px = np.asarray(ax.transData.transform((x1, y1)), dtype=float)
    d_pt = (p1_px - p0_px) / px_per_pt
    dist_pt = float(np.hypot(d_pt[0], d_pt[1]))
    if dist_pt < 1e-6:
        return []
    u = d_pt / dist_pt
    n = np.array([-u[1], u[0]])
    hl = min(head_len_pt, dist_pt * 0.55)
    hw = head_w_pt * (hl / max(head_len_pt, 1e-6))

    inv = ax.transData.inverted().transform
    shaft_end_px = p1_px - (hl * 0.78 * px_per_pt) * u
    ts = np.linspace(0.0, 1.0, 24)[:, None]
    seg_data = inv(p0_px * (1.0 - ts) + shaft_end_px * ts)
    ax.plot(
        seg_data[:, 0],
        seg_data[:, 1],
        color=color,
        linewidth=lw,
        linestyle=ls,
        solid_capstyle="round",
        zorder=zorder,
    )

    base_px = p1_px - (hl * px_per_pt) * u
    pl_px = base_px + (hw * 0.5 * px_per_pt) * n
    pr_px = base_px - (hw * 0.5 * px_per_pt) * n
    tri_data = inv(np.vstack([p1_px, pl_px, pr_px]))
    ax.add_patch(
        Polygon(
            tri_data,
            closed=True,
            facecolor=color,
            edgecolor=color,
            linewidth=0.4,
            joinstyle="round",
            zorder=zorder + 0.1,
        )
    )
    return [((x0, y0), (x1, y1))]


def draw_stage_header(
    ax: plt.Axes,
    parent_id: str,
    x: float,
    w: float,
    y_mid: float,
    title: str,
    title_col: str,
    title_fs: float,
    pill_txt: str,
    pill_col: str,
    pill_fs: float,
    pill_h_mult: float,
    margin_x: float,
    *,
    pill_padx_pt: float = 2.8,
    r_pt: float = 2.8,
    min_gap_pt: float = 4.8,
    zorder: float = 5.0,
) -> tuple[plt.Text, plt.Text, PathPatch, float]:
    """Draw left header title + right physical-point mathematical badge with gap verification."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    sx, sy = pt_to_data_scale(ax)
    px_to_pt = 72.0 / fig.dpi

    t_title = ax.text(
        x + margin_x,
        y_mid,
        title,
        ha="left",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        color=title_col,
        zorder=zorder,
    )
    t_pill = ax.text(
        x + w - margin_x,
        y_mid,
        pill_txt,
        ha="center",
        va="center",
        fontsize=pill_fs,
        fontweight="bold",
        color=WHITE,
        zorder=zorder + 0.3,
    )
    fig.canvas.draw()
    pw_pt = (t_pill.get_window_extent(rend).width * px_to_pt) + 2.0 * pill_padx_pt
    ph_pt = pill_fs * pill_h_mult
    pw = pw_pt * sx
    ph = ph_pt * sy
    px0 = x + w - margin_x - pw
    pill_patch = rrect(
        ax,
        px0,
        y_mid - ph / 2.0,
        pw,
        ph,
        r_pt=r_pt,
        facecolor=pill_col,
        edgecolor="none",
        linewidth=0.0,
        zorder=zorder + 0.1,
    )
    t_pill.set_position((px0 + pw / 2.0, y_mid))
    fig.canvas.draw()

    title_bb = t_title.get_window_extent(rend)
    pill_bb = pill_patch.get_window_extent(rend)
    gap_pt = (pill_bb.x0 - title_bb.x1) * px_to_pt
    if gap_pt < min_gap_pt:
        raise AssertionError(
            f"Header '{parent_id}' grazes pill '{pill_txt}': {gap_pt:.2f} pt < {min_gap_pt:.1f} pt"
        )
    return t_title, t_pill, pill_patch, gap_pt


def _rect_overlaps(a: Bbox, b: Bbox, tol: float = 0.0) -> bool:
    return (
        a.x0 + tol < b.x1
        and b.x0 + tol < a.x1
        and a.y0 + tol < b.y1
        and b.y0 + tol < a.y1
    )


def _segment_intersects_bbox(
    p0: tuple[float, float],
    p1: tuple[float, float],
    bb: Bbox,
    pad: float = 0.0,
) -> bool:
    """Liang-Barsky segment-vs-AABB intersection check in display pixels."""
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    xmin, ymin = bb.x0 - pad, bb.y0 - pad
    xmax, ymax = bb.x1 + pad, bb.y1 + pad

    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def run_six_gate_audit(
    fig: plt.Figure,
    ax: plt.Axes,
    *,
    cards: dict[str, tuple[float, float, float, float, bool]],
    child_texts: list[tuple[plt.Text, str]],
    pill_records: list[tuple[str, plt.Text, PathPatch, float]],
    bars_and_cells: list[Rectangle],
    rail_segments: list[tuple[tuple[float, float], tuple[float, float]]],
    min_canvas_px: float = 2.0,
    min_child_px: float = 1.25,
    min_leaf_gap_px: float = 2.0,
    min_pill_gap_pt: float = 4.8,
    max_pill_h_ratio: float = 0.28,
    tol_px: float = 0.0,
) -> dict[str, object]:
    """Run all 6 programmatic overlap, containment, clearance, and proportion checks."""
    if getattr(fig, "_suptitle", None) is not None and fig._suptitle.get_text().strip():
        raise AssertionError("Gate 1 failed: fig.suptitle() is forbidden.")

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fig_bb = fig.bbox
    px_per_pt = fig.dpi / 72.0
    px_to_pt = 72.0 / fig.dpi

    def data_box_to_px(rect: tuple[float, float, float, float]) -> Bbox:
        x, y, w, h = rect
        p0 = ax.transData.transform((x, y))
        p1 = ax.transData.transform((x + w, y + h))
        return Bbox.from_extents(p0[0], p0[1], p1[0], p1[1])

    sx, sy = pt_to_data_scale(ax)
    if abs(sx - 1.0 / 18.0) > 1e-9 or abs(sy - 1.0 / 18.0) > 1e-9:
        raise AssertionError(f"Isotropic scale check failed: sx={sx}, sy={sy} (expected 1/18)")

    card_px = {cid: data_box_to_px((x, y, w, h)) for cid, (x, y, w, h, _) in cards.items()}
    for cid, bb in card_px.items():
        if (
            bb.x0 - fig_bb.x0 < min_canvas_px
            or bb.y0 - fig_bb.y0 < min_canvas_px
            or fig_bb.x1 - bb.x1 < min_canvas_px
            or fig_bb.y1 - bb.y1 < min_canvas_px
        ):
            raise AssertionError(f"Gate 1 failed: card '{cid}' clips canvas edge.")

    all_texts = [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
    text_bbs = [(t, t.get_window_extent(rend)) for t in all_texts]
    for t, bb in text_bbs:
        if (
            bb.x0 - fig_bb.x0 < min_canvas_px
            or bb.y0 - fig_bb.y0 < min_canvas_px
            or fig_bb.x1 - bb.x1 < min_canvas_px
            or fig_bb.y1 - bb.y1 < min_canvas_px
        ):
            raise AssertionError(f"Gate 1 failed: text '{t.get_text()}' clips canvas edge.")

    # Gate 2: Zero text-text overlaps + pill clearance (>= 4.8 pt) + pill height <= 28%
    for i in range(len(text_bbs)):
        ti, bi = text_bbs[i]
        for j in range(i + 1, len(text_bbs)):
            tj, bj = text_bbs[j]
            if _rect_overlaps(bi, bj, tol=tol_px):
                raise AssertionError(
                    f"Gate 2 failed: text overlap '{ti.get_text()}' vs '{tj.get_text()}'"
                )

    pill_gap_px = min_pill_gap_pt * px_per_pt
    pill_h_ratios: dict[str, float] = {}
    pill_gaps_pt: dict[str, float] = {}
    for parent_id, t_pill, p_patch, gap_pt in pill_records:
        pbb = p_patch.get_window_extent(rend)
        parent_bb = card_px[parent_id]
        ratio = pbb.height / max(parent_bb.height, 1e-9)
        pill_h_ratios[parent_id] = ratio
        pill_gaps_pt[parent_id] = gap_pt
        if ratio > max_pill_h_ratio:
            raise AssertionError(
                f"Gate 2 failed: pill on '{parent_id}' height ratio {ratio:.3f} > {max_pill_h_ratio:.2f}"
            )
        if gap_pt < min_pill_gap_pt:
            raise AssertionError(
                f"Gate 2 failed: pill on '{parent_id}' gap {gap_pt:.2f} pt < {min_pill_gap_pt:.1f} pt"
            )
        for t, tbb in text_bbs:
            if t is t_pill:
                continue
            if tbb.y0 + tol_px < pbb.y1 and pbb.y0 + tol_px < tbb.y1:
                if tbb.x0 - pill_gap_px < pbb.x1 and pbb.x0 - pill_gap_px < tbb.x1:
                    raise AssertionError(
                        f"Gate 2 failed: text '{t.get_text()}' violates pill clearance on '{parent_id}'"
                    )

    # Gate 3: 100% of direct child texts inside assigned parent box (>= min_child_px padding)
    min_child_pad = float("inf")
    for t, parent_id in child_texts:
        tbb = t.get_window_extent(rend)
        pbb = card_px[parent_id]
        pad_l = tbb.x0 - pbb.x0
        pad_r = pbb.x1 - tbb.x1
        pad_b = tbb.y0 - pbb.y0
        pad_t = pbb.y1 - tbb.y1
        pad_min = float(min(pad_l, pad_r, pad_b, pad_t))
        min_child_pad = min(min_child_pad, pad_min)
        if pad_min < min_child_px:
            raise AssertionError(
                f"Gate 3 failed: text '{t.get_text()}' in '{parent_id}' padding "
                f"(l={pad_l:.2f}, r={pad_r:.2f}, b={pad_b:.2f}, t={pad_t:.2f}) < {min_child_px:.2f} px"
            )

    # Gate 4: Zero leaf-box collisions (>= 2.0 px gap)
    leaf_ids = [cid for cid, (_, _, _, _, is_container) in cards.items() if not is_container]
    for i in range(len(leaf_ids)):
        id_a = leaf_ids[i]
        ba = card_px[id_a]
        ba_exp = Bbox.from_extents(
            ba.x0 - min_leaf_gap_px * 0.5,
            ba.y0 - min_leaf_gap_px * 0.5,
            ba.x1 + min_leaf_gap_px * 0.5,
            ba.y1 + min_leaf_gap_px * 0.5,
        )
        for j in range(i + 1, len(leaf_ids)):
            id_b = leaf_ids[j]
            bb = card_px[id_b]
            bb_exp = Bbox.from_extents(
                bb.x0 - min_leaf_gap_px * 0.5,
                bb.y0 - min_leaf_gap_px * 0.5,
                bb.x1 + min_leaf_gap_px * 0.5,
                bb.y1 + min_leaf_gap_px * 0.5,
            )
            if _rect_overlaps(ba_exp, bb_exp, tol=0.0):
                raise AssertionError(
                    f"Gate 4 failed: leaf boxes '{id_a}' and '{id_b}' violate {min_leaf_gap_px:.1f} px gap"
                )

    # Gate 5: Zero text-bar/cell collisions
    bar_bbs = [rect.get_window_extent(rend) for rect in bars_and_cells]
    for t, tbb in text_bbs:
        for b_idx, bbb in enumerate(bar_bbs):
            if _rect_overlaps(tbb, bbb, tol=tol_px):
                raise AssertionError(
                    f"Gate 5 failed: text '{t.get_text()}' overlaps bar/cell #{b_idx}"
                )

    # Gate 6: Zero text-rail segment intersections
    seg_px = [
        (
            tuple(ax.transData.transform(p0)),
            tuple(ax.transData.transform(p1)),
        )
        for p0, p1 in rail_segments
    ]
    for t, tbb in text_bbs:
        for s_idx, (sp0, sp1) in enumerate(seg_px):
            if _segment_intersects_bbox(sp0, sp1, tbb, pad=0.0):
                raise AssertionError(
                    f"Gate 6 failed: text '{t.get_text()}' intersects rail segment #{s_idx}"
                )

    return {
        "n_texts": len(text_bbs),
        "n_cards": len(cards),
        "n_pills": len(pill_records),
        "n_bars_cells": len(bars_and_cells),
        "n_rail_segments": len(rail_segments),
        "min_pill_gap_pt": round(float(min(pill_gaps_pt.values())), 2),
        "max_pill_h_ratio": round(float(max(pill_h_ratios.values())), 3),
        "min_child_pad_px_100dpi": round(min_child_pad, 2),
        "px_to_pt": round(float(px_to_pt), 4),
    }


def verify_pdf_type42_fonts(
    pdf_paths: Iterable[str | Path],
    *,
    expected_fonts: Sequence[str] = ("InterPlot-Bold", "InterPlot-Regular"),
) -> dict[str, list[str]]:
    """Verify raw PDF contains only expected pure-static Type 42 InterPlot fonts."""
    report: dict[str, list[str]] = {}
    expected = sorted(expected_fonts)
    for p in pdf_paths:
        path = Path(p)
        raw = path.read_bytes()
        if b"/Subtype /Type3" in raw or b"/Subtype/Type3" in raw:
            raise AssertionError(f"Type 3 bitmap font detected in {path}!")
        fonts = sorted({
            m.decode("latin1").split("+")[-1]
            for m in re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-_]+)", raw)
        })
        if fonts != expected:
            raise AssertionError(
                f"Unexpected embedded PDF fonts in {path}: got {fonts}, expected {expected}"
            )
        report[path.name] = fonts
    return report


def _atomic_savefig(fig: plt.Figure, out_path: Path, **savefig_kw) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.stem}_", suffix=out_path.suffix, dir=out_path.parent)
    os.close(fd)
    try:
        fig.savefig(tmp_name, **savefig_kw)
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def build_figure() -> tuple[plt.Figure, dict[str, object]]:
    apply_style()

    fig = plt.figure(figsize=(6.75, 2.88), facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 27.0)
    ax.set_ylim(0.0, 11.52)
    ax.axis("off")

    # ------------------------------------------------------------------
    # Cards & containers: (id, x, y, w, h, r_pt, fc, ec, lw, z, is_container)
    # ------------------------------------------------------------------
    card_specs: list[tuple[str, float, float, float, float, float, str, str, float, float, bool]] = [
        # Top Tier (a): Output Softmax Boundary
        ("A.outer", 0.22, 5.14, 26.56, 6.20, 7.2, TIER_A_FILL, SLATE, 1.25, 1.0, True),
        ("L.card", 0.48, 5.38, 5.76, 5.14, 6.0, TRUNK_FILL, SLATE, 1.20, 1.5, True),
        ("L.gcm", 0.72, 5.56, 5.28, 1.64, 4.5, CRIMSON_SOFT, CRIMSON, 1.15, 2.5, False),
        # Upper sub-lane: Coupled standard AdamW head
        ("A.coupled", 6.84, 8.04, 19.68, 2.48, 6.0, CRIMSON_LANE, CRIMSON, 1.20, 1.5, True),
        ("A.c_head", 7.86, 8.20, 5.66, 1.74, 4.8, WHITE, CRIMSON, 1.20, 2.5, False),
        ("A.c_spike", 17.70, 8.20, 8.54, 1.74, 4.8, WHITE, CRIMSON, 1.20, 2.5, False),
        # Lower sub-lane: Decoupled HadaSmooth & Tied Dual-Hadamard
        ("A.decoupled", 6.84, 5.38, 19.68, 2.48, 6.0, COBALT_LANE, COBALT, 1.20, 1.5, True),
        ("A.opH", 7.84, 6.01, 0.80, 0.80, 3.2, BADGE_BLUE, COBALT, 1.35, 3.0, False),
        ("A.d_hbasis", 9.30, 5.56, 4.90, 1.70, 4.8, WHITE, COBALT, 1.20, 2.5, False),
        ("A.opHT", 14.86, 6.01, 0.80, 0.80, 3.2, BADGE_BLUE, COBALT, 1.35, 3.0, False),
        ("A.d_flat", 16.32, 5.56, 4.66, 1.70, 4.8, WHITE, COBALT, 1.20, 2.5, False),
        ("A.d_fold", 21.96, 5.56, 4.28, 1.70, 4.8, COBALT_SOFT, COBALT, 1.30, 2.5, False),
        # Bottom Tier (b): Extrapolating Across Boundaries via Shift Invariance
        ("B.outer", 0.22, 0.18, 26.56, 4.70, 7.2, TIER_B_FILL, SLATE, 1.25, 1.0, True),
        ("B.sm", 0.48, 0.42, 8.48, 3.68, 5.6, COBALT_LANE, COBALT, 1.25, 1.5, True),
        ("B.sm_chip", 0.76, 0.59, 7.92, 0.74, 3.6, WHITE, COBALT_EDGE, 0.95, 2.5, False),
        ("B.sig", 9.22, 0.42, 8.48, 3.68, 5.6, AMBER_SOFT, AMBER, 1.25, 1.5, True),
        ("B.sig_chip", 9.50, 0.59, 7.92, 0.74, 3.6, WHITE, AMBER, 0.95, 2.5, False),
        ("B.attn", 17.96, 0.42, 8.56, 3.68, 5.6, TEAL_LANE, TEAL, 1.25, 1.5, True),
        ("B.attn_nope", 20.48, 2.10, 5.78, 1.28, 4.4, WHITE, TEAL, 1.15, 2.5, False),
        ("B.attn_rope", 20.48, 0.58, 5.78, 1.34, 4.4, AMBER_SOFT, AMBER, 1.15, 2.5, False),
    ]
    cards: dict[str, tuple[float, float, float, float, bool]] = {}
    for cid, x, y, w, h, r_pt, fc, ec, lw, z, is_container in card_specs:
        rrect(ax, x, y, w, h, r_pt=r_pt, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
        cards[cid] = (x, y, w, h, is_container)

    # ------------------------------------------------------------------
    # Stage headers with right-aligned mathematical badges
    # ------------------------------------------------------------------
    child_texts: list[tuple[plt.Text, str]] = []
    pill_records: list[tuple[str, plt.Text, PathPatch, float]] = []

    header_specs = [
        (
            "A.outer", 0.22, 26.56, 10.94,
            "(a) Output Softmax Boundary \u2014 Common-Mode Feedback Loop vs. Foldable Basis Decoupling",
            COBALT, 6.75,
            "Shift-invariant: 1$^\\top$\u03b4$_t$ = 0",
            COBALT, 5.15, 1.42, 0.28,
        ),
        (
            "B.outer", 0.22, 26.56, 4.49,
            "(b) Extrapolating Across Linear Boundary Projections via Pointwise Shift Invariance",
            BLACK, 6.75,
            "f(z + c1) = f(z) \u21d4 1$^\\top$\u03b4$_t$ = 0",
            TEAL, 5.15, 1.42, 0.28,
        ),
    ]
    for pid, x, w, y_mid, title, t_col, t_fs, p_txt, p_col, p_fs, p_mult, mx in header_specs:
        t_title, t_pill, p_patch, gap_pt = draw_stage_header(
            ax, pid, x, w, y_mid, title, t_col, t_fs, p_txt, p_col, p_fs, p_mult, mx,
            pill_padx_pt=3.0, r_pt=2.8, min_gap_pt=4.8, zorder=5.0,
        )
        child_texts.append((t_title, pid))
        child_texts.append((t_pill, pid))
        pill_records.append((pid, t_pill, p_patch, gap_pt))

    # ------------------------------------------------------------------
    # Micro-visuals (track all bars & mask cells for Gate 5)
    # ------------------------------------------------------------------
    bars_and_cells: list[Rectangle] = []

    # Subtle divider inside left shared trunk card
    ax.plot([0.74, 5.98], [8.34, 8.34], color=DIVIDER, lw=0.75, zorder=2.6)

    # 1. Coupled LM Head bipolar bar visual inside A.c_head
    ax.plot([10.69, 10.69], [8.40, 8.99], color=SLATE, lw=0.75, ls=(0, (1.8, 1.5)), zorder=3.0)
    pos_bar = Rectangle((10.75, 8.82), 1.56, 0.11, facecolor=TEAL, edgecolor="none", zorder=3.2)
    neg_bar = Rectangle((9.07, 8.48), 1.56, 0.11, facecolor=AMBER, edgecolor="none", zorder=3.2)
    ax.add_patch(pos_bar)
    ax.add_patch(neg_bar)
    bars_and_cells.extend([pos_bar, neg_bar])

    # 2. Coupled 7-bar massive-activation spectrum inside A.c_spike
    y_base_cs, max_h_cs = 8.44, 1.00
    step_cs = 2.94 / 7.0
    bw_cs = 0.64 * step_cs
    ax.plot([18.08, 21.14], [y_base_cs, y_base_cs], color=DARK, lw=0.70, zorder=3.0)
    h_coupled = [0.14, 0.18, 0.13, 0.96, 0.16, 0.19, 0.14]
    cs_peak_right = 0.0
    for i, hv in enumerate(h_coupled):
        bx = 18.14 + i * step_cs + 0.5 * (step_cs - bw_cs)
        col = CRIMSON if i == 3 else MUTED
        rect = Rectangle((bx, y_base_cs), bw_cs, hv * max_h_cs, facecolor=col, edgecolor="none", zorder=3.1)
        ax.add_patch(rect)
        bars_and_cells.append(rect)
        if i == 3:
            cs_peak_right = bx + bw_cs

    # 3. Decoupled rotated head-basis 7-bar spectrum inside A.d_hbasis
    y_base_hb, max_h_hb = 6.18, 0.48
    step_hb = 2.52 / 7.0
    bw_hb = 0.64 * step_hb
    ax.plot([9.54, 12.16], [y_base_hb, y_base_hb], color=DARK, lw=0.70, zorder=3.0)
    h_basis = [0.16, 0.20, 0.15, 0.94, 0.18, 0.21, 0.16]
    for i, hv in enumerate(h_basis):
        bx = 9.59 + i * step_hb + 0.5 * (step_hb - bw_hb)
        col = COBALT_HI if i == 3 else MUTED
        rect = Rectangle((bx, y_base_hb), bw_hb, hv * max_h_hb, facecolor=col, edgecolor="none", zorder=3.1)
        ax.add_patch(rect)
        bars_and_cells.append(rect)

    # 4. Decoupled flat residual 7-bar spectrum inside A.d_flat
    y_base_fl, max_h_fl = 6.18, 0.48
    step_fl = 3.50 / 7.0
    bw_fl = 0.60 * step_fl
    ax.plot([16.82, 20.48], [y_base_fl, y_base_fl], color=DARK, lw=0.70, zorder=3.0)
    for i, hv in enumerate([0.46, 0.50, 0.44, 0.48, 0.47, 0.51, 0.45]):
        bx = 16.90 + i * step_fl + 0.5 * (step_fl - bw_fl)
        rect = Rectangle((bx, y_base_fl), bw_fl, hv * max_h_fl, facecolor=COBALT_HI, edgecolor="none", zorder=3.1)
        ax.add_patch(rect)
        bars_and_cells.append(rect)

    # 5. Tier (b) Card 1: Uniform 6-bar Softmax MoE load inside B.sm
    y_base_sm, max_h_sm = 1.56, 0.96
    step_sm = 2.40 / 6.0
    bw_sm = 0.64 * step_sm
    ax.plot([6.16, 8.68], [y_base_sm, y_base_sm], color=DARK, lw=0.70, zorder=3.0)
    for i, hv in enumerate([0.84, 0.90, 0.82, 0.88, 0.86, 0.87]):
        bx = 6.22 + i * step_sm + 0.5 * (step_sm - bw_sm)
        rect = Rectangle((bx, y_base_sm), bw_sm, hv * max_h_sm, facecolor=COBALT_HI, edgecolor="none", zorder=3.1)
        ax.add_patch(rect)
        bars_and_cells.append(rect)

    # 6. Tier (b) Card 2: Mini sigma(z) curve inside B.sig
    z_min, z_max = -5.4, 3.0
    sx0, sx1 = 13.86, 17.42
    y_sig_base, y_sig_h = 1.66, 1.38

    def sig_xy(zv: float) -> tuple[float, float]:
        xp = sx0 + (zv - z_min) / (z_max - z_min) * (sx1 - sx0)
        yp = y_sig_base + y_sig_h / (1.0 + math.exp(-zv))
        return xp, yp

    zs = np.linspace(z_min, z_max, 120)
    xs = sx0 + (zs - z_min) / (z_max - z_min) * (sx1 - sx0)
    ys = y_sig_base + y_sig_h / (1.0 + np.exp(-zs))
    ax.plot([sx0, sx1], [y_sig_base, y_sig_base], color=MUTED, lw=0.65, zorder=3.0)
    x_z0, y_half = sig_xy(0.0)
    x_anc, y_anc = sig_xy(-3.1)
    ax.plot([x_z0, x_z0], [y_sig_base, 3.12], color=SLATE, lw=0.65, ls=(0, (1.6, 1.5)), zorder=3.0)
    ax.plot([sx0, x_z0], [y_half, y_half], color=SLATE, lw=0.65, ls=(0, (1.6, 1.5)), zorder=3.0)
    ax.plot(xs, ys, color=SIG_INK, lw=1.25, solid_capstyle="round", zorder=3.5)
    physical_circle(ax, x_anc, y_anc, radius_pt=1.80, facecolor=TEAL, edgecolor=WHITE, lw=0.80, zorder=6.0)
    physical_circle(ax, x_z0, y_half, radius_pt=1.80, facecolor=AMBER, edgecolor=WHITE, lw=0.80, zorder=6.0)

    # 7. Tier (b) Card 3: 4x4 lower-triangular causal mask matrix (single clean black frame)
    mx0, my0, cell = 18.38, 1.24, 0.44
    for r_idx in range(4):
        for c_idx in range(4):
            if c_idx <= r_idx and r_idx == 2:
                fc_cell = TEAL_ROW_HI
            elif c_idx <= r_idx:
                fc_cell = TEAL_CELL
            else:
                fc_cell = WHITE
            rect = Rectangle(
                (mx0 + c_idx * cell, my0 + (3 - r_idx) * cell),
                cell,
                cell,
                facecolor=fc_cell,
                edgecolor=MUTED,
                linewidth=0.45,
                zorder=3.2,
            )
            ax.add_patch(rect)
            bars_and_cells.append(rect)
    ax.add_patch(
        Rectangle((mx0, my0), 1.76, 1.76, facecolor="none", edgecolor=BLACK, linewidth=1.05, zorder=4.2)
    )
    sx_m, sy_m = pt_to_data_scale(ax)
    mask_frame_guard = Rectangle(
        (mx0 - 0.525 * sx_m, my0 - 0.525 * sy_m),
        1.76 + 1.05 * sx_m,
        1.76 + 1.05 * sy_m,
        facecolor="none",
        edgecolor="none",
        linewidth=0.0,
        zorder=0.0,
    )
    ax.add_patch(mask_frame_guard)
    bars_and_cells.append(mask_frame_guard)
    uno_span_bar(ax, mx0, mx0 + 1.76, 1.07, color=TEAL, lw=1.05, zorder=3.8)

    # ------------------------------------------------------------------
    # Keynote arrows (all shaft segments tracked for Gate 6)
    # ------------------------------------------------------------------
    rail_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    # Upper sub-lane (Coupled feedback loop)
    rail_segments += keynote_arrow(ax, 6.24, 9.06, 7.79, 9.06, color=CRIMSON, lw=1.30, head_len_pt=4.2, head_w_pt=4.6)
    rail_segments += keynote_arrow(ax, 13.59, 9.06, 17.63, 9.06, color=CRIMSON, lw=1.30, head_len_pt=4.3, head_w_pt=4.7)
    # Lower sub-lane (Decoupled HadaSmooth & Fold)
    rail_segments += keynote_arrow(ax, 6.24, 6.41, 7.77, 6.41, color=COBALT, lw=1.30, head_len_pt=4.2, head_w_pt=4.6)
    rail_segments += keynote_arrow(ax, 8.71, 6.41, 9.23, 6.41, color=COBALT, lw=1.25, head_len_pt=3.6, head_w_pt=4.0)
    rail_segments += keynote_arrow(ax, 14.27, 6.41, 14.79, 6.41, color=COBALT, lw=1.25, head_len_pt=3.6, head_w_pt=4.0)
    rail_segments += keynote_arrow(ax, 15.73, 6.41, 16.25, 6.41, color=COBALT, lw=1.25, head_len_pt=3.6, head_w_pt=4.0)
    rail_segments += keynote_arrow(
        ax, 21.05, 6.41, 21.89, 6.41, color=COBALT, lw=1.25,
        ls=(0, (2.2, 1.5)), head_len_pt=3.6, head_w_pt=4.0,
    )
    # Sigmoid shift arrow inside B.sig
    rail_segments += keynote_arrow(
        ax, x_anc + 0.19, y_anc + 0.08, x_z0 - 0.19, y_half - 0.07,
        color=AMBER_DARK, lw=1.05, head_len_pt=3.4, head_w_pt=3.8, zorder=4.8,
    )

    # ------------------------------------------------------------------
    # Body, sub-lane headers, chips, and micro-visual labels
    # ------------------------------------------------------------------
    body_specs: list[tuple[str, float, float, str, float, str, str, str]] = [
        # Left shared input & gradient card
        ("L.card", 3.36, 10.12, "center", 6.35, "bold", BLACK, "Muon Trunk & Norm"),
        ("L.card", 3.36, 9.42, "center", 6.45, "bold", BLACK, r"$\mathbf{h}_t = \mathbf{\mu} + \tilde{\mathbf{h}}_t$"),
        ("L.card", 3.36, 8.78, "center", 5.55, "normal", DARK, "Shared mean \u03bc = E[h$_t$] \u2260 0"),
        ("L.card", 3.36, 7.96, "center", 5.85, "bold", BLACK, "Linear Boundary Gradient"),
        ("L.card", 3.36, 7.46, "center", 5.65, "bold", SIG_INK, r"$\mathbf{G} = \bar{\mathbf{\delta}}\mathbf{\mu}^\top + \mathbf{Cov}(\mathbf{\delta}_t, \mathbf{h}_t)$"),
        ("L.gcm", 3.36, 6.83, "center", 6.20, "bold", CRIMSON_DARK, r"$\mathbf{G}_{\mathbf{cm}} = \bar{\mathbf{\delta}}\mathbf{\mu}^\top$"),
        ("L.gcm", 3.36, 6.37, "center", 5.35, "bold", CRIMSON, "Skewed Softmax common-mode"),
        ("L.gcm", 3.36, 5.93, "center", 5.20, "normal", DARK, r"AdamW step: $\|\mathbf{\mu}\|_1 : 1$ vs. bias"),
        # Upper sub-lane (Coupled)
        ("A.coupled", 7.08, 10.18, "left", 5.95, "bold", CRIMSON_DARK, "Coupled Head\u2013Residual Basis (Standard AdamW Head)"),
        ("A.coupled", 7.34, 9.40, "center", 5.30, "bold", CRIMSON_DARK, "h$_{\\mathrm{res}}$"),
        ("A.c_head", 10.69, 9.62, "center", 5.85, "bold", CRIMSON_DARK, "LM Head W (AdamW)"),
        ("A.c_head", 10.69, 9.24, "center", 5.05, "normal", DARK, "Concentrates rows on 1 axis"),
        ("A.c_head", 10.55, 8.88, "right", 4.85, "bold", TEAL, "Freq. > 0"),
        ("A.c_head", 10.83, 8.53, "left", 4.85, "bold", AMBER_DARK, "Rare < 0"),
        ("A.coupled", 15.61, 9.42, "center", 5.35, "bold", CRIMSON_DARK, "Aligned return grad"),
        ("A.coupled", 15.61, 8.70, "center", 5.45, "bold", CRIMSON, r"$\mathbf{W}^\top\mathbf{\delta}_t + \mathbf{\gamma}$"),
        ("A.c_spike", cs_peak_right + 0.12, 9.26, "left", 5.65, "bold", CRIMSON, r"$\mathbf{e}_{\mathbf{k}^*}$"),
        ("A.c_spike", 23.69, 9.50, "center", 6.00, "bold", CRIMSON_DARK, "Late Residual Channels"),
        ("A.c_spike", 23.69, 9.02, "center", 5.35, "bold", CRIMSON, "1-axis massive activation"),
        ("A.c_spike", 23.69, 8.58, "center", 4.95, "normal", DARK, "Outliers amplify W8A8 / W8A4 error"),
        # Lower sub-lane (Decoupled)
        ("A.decoupled", 7.08, 7.52, "left", 5.95, "bold", COBALT, "Decoupled Basis (HadaSmooth & Tied Dual-Hadamard)"),
        ("A.decoupled", 7.34, 6.75, "center", 5.30, "bold", COBALT, "h$_{\\mathrm{res}}$"),
        ("A.opH", 8.24, 6.41, "center", 6.80, "bold", COBALT, "H"),
        ("A.d_hbasis", 11.75, 6.94, "center", 5.65, "bold", COBALT, "LM Head W on Hh$_{\\mathrm{res}}$"),
        ("A.d_hbasis", 12.34, 6.40, "left", 4.80, "bold", COBALT, "head\ncalibration"),
        ("A.d_hbasis", 11.75, 5.89, "center", 5.05, "bold", DARK, "Tied E = W: input H$^\\top$"),
        ("A.decoupled", 15.26, 7.05, "center", 4.80, "bold", COBALT, "Return grad"),
        ("A.opHT", 15.26, 6.41, "center", 5.80, "bold", COBALT, "H$^\\top$"),
        ("A.decoupled", 15.26, 5.76, "center", 4.55, "bold", COBALT, r"$\mathbf{H}^\top\!\mathbf{W}^\top\!\mathbf{\delta}_t$"),
        ("A.d_flat", 18.65, 6.93, "center", 5.60, "bold", COBALT, "Flat Residual Channels"),
        ("A.d_flat", 18.65, 5.89, "center", 4.95, "normal", DARK, r"$\pm d^{-1/2}$ scatter, $1/d$ energy"),
        ("A.decoupled", 21.47, 6.72, "center", 4.65, "bold", COBALT, "Deploy"),
        ("A.d_fold", 24.10, 6.92, "center", 5.95, "bold", COBALT, "Offline Fold"),
        ("A.d_fold", 24.10, 6.41, "center", 6.00, "bold", COBALT, "W$_{\\mathbf{deploy}}$ \u2190 WH"),
        ("A.d_fold", 24.10, 5.90, "center", 4.75, "normal", DARK, "Unmodified inference graph"),
        # Bottom Tier (b) Card 1: Softmax MoE Router
        ("B.sm", 4.72, 3.71, "center", 6.05, "bold", COBALT, "Softmax MoE Router (1$^\\top$\u03b4$_t$ = 0)"),
        ("B.sm", 0.78, 3.24, "left", 5.15, "normal", DARK, "Symmetric experts: no prior offset needed"),
        ("B.sm", 0.78, 2.66, "left", 5.40, "bold", COBALT, r"EMA centering: $\mathbf{h}_t - \hat{\mathbf{\mu}}_{\mathbf{corr}}$"),
        ("B.sm", 0.78, 2.15, "left", 5.30, "bold", BLACK, "Clears G$_{\\mathbf{cm}}$ \u2192 0"),
        ("B.sm", 0.78, 1.68, "left", 5.25, "bold", COBALT, "0% dead experts"),
        ("B.sm", 7.42, 2.74, "center", 5.05, "bold", COBALT, "balanced load"),
        ("B.sm_chip", 4.72, 0.96, "center", 5.75, "bold", COBALT, "Offline fold: b$_{\\mathbf{fold}}$ \u2190 \u2212W$_{\\mathbf{r}}$$\\hat{\\mathbf{\\mu}}_{\\mathbf{corr}}$"),
        # Bottom Tier (b) Card 2: Sigmoid + ALF Router
        ("B.sig", 13.46, 3.71, "center", 6.05, "bold", AMBER_DARK, "Sigmoid + ALF Router (1$^\\top$\u03b4$_t$ > 0)"),
        ("B.sig", 9.52, 3.21, "left", 5.15, "normal", DARK, "Elementwise \u03c3(z) breaks shift invariance"),
        ("B.sig", 9.52, 2.65, "left", 5.25, "bold", TEAL, r"Tail: $\bar{\mathbf{w}}^\top\mathbf{\mu} \approx -3.1$"),
        ("B.sig", 9.52, 2.16, "left", 5.25, "bold", AMBER_DARK, "Shift: z \u2248 0 (\u03c3(0) = 0.5)"),
        ("B.sig", 9.52, 1.71, "left", 4.95, "normal", DARK, "Sparse tail \u2192 mid-slope"),
        ("B.sig", 16.96, 2.12, "center", 5.25, "bold", SIG_INK, "\u03c3(z)"),
        ("B.sig_chip", 13.46, 0.96, "center", 5.55, "bold", AMBER_DARK, "Input centering collapses router rows"),
        # Bottom Tier (b) Card 3: Causal Attention Projections
        ("B.attn", 22.24, 3.71, "center", 6.05, "bold", TEAL, "Causal Attention Projections"),
        ("B.attn", 19.26, 3.28, "center", 5.15, "bold", BLACK, "Key pos s"),
        ("B.attn", 18.23, 2.12, "right", 5.30, "bold", BLACK, "t"),
        ("B.attn", 19.26, 0.77, "center", 5.25, "bold", TEAL, "\u2211$_{s \u2264 t}$ \u03b3$_{t,s}$ = 0"),
        ("B.attn_nope", 20.68, 2.97, "left", 5.35, "bold", TEAL, "Unrotated Key (W$_K^{\\mathbf{NoPE}}$, W$_{\\mathbf{UK}}$)"),
        ("B.attn_nope", 20.68, 2.45, "left", 5.15, "bold", BLACK, "Key sum vanishes \u21d2 G$_{\\mathrm{cm}}$ = 0"),
        ("B.attn_rope", 20.68, 1.60, "left", 5.35, "bold", AMBER_DARK, "Rotary Q / K (RoPE)"),
        ("B.attn_rope", 20.68, 1.24, "left", 4.95, "normal", DARK, "Bilinear in (t, s); G$_{\\mathrm{cm}}$ \u2260 0"),
        ("B.attn_rope", 20.68, 0.89, "left", 4.75, "bold", SIG_INK, "Scale bounded by QK-Norm / QK-Clip"),
    ]
    for parent_id, tx, ty, ha, fs, fw, col, txt in body_specs:
        t_obj = ax.text(
            tx, ty, txt, ha=ha, va="center", fontsize=fs, fontweight=fw, color=col, zorder=5.2
        )
        child_texts.append((t_obj, parent_id))

    metrics = run_six_gate_audit(
        fig,
        ax,
        cards=cards,
        child_texts=child_texts,
        pill_records=pill_records,
        bars_and_cells=bars_and_cells,
        rail_segments=rail_segments,
        min_child_px=1.25,
        tol_px=0.0,
    )
    return fig, metrics


def main() -> int:
    pdf_path = Path(PDF_DIR) / f"{STEM}.pdf"
    png_path = Path(PNG_DIR) / f"{STEM}.png"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, metrics = build_figure()
        _atomic_savefig(fig, pdf_path, facecolor=WHITE)
        _atomic_savefig(fig, png_path, dpi=350, facecolor=WHITE)
        plt.close(fig)

    if caught:
        all_msgs = [f"{w.category.__name__}: {w.message}" for w in caught]
        raise RuntimeError(f"Warnings detected during figure rendering: {all_msgs}")

    font_report = verify_pdf_type42_fonts([pdf_path])
    print(f"AUDIT_METRICS: {metrics}")
    print(f"FONT_REPORT: {font_report}")
    print(f"WROTE_PDF: {pdf_path} ({pdf_path.stat().st_size} bytes)")
    print(f"WROTE_PNG: {png_path} ({png_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

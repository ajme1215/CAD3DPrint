"""GUI-free 2D CAD Blueprint SVG renderer and summary formatter.

Pure Python stdlib plus ``cad_core.units``, ``sketch_ingest.blueprint``, and
``sketch_ingest.design_variants`` — zero Qt, VTK, OCP, OpenCV, or AI/ML imports.
"""

from __future__ import annotations

import html
import math
import zlib
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from cad_core.units import Length, Unit
from sketch_ingest.blueprint import (
    BlueprintConflict,
    BlueprintDimension,
    BlueprintView,
    DrawingBlueprint,
    blueprint_view_to_ingest_result,
)
from sketch_ingest.design_variants import compute_variant_metrics

_THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#11161D",
        "grid_minor": "#1D2632",
        "grid_major": "#283546",
        "sheet_border": "#314054",
        "title_bg": "#171E28",
        "profile_fill": "rgba(66, 133, 204, 0.12)",
        "profile_stroke": "#7CC0F5",
        "feature_fill": "#11161D",
        "feature_stroke": "#8ED081",
        "boss_fill": "rgba(142, 208, 129, 0.16)",
        "centerline": "#5E738B",
        "dim_line": "#D8B36A",
        "dim_text": "#F1D491",
        "dim_bg": "#11161D",
        "note_text": "#9BAABA",
        "title_text": "#E6EDF5",
        "fold_line": "#3D5169",
        "error": "#F06464",
        "warning": "#E8B04B",
        "info": "#5CA9F2",
    },
    "light": {
        "bg": "#FAFBFD",
        "grid_minor": "#EDF1F6",
        "grid_major": "#DCE3EC",
        "sheet_border": "#B8C4D4",
        "title_bg": "#F0F4F9",
        "profile_fill": "rgba(37, 99, 175, 0.08)",
        "profile_stroke": "#1B4B7A",
        "feature_fill": "#FAFBFD",
        "feature_stroke": "#1E6B47",
        "boss_fill": "rgba(30, 107, 71, 0.12)",
        "centerline": "#7B8A9C",
        "dim_line": "#8A5A10",
        "dim_text": "#6B4509",
        "dim_bg": "#FAFBFD",
        "note_text": "#4B596A",
        "title_text": "#17212E",
        "fold_line": "#B8C4D4",
        "error": "#C92A2A",
        "warning": "#B4690E",
        "info": "#1D6FA5",
    },
    "auto": {
        "bg": "var(--card)",
        "grid_minor": "var(--border)",
        "grid_major": "var(--card-border)",
        "sheet_border": "var(--border)",
        "title_bg": "var(--sidebar)",
        "profile_fill": "color-mix(in srgb, var(--primary) 12%, transparent)",
        "profile_stroke": "var(--primary)",
        "feature_fill": "var(--card)",
        "feature_stroke": "var(--success)",
        "boss_fill": "color-mix(in srgb, var(--success) 16%, transparent)",
        "centerline": "var(--muted-foreground)",
        "dim_line": "var(--warning)",
        "dim_text": "var(--foreground)",
        "dim_bg": "var(--card)",
        "note_text": "var(--muted-foreground)",
        "title_text": "var(--foreground)",
        "fold_line": "var(--border)",
        "error": "var(--error)",
        "warning": "var(--warning)",
        "info": "var(--accent)",
    },
}


def _theme_palette(theme: str) -> dict[str, str]:
    key = (theme or "dark").strip().lower()
    if key in _THEMES:
        return _THEMES[key]
    raise ValueError(f"Unsupported SVG theme {theme!r}; expected 'dark', 'light', or 'auto'.")


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _fmt_len(value_mm: float, unit: Unit) -> str:
    val = Length.from_mm(value_mm).to(unit)
    if unit == Unit.INCH:
        whole, sixteenths = divmod(round(val * 16), 16)
        if sixteenths and abs(val * 16 - round(val * 16)) < 0.005:  # 54 3/4", the way a tape measure reads
            part = Fraction(sixteenths, 16)
            return (f"{whole} " if whole else "") + f"{part.numerator}/{part.denominator}\""
        return f"{val:.3f}".rstrip("0").rstrip(".") + '"'
    return f"{val:.2f}".rstrip("0").rstrip(".") + " mm"


def _view_bounds_mm(view: BlueprintView) -> tuple[float, float, float, float]:
    """Return ``(min_x, max_x, min_y, max_y)`` covering profile and features."""
    xs = [0.0, float(view.profile.width_mm)]
    ys = [0.0, float(view.profile.height_mm)]
    if view.profile.shape == "circle" and view.profile.radius_mm:
        cx, cy = view.profile.center_mm or (0.5 * view.profile.width_mm, 0.5 * view.profile.height_mm)
        r = float(view.profile.radius_mm)
        xs.extend([cx - r, cx + r])
        ys.extend([cy - r, cy + r])
    for px, py in view.profile.vertices_mm:
        xs.append(float(px))
        ys.append(float(py))
    for feat in view.features:
        fx, fy = float(feat.center_mm[0]), float(feat.center_mm[1])
        half = 0.5 * max(float(feat.diameter_mm or 0.0), float(feat.width_mm or 0.0), float(feat.height_mm or 0.0))
        xs.extend([fx - half, fx + half])
        ys.extend([fy - half, fy + half])
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if max_x - min_x < 1e-3:
        max_x = min_x + 1.0
    if max_y - min_y < 1e-3:
        max_y = min_y + 1.0
    return (min_x, max_x, min_y, max_y)


def _svg_arc_path(
    x0_mm: float,
    y0_mm: float,
    x1_mm: float,
    y1_mm: float,
    cx_mm: float,
    cy_mm: float,
    ccw: bool,
    to_svg,
    scale: float,
) -> str:
    """Build an SVG arc path command from Y-up millimeter coordinates."""
    r = math.hypot(x0_mm - cx_mm, y0_mm - cy_mm) * scale
    sx0, sy0 = to_svg(x0_mm, y0_mm)
    sx1, sy1 = to_svg(x1_mm, y1_mm)
    if r <= 1e-4:
        return f"M {sx0:.2f} {sy0:.2f} L {sx1:.2f} {sy1:.2f}"
    a0 = math.atan2(y0_mm - cy_mm, x0_mm - cx_mm)
    a1 = math.atan2(y1_mm - cy_mm, x1_mm - cx_mm)
    delta = ((a1 - a0) % (2.0 * math.pi)) if ccw else ((a0 - a1) % (2.0 * math.pi))
    large_arc = 1 if delta > math.pi + 1e-5 else 0
    # Y-axis inversion turns Y-up CCW into screen CCW (sweep-flag=0 in SVG)
    sweep_flag = 0 if ccw else 1
    return f"M {sx0:.2f} {sy0:.2f} A {r:.2f} {r:.2f} 0 {large_arc} {sweep_flag} {sx1:.2f} {sy1:.2f}"


def _chain_outer_profile_path(
    lines,
    arcs,
    to_svg,
    scale: float,
) -> tuple[str | None, set[str], set[str]]:
    """Attempt to chain outer profile segments into one closed SVG path for clean translucent fill."""
    segs: list[tuple[str, str, tuple[float, float], tuple[float, float], object]] = []
    for ln in lines:
        segs.append(("line", ln.id, ln.start_mm, ln.end_mm, ln))
    for arc in arcs:
        segs.append(("arc", arc.id, arc.start_mm, arc.end_mm, arc))
    if not segs:
        return None, set(), set()

    used: set[tuple[str, str]] = set()
    kind0, id0, p0, p1, obj0 = segs[0]
    used.add((kind0, id0))
    chain = [(kind0, id0, p0, p1, obj0, False)]
    cur = p1

    for _ in range(len(segs) - 1):
        found = None
        for kind, sid, sp, ep, obj in segs:
            if (kind, sid) in used:
                continue
            if math.hypot(sp[0] - cur[0], sp[1] - cur[1]) <= 0.05:
                found = (kind, sid, sp, ep, obj, False)
                break
            if math.hypot(ep[0] - cur[0], ep[1] - cur[1]) <= 0.05:
                found = (kind, sid, ep, sp, obj, True)
                break
        if found is None:
            break
        used.add((found[0], found[1]))
        chain.append(found)
        cur = found[3]

    closed = math.hypot(cur[0] - p0[0], cur[1] - p0[1]) <= 0.05
    if not closed or len(chain) < 2:
        return None, set(), set()

    sx0, sy0 = to_svg(p0[0], p0[1])
    cmds = [f"M {sx0:.2f} {sy0:.2f}"]
    used_lines: set[str] = set()
    used_arcs: set[str] = set()
    for kind, sid, sp, ep, obj, rev in chain:
        if kind == "line":
            used_lines.add(sid)
            ex, ey = to_svg(ep[0], ep[1])
            cmds.append(f"L {ex:.2f} {ey:.2f}")
        else:
            used_arcs.add(sid)
            cx_mm, cy_mm = obj.center_mm  # type: ignore[attr-defined]
            ccw = (not obj.ccw) if rev else bool(obj.ccw)  # type: ignore[attr-defined]
            r = math.hypot(sp[0] - cx_mm, sp[1] - cy_mm) * scale
            a0 = math.atan2(sp[1] - cy_mm, sp[0] - cx_mm)
            a1 = math.atan2(ep[1] - cy_mm, ep[0] - cx_mm)
            delta = ((a1 - a0) % (2.0 * math.pi)) if ccw else ((a0 - a1) % (2.0 * math.pi))
            large_arc = 1 if delta > math.pi + 1e-5 else 0
            sweep_flag = 0 if ccw else 1
            ex, ey = to_svg(ep[0], ep[1])
            cmds.append(f"A {r:.2f} {r:.2f} 0 {large_arc} {sweep_flag} {ex:.2f} {ey:.2f}")
    cmds.append("Z")
    return " ".join(cmds), used_lines, used_arcs


def _conflict_severity_by_feature(
    view_id: str,
    conflicts: Sequence[BlueprintConflict],
) -> dict[str, str]:
    rank = {"info": 1, "warning": 2, "error": 3}
    out: dict[str, str] = {}
    for c in conflicts:
        if c.view_ids and view_id not in c.view_ids:
            continue
        for fid in c.feature_ids:
            prev = out.get(fid)
            if prev is None or rank.get(c.severity, 0) > rank.get(prev, 0):
                out[fid] = c.severity
    return out


def _render_view_group(
    view: BlueprintView,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    *,
    unit: Unit,
    show_dimensions: bool,
    show_centerlines: bool,
    pal: dict[str, str],
    conflicts: Sequence[BlueprintConflict],
    scale_override: float | None = None,
    origin_offset_override: tuple[float, float] | None = None,
    show_title: bool = True,
) -> tuple[str, float, float, float]:
    """Render one ``BlueprintView`` inside ``(box_x, box_y, box_w, box_h)``.

    Returns ``(svg_group_markup, used_scale, ox, oy)``.
    """
    min_x, max_x, min_y, max_y = _view_bounds_mm(view)
    span_x = max_x - min_x
    span_y = max_y - min_y

    pad_left = 48.0 if show_dimensions else 24.0
    pad_right = 68.0 if show_dimensions else 24.0
    pad_top = 34.0 if show_title else 20.0
    pad_bottom = 52.0 if show_dimensions else 24.0
    chain_px = 26.0 if show_dimensions and view.sections else 0.0  # room for the row of section sizes
    pad_bottom += chain_px
    avail_w = max(40.0, box_w - pad_left - pad_right)
    avail_h = max(40.0, box_h - pad_top - pad_bottom)

    scale = scale_override if (scale_override is not None and scale_override > 0.0) else min(avail_w / span_x, avail_h / span_y)
    draw_w = span_x * scale
    draw_h = span_y * scale
    if origin_offset_override is not None:
        ox, oy = origin_offset_override
    else:
        ox = box_x + pad_left + 0.5 * (avail_w - draw_w)
        oy = box_y + pad_top + 0.5 * (avail_h - draw_h)

    def to_svg(x_mm: float, y_mm: float) -> tuple[float, float]:
        return (ox + (x_mm - min_x) * scale, oy + (max_y - y_mm) * scale)

    parts: list[str] = [f'<g data-view-id="{_esc(view.id)}" data-view-role="{_esc(view.role)}">']

    if show_title:
        parts.append(
            f'<text x="{ox:.1f}" y="{max(box_y + 18.0, oy - 14.0):.1f}" '
            f'fill="{pal["title_text"]}" font-size="12" font-weight="600">{_esc(view.title)}</text>'
        )

    res = blueprint_view_to_ingest_result(view)
    profile = view.profile
    conflict_feats = _conflict_severity_by_feature(view.id, conflicts)

    # Outer profile fill + stroke (circle vs polygon/filleted/chamfered loop)
    used_lines: set[str] = set()
    used_arcs: set[str] = set()
    if profile.shape == "circle" and res.circles:
        outer_c = res.circles[0]
        cx_s, cy_s = to_svg(outer_c.center_mm[0], outer_c.center_mm[1])
        r_s = outer_c.radius_mm * scale
        parts.append(
            f'<circle cx="{cx_s:.2f}" cy="{cy_s:.2f}" r="{r_s:.2f}" '
            f'fill="{pal["profile_fill"]}" stroke="{pal["profile_stroke"]}" stroke-width="2.2" />'
        )
    else:
        closed_d, used_lines, used_arcs = _chain_outer_profile_path(res.lines, res.arcs, to_svg, scale)
        if closed_d:
            parts.append(
                f'<path d="{closed_d}" fill="{pal["profile_fill"]}" '
                f'stroke="{pal["profile_stroke"]}" stroke-width="2.2" stroke-linejoin="round" />'
            )
        else:
            for ln in res.lines:
                x0, y0 = to_svg(ln.start_mm[0], ln.start_mm[1])
                x1, y1 = to_svg(ln.end_mm[0], ln.end_mm[1])
                parts.append(
                    f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}" '
                    f'stroke="{pal["profile_stroke"]}" stroke-width="2.2" stroke-linecap="round" />'
                )
            for arc in res.arcs:
                d_str = _svg_arc_path(
                    arc.start_mm[0], arc.start_mm[1],
                    arc.end_mm[0], arc.end_mm[1],
                    arc.center_mm[0], arc.center_mm[1],
                    arc.ccw, to_svg, scale,
                )
                parts.append(
                    f'<path d="{d_str}" fill="none" stroke="{pal["profile_stroke"]}" stroke-width="2.2" />'
                )
            used_lines = {ln.id for ln in res.lines}
            used_arcs = {arc.id for arc in res.arcs}

    # Any remaining primitives (e.g. slots, rect cutouts) not consumed in outer loop
    for ln in res.lines:
        if ln.id in used_lines:
            continue
        x0, y0 = to_svg(ln.start_mm[0], ln.start_mm[1])
        x1, y1 = to_svg(ln.end_mm[0], ln.end_mm[1])
        parts.append(
            f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}" '
            f'stroke="{pal["feature_stroke"]}" stroke-width="1.8" stroke-linecap="round" />'
        )
    for arc in res.arcs:
        if arc.id in used_arcs:
            continue
        d_str = _svg_arc_path(
            arc.start_mm[0], arc.start_mm[1],
            arc.end_mm[0], arc.end_mm[1],
            arc.center_mm[0], arc.center_mm[1],
            arc.ccw, to_svg, scale,
        )
        parts.append(
            f'<path d="{d_str}" fill="none" stroke="{pal["feature_stroke"]}" stroke-width="1.8" />'
        )

    # Overall part symmetry centerlines
    if show_centerlines and ("bilateral_x" in view.implied_symmetry or "bilateral_y" in view.implied_symmetry):
        mid_x_mm = 0.5 * (min_x + max_x)
        mid_y_mm = 0.5 * (min_y + max_y)
        if "bilateral_x" in view.implied_symmetry:
            lx, ly0 = to_svg(mid_x_mm, min_y)
            _, ly1 = to_svg(mid_x_mm, max_y)
            parts.append(
                f'<line x1="{lx:.2f}" y1="{ly1 - 8:.2f}" x2="{lx:.2f}" y2="{ly0 + 8:.2f}" '
                f'stroke="{pal["centerline"]}" stroke-width="1" stroke-dasharray="8 4 2 4" opacity="0.75" />'
            )
        if "bilateral_y" in view.implied_symmetry:
            lx0, ly = to_svg(min_x, mid_y_mm)
            lx1, _ = to_svg(max_x, mid_y_mm)
            parts.append(
                f'<line x1="{lx0 - 8:.2f}" y1="{ly:.2f}" x2="{lx1 + 8:.2f}" y2="{ly:.2f}" '
                f'stroke="{pal["centerline"]}" stroke-width="1" stroke-dasharray="8 4 2 4" opacity="0.75" />'
            )

    # Interior features (holes, bosses, conflict rings, crosshairs)
    labeled_dia_groups: set[tuple[str, float]] = set()
    for feat in view.features:
        cx_s, cy_s = to_svg(feat.center_mm[0], feat.center_mm[1])
        sev = conflict_feats.get(feat.id)
        if feat.kind in ("hole", "circle_boss") and feat.diameter_mm and feat.diameter_mm > 0.0:
            r_s = max(2.0, 0.5 * float(feat.diameter_mm) * scale)
            fill = pal["boss_fill"] if feat.kind == "circle_boss" else pal["feature_fill"]
            stroke = pal[sev] if sev in ("error", "warning", "info") else pal["feature_stroke"]
            parts.append(
                f'<circle cx="{cx_s:.2f}" cy="{cy_s:.2f}" r="{r_s:.2f}" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1.8" />'
            )
            if sev in ("error", "warning"):
                parts.append(
                    f'<circle cx="{cx_s:.2f}" cy="{cy_s:.2f}" r="{r_s + 5.0:.2f}" '
                    f'fill="none" stroke="{pal[sev]}" stroke-width="1.5" stroke-dasharray="4 3" />'
                )
            if show_centerlines:
                ch = max(4.0, r_s + 4.5)
                parts.append(
                    f'<line x1="{cx_s - ch:.2f}" y1="{cy_s:.2f}" x2="{cx_s + ch:.2f}" y2="{cy_s:.2f}" '
                    f'stroke="{pal["centerline"]}" stroke-width="0.9" stroke-dasharray="4 2 1 2" />'
                    f'<line x1="{cx_s:.2f}" y1="{cy_s - ch:.2f}" x2="{cx_s:.2f}" y2="{cy_s + ch:.2f}" '
                    f'stroke="{pal["centerline"]}" stroke-width="0.9" stroke-dasharray="4 2 1 2" />'
                )
            if show_dimensions:
                grp_key = (feat.group_id or feat.id, round(float(feat.diameter_mm), 2))
                if grp_key not in labeled_dia_groups:
                    labeled_dia_groups.add(grp_key)
                    cnt = (
                        sum(1 for f in view.features if f.kind == "hole" and f.group_id == feat.group_id)
                        if feat.group_id
                        else 1
                    )
                    prefix = f"{cnt}x " if cnt > 1 else ""
                    dia_txt = f"{prefix}Ø{_fmt_len(float(feat.diameter_mm), unit)}"
                    tx = cx_s + r_s + 6.0
                    ty = cy_s - r_s - 4.0
                    if tx + 78.0 > ox + draw_w + 54.0:
                        tx = max(box_x + 8.0, cx_s - r_s - 66.0)
                    parts.append(
                        f'<line x1="{cx_s + 0.7 * r_s:.2f}" y1="{cy_s - 0.7 * r_s:.2f}" '
                        f'x2="{tx - 2.0:.2f}" y2="{ty + 2.0:.2f}" stroke="{pal["dim_line"]}" stroke-width="0.9" />'
                    )
                    parts.append(
                        f'<text x="{tx:.1f}" y="{ty:.1f}" fill="{pal["dim_text"]}" '
                        f'font-size="12" font-family="ui-monospace, monospace">{_esc(dia_txt)}</text>'
                    )
        elif sev in ("error", "warning"):
            hr = max(8.0, 0.5 * max(float(feat.width_mm or 0.0), float(feat.height_mm or 0.0)) * scale + 5.0)
            parts.append(
                f'<circle cx="{cx_s:.2f}" cy="{cy_s:.2f}" r="{hr:.2f}" '
                f'fill="none" stroke="{pal[sev]}" stroke-width="1.5" stroke-dasharray="4 3" />'
            )

    # Sections of a long part: notches are hatched, every section has its size below
    for section in view.sections:
        xa, ya = to_svg(section.start_mm, profile.height_mm)
        xb, yb = to_svg(section.end_mm, 0.0)
        if section.notched:
            step = max(4.0, 0.25 * (yb - ya))
            lines = []
            c = xa - (yb - ya)
            while c < xb:
                # A 45 degree line through (c, yb), cut off at the sides of the notch
                x_from, x_to = max(c, xa), min(c + (yb - ya), xb)
                if x_to > x_from:
                    lines.append(f"M {x_from:.2f} {yb - (x_from - c):.2f} L {x_to:.2f} {yb - (x_to - c):.2f}")
                c += step
            parts.append(
                f'<rect x="{xa:.2f}" y="{ya:.2f}" width="{xb - xa:.2f}" height="{yb - ya:.2f}" data-notch="1" '
                f'fill="none" stroke="{pal["profile_stroke"]}" stroke-width="1.2" />'
                f'<path d="{" ".join(lines)}" stroke="{pal["profile_stroke"]}" stroke-width="0.8" fill="none" />'
            )
        if show_dimensions:
            cy = yb + 14.0
            parts.append(
                f'<line x1="{xa:.2f}" y1="{yb + 3:.2f}" x2="{xa:.2f}" y2="{cy + 4:.2f}" stroke="{pal["dim_line"]}" stroke-width="0.9" />'
                f'<line x1="{xb:.2f}" y1="{yb + 3:.2f}" x2="{xb:.2f}" y2="{cy + 4:.2f}" stroke="{pal["dim_line"]}" stroke-width="0.9" />'
                f'<line x1="{xa:.2f}" y1="{cy:.2f}" x2="{xb:.2f}" y2="{cy:.2f}" stroke="{pal["dim_line"]}" stroke-width="0.9" />'
                f'<text x="{0.5 * (xa + xb):.1f}" y="{cy + 14:.1f}" text-anchor="middle" fill="{pal["dim_text"]}" '
                f'font-size="11" font-family="ui-monospace, monospace">{_esc(_fmt_len(section.size_mm, unit))}</text>'
            )

    # Overall Width & Height dimension bars
    if show_dimensions:
        blx, bly = to_svg(min_x, min_y)
        brx, _ = to_svg(max_x, min_y)
        _, try_y = to_svg(max_x, max_y)
        dim_y = bly + 26.0 + chain_px
        parts.append(
            f'<line x1="{blx:.2f}" y1="{bly + 4:.2f}" x2="{blx:.2f}" y2="{dim_y + 5:.2f}" stroke="{pal["dim_line"]}" stroke-width="0.9" />'
            f'<line x1="{brx:.2f}" y1="{bly + 4:.2f}" x2="{brx:.2f}" y2="{dim_y + 5:.2f}" stroke="{pal["dim_line"]}" stroke-width="0.9" />'
            f'<line x1="{blx:.2f}" y1="{dim_y:.2f}" x2="{brx:.2f}" y2="{dim_y:.2f}" stroke="{pal["dim_line"]}" stroke-width="1.2" />'
        )
        w_txt = _fmt_len(float(profile.width_mm), unit)
        parts.append(
            f'<text x="{0.5 * (blx + brx):.1f}" y="{dim_y + 15.0:.1f}" text-anchor="middle" '
            f'fill="{pal["dim_text"]}" font-size="12" font-family="ui-monospace, monospace">{_esc(w_txt)}</text>'
        )

        dim_x = brx + 24.0
        parts.append(
            f'<line x1="{brx + 4:.2f}" y1="{try_y:.2f}" x2="{dim_x + 5:.2f}" y2="{try_y:.2f}" stroke="{pal["dim_line"]}" stroke-width="0.9" />'
            f'<line x1="{brx + 4:.2f}" y1="{bly:.2f}" x2="{dim_x + 5:.2f}" y2="{bly:.2f}" stroke="{pal["dim_line"]}" stroke-width="0.9" />'
            f'<line x1="{dim_x:.2f}" y1="{try_y:.2f}" x2="{dim_x:.2f}" y2="{bly:.2f}" stroke="{pal["dim_line"]}" stroke-width="1.2" />'
        )
        h_txt = _fmt_len(float(profile.height_mm), unit)
        parts.append(
            f'<text x="{dim_x + 7.0:.1f}" y="{0.5 * (try_y + bly) + 4.0:.1f}" '
            f'fill="{pal["dim_text"]}" font-size="12" font-family="ui-monospace, monospace">{_esc(h_txt)}</text>'
        )
        if profile.shape == "mitered_board":
            s_mm = float(profile.width_mm) - float(profile.height_mm)
            sx, _sy = to_svg(0.5 * s_mm, profile.height_mm)
            parts.append(
                f'<text x="{sx:.1f}" y="{try_y - 6.0:.1f}" text-anchor="middle" data-short-edge="1" '
                f'fill="{pal["dim_text"]}" font-size="12" font-family="ui-monospace, monospace">{_esc(_fmt_len(s_mm, unit))}</text>'
            )

        # Compact edge-inset summary line if variant_adjusted insets exist
        inset_dims: list[BlueprintDimension] = [
            d for d in view.dimensions if d.kind in ("edge_inset_x", "edge_inset_y") and d.provenance == "variant_adjusted"
        ]
        if inset_dims:
            inset_lbl = " · ".join(
                f"{'X' if d.kind == 'edge_inset_x' else 'Y'} inset {_fmt_len(d.value_mm, unit)}"
                for d in inset_dims[:2]
            )
            parts.append(
                f'<text x="{ox:.1f}" y="{bly + 44.0:.1f}" fill="{pal["note_text"]}" font-size="12">{_esc(inset_lbl)}</text>'
            )

    parts.append("</g>")
    return "\n".join(parts), scale, ox, oy


def _svg_header_and_grid(width_px: int, height_px: int, pal: dict[str, str], pattern_id: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width_px} {height_px}" '
        f'width="100%" height="100%" preserveAspectRatio="xMidYMid meet" '
        f'style="background:{pal["bg"]};border-radius:6px;display:block">\n'
        f'<defs>\n'
        f'  <pattern id="{pattern_id}_sm" width="20" height="20" patternUnits="userSpaceOnUse">\n'
        f'    <path d="M 20 0 L 0 0 0 20" fill="none" stroke="{pal["grid_minor"]}" stroke-width="0.7" />\n'
        f'  </pattern>\n'
        f'  <pattern id="{pattern_id}_lg" width="100" height="100" patternUnits="userSpaceOnUse">\n'
        f'    <rect width="100" height="100" fill="url(#{pattern_id}_sm)" />\n'
        f'    <path d="M 100 0 L 0 0 0 100" fill="none" stroke="{pal["grid_major"]}" stroke-width="1" />\n'
        f'  </pattern>\n'
        f'</defs>\n'
        f'<rect width="{width_px}" height="{height_px}" fill="{pal["bg"]}" />\n'
        f'<rect width="{width_px}" height="{height_px}" fill="url(#{pattern_id}_lg)" />\n'
        f'<rect x="1" y="1" width="{width_px - 2}" height="{height_px - 2}" fill="none" stroke="{pal["sheet_border"]}" stroke-width="1.2" rx="5" />\n'
    )


def render_view_svg(
    view: BlueprintView,
    *,
    width_px: int = 560,
    height_px: int = 380,
    unit: Unit = Unit.MM,
    show_dimensions: bool = True,
    show_centerlines: bool = True,
    theme: str = "dark",
    conflicts: Sequence[BlueprintConflict] = (),
) -> str:
    """Render a single ``BlueprintView`` as a crisp self-contained SVG string."""
    pal = _theme_palette(theme)
    pat_id = f"g_{zlib.crc32(repr((view.id, theme)).encode("utf-8")) % 100000}"
    body, _, _, _ = _render_view_group(
        view,
        8.0,
        8.0,
        float(width_px - 16),
        float(height_px - 16),
        unit=unit,
        show_dimensions=show_dimensions,
        show_centerlines=show_centerlines,
        pal=pal,
        conflicts=conflicts,
    )
    return _svg_header_and_grid(width_px, height_px, pal, pat_id) + body + "\n</svg>\n"


def render_blueprint_sheet_svg(
    blueprint: DrawingBlueprint,
    *,
    width_px: int = 760,
    height_px: int = 480,
    show_dimensions: bool = True,
    show_centerlines: bool = True,
    theme: str = "dark",
) -> str:
    """Render a complete 2.5D or multi-view ``DrawingBlueprint`` engineering sheet as SVG."""
    pal = _theme_palette(theme)
    pat_id = f"s_{zlib.crc32(repr((blueprint.name, len(blueprint.views), theme)).encode("utf-8")) % 100000}"
    title_h = 46.0
    usable_h = max(120.0, float(height_px) - title_h - 16.0)
    usable_w = max(200.0, float(width_px) - 16.0)
    unit = blueprint.default_unit
    parts = [_svg_header_and_grid(width_px, height_px, pal, pat_id)]

    views = blueprint.views
    if not views:
        parts.append(
            f'<text x="{width_px / 2:.1f}" y="{usable_h / 2:.1f}" text-anchor="middle" '
            f'fill="{pal["note_text"]}" font-size="14">No views in blueprint</text>'
        )
    elif len(views) == 1:
        grp, _, _, _ = _render_view_group(
            views[0],
            8.0,
            8.0,
            usable_w,
            usable_h,
            unit=unit,
            show_dimensions=show_dimensions,
            show_centerlines=show_centerlines,
            pal=pal,
            conflicts=blueprint.conflicts,
        )
        parts.append(grp)
    else:
        by_role = {v.role: v for v in views}
        is_ortho_trio = {"top", "front", "right"}.issubset(by_role) and len(views) == 3
        if is_ortho_trio:
            top_v = by_role["top"]
            front_v = by_role["front"]
            right_v = by_role["right"]
            gap = 28.0
            pad_l, pad_r, pad_t, pad_b = 34.0, 68.0, 32.0, 50.0
            max_w_mm = max(top_v.profile.width_mm, front_v.profile.width_mm) + right_v.profile.width_mm
            max_h_mm = top_v.profile.height_mm + front_v.profile.height_mm
            avail_w = max(80.0, usable_w - pad_l - pad_r - gap - 64.0)
            avail_h = max(80.0, usable_h - pad_t - pad_b - gap - 42.0)
            shared_scale = min(avail_w / max(max_w_mm, 1.0), avail_h / max(max_h_mm, 1.0))

            left_x = 8.0 + pad_l
            top_y = 8.0 + pad_t
            top_h_px = top_v.profile.height_mm * shared_scale
            front_w_px = max(top_v.profile.width_mm, front_v.profile.width_mm) * shared_scale
            front_y = top_y + top_h_px + gap + 42.0
            right_x = left_x + front_w_px + gap + 64.0

            # Dashed orthographic projection guides
            parts.append(
                f'<line x1="{left_x:.1f}" y1="{top_y + top_h_px + 2:.1f}" '
                f'x2="{left_x:.1f}" y2="{front_y - 2:.1f}" stroke="{pal["fold_line"]}" stroke-width="1" stroke-dasharray="4 4" />'
                f'<line x1="{left_x + front_w_px:.1f}" y1="{top_y + top_h_px + 2:.1f}" '
                f'x2="{left_x + front_w_px:.1f}" y2="{front_y - 2:.1f}" stroke="{pal["fold_line"]}" stroke-width="1" stroke-dasharray="4 4" />'
                f'<line x1="{left_x + front_w_px + 2:.1f}" y1="{front_y:.1f}" '
                f'x2="{right_x - 2:.1f}" y2="{front_y:.1f}" stroke="{pal["fold_line"]}" stroke-width="1" stroke-dasharray="4 4" />'
                f'<line x1="{left_x + front_w_px + 2:.1f}" y1="{front_y + front_v.profile.height_mm * shared_scale:.1f}" '
                f'x2="{right_x - 2:.1f}" y2="{front_y + front_v.profile.height_mm * shared_scale:.1f}" stroke="{pal["fold_line"]}" stroke-width="1" stroke-dasharray="4 4" />'
            )

            for v, ox, oy in ((top_v, left_x, top_y), (front_v, left_x, front_y), (right_v, right_x, front_y)):
                grp, _, _, _ = _render_view_group(
                    v,
                    ox - 24.0,
                    oy - 24.0,
                    v.profile.width_mm * shared_scale + 96.0,
                    v.profile.height_mm * shared_scale + 76.0,
                    unit=unit,
                    show_dimensions=show_dimensions,
                    show_centerlines=show_centerlines,
                    pal=pal,
                    conflicts=blueprint.conflicts,
                    scale_override=shared_scale,
                    origin_offset_override=(ox, oy),
                )
                parts.append(grp)
        else:
            cols = 2
            rows = math.ceil(len(views) / cols)
            cell_w = usable_w / cols
            cell_h = usable_h / rows
            for idx, v in enumerate(views):
                r, c = divmod(idx, cols)
                grp, _, _, _ = _render_view_group(
                    v,
                    8.0 + c * cell_w,
                    8.0 + r * cell_h,
                    cell_w,
                    cell_h,
                    unit=unit,
                    show_dimensions=show_dimensions,
                    show_centerlines=show_centerlines,
                    pal=pal,
                    conflicts=blueprint.conflicts,
                )
                parts.append(grp)

    # Compact engineering title block at bottom of sheet
    tb_y = float(height_px) - title_h
    metrics = compute_variant_metrics(blueprint)
    mode_lbl = "Multi-View Orthographic" if blueprint.drawing_mode == "multi_view" else "2.5D Single View"
    thick_lbl = _fmt_len(blueprint.part_thickness_mm, unit) if blueprint.part_thickness_mm else "Unset"
    engine_lbl = "Local AI (127.0.0.1)" if blueprint.ingest_engine == "local_ai" else "OpenCV + Tesseract"
    if any(v.notches for v in views):
        depth = next((v.notch_depth_mm for v in views if v.notches and v.notch_depth_mm is not None), None)
        thick_lbl += f" · Notch depth: {_fmt_len(depth, unit) if depth is not None else 'Unset'}"
    if blueprint.quantity > 1:
        thick_lbl = f"Make {blueprint.quantity} · Thickness: {thick_lbl}"
    else:
        thick_lbl = f"Thickness: {thick_lbl}"
    conflict_color = pal["error"] if metrics.conflict_errors else (pal["warning"] if metrics.conflict_warnings else pal["note_text"])
    conflict_lbl = f"{metrics.conflict_errors} err / {metrics.conflict_warnings} warn"
    parts.append(
        f'<rect x="1" y="{tb_y:.1f}" width="{width_px - 2}" height="{title_h - 1:.1f}" fill="{pal["title_bg"]}" />'
        f'<line x1="1" y1="{tb_y:.1f}" x2="{width_px - 1}" y2="{tb_y:.1f}" stroke="{pal["sheet_border"]}" stroke-width="1" />'
        f'<text x="16" y="{tb_y + 21:.1f}" fill="{pal["title_text"]}" font-size="13" font-weight="600">{_esc(blueprint.name)}</text>'
        f'<text x="16" y="{tb_y + 37:.1f}" fill="{pal["note_text"]}" font-size="12">{_esc(mode_lbl)} · {_esc(thick_lbl)} · Engine: {_esc(engine_lbl)}</text>'
        f'<text x="{width_px - 16}" y="{tb_y + 28:.1f}" text-anchor="end" fill="{conflict_color}" font-size="12" font-family="ui-monospace, monospace">{_esc(conflict_lbl)}</text>'
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def export_blueprint_svg(
    blueprint: DrawingBlueprint,
    dest_path: str | Path,
    *,
    width_px: int = 960,
    height_px: int = 620,
    show_dimensions: bool = True,
    show_centerlines: bool = True,
    theme: str = "light",
) -> Path:
    """Write a blueprint engineering sheet SVG file to ``dest_path`` using LF line endings."""
    svg = render_blueprint_sheet_svg(
        blueprint,
        width_px=width_px,
        height_px=height_px,
        show_dimensions=show_dimensions,
        show_centerlines=show_centerlines,
        theme=theme,
    )
    out = Path(dest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(svg)
    return out


def format_blueprint_summary_rows(blueprint: DrawingBlueprint) -> list[dict[str, object]]:
    """Return UI-friendly flat dictionaries describing every dimension in ``blueprint``."""
    unit = blueprint.default_unit
    rows: list[dict[str, object]] = []
    for view in blueprint.views:
        for dim in view.dimensions:
            rows.append(
                {
                    "view_id": view.id,
                    "view_role": view.role,
                    "dim_id": dim.id,
                    "kind": dim.kind,
                    "value": round(float(dim.value), 4),
                    "unit": dim.unit.value,
                    "display": _fmt_len(dim.value_mm, unit),
                    "target_ids": list(dim.target_ids),
                    "provenance": dim.provenance,
                    "check_value": bool(dim.check_value),
                    "needs_review": bool(dim.needs_review),
                    "note": dim.note,
                }
            )
    return rows

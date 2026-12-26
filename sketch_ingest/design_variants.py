"""Deterministic Drawing Versions (V1-V4) and 3D-Print Practical Suggestions Engine.

Builds four live, composable 2D engineering drawing variants directly from a Phase B
``DrawingBlueprint`` without mutating the source blueprint:

* ``v1_literal`` — Cleaned As-Drawn (grid-snapped coordinates, written dimensions preserved).
* ``v2_symmetric`` — Symmetric & Standardized (equalized bolt patterns & edge insets).
* ``v3_print_practical`` — 3D-Print Practical (DFM fastener clearance, safe wall margin,
  minimum thickness advisory, stress-relief internal corner fillets).
* ``v4_polished`` — Polished & Aesthetic (adds concentric outer corner fillets).

GUI-free and zero Qt, VTK, OCP, OpenCV, or AI/ML imports.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from cad_core.units import Length, Unit
from sketch_ingest.blueprint import (
    BlueprintDimension,
    BlueprintFeature,
    BlueprintProfile,
    BlueprintView,
    DrawingBlueprint,
    reconcile_multiview_dimensions,
    rect_vertices_mm,
    verify_blueprint_geometry,
)

VARIANT_IDS: tuple[str, ...] = (
    "v1_literal",
    "v2_symmetric",
    "v3_print_practical",
    "v4_polished",
)

SUGGESTION_ORDER: tuple[str, ...] = (
    "snap_clean",
    "enforce_symmetry",
    "dfm_fastener_clearance",
    "dfm_edge_margin",
    "dfm_min_thickness",
    "dfm_internal_fillets",
    "aesthetic_outer_fillets",
    "aesthetic_outer_chamfers",
)

# Common metric & imperial fastener nominal -> 3D-print clearance hole diameter (mm)
FASTENER_CLEARANCE_TABLE: dict[str, tuple[float, float]] = {
    "M2": (2.0, 2.3),
    "M2.5": (2.5, 2.8),
    "M3": (3.0, 3.4),
    "M4": (4.0, 4.5),
    "M5": (5.0, 5.5),
    "M6": (6.0, 6.6),
    "M8": (8.0, 8.6),
    "M10": (10.0, 10.6),
    "M12": (12.0, 12.6),
    "#6": (3.51, 3.9),
    "#8": (4.17, 4.6),
    "#10": (4.83, 5.3),
    "1/4-20": (6.35, 6.9),
    "3/8-16": (9.53, 10.1),
}

_CORNER_ROLES = frozenset({"bottom_left", "bottom_right", "top_left", "top_right"})
_MIN_PLATE_THICKNESS_MM = 2.4
_SUGGESTED_PLATE_THICKNESS_MM = 3.0


def match_fastener_clearance(
    diameter_mm: float,
    *,
    tol_mm: float = 0.15,
) -> tuple[str, float, float] | None:
    """Return ``(name, nominal_mm, clearance_mm)`` for the closest standard fastener, else ``None``."""
    d = float(diameter_mm)
    if d <= 0.0:
        return None
    best: tuple[float, str, float, float] | None = None
    for name, (nominal, clearance) in FASTENER_CLEARANCE_TABLE.items():
        diff = abs(d - nominal)
        if diff <= tol_mm and (best is None or diff < best[0]):
            best = (diff, name, nominal, clearance)
    if best is None:
        return None
    return (best[1], best[2], best[3])


@dataclass(slots=True)
class DesignSuggestion:
    """One toggleable geometric, DFM, or aesthetic improvement card."""

    id: str
    category: str  # "cleanup" | "symmetry" | "dfm" | "aesthetic"
    title: str
    description: str
    rationale: str
    applicable: bool
    recommended: bool
    view_ids: list[str] = field(default_factory=list)
    parameters: dict[str, object] = field(default_factory=dict)
    mutually_exclusive_with: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "category": self.category,
            "title": self.title,
            "description": self.description,
            "rationale": self.rationale,
            "applicable": bool(self.applicable),
            "recommended": bool(self.recommended),
            "view_ids": list(self.view_ids),
            "parameters": dict(self.parameters),
            "mutually_exclusive_with": list(self.mutually_exclusive_with),
        }


@dataclass(slots=True)
class VariantMetrics:
    """Quantified comparison metrics for one drawing version."""

    min_wall_margin_mm: float | None
    hole_count: int
    filleted_corners: int
    chamfered_corners: int
    conflict_errors: int
    conflict_warnings: int
    symmetric_views: int

    def to_dict(self) -> dict[str, object]:
        return {
            "min_wall_margin_mm": float(self.min_wall_margin_mm) if self.min_wall_margin_mm is not None else None,
            "hole_count": int(self.hole_count),
            "filleted_corners": int(self.filleted_corners),
            "chamfered_corners": int(self.chamfered_corners),
            "conflict_errors": int(self.conflict_errors),
            "conflict_warnings": int(self.conflict_warnings),
            "symmetric_views": int(self.symmetric_views),
        }


@dataclass(slots=True)
class DrawingVariant:
    """One named 2D drawing version produced from a source ``DrawingBlueprint``."""

    id: str
    label: str
    tagline: str
    blueprint: DrawingBlueprint
    applied_suggestion_ids: list[str] = field(default_factory=list)
    changes_summary: list[str] = field(default_factory=list)
    metrics: VariantMetrics | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "label": self.label,
            "tagline": self.tagline,
            "blueprint": self.blueprint.to_dict(),
            "applied_suggestion_ids": list(self.applied_suggestion_ids),
            "changes_summary": list(self.changes_summary),
            "metrics": self.metrics.to_dict() if self.metrics is not None else None,
        }


@dataclass(slots=True)
class VariantStudioBundle:
    """Complete Phase C output bundle consumed by the Base Drawing Studio UI or previews."""

    source_blueprint: DrawingBlueprint
    suggestions: list[DesignSuggestion]
    variants: list[DrawingVariant]
    recommended_variant_id: str

    def to_dict(self) -> dict[str, object]:
        return {
            "source_blueprint": self.source_blueprint.to_dict(),
            "suggestions": [s.to_dict() for s in self.suggestions],
            "variants": [v.to_dict() for v in self.variants],
            "recommended_variant_id": self.recommended_variant_id,
        }


# ---------------------------------------------------------------------------
# Numeric & polygon winding helpers
# ---------------------------------------------------------------------------


def _round_step(val: float, step: float) -> float:
    if step <= 0.0:
        return float(val)
    return round(float(val) / step) * step


def _floor_step(val: float, step: float) -> float:
    if step <= 0.0:
        return float(val)
    return math.floor((float(val) + 1e-9) / step) * step


def _round_up_step(val: float, step: float) -> float:
    if step <= 0.0:
        return float(val)
    return math.ceil((float(val) - 1e-9) / step) * step


def _clamp(val: float, lo: float, hi: float) -> float:
    if hi < lo:
        return lo
    return max(lo, min(hi, val))


def _normalize_corner_style(raw: str | None, radius_mm: float) -> str:
    st = (raw or "").strip().lower()
    if st:
        return st
    return "fillet" if radius_mm > 1e-6 else "sharp"


def _signed_area(verts: Sequence[tuple[float, float]]) -> float:
    n = len(verts)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x0, y0 = verts[i]
        x1, y1 = verts[(i + 1) % n]
        total += x0 * y1 - x1 * y0
    return 0.5 * total


def _ensure_ccw_profile(profile: BlueprintProfile) -> bool:
    """Ensure polygon vertices are CCW with aligned ``corner_radii_mm`` / ``corner_styles``.

    Returns True if ``profile`` has a usable polygon boundary (``>= 3`` vertices).
    """
    if profile.shape == "circle":
        return False
    if len(profile.vertices_mm) < 3:
        if profile.width_mm <= 0.0 or profile.height_mm <= 0.0:
            return False
        profile.vertices_mm = rect_vertices_mm(profile.width_mm, profile.height_mm)
    n = len(profile.vertices_mm)
    radii = [float(profile.corner_radii_mm[i]) if i < len(profile.corner_radii_mm) else 0.0 for i in range(n)]
    styles = [
        _normalize_corner_style(profile.corner_styles[i] if i < len(profile.corner_styles) else "", radii[i])
        for i in range(n)
    ]
    if _signed_area(profile.vertices_mm) < 0.0:
        profile.vertices_mm = list(reversed(profile.vertices_mm))
        radii = list(reversed(radii))
        styles = list(reversed(styles))
    profile.corner_radii_mm = radii
    profile.corner_styles = styles
    return True


def _vertex_cross(verts: Sequence[tuple[float, float]], idx: int) -> float:
    n = len(verts)
    vp = verts[(idx - 1) % n]
    v = verts[idx]
    vn = verts[(idx + 1) % n]
    ax, ay = v[0] - vp[0], v[1] - vp[1]
    bx, by = vn[0] - v[0], vn[1] - v[1]
    return ax * by - ay * bx


def _vertex_turn_and_edges(verts: Sequence[tuple[float, float]], idx: int) -> tuple[float, float, float]:
    """Return ``(len_in, len_out, interior_angle_rad)`` for vertex ``idx``."""
    n = len(verts)
    vp = verts[(idx - 1) % n]
    v = verts[idx]
    vn = verts[(idx + 1) % n]
    dx1, dy1 = vp[0] - v[0], vp[1] - v[1]
    dx2, dy2 = vn[0] - v[0], vn[1] - v[1]
    l1 = math.hypot(dx1, dy1)
    l2 = math.hypot(dx2, dy2)
    if l1 < 1e-6 or l2 < 1e-6:
        return l1, l2, 0.0
    dot = max(-1.0, min(1.0, (dx1 * dx2 + dy1 * dy2) / (l1 * l2)))
    return l1, l2, math.acos(dot)


def _clamp_adjacent_corner_radii(profile: BlueprintProfile) -> None:
    """Ensure adjacent corner trims never consume more than 85% of any polygon edge."""
    verts = profile.vertices_mm
    n = len(verts)
    if n < 3 or len(profile.corner_radii_mm) < n:
        return
    trims: list[float] = []
    tan_halves: list[float] = []
    styles: list[str] = []
    for i in range(n):
        r = float(profile.corner_radii_mm[i])
        st = _normalize_corner_style(profile.corner_styles[i] if i < len(profile.corner_styles) else "", r)
        styles.append(st)
        l1, l2, theta = _vertex_turn_and_edges(verts, i)
        if r <= 1e-6 or st == "sharp" or theta < 1e-3 or abs(theta - math.pi) < 1e-3:
            trims.append(0.0)
            tan_halves.append(1.0)
            continue
        if st == "chamfer":
            trims.append(min(r, 0.42 * min(l1, l2)))
            tan_halves.append(1.0)
        else:
            th = max(math.tan(0.5 * theta), 1e-6)
            trims.append(min(r / th, 0.42 * min(l1, l2)))
            tan_halves.append(th)

    for i in range(n):
        j = (i + 1) % n
        elen = math.hypot(verts[j][0] - verts[i][0], verts[j][1] - verts[i][1])
        total = trims[i] + trims[j]
        if elen > 1e-6 and total > 0.85 * elen:
            scale = (0.85 * elen) / total
            trims[i] *= scale
            trims[j] *= scale

    profile.corner_styles = styles
    for i in range(n):
        if trims[i] <= 1e-6:
            profile.corner_radii_mm[i] = 0.0
            profile.corner_styles[i] = "sharp"
            continue
        if styles[i] == "chamfer":
            profile.corner_radii_mm[i] = round(trims[i], 3)
        else:
            profile.corner_radii_mm[i] = round(trims[i] * tan_halves[i], 3)


def _feature_half_extents(feat: BlueprintFeature) -> tuple[float, float]:
    if feat.kind in ("hole", "circle_boss"):
        r = 0.5 * float(feat.diameter_mm or 0.0)
        return (r, r)
    fw = float(feat.width_mm or feat.diameter_mm or 0.0)
    fh = float(feat.height_mm or feat.diameter_mm or 0.0)
    rad = math.radians(float(feat.angle_deg or 0.0))
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    return (0.5 * (fw * c + fh * s), 0.5 * (fw * s + fh * c))


def _feature_span(feat: BlueprintFeature) -> float:
    if feat.kind in ("hole", "circle_boss"):
        return float(feat.diameter_mm or 0.0)
    return min(float(feat.width_mm or feat.diameter_mm or 0.0), float(feat.height_mm or feat.diameter_mm or 0.0))


def _safe_wall_mm(feat: BlueprintFeature, min_wall_override: float | None = None) -> float:
    if min_wall_override is not None and min_wall_override > 0.0:
        return float(min_wall_override)
    return max(3.0, 0.35 * _feature_span(feat))


def _min_feature_wall_margin(view: BlueprintView) -> float | None:
    w, h = float(view.profile.width_mm), float(view.profile.height_mm)
    if w <= 0.0 or h <= 0.0:
        return None
    margins: list[float] = []
    for feat in view.features:
        if feat.kind not in ("hole", "slot", "rect_cutout"):
            continue
        rx, ry = _feature_half_extents(feat)
        if rx <= 0.0 or ry <= 0.0:
            continue
        cx, cy = feat.center_mm
        margins.append(min(cx - rx, w - (cx + rx), cy - ry, h - (cy + ry)))
    return min(margins) if margins else None


def _group_similar_holes(features: Sequence[BlueprintFeature]) -> list[list[BlueprintFeature]]:
    """Cluster hole features by explicit ``group_id`` or similar diameter (<= 1.25x ratio)."""
    holes = [f for f in features if f.kind == "hole" and f.diameter_mm and f.diameter_mm > 0.0]
    by_explicit: dict[str, list[BlueprintFeature]] = {}
    ungrouped: list[BlueprintFeature] = []
    for h in holes:
        if h.group_id:
            by_explicit.setdefault(h.group_id, []).append(h)
        else:
            ungrouped.append(h)

    groups: list[list[BlueprintFeature]] = list(by_explicit.values())
    ungrouped.sort(key=lambda f: float(f.diameter_mm or 0.0))
    cur: list[BlueprintFeature] = []
    for h in ungrouped:
        d = float(h.diameter_mm or 0.0)
        if not cur:
            cur.append(h)
        else:
            d0 = float(cur[0].diameter_mm or 0.0)
            if max(d, d0) / max(min(d, d0), 1e-6) <= 1.25:
                cur.append(h)
            else:
                groups.append(cur)
                cur = [h]
    if cur:
        groups.append(cur)
    return groups


def _is_four_corner_pattern(holes: Sequence[BlueprintFeature], w: float, h: float) -> dict[str, BlueprintFeature] | None:
    if len(holes) != 4 or w <= 0.0 or h <= 0.0:
        return None
    mx, my = 0.5 * w, 0.5 * h
    quads: dict[str, BlueprintFeature] = {}
    for feat in holes:
        cx, cy = feat.center_mm
        if abs(cx - mx) < 1e-3 or abs(cy - my) < 1e-3:
            return None
        key = ("bottom_" if cy < my else "top_") + ("left" if cx < mx else "right")
        if key in quads:
            return None
        quads[key] = feat
    return quads if len(quads) == 4 else None


def _is_horiz_pair(holes: Sequence[BlueprintFeature], w: float, h: float) -> tuple[BlueprintFeature, BlueprintFeature] | None:
    if len(holes) != 2 or w <= 0.0 or h <= 0.0:
        return None
    a, b = sorted(holes, key=lambda f: f.center_mm[0])
    if not (a.center_mm[0] < 0.5 * w < b.center_mm[0]):
        return None
    if abs(a.center_mm[1] - b.center_mm[1]) <= 0.12 * h:
        return (a, b)
    return None


def _is_vert_pair(holes: Sequence[BlueprintFeature], w: float, h: float) -> tuple[BlueprintFeature, BlueprintFeature] | None:
    if len(holes) != 2 or w <= 0.0 or h <= 0.0:
        return None
    a, b = sorted(holes, key=lambda f: f.center_mm[1])
    if not (a.center_mm[1] < 0.5 * h < b.center_mm[1]):
        return None
    if abs(a.center_mm[0] - b.center_mm[0]) <= 0.12 * w:
        return (a, b)
    return None


def _is_single_centered(feat: BlueprintFeature, w: float, h: float) -> bool:
    if w <= 0.0 or h <= 0.0:
        return False
    return abs(feat.center_mm[0] - 0.5 * w) <= 0.12 * w and abs(feat.center_mm[1] - 0.5 * h) <= 0.12 * h


def _upsert_variant_dim(
    view: BlueprintView,
    kind: str,
    value_mm: float,
    target_ids: list[str],
    unit: Unit,
    note: str,
) -> None:
    val = Length.from_mm(value_mm).to(unit)
    for dim in view.dimensions:
        if dim.kind == kind and set(dim.target_ids) == set(target_ids) and dim.provenance == "variant_adjusted":
            dim.value = round(val, 4)
            dim.unit = unit
            dim.raw_text = f"{val:g} {unit.value}"
            dim.note = note
            return
    existing_ids = {d.id for d in view.dimensions}
    idx = 1
    while f"{view.id}_var_{kind}_{idx}" in existing_ids:
        idx += 1
    view.dimensions.append(
        BlueprintDimension(
            id=f"{view.id}_var_{kind}_{idx}",
            view_id=view.id,
            kind=kind,
            value=round(val, 4),
            unit=unit,
            target_ids=list(target_ids),
            raw_text=f"{val:g} {unit.value}",
            provenance="variant_adjusted",
            confidence=1.0,
            note=note,
        )
    )


def _is_orthogonal_quad(verts: Sequence[tuple[float, float]], *, tol_rad: float = 0.08) -> bool:
    if len(verts) != 4:
        return False
    for i in range(4):
        l1, l2, theta = _vertex_turn_and_edges(verts, i)
        if l1 < 1e-4 or l2 < 1e-4 or abs(theta - 0.5 * math.pi) > tol_rad:
            return False
    return True


def _corner_basis(verts: Sequence[tuple[float, float]], idx: int) -> tuple[tuple[float, float], tuple[float, float], float] | None:
    """Return ``(u_in, u_out, theta)`` for vertex ``idx``, or ``None`` if degenerate/collinear."""
    n = len(verts)
    v = verts[idx]
    vp = verts[(idx - 1) % n]
    vn = verts[(idx + 1) % n]
    l1 = math.hypot(vp[0] - v[0], vp[1] - v[1])
    l2 = math.hypot(vn[0] - v[0], vn[1] - v[1])
    if l1 < 1e-6 or l2 < 1e-6:
        return None
    ui = ((vp[0] - v[0]) / l1, (vp[1] - v[1]) / l1)
    uo = ((vn[0] - v[0]) / l2, (vn[1] - v[1]) / l2)
    dot = max(-1.0, min(1.0, ui[0] * uo[0] + ui[1] * uo[1]))
    theta = math.acos(dot)
    if theta < 1e-3 or abs(theta - math.pi) < 1e-3:
        return None
    return (ui, uo, theta)


def _cap_fillet_radius_for_features(
    verts: Sequence[tuple[float, float]],
    idx: int,
    candidate_r: float,
    features: Sequence[BlueprintFeature],
) -> float:
    """Shrink convex corner fillet radius so no interior hole/feature crosses the rounded arc."""
    if candidate_r <= 0.0:
        return 0.0
    basis = _corner_basis(verts, idx)
    if basis is None:
        return 0.0
    ui, uo, theta = basis
    bx, by = ui[0] + uo[0], ui[1] + uo[1]
    blen = math.hypot(bx, by)
    half_sin = math.sin(0.5 * theta)
    half_tan = math.tan(0.5 * theta)
    if blen < 1e-9 or half_sin < 1e-6 or half_tan < 1e-6:
        return 0.0
    v = verts[idx]
    ux, uy = bx / blen, by / blen

    def _fits(r: float) -> bool:
        trim = r / half_tan
        dist_c = r / half_sin
        cx = v[0] + ux * dist_c
        cy = v[1] + uy * dist_c
        for feat in features:
            if feat.kind not in ("hole", "slot", "rect_cutout"):
                continue
            rx, ry = _feature_half_extents(feat)
            f_rad = max(rx, ry)
            if f_rad <= 0.0:
                continue
            fx, fy = feat.center_mm
            dx, dy = fx - v[0], fy - v[1]
            # Only features centered inside this corner's fillet quadrant are bounded by the arc
            proj_in = dx * ui[0] + dy * ui[1]
            proj_out = dx * uo[0] + dy * uo[1]
            if 0.0 <= proj_in < trim and 0.0 <= proj_out < trim:
                if math.hypot(fx - cx, fy - cy) + f_rad > r + 1e-6:
                    return False
        return True

    if _fits(candidate_r):
        return candidate_r
    lo, hi = 0.0, candidate_r
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if _fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


def _cap_chamfer_for_features(
    verts: Sequence[tuple[float, float]],
    idx: int,
    candidate_c: float,
    features: Sequence[BlueprintFeature],
) -> float:
    """Cap convex 45-deg chamfer trim so no interior feature crosses the bevel line."""
    if candidate_c <= 0.0:
        return 0.0
    basis = _corner_basis(verts, idx)
    if basis is None:
        return 0.0
    ui, uo, theta = basis
    if abs(theta - 0.5 * math.pi) > 0.25:
        return candidate_c
    v = verts[idx]
    limit = candidate_c
    for feat in features:
        if feat.kind not in ("hole", "slot", "rect_cutout"):
            continue
        rx, ry = _feature_half_extents(feat)
        f_rad = max(rx, ry)
        if f_rad <= 0.0:
            continue
        dx, dy = feat.center_mm[0] - v[0], feat.center_mm[1] - v[1]
        d_in = dx * ui[0] + dy * ui[1]
        d_out = dx * uo[0] + dy * uo[1]
        if d_in >= -f_rad and d_out >= -f_rad:
            max_c = d_in + d_out - math.sqrt(2.0) * f_rad
            limit = min(limit, max(0.0, max_c))
    return limit


def _next_corner_radii_match_holes(view: BlueprintView, override_r: float | None) -> list[float] | None:
    """Compute concentric outer corner radii for rectangular plates with corner mounting holes."""
    profile = view.profile
    verts = profile.vertices_mm
    if not _is_orthogonal_quad(verts):
        return None
    w, h = float(profile.width_mm), float(profile.height_mm)
    corner_holes = [f for f in view.features if f.kind == "hole" and f.symmetry_role in _CORNER_ROLES]
    if len(corner_holes) != 4:
        groups = _group_similar_holes(view.features)
        quads = next((_is_four_corner_pattern(g, w, h) for g in groups if _is_four_corner_pattern(g, w, h) is not None), None)
        if quads is None:
            return None
        corner_holes = list(quads.values())

    max_allowed = 0.38 * min(w, h)
    if override_r is not None and override_r > 0.0:
        r = _floor_step(min(float(override_r), max_allowed), 0.5)
        return [r] * 4 if r >= 0.5 else None

    insets_x = [min(f.center_mm[0], w - f.center_mm[0]) for f in corner_holes]
    insets_y = [min(f.center_mm[1], h - f.center_mm[1]) for f in corner_holes]
    max_dia = max(float(f.diameter_mm or 0.0) for f in corner_holes)
    base_r = min(sum(insets_x) / 4.0, sum(insets_y) / 4.0)
    min_r = max(2.0, 0.5 * max_dia + 2.0)
    r = _floor_step(_clamp(base_r, min_r, max_allowed), 0.5)
    r = min(r, max_allowed)
    return [r] * 4 if r >= 1.0 else None


def _reflex_vertices(profile: BlueprintProfile) -> list[int]:
    if not _ensure_ccw_profile(profile):
        return []
    verts = profile.vertices_mm
    out: list[int] = []
    for i in range(len(verts)):
        if _vertex_cross(verts, i) >= -1e-6:
            continue
        if _corner_basis(verts, i) is not None:
            out.append(i)
    return out


def _convex_vertices(profile: BlueprintProfile) -> list[int]:
    if not _ensure_ccw_profile(profile):
        return []
    verts = profile.vertices_mm
    out: list[int] = []
    for i in range(len(verts)):
        if _vertex_cross(verts, i) <= 1e-6:
            continue
        if _corner_basis(verts, i) is not None:
            out.append(i)
    return out


# ---------------------------------------------------------------------------
# Suggestion Analysis
# ---------------------------------------------------------------------------


def analyze_design_suggestions(blueprint: DrawingBlueprint) -> list[DesignSuggestion]:
    """Inspect ``blueprint`` and return the full ordered list of toggleable design suggestions."""
    snap_views: list[str] = []
    sym_views: list[str] = []
    fastener_views: list[str] = []
    fastener_details: list[str] = []
    edge_margin_views: list[str] = []
    internal_fillet_views: list[str] = []
    outer_treat_views: list[str] = []
    has_concentric_plate = False

    for view in blueprint.views:
        w, h = float(view.profile.width_mm), float(view.profile.height_mm)
        if view.features:
            snap_views.append(view.id)

        groups = _group_similar_holes(view.features)
        can_sym = any(
            _is_four_corner_pattern(g, w, h) is not None
            or _is_horiz_pair(g, w, h) is not None
            or _is_vert_pair(g, w, h) is not None
            for g in groups
        ) or (len(view.features) == 1 and _is_single_centered(view.features[0], w, h))
        if can_sym:
            sym_views.append(view.id)

        matched_fasteners: set[str] = set()
        for feat in view.features:
            if feat.kind == "hole" and feat.diameter_mm:
                m = match_fastener_clearance(feat.diameter_mm)
                if m is not None:
                    matched_fasteners.add(f"{m[0]} ({m[1]:g}→{m[2]:g} mm)")
            if feat.kind in ("hole", "slot", "rect_cutout"):
                rx, ry = _feature_half_extents(feat)
                cx, cy = feat.center_mm
                margin = min(cx - rx, w - (cx + rx), cy - ry, h - (cy + ry))
                if margin < _safe_wall_mm(feat):
                    if view.id not in edge_margin_views:
                        edge_margin_views.append(view.id)
        if matched_fasteners:
            fastener_views.append(view.id)
            fastener_details.extend(sorted(matched_fasteners))

        view_copy = copy.deepcopy(view)
        prof_copy = view_copy.profile
        if _reflex_vertices(prof_copy):
            internal_fillet_views.append(view.id)
        if _convex_vertices(prof_copy):
            outer_treat_views.append(view.id)
            if _next_corner_radii_match_holes(view_copy, None) is not None or any(
                _is_four_corner_pattern(g, w, h) is not None for g in groups
            ):
                has_concentric_plate = True

    thin_plate = (
        blueprint.part_thickness_mm is not None
        and blueprint.part_thickness_mm < _MIN_PLATE_THICKNESS_MM
        and any(max(v.profile.width_mm, v.profile.height_mm) >= 35.0 for v in blueprint.views)
    )
    thick_views = [v.id for v in blueprint.views] if thin_plate else []

    fastener_summary = ", ".join(dict.fromkeys(fastener_details))
    return [
        DesignSuggestion(
            id="snap_clean",
            category="cleanup",
            title="Snap Coordinates to Clean Grid",
            description="Round freehand feature centers to crisp 0.5 mm (or 1/32 in) increments and keep them inside the outline.",
            rationale="Removes freehand jitter without altering written overall dimensions or hole diameters.",
            applicable=bool(snap_views),
            recommended=bool(snap_views),
            view_ids=snap_views,
            parameters={"step_mm": 0.5},
        ),
        DesignSuggestion(
            id="enforce_symmetry",
            category="symmetry",
            title="Standardize Symmetry & Bolt Patterns",
            description="Equalize corner/pair hole edge insets and center lone features on the part midlines.",
            rationale="Matches engineering intent from freehand sketches and generates explicit editable edge-inset dimensions.",
            applicable=bool(sym_views),
            recommended=bool(sym_views),
            view_ids=sym_views,
        ),
        DesignSuggestion(
            id="dfm_fastener_clearance",
            category="dfm",
            title="3D-Print Fastener Clearance Fit",
            description=(
                f"Expand nominal bolt holes for FDM shrinkage/fit: {fastener_summary}."
                if fastener_summary
                else "Expand nominal bolt holes (M2-M12, #6-#10, 1/4-20, 3/8-16) for FDM clearance fit."
            ),
            rationale="Printed vertical holes shrink slightly; nominal diameters bind on screws without clearance allowance.",
            applicable=bool(fastener_views),
            recommended=bool(fastener_views),
            view_ids=fastener_views,
        ),
        DesignSuggestion(
            id="dfm_edge_margin",
            category="dfm",
            title="Enforce Safe Wall Margin Around Holes",
            description="Shift features inward when wall thickness drops below max(3.0 mm, 0.35 × feature size).",
            rationale="Prevents cracked perimeters, delamination, and weak fastener bosses on 3D-printed parts.",
            applicable=bool(edge_margin_views),
            recommended=bool(edge_margin_views),
            view_ids=edge_margin_views,
            parameters={"min_wall_mm": None},
        ),
        DesignSuggestion(
            id="dfm_min_thickness",
            category="dfm",
            title="Increase Thin Plate Thickness",
            description=f"Raise part thickness from {blueprint.part_thickness_mm:g} mm to {_SUGGESTED_PLATE_THICKNESS_MM:g} mm."
            if thin_plate and blueprint.part_thickness_mm is not None
            else f"Raise plates thinner than {_MIN_PLATE_THICKNESS_MM:g} mm to {_SUGGESTED_PLATE_THICKNESS_MM:g} mm.",
            rationale="Thin wide plates warp off the bed and flex under fastener preload.",
            applicable=thin_plate,
            recommended=thin_plate,
            view_ids=thick_views,
            parameters={"min_thickness_mm": _SUGGESTED_PLATE_THICKNESS_MM},
        ),
        DesignSuggestion(
            id="dfm_internal_fillets",
            category="dfm",
            title="Add Internal Stress-Relief Fillets",
            description="Round sharp concave inner corners (L-brackets, cutouts, steps) to ~3.0 mm radius.",
            rationale="Sharp internal corners concentrate stress and crack cleanly along FDM layer lines.",
            applicable=bool(internal_fillet_views),
            recommended=bool(internal_fillet_views),
            view_ids=internal_fillet_views,
            parameters={"internal_fillet_radius_mm": 3.0},
        ),
        DesignSuggestion(
            id="aesthetic_outer_fillets",
            category="aesthetic",
            title="Add Concentric Outer Corner Fillets" if has_concentric_plate else "Round Outer Corners",
            description=(
                "Match outer corner radius to the corner hole inset for a clean concentric hardware profile."
                if has_concentric_plate
                else "Round convex outer corners cleanly (2–6 mm radius) to finish sharp edges."
            ),
            rationale="Improves ergonomics, visual polish, and reduces 3D-print corner lifting/warping.",
            applicable=bool(outer_treat_views),
            recommended=bool(outer_treat_views),
            view_ids=outer_treat_views,
            parameters={"outer_fillet_radius_mm": None},
            mutually_exclusive_with=["aesthetic_outer_chamfers"],
        ),
        DesignSuggestion(
            id="aesthetic_outer_chamfers",
            category="aesthetic",
            title="Chamfer Outer Corners (45°)",
            description="Bevel convex outer corners with a crisp 45° chamfer (2–5 mm).",
            rationale="Gives a machined look, removes sharp burrs, and softens corners without wide radii.",
            applicable=bool(outer_treat_views),
            recommended=False,
            view_ids=outer_treat_views,
            parameters={"outer_chamfer_mm": None},
            mutually_exclusive_with=["aesthetic_outer_fillets"],
        ),
    ]


# ---------------------------------------------------------------------------
# Suggestion Application Steps
# ---------------------------------------------------------------------------


def _apply_snap_clean(bp: DrawingBlueprint, summary: list[str]) -> None:
    step = (25.4 / 32.0) if bp.default_unit == Unit.INCH else 0.5
    moved = 0
    for view in bp.views:
        w, h = float(view.profile.width_mm), float(view.profile.height_mm)
        if w <= 0.0 or h <= 0.0:
            continue
        for feat in view.features:
            rx, ry = _feature_half_extents(feat)
            nx = _round_step(feat.center_mm[0], step)
            ny = _round_step(feat.center_mm[1], step)
            nx = _clamp(nx, rx + 0.5 if w > 2 * rx + 1.0 else 0.5 * w, w - rx - 0.5 if w > 2 * rx + 1.0 else 0.5 * w)
            ny = _clamp(ny, ry + 0.5 if h > 2 * ry + 1.0 else 0.5 * h, h - ry - 0.5 if h > 2 * ry + 1.0 else 0.5 * h)
            if math.hypot(nx - feat.center_mm[0], ny - feat.center_mm[1]) > 1e-4:
                feat.center_mm = (round(nx, 4), round(ny, 4))
                moved += 1
    if moved:
        unit_lbl = "1/32 in" if bp.default_unit == Unit.INCH else "0.5 mm"
        summary.append(f"Snapped {moved} feature center(s) to {unit_lbl} grid.")


def _apply_enforce_symmetry(bp: DrawingBlueprint, summary: list[str]) -> None:
    for view in bp.views:
        w, h = float(view.profile.width_mm), float(view.profile.height_mm)
        if w <= 0.0 or h <= 0.0:
            continue
        step = 0.5 if min(w, h) < 35.0 else 1.0
        applied_view = False

        for grp in _group_similar_holes(view.features):
            quads = _is_four_corner_pattern(quads_in := grp, w, h)
            if quads is not None:
                insets_x = [min(f.center_mm[0], w - f.center_mm[0]) for f in quads_in]
                insets_y = [min(f.center_mm[1], h - f.center_mm[1]) for f in quads_in]
                max_r = max(0.5 * float(f.diameter_mm or 0.0) for f in quads_in)
                max_ix = 0.5 * (w - 2.0 * max_r) if w >= 2.0 * max_r else 0.25 * w
                max_iy = 0.5 * (h - 2.0 * max_r) if h >= 2.0 * max_r else 0.25 * h
                ix = _round_step(sum(insets_x) / 4.0, step)
                iy = _round_step(sum(insets_y) / 4.0, step)
                if abs(ix - iy) <= max(2.5, 0.20 * max(ix, iy)):
                    eq = _round_step(0.5 * (ix + iy), step)
                    if eq <= max_ix + 1e-6 and eq <= max_iy + 1e-6:
                        ix = iy = eq
                ix = _clamp(ix, min(max_r + 0.5, max_ix), max_ix)
                iy = _clamp(iy, min(max_r + 0.5, max_iy), max_iy)
                grp_name = next((f.group_id for f in quads_in if f.group_id), "corner_holes")
                coords = {
                    "bottom_left": (ix, iy),
                    "bottom_right": (w - ix, iy),
                    "top_left": (ix, h - iy),
                    "top_right": (w - ix, h - iy),
                }
                for role, feat in quads.items():
                    feat.center_mm = coords[role]
                    feat.symmetry_role = role
                    feat.group_id = grp_name
                t_ids = [f.id for f in quads_in]
                _upsert_variant_dim(view, "edge_inset_x", ix, t_ids, bp.default_unit, f"Symmetric corner hole X inset ({ix:g} mm)")
                _upsert_variant_dim(view, "edge_inset_y", iy, t_ids, bp.default_unit, f"Symmetric corner hole Y inset ({iy:g} mm)")
                for sym in ("bilateral_x", "bilateral_y"):
                    if sym not in view.implied_symmetry:
                        view.implied_symmetry.append(sym)
                summary.append(f"View '{view.id}': equalized 4-corner bolt pattern at ({ix:g}, {iy:g}) mm edge insets.")
                applied_view = True
                continue

            hpair = _is_horiz_pair(grp, w, h)
            if hpair is not None:
                left_f, right_f = hpair
                y_mean = 0.5 * (left_f.center_mm[1] + right_f.center_mm[1])
                y_pos = 0.5 * h if abs(y_mean - 0.5 * h) <= 0.10 * h else _round_step(y_mean, step)
                ix = _round_step(0.5 * (left_f.center_mm[0] + (w - right_f.center_mm[0])), step)
                max_r = max(0.5 * float(left_f.diameter_mm or 0.0), 0.5 * float(right_f.diameter_mm or 0.0))
                max_ix = 0.5 * (w - 2.0 * max_r) if w >= 2.0 * max_r else 0.25 * w
                ix = _clamp(ix, min(max_r + 0.5, max_ix), max_ix)
                left_f.center_mm = (ix, y_pos)
                right_f.center_mm = (w - ix, y_pos)
                left_f.symmetry_role = "left"
                right_f.symmetry_role = "right"
                _upsert_variant_dim(view, "edge_inset_x", ix, [left_f.id, right_f.id], bp.default_unit, f"Symmetric horizontal hole inset ({ix:g} mm)")
                if "bilateral_x" not in view.implied_symmetry:
                    view.implied_symmetry.append("bilateral_x")
                summary.append(f"View '{view.id}': mirrored horizontal hole pair at {ix:g} mm from edges.")
                applied_view = True
                continue

            vpair = _is_vert_pair(grp, w, h)
            if vpair is not None:
                bot_f, top_f = vpair
                x_mean = 0.5 * (bot_f.center_mm[0] + top_f.center_mm[0])
                x_pos = 0.5 * w if abs(x_mean - 0.5 * w) <= 0.10 * w else _round_step(x_mean, step)
                iy = _round_step(0.5 * (bot_f.center_mm[1] + (h - top_f.center_mm[1])), step)
                max_r = max(0.5 * float(bot_f.diameter_mm or 0.0), 0.5 * float(top_f.diameter_mm or 0.0))
                max_iy = 0.5 * (h - 2.0 * max_r) if h >= 2.0 * max_r else 0.25 * h
                iy = _clamp(iy, min(max_r + 0.5, max_iy), max_iy)
                bot_f.center_mm = (x_pos, iy)
                top_f.center_mm = (x_pos, h - iy)
                bot_f.symmetry_role = "bottom"
                top_f.symmetry_role = "top"
                _upsert_variant_dim(view, "edge_inset_y", iy, [bot_f.id, top_f.id], bp.default_unit, f"Symmetric vertical hole inset ({iy:g} mm)")
                if "bilateral_y" not in view.implied_symmetry:
                    view.implied_symmetry.append("bilateral_y")
                summary.append(f"View '{view.id}': mirrored vertical hole pair at {iy:g} mm from edges.")
                applied_view = True

        if not applied_view and len(view.features) == 1 and _is_single_centered(view.features[0], w, h):
            feat = view.features[0]
            feat.center_mm = (0.5 * w, 0.5 * h)
            feat.symmetry_role = "center"
            for sym in ("bilateral_x", "bilateral_y"):
                if sym not in view.implied_symmetry:
                    view.implied_symmetry.append(sym)
            summary.append(f"View '{view.id}': centered '{feat.id}' at ({0.5 * w:g}, {0.5 * h:g}) mm.")


def _would_overlap_other_features(
    target: BlueprintFeature,
    center_mm: tuple[float, float],
    rx_new: float,
    ry_new: float,
    all_features: Sequence[BlueprintFeature],
    *,
    clearance_mm: float = 0.2,
    pending_diameters: dict[str, float] | None = None,
) -> bool:
    cx, cy = center_mm
    for other in all_features:
        if other.id == target.id:
            continue
        if other.kind in ("hole", "circle_boss") and target.kind in ("hole", "circle_boss"):
            other_dia = pending_diameters.get(other.id, float(other.diameter_mm or 0.0)) if pending_diameters else float(other.diameter_mm or 0.0)
            r_other = 0.5 * other_dia
            if r_other <= 0.0:
                continue
            dist = math.hypot(cx - other.center_mm[0], cy - other.center_mm[1])
            if dist < rx_new + r_other + clearance_mm:
                return True
            continue
        orx, ory = _feature_half_extents(other)
        if orx <= 0.0 or ory <= 0.0:
            continue
        ox, oy = other.center_mm
        if abs(cx - ox) < rx_new + orx + clearance_mm and abs(cy - oy) < ry_new + ory + clearance_mm:
            return True
    return False


def _already_clearance_adjusted(feat_id: str, dims: Sequence[BlueprintDimension]) -> bool:
    """True when the hole already has its clearance, or when the user typed its exact diameter."""
    return any(
        d.kind == "diameter"
        and feat_id in d.target_ids
        and (
            d.provenance == "user_edited"
            or (d.provenance == "variant_adjusted" and "clearance fit" in d.note.lower())
        )
        for d in dims
    )


def _apply_fastener_clearance(bp: DrawingBlueprint, summary: list[str], *, allow_edge_shift: bool) -> None:
    updated_notes: list[str] = []
    for view in bp.views:
        w, h = float(view.profile.width_mm), float(view.profile.height_mm)

        # Group holes that share a symmetry pattern so expansion is all-or-nothing per group
        grouped_holes: list[list[BlueprintFeature]] = []
        by_group: dict[str, list[BlueprintFeature]] = {}
        for feat in view.features:
            if feat.kind != "hole" or not feat.diameter_mm:
                continue
            if feat.group_id:
                by_group.setdefault(feat.group_id, []).append(feat)
            elif feat.symmetry_role in ("left", "right"):
                by_group.setdefault("__lr_pair__", []).append(feat)
            elif feat.symmetry_role in ("bottom", "top"):
                by_group.setdefault("__bt_pair__", []).append(feat)
            elif feat.symmetry_role in _CORNER_ROLES:
                by_group.setdefault("__corners__", []).append(feat)
            else:
                grouped_holes.append([feat])
        grouped_holes.extend(by_group.values())

        updated_map: dict[str, tuple[float, str]] = {}
        for grp in grouped_holes:
            candidates: list[tuple[BlueprintFeature, str, float, float]] = []
            for feat in grp:
                if _already_clearance_adjusted(feat.id, view.dimensions):
                    continue
                match = match_fastener_clearance(float(feat.diameter_mm or 0.0))
                if match is None:
                    continue
                name, nominal, clearance = match
                if abs(float(feat.diameter_mm or 0.0) - clearance) < 1e-4:
                    continue
                candidates.append((feat, name, nominal, clearance))
            if not candidates:
                continue
            pending = {feat.id: clearance for feat, _, _, clearance in candidates}
            can_apply = True
            for feat, _, _, clearance in candidates:
                r = 0.5 * clearance
                if _would_overlap_other_features(
                    feat,
                    feat.center_mm,
                    r,
                    r,
                    view.features,
                    pending_diameters=pending,
                ):
                    can_apply = False
                    break
                if not allow_edge_shift:
                    cx, cy = feat.center_mm
                    if cx - r < 0.0 or cx + r > w or cy - r < 0.0 or cy + r > h:
                        can_apply = False
                        break
            if not can_apply:
                continue
            for feat, name, nominal, clearance in candidates:
                old_d = float(feat.diameter_mm or 0.0)
                feat.diameter_mm = clearance
                note = f"{name} 3D-print clearance fit (nominal {nominal:g} mm -> {clearance:g} mm)"
                updated_map[feat.id] = (clearance, note)
                label = f"{name}: {old_d:g}→{clearance:g} mm"
                if label not in updated_notes:
                    updated_notes.append(label)

        covered_ids: set[str] = set()
        for dim in view.dimensions:
            if dim.kind != "diameter" or not dim.target_ids:
                continue
            if all(tid in updated_map for tid in dim.target_ids):
                vals = {updated_map[tid][0] for tid in dim.target_ids}
                if len(vals) == 1:
                    clearance = next(iter(vals))
                    note = updated_map[dim.target_ids[0]][1]
                    dim.value = round(Length.from_mm(clearance).to(dim.unit), 4)
                    dim.raw_text = f"{dim.value:g} {dim.unit.value}"
                    dim.provenance = "variant_adjusted"
                    dim.note = note
                    covered_ids.update(dim.target_ids)
        for feat_id, (clearance, note) in updated_map.items():
            if feat_id not in covered_ids:
                _upsert_variant_dim(view, "diameter", clearance, [feat_id], bp.default_unit, note)

    if updated_notes:
        summary.append("Applied 3D-print fastener clearance (" + ", ".join(updated_notes) + ").")


def _apply_edge_margin(bp: DrawingBlueprint, summary: list[str], *, min_wall_override: float | None) -> None:
    adjusted_count = 0
    for view in bp.views:
        w, h = float(view.profile.width_mm), float(view.profile.height_mm)
        if w <= 0.0 or h <= 0.0:
            continue

        handled_ids: set[str] = set()
        # First shift 4-corner symmetric groups identically so symmetry stays exact
        corner_groups: dict[str, list[BlueprintFeature]] = {}
        for feat in view.features:
            if feat.kind == "hole" and feat.symmetry_role in _CORNER_ROLES:
                corner_groups.setdefault(feat.group_id or "__corners__", []).append(feat)
        for grp_feats in corner_groups.values():
            if len(grp_feats) != 4:
                continue
            by_role = {f.symmetry_role: f for f in grp_feats}
            if set(by_role) != _CORNER_ROLES:
                continue
            max_r = max(0.5 * float(f.diameter_mm or 0.0) for f in grp_feats)
            safe_w = max(_safe_wall_mm(f, min_wall_override) for f in grp_feats)
            bridge = max(3.0, 0.3 * (2.0 * max_r))
            max_ix = max(max_r + 0.5, 0.5 * (w - 2.0 * max_r - bridge))
            max_iy = max(max_r + 0.5, 0.5 * (h - 2.0 * max_r - bridge))
            cur_ix = min(
                by_role["bottom_left"].center_mm[0],
                by_role["top_left"].center_mm[0],
                w - by_role["bottom_right"].center_mm[0],
                w - by_role["top_right"].center_mm[0],
            )
            cur_iy = min(
                by_role["bottom_left"].center_mm[1],
                by_role["bottom_right"].center_mm[1],
                h - by_role["top_left"].center_mm[1],
                h - by_role["top_right"].center_mm[1],
            )
            need_inset = _round_up_step(max_r + safe_w, 0.5)
            new_ix = cur_ix if (cur_ix - max_r >= safe_w - 1e-6) else max(cur_ix, min(need_inset, max_ix))
            new_iy = cur_iy if (cur_iy - max_r >= safe_w - 1e-6) else max(cur_iy, min(need_inset, max_iy))
            if abs(new_ix - cur_ix) > 1e-4 or abs(new_iy - cur_iy) > 1e-4:
                by_role["bottom_left"].center_mm = (new_ix, new_iy)
                by_role["bottom_right"].center_mm = (w - new_ix, new_iy)
                by_role["top_left"].center_mm = (new_ix, h - new_iy)
                by_role["top_right"].center_mm = (w - new_ix, h - new_iy)
                t_ids = [f.id for f in grp_feats]
                _upsert_variant_dim(view, "edge_inset_x", new_ix, t_ids, bp.default_unit, f"Adjusted for FDM wall margin ({new_ix - max_r:.1f} mm)")
                _upsert_variant_dim(view, "edge_inset_y", new_iy, t_ids, bp.default_unit, f"Adjusted for FDM wall margin ({new_iy - max_r:.1f} mm)")
                adjusted_count += 4
            handled_ids.update(f.id for f in grp_feats)

        # Shift symmetric 2-hole pairs together, grouped by group_id with distinct roles
        lr_groups: dict[str, list[BlueprintFeature]] = {}
        bt_groups: dict[str, list[BlueprintFeature]] = {}
        for feat in view.features:
            if feat.id in handled_ids or feat.kind != "hole":
                continue
            if feat.symmetry_role in ("left", "right"):
                lr_groups.setdefault(feat.group_id or "__lr_pair__", []).append(feat)
            elif feat.symmetry_role in ("bottom", "top"):
                bt_groups.setdefault(feat.group_id or "__bt_pair__", []).append(feat)

        for pair in list(lr_groups.values()) + list(bt_groups.values()):
            if len(pair) != 2 or any(f.id in handled_ids for f in pair):
                continue
            roles = {f.symmetry_role for f in pair}
            if roles not in ({"left", "right"}, {"bottom", "top"}):
                continue
            by_role = {f.symmetry_role: f for f in pair}
            max_r = max(0.5 * float(f.diameter_mm or 0.0) for f in pair)
            safe_w = max(_safe_wall_mm(f, min_wall_override) for f in pair)
            bridge = max(3.0, 0.3 * (2.0 * max_r))
            need_inset = _round_up_step(max_r + safe_w, 0.5)
            if roles == {"left", "right"}:
                left_f, right_f = by_role["left"], by_role["right"]
                cur_ix = min(left_f.center_mm[0], w - right_f.center_mm[0])
                max_ix = max(max_r + 0.5, 0.5 * (w - 2.0 * max_r - bridge))
                new_ix = cur_ix if (cur_ix - max_r >= safe_w - 1e-6) else max(cur_ix, min(need_inset, max_ix))
                cur_y = 0.5 * (left_f.center_mm[1] + right_f.center_mm[1])
                lo_y = need_inset
                hi_y = h - need_inset
                new_y = cur_y if (cur_y - max_r >= safe_w - 1e-6 and h - (cur_y + max_r) >= safe_w - 1e-6) else (
                    _clamp(cur_y, lo_y, hi_y) if hi_y >= lo_y else 0.5 * h
                )
                if abs(new_ix - cur_ix) > 1e-4 or abs(new_y - left_f.center_mm[1]) > 1e-4 or abs(new_y - right_f.center_mm[1]) > 1e-4:
                    left_f.center_mm = (new_ix, new_y)
                    right_f.center_mm = (w - new_ix, new_y)
                    _upsert_variant_dim(view, "edge_inset_x", new_ix, [left_f.id, right_f.id], bp.default_unit, "Adjusted for FDM wall margin")
                    adjusted_count += 2
            else:
                bot_f, top_f = by_role["bottom"], by_role["top"]
                cur_iy = min(bot_f.center_mm[1], h - top_f.center_mm[1])
                max_iy = max(max_r + 0.5, 0.5 * (h - 2.0 * max_r - bridge))
                new_iy = cur_iy if (cur_iy - max_r >= safe_w - 1e-6) else max(cur_iy, min(need_inset, max_iy))
                cur_x = 0.5 * (bot_f.center_mm[0] + top_f.center_mm[0])
                lo_x = need_inset
                hi_x = w - need_inset
                new_x = cur_x if (cur_x - max_r >= safe_w - 1e-6 and w - (cur_x + max_r) >= safe_w - 1e-6) else (
                    _clamp(cur_x, lo_x, hi_x) if hi_x >= lo_x else 0.5 * w
                )
                if abs(new_iy - cur_iy) > 1e-4 or abs(new_x - bot_f.center_mm[0]) > 1e-4 or abs(new_x - top_f.center_mm[0]) > 1e-4:
                    bot_f.center_mm = (new_x, new_iy)
                    top_f.center_mm = (new_x, h - new_iy)
                    _upsert_variant_dim(view, "edge_inset_y", new_iy, [bot_f.id, top_f.id], bp.default_unit, "Adjusted for FDM wall margin")
                    adjusted_count += 2
            handled_ids.update(f.id for f in pair)

        # Individual remaining features (avoid creating overlaps with existing features)
        for feat in view.features:
            if feat.id in handled_ids or feat.kind not in ("hole", "slot", "rect_cutout"):
                continue
            rx, ry = _feature_half_extents(feat)
            if rx <= 0.0 or ry <= 0.0:
                continue
            safe_w = _safe_wall_mm(feat, min_wall_override)
            cx, cy = feat.center_mm
            min_cx = _round_up_step(rx + safe_w, 0.5)
            max_cx = _floor_step(w - rx - safe_w, 0.5)
            min_cy = _round_up_step(ry + safe_w, 0.5)
            max_cy = _floor_step(h - ry - safe_w, 0.5)
            nx = cx if (cx - rx >= safe_w - 1e-6 and w - (cx + rx) >= safe_w - 1e-6) else (
                _clamp(cx, min_cx, max_cx) if max_cx >= min_cx else 0.5 * w
            )
            ny = cy if (cy - ry >= safe_w - 1e-6 and h - (cy + ry) >= safe_w - 1e-6) else (
                _clamp(cy, min_cy, max_cy) if max_cy >= min_cy else 0.5 * h
            )
            if math.hypot(nx - cx, ny - cy) > 1e-4:
                if _would_overlap_other_features(feat, (nx, ny), rx, ry, view.features):
                    continue
                feat.center_mm = (nx, ny)
                adjusted_count += 1

    if adjusted_count:
        summary.append(f"Shifted {adjusted_count} feature(s) inward to keep a safe 3D-print wall margin.")


def _apply_min_thickness(bp: DrawingBlueprint, summary: list[str], *, min_thickness_mm: float | None) -> None:
    if bp.part_thickness_mm is None or bp.thickness_provenance == "user_edited":
        return
    if bp.part_thickness_mm >= _MIN_PLATE_THICKNESS_MM:
        return
    if not any(max(v.profile.width_mm, v.profile.height_mm) >= 35.0 for v in bp.views):
        return
    target = float(min_thickness_mm) if (min_thickness_mm is not None and min_thickness_mm > 0.0) else _SUGGESTED_PLATE_THICKNESS_MM
    if target > bp.part_thickness_mm:
        old = bp.part_thickness_mm
        bp.part_thickness_mm = target
        bp.thickness_provenance = "variant_adjusted"
        for view in bp.views:
            if view.role in ("front", "back", "right", "left") and old > 1e-6 and abs(view.profile.height_mm - old) <= 0.5:
                scale_y = target / old
                view.profile.height_mm = target
                if view.profile.vertices_mm:
                    view.profile.vertices_mm = [(x, round(y * scale_y, 4)) for x, y in view.profile.vertices_mm]
                for feat in view.features:
                    feat.center_mm = (feat.center_mm[0], round(feat.center_mm[1] * scale_y, 4))
                updated_h = False
                for dim in view.dimensions:
                    if dim.kind in ("height", "thickness") and (not dim.target_ids or all(t in ("profile", "outline", "part", view.id) for t in dim.target_ids)):
                        dim.value = round(Length.from_mm(target).to(dim.unit), 4)
                        dim.raw_text = f"{dim.value:g} {dim.unit.value}"
                        dim.provenance = "variant_adjusted"
                        dim.note = f"Raised for minimum plate thickness ({old:g} -> {target:g} mm)"
                        updated_h = True
                if not updated_h:
                    _upsert_variant_dim(view, "height", target, ["profile"], bp.default_unit, f"Raised for minimum plate thickness ({old:g} -> {target:g} mm)")
        summary.append(f"Increased plate thickness from {old:g} mm to {target:g} mm for stiffness.")


def _apply_internal_fillets(bp: DrawingBlueprint, summary: list[str], *, radius_override: float | None) -> None:
    default_r = float(radius_override) if (radius_override is not None and radius_override > 0.0) else 3.0
    filleted = 0
    for view in bp.views:
        prof = view.profile
        reflex = _reflex_vertices(prof)
        if not reflex:
            continue
        for idx in reflex:
            basis = _corner_basis(prof.vertices_mm, idx)
            if basis is None:
                continue
            l1, l2, theta = _vertex_turn_and_edges(prof.vertices_mm, idx)
            max_r = 0.30 * min(l1, l2) * math.tan(0.5 * theta)
            r = _floor_step(min(default_r, max_r), 0.5)
            if r < 1.0 and max_r >= 1.0:
                r = 1.0
            if r >= 0.5:
                prof.corner_radii_mm[idx] = r
                prof.corner_styles[idx] = "fillet"
        _clamp_adjacent_corner_radii(prof)
        filleted += sum(1 for idx in reflex if prof.corner_styles[idx] == "fillet" and prof.corner_radii_mm[idx] > 1e-6)
    if filleted:
        summary.append(f"Added stress-relief internal fillet(s) on {filleted} concave corner(s).")


def _apply_outer_fillets(bp: DrawingBlueprint, summary: list[str], *, radius_override: float | None) -> None:
    filleted = 0
    used_r: list[float] = []
    for view in bp.views:
        prof = view.profile
        convex = _convex_vertices(prof)
        if not convex:
            continue
        concentric = _next_corner_radii_match_holes(view, radius_override)
        if concentric is not None and len(convex) == 4:
            for idx, r in zip(convex, concentric):
                capped = _cap_fillet_radius_for_features(prof.vertices_mm, idx, r, view.features)
                r_final = _floor_step(capped, 0.5)
                if r_final >= 0.5:
                    prof.corner_radii_mm[idx] = r_final
                    prof.corner_styles[idx] = "fillet"
        else:
            w, h = float(prof.width_mm), float(prof.height_mm)
            base = float(radius_override) if (radius_override is not None and radius_override > 0.0) else _clamp(_round_step(0.08 * min(w, h), 0.5), 2.0, 6.0)
            for idx in convex:
                basis = _corner_basis(prof.vertices_mm, idx)
                if basis is None:
                    continue
                l1, l2, theta = _vertex_turn_and_edges(prof.vertices_mm, idx)
                max_r = 0.35 * min(l1, l2) * math.tan(0.5 * theta)
                capped = _cap_fillet_radius_for_features(prof.vertices_mm, idx, min(base, max_r), view.features)
                r = _floor_step(capped, 0.5)
                if r >= 0.5:
                    prof.corner_radii_mm[idx] = r
                    prof.corner_styles[idx] = "fillet"
        _clamp_adjacent_corner_radii(prof)
        for idx in convex:
            if prof.corner_styles[idx] == "fillet" and prof.corner_radii_mm[idx] > 1e-6:
                filleted += 1
                used_r.append(float(prof.corner_radii_mm[idx]))
        if prof.shape == "rectangle" and any(
            prof.corner_styles[i] == "fillet" and prof.corner_radii_mm[i] > 1e-6
            for i in range(len(prof.vertices_mm))
        ):
            prof.shape = "rounded_rectangle"
    if filleted:
        r_disp = used_r[0] if len(set(used_r)) == 1 else sum(used_r) / len(used_r)
        summary.append(f"Rounded {filleted} convex outer corner(s) (R{r_disp:g} mm).")


def _apply_outer_chamfers(bp: DrawingBlueprint, summary: list[str], *, chamfer_override: float | None) -> None:
    chamfered = 0
    used_c: list[float] = []
    for view in bp.views:
        prof = view.profile
        convex = _convex_vertices(prof)
        if not convex:
            continue
        w, h = float(prof.width_mm), float(prof.height_mm)
        base = float(chamfer_override) if (chamfer_override is not None and chamfer_override > 0.0) else _clamp(_round_step(0.06 * min(w, h), 0.5), 2.0, 5.0)
        for idx in convex:
            basis = _corner_basis(prof.vertices_mm, idx)
            if basis is None:
                continue
            l1, l2, _theta = _vertex_turn_and_edges(prof.vertices_mm, idx)
            max_c = 0.35 * min(l1, l2)
            capped = _cap_chamfer_for_features(prof.vertices_mm, idx, min(base, max_c), view.features)
            c = _floor_step(capped, 0.5)
            if c >= 0.5:
                prof.corner_radii_mm[idx] = c
                prof.corner_styles[idx] = "chamfer"
        _clamp_adjacent_corner_radii(prof)
        for idx in convex:
            if prof.corner_styles[idx] == "chamfer" and prof.corner_radii_mm[idx] > 1e-6:
                chamfered += 1
                used_c.append(float(prof.corner_radii_mm[idx]))
        if prof.shape == "rounded_rectangle" and not any(
            prof.corner_styles[i] == "fillet" and prof.corner_radii_mm[i] > 1e-6
            for i in range(len(prof.vertices_mm))
        ):
            prof.shape = "rectangle"
    if chamfered:
        c_disp = used_c[0] if len(set(used_c)) == 1 else sum(used_c) / len(used_c)
        summary.append(f"Chamfered {chamfered} convex outer corner(s) ({c_disp:g} mm × 45°).")


# ---------------------------------------------------------------------------
# Public API: apply, metrics, and V1-V4 preset generator
# ---------------------------------------------------------------------------


def _override_float(overrides: dict[str, object], key: str) -> float | None:
    ov = overrides.get(key)
    if isinstance(ov, bool) or not isinstance(ov, (int, float)):
        return None
    return float(ov)


def apply_design_suggestions(
    blueprint: DrawingBlueprint,
    suggestion_ids: Sequence[str],
    *,
    parameter_overrides: dict[str, object] | None = None,
) -> tuple[DrawingBlueprint, list[str]]:
    """Apply a composable subset of suggestion IDs to a deep copy of ``blueprint``.

    If both mutually exclusive outer corner treatments (``aesthetic_outer_fillets`` and
    ``aesthetic_outer_chamfers``) are supplied, the one appearing later in ``suggestion_ids`` wins.
    """
    bp = copy.deepcopy(blueprint)
    overrides = parameter_overrides or {}
    summary: list[str] = []

    ordered_req = [sid for sid in suggestion_ids if sid in SUGGESTION_ORDER]
    selected = set(ordered_req)
    if "aesthetic_outer_fillets" in selected and "aesthetic_outer_chamfers" in selected:
        last_fillet = max(i for i, sid in enumerate(ordered_req) if sid == "aesthetic_outer_fillets")
        last_chamfer = max(i for i, sid in enumerate(ordered_req) if sid == "aesthetic_outer_chamfers")
        if last_chamfer > last_fillet:
            selected.discard("aesthetic_outer_fillets")
        else:
            selected.discard("aesthetic_outer_chamfers")

    allow_edge_shift = "dfm_edge_margin" in selected

    for sid in SUGGESTION_ORDER:
        if sid not in selected:
            continue
        if sid == "snap_clean":
            _apply_snap_clean(bp, summary)
        elif sid == "enforce_symmetry":
            _apply_enforce_symmetry(bp, summary)
        elif sid == "dfm_fastener_clearance":
            _apply_fastener_clearance(bp, summary, allow_edge_shift=allow_edge_shift)
        elif sid == "dfm_edge_margin":
            _apply_edge_margin(bp, summary, min_wall_override=_override_float(overrides, "min_wall_mm"))
        elif sid == "dfm_min_thickness":
            _apply_min_thickness(bp, summary, min_thickness_mm=_override_float(overrides, "min_thickness_mm"))
        elif sid == "dfm_internal_fillets":
            _apply_internal_fillets(bp, summary, radius_override=_override_float(overrides, "internal_fillet_radius_mm"))
        elif sid == "aesthetic_outer_fillets":
            _apply_outer_fillets(bp, summary, radius_override=_override_float(overrides, "outer_fillet_radius_mm"))
        elif sid == "aesthetic_outer_chamfers":
            _apply_outer_chamfers(bp, summary, chamfer_override=_override_float(overrides, "outer_chamfer_mm"))

    flagged_dim_ids = {d.id for v in bp.views for d in v.dimensions if d.check_value}
    prior_cross = [
        c
        for c in bp.conflicts
        if c.code == "cross_view_mismatch" and (not c.dimension_ids or any(did in flagged_dim_ids for did in c.dimension_ids))
    ]
    if len(bp.views) > 1:
        bp = reconcile_multiview_dimensions(bp)
    new_cross = [c for c in bp.conflicts if c.code == "cross_view_mismatch"]
    covered_dims = {did for c in new_cross for did in c.dimension_ids}
    preserved_cross = [
        c for c in prior_cross if not c.dimension_ids or not set(c.dimension_ids).issubset(covered_dims)
    ]
    # The drawn proportions are only known at ingest, so this warning can't be recomputed here: keep it.
    preserved_aspect = [
        c
        for c in bp.conflicts
        if c.code == "aspect_ratio_mismatch" and any(did in flagged_dim_ids for did in c.dimension_ids)
    ]
    bp.conflicts = new_cross + preserved_cross + preserved_aspect + verify_blueprint_geometry(bp)
    return bp, summary


def compute_variant_metrics(blueprint: DrawingBlueprint) -> VariantMetrics:
    """Compute summary geometry, DFM, and conflict metrics for a drawing version."""
    margins: list[float] = []
    hole_count = 0
    filleted = 0
    chamfered = 0
    sym_views = 0

    for view in blueprint.views:
        m = _min_feature_wall_margin(view)
        if m is not None:
            margins.append(m)
        hole_count += sum(1 for f in view.features if f.kind == "hole")
        prof = view.profile
        if prof.shape != "circle":
            n = len(prof.vertices_mm) if len(prof.vertices_mm) >= 3 else (4 if prof.width_mm > 0.0 and prof.height_mm > 0.0 else 0)
            for i in range(min(n, len(prof.corner_radii_mm))):
                r = float(prof.corner_radii_mm[i])
                if r <= 1e-6:
                    continue
                st = _normalize_corner_style(prof.corner_styles[i] if i < len(prof.corner_styles) else "", r)
                if st == "chamfer":
                    chamfered += 1
                elif st == "fillet":
                    filleted += 1
        if view.implied_symmetry:
            sym_views += 1

    errors = sum(1 for c in blueprint.conflicts if c.severity == "error")
    warnings = sum(1 for c in blueprint.conflicts if c.severity == "warning")
    return VariantMetrics(
        min_wall_margin_mm=round(min(margins), 3) if margins else None,
        hole_count=hole_count,
        filleted_corners=filleted,
        chamfered_corners=chamfered,
        conflict_errors=errors,
        conflict_warnings=warnings,
        symmetric_views=sym_views,
    )


def generate_drawing_variants(
    blueprint: DrawingBlueprint,
    *,
    parameter_overrides: dict[str, object] | None = None,
) -> VariantStudioBundle:
    """Generate the 4 live drawing versions (V1-V4) plus full suggestion catalog."""
    suggestions = analyze_design_suggestions(blueprint)
    applicable = {s.id for s in suggestions if s.applicable}

    v1_ids = [sid for sid in ("snap_clean",) if sid in applicable]
    v2_ids = [sid for sid in ("snap_clean", "enforce_symmetry") if sid in applicable]
    v3_ids = [
        sid
        for sid in (
            "snap_clean",
            "enforce_symmetry",
            "dfm_fastener_clearance",
            "dfm_edge_margin",
            "dfm_min_thickness",
            "dfm_internal_fillets",
        )
        if sid in applicable
    ]
    v4_ids = [*v3_ids, *([sid for sid in ("aesthetic_outer_fillets",) if sid in applicable])]

    specs = (
        (
            "v1_literal",
            "V1 — Cleaned As-Drawn",
            "Exact written dimensions with crisp snapped coordinates.",
            v1_ids,
        ),
        (
            "v2_symmetric",
            "V2 — Symmetric & Standardized",
            "Equalized hole patterns, midlines, and explicit edge-inset dimensions.",
            v2_ids,
        ),
        (
            "v3_print_practical",
            "V3 — 3D-Print Practical (DFM)",
            "Adds fastener clearances, safe wall margins, and internal stress-relief fillets.",
            v3_ids,
        ),
        (
            "v4_polished",
            "V4 — Polished & Aesthetic",
            "Combines DFM improvements with concentric outer corner fillets.",
            v4_ids,
        ),
    )

    variants: list[DrawingVariant] = []
    for vid, label, tagline, sids in specs:
        bp_var, changes = apply_design_suggestions(blueprint, sids, parameter_overrides=parameter_overrides)
        variants.append(
            DrawingVariant(
                id=vid,
                label=label,
                tagline=tagline,
                blueprint=bp_var,
                applied_suggestion_ids=list(sids),
                changes_summary=changes,
                metrics=compute_variant_metrics(bp_var),
            )
        )

    v_map = {v.id: v for v in variants}
    v4 = v_map["v4_polished"]
    v3 = v_map["v3_print_practical"]
    if v4.metrics is not None and v4.metrics.conflict_errors == 0 and (
        v4.metrics.filleted_corners > 0 or len(v4.applied_suggestion_ids) > len(v2_ids)
    ):
        recommended = "v4_polished"
    elif v3.metrics is not None and v3.metrics.conflict_errors == 0:
        recommended = "v3_print_practical"
    else:
        recommended = "v2_symmetric"
    if any(v.is_long_part for v in blueprint.views):
        recommended = "v1_literal"  # a rail or a mitered board that other boards fit against: keep its corners as drawn

    return VariantStudioBundle(
        source_blueprint=copy.deepcopy(blueprint),
        suggestions=suggestions,
        variants=variants,
        recommended_variant_id=recommended,
    )

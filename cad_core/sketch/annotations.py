"""GUI-free layout of sketch annotations (Phase 3A.5): constraint glyphs, dimension labels, hit tests and
window selection. The Qt overlay only draws what these functions return (all positions in sketch mm).

* ``constraint_glyphs``: one small text glyph per geometric constraint and referenced entity / point
  (H, V, //, ⊥, tan, =, ◎, mid, on, fix, sym), placed beside the geometry and stacked when several
  constraints share an entity. Clicking a glyph selects its constraint (``glyph_at``).
* ``dimension_label``: the text of a dimension label (lengths in display units, angles in degrees).
* ``dimension_at``: which dimension label a double-click hit (for inline editing).
* ``entities_in_polygon``: window selection -- *inside* (every sample of the entity in the window,
  dragged left to right) or *crossing* (any part in the window, dragged right to left).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from cad_core.sketch.constraints import (
    AngleConstraint,
    ConcentricConstraint,
    DiameterConstraint,
    DirectionAngleConstraint,
    EqualConstraint,
    FixedPointConstraint,
    HorizontalConstraint,
    HorizontalPointsConstraint,
    MidpointConstraint,
    ParallelConstraint,
    PerpendicularConstraint,
    PointOnCircleConstraint,
    PointOnLineConstraint,
    RadiusConstraint,
    SketchConstraint,
    SymmetricConstraint,
    TangentConstraint,
    VerticalConstraint,
    VerticalPointsConstraint,
)
from cad_core.sketch.editor import SketchEditSession, dimension_value, entity_polyline
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchEllipse, SketchLine
from cad_core.sketch.solver import Sketch
from cad_core.units import DocumentUnits

Point2 = tuple[float, float]

GLYPH_TEXT: dict[type, str] = {
    HorizontalConstraint: "H",
    VerticalConstraint: "V",
    HorizontalPointsConstraint: "H",
    VerticalPointsConstraint: "V",
    ParallelConstraint: "//",
    PerpendicularConstraint: "⊥",
    TangentConstraint: "tan",
    EqualConstraint: "=",
    ConcentricConstraint: "◎",
    MidpointConstraint: "mid",
    PointOnLineConstraint: "on",
    PointOnCircleConstraint: "on",
    FixedPointConstraint: "fix",
    SymmetricConstraint: "sym",
}


@dataclass(frozen=True, slots=True)
class ConstraintGlyph:
    constraint_id: str
    text: str
    pos: Point2


def _entity_anchor(sketch: Sketch, eid: str) -> tuple[Point2, Point2]:
    """(anchor point, unit 'along' direction) where an entity's glyphs start."""
    ent = sketch.entities[eid]
    pts = sketch.points
    if isinstance(ent, SketchLine):
        a, b = pts[ent.start_id], pts[ent.end_id]
        d = math.hypot(b.x - a.x, b.y - a.y) or 1.0
        return ((a.x + b.x) / 2, (a.y + b.y) / 2), ((b.x - a.x) / d, (b.y - a.y) / d)
    if isinstance(ent, (SketchCircle, SketchArc)):
        poly = entity_polyline(sketch, eid, steps=16)
        p = poly[len(poly) // 4] if isinstance(ent, SketchCircle) else poly[len(poly) // 2]
        c = pts[ent.center_id]
        rx, ry = p[0] - c.x, p[1] - c.y
        r = math.hypot(rx, ry) or 1.0
        return p, (-ry / r, rx / r)
    poly = entity_polyline(sketch, eid, steps=16)
    return poly[len(poly) // 2], (1.0, 0.0)


def _side(sketch: Sketch, eid: str) -> Point2:
    """Unit normal pointing away from the entity (glyphs sit on that side)."""
    ent = sketch.entities[eid]
    if isinstance(ent, (SketchCircle, SketchArc, SketchEllipse)):
        (px, py), _ = _entity_anchor(sketch, eid)
        c = sketch.points[ent.center_id]
        d = math.hypot(px - c.x, py - c.y) or 1.0
        return ((px - c.x) / d, (py - c.y) / d)
    _, (ux, uy) = _entity_anchor(sketch, eid)
    return (-uy, ux)


def _glyph_refs(c: SketchConstraint) -> tuple[list[str], list[str]]:
    """(entity ids, point ids) a glyph is drawn next to."""
    if isinstance(c, (HorizontalConstraint, VerticalConstraint)):
        return [c.line_id], []
    if isinstance(c, (ParallelConstraint, PerpendicularConstraint)):
        return [c.line_a_id, c.line_b_id], []
    if isinstance(c, (TangentConstraint, EqualConstraint, ConcentricConstraint)):
        return [c.entity_a_id, c.entity_b_id], []
    if isinstance(c, (MidpointConstraint, PointOnLineConstraint, PointOnCircleConstraint, FixedPointConstraint)):
        return [], [c.point_id]
    if isinstance(c, (HorizontalPointsConstraint, VerticalPointsConstraint)):
        return [], [c.point_a_id, c.point_b_id]
    if isinstance(c, SymmetricConstraint):
        return [], [c.point_a_id, c.point_b_id]
    return [], []


def constraint_glyphs(sketch: Sketch, size_mm: float) -> list[ConstraintGlyph]:
    """Glyph positions for the geometric constraints; ``size_mm`` is about one glyph's on-screen size."""
    out: list[ConstraintGlyph] = []
    per_entity: dict[str, int] = {}
    per_point: dict[str, int] = {}
    for c in sketch.constraints:
        text = GLYPH_TEXT.get(type(c))
        if text is None:
            continue
        ents, pts = _glyph_refs(c)
        for eid in ents:
            if eid not in sketch.entities:
                continue
            (ax, ay), (ux, uy) = _entity_anchor(sketch, eid)
            nx, ny = _side(sketch, eid)
            k = per_entity.get(eid, 0)
            per_entity[eid] = k + 1
            shift = k * 1.6 * size_mm
            out.append(ConstraintGlyph(c.id, text, (ax + 1.2 * size_mm * nx + shift * ux, ay + 1.2 * size_mm * ny + shift * uy)))
        for pid in pts:
            p = sketch.points.get(pid)
            if p is None:
                continue
            k = per_point.get(pid, 0)
            per_point[pid] = k + 1
            out.append(ConstraintGlyph(c.id, text, (p.x + (1.0 + 1.6 * k) * size_mm, p.y - 1.0 * size_mm)))
    return out


def glyph_at(glyphs: Sequence[ConstraintGlyph], p: Point2, tol_mm: float) -> str | None:
    """Constraint id of the glyph nearest ``p`` within ``tol_mm``."""
    best, best_d = None, float("inf")
    for g in glyphs:
        d = math.hypot(g.pos[0] - p[0], g.pos[1] - p[1])
        if d <= tol_mm and d < best_d:
            best, best_d = g.constraint_id, d
    return best


def dimension_label(c: SketchConstraint, units: DocumentUnits) -> str:
    """Label text: ``d1: 25 mm``, ``d2: ⌀10 mm``, ``d3: R5 mm``, ``d4: 30°``."""
    val = dimension_value(c)
    assert val is not None
    name = getattr(c, "name", None) or c.id
    if val[1] == "angle":
        return f"{name}: {val[0]:.4g}°"
    prefix = "⌀" if isinstance(c, DiameterConstraint) else ("R" if isinstance(c, RadiusConstraint) else "")
    return f"{name}: {prefix}{units.format_length(val[0], 2)}"


def dimension_at(session: SketchEditSession, p: Point2, tol_mm: float) -> str | None:
    """Constraint id of the dimension whose label anchor is nearest ``p`` within ``tol_mm``."""
    best, best_d = None, float("inf")
    for c in session.all_dimensions():
        u, v = session.dimension_anchor(c)
        d = math.hypot(u - p[0], v - p[1])
        if d <= tol_mm and d < best_d:
            best, best_d = c.id, d
    return best


def is_angle_dimension(c: SketchConstraint) -> bool:
    return isinstance(c, (AngleConstraint, DirectionAngleConstraint))


# ---------------------------------------------------------------------------
# Window selection
# ---------------------------------------------------------------------------


def _point_in_polygon(p: Point2, poly: Sequence[Point2]) -> bool:
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-18) + x1:
            inside = not inside
    return inside


def _segments_cross(a: Point2, b: Point2, c: Point2, d: Point2) -> bool:
    def orient(p: Point2, q: Point2, r: Point2) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def entities_in_polygon(sketch: Sketch, polygon: Sequence[Point2], *, crossing: bool) -> list[str]:
    """Entities inside (all samples in) or crossing (any sample in, or an edge crossing) a window polygon."""
    poly = [(float(p[0]), float(p[1])) for p in polygon]
    if len(poly) < 3:
        return []
    out: list[str] = []
    for eid in sketch.entities:
        samples = entity_polyline(sketch, eid, steps=32)
        inside = [_point_in_polygon(q, poly) for q in samples]
        if all(inside):
            out.append(eid)
        elif crossing:
            if any(inside):
                out.append(eid)
                continue
            n = len(poly)
            if any(
                _segments_cross(samples[i], samples[i + 1], poly[j], poly[(j + 1) % n])
                for i in range(len(samples) - 1)
                for j in range(n)
            ):
                out.append(eid)
    return out


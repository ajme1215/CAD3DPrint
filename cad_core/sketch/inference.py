"""GUI-free inference snapping for sketch drawing (Phase 3A.5).

``infer`` turns a raw cursor position (sketch-plane mm) into the point a draw click should land on, plus
the constraints that the click will add and what to draw as feedback (a glyph and dotted guide lines).

Candidates, in priority order (first tier with a candidate within ``tol`` wins; nearest inside a tier):

1. **Point snaps** -- tier 0: existing endpoint / center / curve-curve intersection; tier 1: line
   midpoint; tier 2: circle / arc quadrant.
2. **Shift**: exact horizontal / vertical from the previous click (the 3A behavior; point snaps still win).
3. **Loci** -- lines / circles the point may slide along:
   * direction hints from the previous click (only for steps that draw a line segment): horizontal,
     vertical, parallel / perpendicular to a line attached at the previous click or recently hovered,
     tangent to an arc ending at the previous click,
   * on-curve: the nearest line / circle / arc,
   * alignment guides: horizontal / vertical through nearby existing points (positioning only).
   Two loci that both pass near the cursor combine (their intersection), e.g. H guide + V guide, or a
   direction hint + on-curve; otherwise the best single locus (direction > curve > guide) is used and,
   where a coordinate is still free, it is grid-snapped.
4. **Grid** (when enabled).

``suppress`` (Ctrl held) skips all of it, grid included: the raw cursor is used.

Constraint mapping (applied by ``editor.build_shape``): endpoint / center -> coincident (``point_id``);
midpoint -> Midpoint; on-curve -> PointOnLine / PointOnCircle; intersection -> on-curve x 2; quadrant ->
on-curve + Horizontal / Vertical alignment with the center; H / V -> Horizontal / Vertical line (``hv``);
parallel / perpendicular / tangent -> the matching line constraint. Guides add nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from cad_core.sketch import draw_tools
from cad_core.sketch.constraints import CoincidentConstraint
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchEllipse, SketchLine, SketchSpline
from cad_core.sketch.solver import Sketch

Point2 = tuple[float, float]

# Glyph text drawn next to the cursor for each inference kind (plain ASCII: renders in any VTK font)
GLYPHS: dict[str, str] = {
    "endpoint": "pt",
    "center": "ctr",
    "midpoint": "mid",
    "quadrant": "quad",
    "intersection": "x",
    "on_curve": "on",
    "h": "H",
    "v": "V",
    "parallel": "//",
    "perpendicular": "_|_",
    "tangent": "tan",
    "guide": "",
    "grid": "",
    "none": "",
}

# Locus classes (lower wins when only one locus is used)
_DIRECTION, _CURVE, _GUIDE = 0, 1, 2


@dataclass(frozen=True, slots=True)
class InferredConstraint:
    """A constraint a draw click will add. ``scope`` "point": on the new point; "segment": on the new line."""

    kind: str  # point: midpoint | on_curve | align_h | align_v ; segment: parallel | perpendicular | tangent
    ref: str  # entity id (or the center point id for align_h / align_v)
    scope: str = "point"


@dataclass(frozen=True, slots=True)
class Inference:
    pos: Point2
    kind: str  # key of GLYPHS (the primary candidate); "none" when nothing applied
    point_id: str | None = None  # existing point snapped onto (-> coincident)
    constraints: tuple[InferredConstraint, ...] = ()
    hv: str | None = None  # "h" / "v": the new segment is horizontal / vertical
    guides: tuple[tuple[Point2, Point2], ...] = ()  # dotted feedback segments
    glyph: str = ""
    kinds: tuple[str, ...] = ()  # every kind that contributed (combinations)


@dataclass(frozen=True, slots=True)
class Anchor:
    """The previous click of the shape in progress (direction hints are measured from it)."""

    pos: Point2
    point_id: str | None = None  # existing point it snapped to (for attached lines / arcs)


@dataclass(slots=True)
class _Locus:
    cls: int
    kind: str  # "h" | "v" | "parallel" | "perpendicular" | "tangent" | "on_curve" | "guide"
    shape: str  # "line" | "circle"
    origin: Point2  # line: a point on it; circle: center
    unit: Point2 = (1.0, 0.0)  # line direction
    radius: float = 0.0
    ref: str | None = None  # entity id (curve / direction reference)
    arc: tuple[float, float] | None = None  # arc start angle and signed sweep
    segment: tuple[Point2, Point2] | None = None  # line curves: restrict to the segment
    guide_from: Point2 | None = None
    distance: float = 0.0


def _wrap_in_sweep(ang: float, a0: float, sweep: float, slack: float = 1e-9) -> bool:
    rel = (ang - a0) % (2 * math.pi) if sweep > 0 else (a0 - ang) % (2 * math.pi)
    return rel <= abs(sweep) + slack or rel >= 2 * math.pi - slack


def _arc_geom(sk: Sketch, arc: SketchArc) -> tuple[Point2, float, float, float]:
    c = sk.points[arc.center_id]
    s = sk.points[arc.start_id]
    e = sk.points[arc.end_id]
    r = math.hypot(s.x - c.x, s.y - c.y)
    a0 = math.atan2(s.y - c.y, s.x - c.x)
    a1 = math.atan2(e.y - c.y, e.x - c.x)
    if arc.ccw:
        sweep = (a1 - a0) % (2 * math.pi) or 2 * math.pi
    else:
        sweep = -((a0 - a1) % (2 * math.pi) or 2 * math.pi)
    return (c.x, c.y), r, a0, sweep


class SnapIndex:
    """Snap targets of a sketch, built once per sketch revision (not per mouse move)."""

    def __init__(self, sketch: Sketch, *, include_points: Iterable[str] = ("origin",)) -> None:
        sk = sketch
        self.sketch = sk
        self.points: list[tuple[str, Point2, str]] = []  # (point id, position, "endpoint" | "center")
        self.midpoints: list[tuple[str, Point2]] = []  # (line id, midpoint)
        self.quadrants: list[tuple[str, str, Point2, str]] = []  # (curve id, center id, position, "h" | "v")
        self.lines: list[tuple[str, Point2, Point2]] = []
        self.circles: list[tuple[str, Point2, float, tuple[float, float] | None]] = []  # arcs carry (a0, sweep)
        self.lines_at: dict[str, list[str]] = {}  # point class -> lines with an endpoint there
        self.arcs_at: dict[str, list[str]] = {}  # point class -> arcs with an endpoint there
        seen: set[str] = set()

        parent: dict[str, str] = {}

        def find(p: str) -> str:
            while parent.get(p, p) != p:
                p = parent[p]
            return p

        for c in sk.constraints:
            if isinstance(c, CoincidentConstraint):
                ra, rb = find(c.point_a_id), find(c.point_b_id)
                if ra != rb:
                    parent[ra] = rb
        self._find = find

        def add_point(pid: str, kind: str) -> None:
            if pid in seen or pid not in sk.points:
                return
            seen.add(pid)
            p = sk.points[pid]
            self.points.append((pid, (p.x, p.y), kind))

        for pid in include_points:
            add_point(pid, "endpoint")
        for eid, ent in sk.entities.items():
            if isinstance(ent, SketchLine):
                a, b = sk.points[ent.start_id], sk.points[ent.end_id]
                add_point(ent.start_id, "endpoint")
                add_point(ent.end_id, "endpoint")
                self.lines.append((eid, (a.x, a.y), (b.x, b.y)))
                self.midpoints.append((eid, ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)))
                for pid in (ent.start_id, ent.end_id):
                    self.lines_at.setdefault(find(pid), []).append(eid)
            elif isinstance(ent, SketchCircle):
                c = sk.points[ent.center_id]
                add_point(ent.center_id, "center")
                self.circles.append((eid, (c.x, c.y), ent.radius, None))
                self._add_quadrants(eid, ent.center_id, (c.x, c.y), ent.radius, None)
            elif isinstance(ent, SketchArc):
                (cx, cy), r, a0, sweep = _arc_geom(sk, ent)
                add_point(ent.start_id, "endpoint")
                add_point(ent.end_id, "endpoint")
                add_point(ent.center_id, "center")
                self.circles.append((eid, (cx, cy), r, (a0, sweep)))
                self._add_quadrants(eid, ent.center_id, (cx, cy), r, (a0, sweep))
                for pid in (ent.start_id, ent.end_id):
                    self.arcs_at.setdefault(find(pid), []).append(eid)
            elif isinstance(ent, SketchEllipse):
                add_point(ent.center_id, "center")
                add_point(ent.major_id, "endpoint")
                add_point(ent.minor_id, "endpoint")
            elif isinstance(ent, SketchSpline):
                for pid in ent.control_point_ids:
                    add_point(pid, "endpoint")

    def _add_quadrants(self, eid: str, center_id: str, c: Point2, r: float, arc: tuple[float, float] | None) -> None:
        for ang, axis in ((0.0, "h"), (math.pi / 2, "v"), (math.pi, "h"), (3 * math.pi / 2, "v")):
            if arc is not None and not _wrap_in_sweep(ang, arc[0], arc[1]):
                continue
            pos = (c[0] + r * math.cos(ang), c[1] + r * math.sin(ang))
            # skip quadrants that coincide with an endpoint (the endpoint snap covers them)
            if any(math.hypot(pos[0] - q[0], pos[1] - q[1]) < 1e-9 for _, q, _ in self.points):
                continue
            self.quadrants.append((eid, center_id, pos, axis))

    def point_class(self, pid: str) -> str:
        return self._find(pid)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _project_line(p: Point2, origin: Point2, unit: Point2) -> tuple[Point2, float]:
    t = (p[0] - origin[0]) * unit[0] + (p[1] - origin[1]) * unit[1]
    q = (origin[0] + t * unit[0], origin[1] + t * unit[1])
    return q, math.hypot(p[0] - q[0], p[1] - q[1])


def _line_line(o1: Point2, u1: Point2, o2: Point2, u2: Point2) -> Point2 | None:
    den = u1[0] * u2[1] - u1[1] * u2[0]
    if abs(den) < 1e-9:
        return None
    t = ((o2[0] - o1[0]) * u2[1] - (o2[1] - o1[1]) * u2[0]) / den
    return (o1[0] + t * u1[0], o1[1] + t * u1[1])


def _line_circle(o: Point2, u: Point2, c: Point2, r: float) -> list[Point2]:
    fx, fy = o[0] - c[0], o[1] - c[1]
    b = fx * u[0] + fy * u[1]
    cc = fx * fx + fy * fy - r * r
    disc = b * b - cc
    if disc < 0:
        return []
    sq = math.sqrt(disc)
    return [(o[0] + t * u[0], o[1] + t * u[1]) for t in (-b - sq, -b + sq)]


def _circle_circle(c1: Point2, r1: float, c2: Point2, r2: float) -> list[Point2]:
    d = math.hypot(c2[0] - c1[0], c2[1] - c1[1])
    if d < 1e-12 or d > r1 + r2 or d < abs(r1 - r2):
        return []
    a = (r1 * r1 - r2 * r2 + d * d) / (2 * d)
    h = math.sqrt(max(r1 * r1 - a * a, 0.0))
    mx = c1[0] + a * (c2[0] - c1[0]) / d
    my = c1[1] + a * (c2[1] - c1[1]) / d
    ox, oy = -h * (c2[1] - c1[1]) / d, h * (c2[0] - c1[0]) / d
    return [(mx + ox, my + oy), (mx - ox, my - oy)]


def _on_locus(loc: _Locus, q: Point2, slack: float) -> bool:
    """q lies on the drawable part of the locus (segment / arc sweep; infinite for rays and guides)."""
    if loc.shape == "line":
        if loc.segment is None:
            return True
        a, b = loc.segment
        return draw_tools.point_to_segment_distance(q, a, b) <= slack
    if loc.arc is None:
        return True
    ang = math.atan2(q[1] - loc.origin[1], q[0] - loc.origin[0])
    return _wrap_in_sweep(ang, loc.arc[0], loc.arc[1], slack / max(loc.radius, 1e-9))


def _locus_project(loc: _Locus, p: Point2) -> tuple[Point2, float]:
    if loc.shape == "line":
        return _project_line(p, loc.origin, loc.unit)
    dx, dy = p[0] - loc.origin[0], p[1] - loc.origin[1]
    d = math.hypot(dx, dy)
    if d < 1e-12:
        return (loc.origin[0] + loc.radius, loc.origin[1]), loc.radius
    q = (loc.origin[0] + dx * loc.radius / d, loc.origin[1] + dy * loc.radius / d)
    return q, abs(d - loc.radius)


def _locus_intersections(a: _Locus, b: _Locus) -> list[Point2]:
    if a.shape == "line" and b.shape == "line":
        q = _line_line(a.origin, a.unit, b.origin, b.unit)
        return [q] if q is not None else []
    if a.shape == "line":
        return _line_circle(a.origin, a.unit, b.origin, b.radius)
    if b.shape == "line":
        return _line_circle(b.origin, b.unit, a.origin, a.radius)
    return _circle_circle(a.origin, a.radius, b.origin, b.radius)


def _unit(dx: float, dy: float) -> Point2 | None:
    n = math.hypot(dx, dy)
    if n < 1e-12:
        return None
    return (dx / n, dy / n)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def _with_glyph(inf: Inference) -> Inference:
    kinds = inf.kinds or (inf.kind,)
    glyph = " ".join(g for g in (GLYPHS.get(k, "") for k in kinds) if g)
    return Inference(inf.pos, inf.kind, inf.point_id, inf.constraints, inf.hv, inf.guides, glyph, kinds)


def _point_snap(index: SnapIndex, cursor: Point2, tol: float) -> Inference | None:
    cx, cy = cursor

    def dist(q: Point2) -> float:
        return math.hypot(q[0] - cx, q[1] - cy)

    # Tier 0: endpoints / centers / intersections
    best: tuple[float, int, Inference] | None = None
    for order, (pid, q, kind) in enumerate(index.points):
        d = dist(q)
        if d <= tol and (best is None or d < best[0]):
            best = (d, order, Inference(q, kind, point_id=pid))
    near_curves: list[_Locus] = []
    for eid, a, b in index.lines:
        if draw_tools.point_to_segment_distance(cursor, a, b) <= 2 * tol:
            u = _unit(b[0] - a[0], b[1] - a[1])
            if u is not None:
                near_curves.append(_Locus(_CURVE, "on_curve", "line", a, u, ref=eid, segment=(a, b)))
    for eid, c, r, arc in index.circles:
        if abs(math.hypot(cx - c[0], cy - c[1]) - r) <= 2 * tol:
            near_curves.append(_Locus(_CURVE, "on_curve", "circle", c, radius=r, ref=eid, arc=arc))
    for i in range(len(near_curves)):
        for j in range(i + 1, len(near_curves)):
            la, lb = near_curves[i], near_curves[j]
            for q in _locus_intersections(la, lb):
                d = dist(q)
                if d > tol or not (_on_locus(la, q, 1e-6) and _on_locus(lb, q, 1e-6)):
                    continue
                if any(math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-6 for _, p, _ in index.points):
                    continue  # it is an existing point: the endpoint snap covers it (with a coincident)
                if best is None or d < best[0]:
                    cons = (InferredConstraint("on_curve", la.ref), InferredConstraint("on_curve", lb.ref))
                    best = (d, 10**6, Inference(q, "intersection", constraints=cons))
    if best is not None:
        return best[2]
    # Tier 1: midpoints
    mids = [(dist(q), lid, q) for lid, q in index.midpoints if dist(q) <= tol]
    if mids:
        _, lid, q = min(mids, key=lambda t: t[0])
        return Inference(q, "midpoint", constraints=(InferredConstraint("midpoint", lid),))
    # Tier 2: quadrants
    quads = [(dist(q), eid, cid, q, axis) for eid, cid, q, axis in index.quadrants if dist(q) <= tol]
    if quads:
        _, eid, cid, q, axis = min(quads, key=lambda t: t[0])
        cons = (InferredConstraint("on_curve", eid), InferredConstraint(f"align_{axis}", cid))
        return Inference(q, "quadrant", constraints=cons)
    return None


def _direction_loci(
    index: SnapIndex, anchor: Anchor, cursor: Point2, tol: float, recent_lines: Sequence[str]
) -> list[_Locus]:
    ax, ay = anchor.pos
    if math.hypot(cursor[0] - ax, cursor[1] - ay) <= tol:
        return []
    loci = [
        _Locus(_DIRECTION, "h", "line", (ax, ay), (1.0, 0.0)),
        _Locus(_DIRECTION, "v", "line", (ax, ay), (0.0, 1.0)),
    ]
    sk = index.sketch
    ref_lines: list[str] = []
    if anchor.point_id is not None and anchor.point_id in sk.points:
        ref_lines.extend(index.lines_at.get(index.point_class(anchor.point_id), []))
    ref_lines.extend(lid for lid in recent_lines if lid not in ref_lines)
    for lid in ref_lines:
        ln = sk.entities.get(lid)
        if not isinstance(ln, SketchLine):
            continue
        a, b = sk.points[ln.start_id], sk.points[ln.end_id]
        u = _unit(b.x - a.x, b.y - a.y)
        if u is None:
            continue
        for kind, d in (("parallel", u), ("perpendicular", (-u[1], u[0]))):
            if abs(d[1]) < 1e-9 or abs(d[0]) < 1e-9:
                continue  # axis-aligned: the H / V hint already covers it
            loci.append(_Locus(_DIRECTION, kind, "line", (ax, ay), d, ref=lid))
    if anchor.point_id is not None and anchor.point_id in sk.points:
        for arc_id in index.arcs_at.get(index.point_class(anchor.point_id), []):
            arc = sk.entities[arc_id]
            c = sk.points[arc.center_id]
            u = _unit(-(ay - c.y), ax - c.x)  # perpendicular to the radius at the anchor
            if u is not None:
                loci.append(_Locus(_DIRECTION, "tangent", "line", (ax, ay), u, ref=arc_id))
    out = []
    for loc in loci:
        _, d = _locus_project(loc, cursor)
        if d <= tol:
            loc.distance = d
            out.append(loc)
    return out


def _curve_loci(index: SnapIndex, cursor: Point2, tol: float) -> list[_Locus]:
    out: list[_Locus] = []
    for eid, a, b in index.lines:
        u = _unit(b[0] - a[0], b[1] - a[1])
        if u is None:
            continue
        d = draw_tools.point_to_segment_distance(cursor, a, b)
        if d <= tol:
            out.append(_Locus(_CURVE, "on_curve", "line", a, u, ref=eid, segment=(a, b), distance=d))
    for eid, c, r, arc in index.circles:
        loc = _Locus(_CURVE, "on_curve", "circle", c, radius=r, ref=eid, arc=arc)
        q, d = _locus_project(loc, cursor)
        if d <= tol and _on_locus(loc, q, 1e-9):
            loc.distance = d
            out.append(loc)
    return out


def _guide_loci(index: SnapIndex, cursor: Point2, tol: float, exclude: Point2 | None) -> list[_Locus]:
    best_h: tuple[float, float, Point2] | None = None
    best_v: tuple[float, float, Point2] | None = None
    for _, q, _ in index.points:
        if exclude is not None and math.hypot(q[0] - exclude[0], q[1] - exclude[1]) < 1e-9:
            continue
        far = math.hypot(q[0] - cursor[0], q[1] - cursor[1])
        if far <= tol:
            continue  # that is a point snap, not a guide
        dy = abs(cursor[1] - q[1])
        dx = abs(cursor[0] - q[0])
        if dy <= tol and (best_h is None or (dy, far) < best_h[:2]):
            best_h = (dy, far, q)
        if dx <= tol and (best_v is None or (dx, far) < best_v[:2]):
            best_v = (dx, far, q)
    out = []
    if best_h is not None:
        out.append(_Locus(_GUIDE, "guide", "line", best_h[2], (1.0, 0.0), guide_from=best_h[2], distance=best_h[0]))
    if best_v is not None:
        out.append(_Locus(_GUIDE, "guide", "line", best_v[2], (0.0, 1.0), guide_from=best_v[2], distance=best_v[0]))
    return out


def _locus_effect(loc: _Locus, pos: Point2) -> tuple[tuple[InferredConstraint, ...], str | None, tuple[tuple[Point2, Point2], ...]]:
    if loc.kind in ("h", "v"):
        return (), loc.kind, ()
    if loc.kind in ("parallel", "perpendicular", "tangent"):
        return (InferredConstraint(loc.kind, loc.ref or "", "segment"),), None, ()
    if loc.kind == "on_curve":
        return (InferredConstraint("on_curve", loc.ref or ""),), None, ()
    assert loc.guide_from is not None
    return (), None, ((loc.guide_from, pos),)


def infer(
    index: SnapIndex,
    cursor: Point2,
    tol: float,
    *,
    anchor: Anchor | None = None,
    allow_direction: bool = False,
    allow_hv: bool = False,
    shift: bool = False,
    suppress: bool = False,
    recent_lines: Sequence[str] = (),
    grid_step: float = 1.0,
    grid_snap: bool = True,
    point_snaps: bool = True,
) -> Inference:
    """Resolve a draw click position; see the module docstring for the rules and priorities."""
    cx, cy = float(cursor[0]), float(cursor[1])
    cursor = (cx, cy)
    if suppress:
        return Inference(cursor, "none")

    def grid(v: float) -> float:
        return draw_tools.snap_to_grid(v, grid_step) if grid_snap else float(v)

    if point_snaps:
        hit = _point_snap(index, cursor, tol)
        if hit is not None:
            return _with_glyph(hit)

    if shift and allow_hv and anchor is not None:
        ax, ay = anchor.pos
        hx, hy = draw_tools.constrain_hv((ax, ay), cursor)
        if hy == ay:
            return _with_glyph(Inference((grid(hx), ay), "h", hv="h"))
        return _with_glyph(Inference((ax, grid(hy)), "v", hv="v"))

    loci: list[_Locus] = []
    if allow_direction and anchor is not None:
        loci.extend(_direction_loci(index, anchor, cursor, tol, recent_lines))
    if point_snaps:
        loci.extend(_curve_loci(index, cursor, tol))
    loci.extend(_guide_loci(index, cursor, tol, anchor.pos if (anchor is not None and allow_direction) else None))

    # Two loci near the cursor combine at their intersection
    best_pair: tuple[tuple[int, float], Point2, _Locus, _Locus] | None = None
    for i in range(len(loci)):
        for j in range(i + 1, len(loci)):
            a, b = loci[i], loci[j]
            if a.cls == _DIRECTION and b.cls == _DIRECTION:
                continue  # two directions from the same anchor only meet at the anchor
            if a.cls == _GUIDE and b.cls == _GUIDE and a.unit == b.unit:
                continue
            for q in _locus_intersections(a, b):
                d = math.hypot(q[0] - cx, q[1] - cy)
                if d > 1.5 * tol or not (_on_locus(a, q, 1e-6) and _on_locus(b, q, 1e-6)):
                    continue
                key = (a.cls + b.cls, d)
                if best_pair is None or key < best_pair[0]:
                    best_pair = (key, q, a, b)
    if best_pair is not None:
        _, q, a, b = best_pair
        ca, hva, ga = _locus_effect(a, q)
        cb, hvb, gb = _locus_effect(b, q)
        first, second = (a, b) if a.cls <= b.cls else (b, a)
        return _with_glyph(
            Inference(q, first.kind, constraints=ca + cb, hv=hva or hvb, guides=ga + gb, kinds=(first.kind, second.kind))
        )

    if loci:
        loc = min(loci, key=lambda lo: (lo.cls, lo.distance))
        q, _ = _locus_project(loc, cursor)
        # Grid-snap the remaining free coordinate / length
        if loc.kind == "h" or (loc.kind == "guide" and loc.unit == (1.0, 0.0)):
            q = (grid(q[0]), q[1])
        elif loc.kind == "v" or (loc.kind == "guide" and loc.unit == (0.0, 1.0)):
            q = (q[0], grid(q[1]))
        elif loc.cls == _DIRECTION and anchor is not None and grid_snap:
            t = (q[0] - anchor.pos[0]) * loc.unit[0] + (q[1] - anchor.pos[1]) * loc.unit[1]
            t = draw_tools.snap_to_grid(t, grid_step)
            q = (anchor.pos[0] + t * loc.unit[0], anchor.pos[1] + t * loc.unit[1])
        cons, hv, guides = _locus_effect(loc, q)
        return _with_glyph(Inference(q, loc.kind, constraints=cons, hv=hv, guides=guides))

    if grid_snap:
        return _with_glyph(Inference((grid(cx), grid(cy)), "grid"))
    return Inference(cursor, "none")


__all__ = ["Anchor", "GLYPHS", "Inference", "InferredConstraint", "SnapIndex", "infer"]

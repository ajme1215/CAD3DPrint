"""Sketch modify operations (Phase 3A.5): trim, extend, fillet, chamfer, offset, mirror, patterns,
construction toggle. GUI-free.

Every operation mutates a ``Sketch`` in place and returns the info dict ``SketchEditSession._apply_edit``
expects (``entity_ids`` / ``constraint_ids`` / ``droppable``); it raises ``ValueError`` when it does not
apply (the session then rolls back and reports the message). Generated constraints keep the design intent:

* Trim / extend: a new end point sits on the cutting curve (point-on-line / point-on-circle); the
  dimensions that measured the trimmed entity (its length, Equal, Midpoint) are removed.
* Fillet / chamfer: the corner point stays as an entity-less *virtual sharp* on both lines, so
  constraints and dimensions that referenced the corner still hold; a line-length dimension becomes a
  distance from the virtual sharp. Fillet: two Tangent + a named Radius; chamfer: two named distances.
* Offset: one ``OffsetConstraint`` (a named dimension) plus Parallel per line; offset arcs / circles share
  the source center.
* Mirror: Symmetric point pairs about the axis; points on the axis are shared and kept on it; circles
  get Equal.
* Linear / circular pattern: plain copies with Equal constraints (linked patterns are Phase 3B).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from cad_core.sketch.constraints import (
    CoincidentConstraint,
    DistanceConstraint,
    EqualConstraint,
    HorizontalConstraint,
    LineLengthConstraint,
    MidpointConstraint,
    OffsetConstraint,
    ParallelConstraint,
    PointOnCircleConstraint,
    PointOnLineConstraint,
    RadiusConstraint,
    SketchConstraint,
    SymmetricConstraint,
    TangentConstraint,
    VerticalConstraint,
)
from cad_core.sketch.editor import (
    _arc_geometry,
    _new_constraint_id,
    constraint_references,
    distance_to_entity,
    entity_polyline,
    remove_from_sketch,
)
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchEllipse, SketchLine, SketchSpline
from cad_core.sketch.solver import Sketch
from cad_core.units import Length

Point2 = tuple[float, float]

_TAU = 2.0 * math.pi
_EPS = 1e-9


# ---------------------------------------------------------------------------
# Curve primitives and intersections
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Seg:
    a: Point2
    b: Point2


@dataclass(frozen=True, slots=True)
class _Circ:
    c: Point2
    r: float
    a0: float = 0.0
    sweep: float | None = None  # signed sweep from a0 (None: full circle)

    def contains_angle(self, ang: float, tol: float = 1e-9) -> bool:
        if self.sweep is None:
            return True
        rel = (ang - self.a0) % _TAU if self.sweep > 0 else (self.a0 - ang) % _TAU
        return rel <= abs(self.sweep) + tol or rel >= _TAU - tol


def _primitives(sketch: Sketch, eid: str) -> list[_Seg | _Circ]:
    ent = sketch.entities[eid]
    pts = sketch.points
    if isinstance(ent, SketchLine):
        a, b = pts[ent.start_id], pts[ent.end_id]
        return [_Seg((a.x, a.y), (b.x, b.y))]
    if isinstance(ent, SketchCircle):
        c = pts[ent.center_id]
        return [_Circ((c.x, c.y), ent.radius)]
    if isinstance(ent, SketchArc):
        (cx, cy), r, a0, sweep = _arc_geometry(sketch, ent)
        return [_Circ((cx, cy), r, a0, sweep)]
    poly = entity_polyline(sketch, eid, steps=96)
    return [_Seg(poly[i], poly[i + 1]) for i in range(len(poly) - 1)]


def _seg_seg(s: _Seg, t: _Seg, *, extend_s: bool = False) -> list[Point2]:
    (ax, ay), (bx, by) = s.a, s.b
    (cx, cy), (dx, dy) = t.a, t.b
    rx, ry = bx - ax, by - ay
    qx, qy = dx - cx, dy - cy
    den = rx * qy - ry * qx
    if abs(den) <= 1e-12 * max(1.0, math.hypot(rx, ry) * math.hypot(qx, qy)):
        return []
    u = ((cx - ax) * qy - (cy - ay) * qx) / den
    v = ((cx - ax) * ry - (cy - ay) * rx) / den
    if not extend_s and not (-_EPS <= u <= 1 + _EPS):
        return []
    if not (-_EPS <= v <= 1 + _EPS):
        return []
    return [(ax + u * rx, ay + u * ry)]


def _line_circle(a: Point2, b: Point2, circ: _Circ, *, bounded: bool = True) -> list[Point2]:
    (ax, ay), (bx, by) = a, b
    dx, dy = bx - ax, by - ay
    fx, fy = ax - circ.c[0], ay - circ.c[1]
    qa = dx * dx + dy * dy
    if qa <= 1e-24:
        return []
    qb = 2 * (fx * dx + fy * dy)
    qc = fx * fx + fy * fy - circ.r * circ.r
    disc = qb * qb - 4 * qa * qc
    if disc < -1e-9 * max(1.0, qb * qb):
        return []
    root = math.sqrt(max(disc, 0.0))
    ts = {(-qb - root) / (2 * qa), (-qb + root) / (2 * qa)}
    out = []
    for t in sorted(ts):
        if bounded and not (-_EPS <= t <= 1 + _EPS):
            continue
        p = (ax + t * dx, ay + t * dy)
        if circ.contains_angle(math.atan2(p[1] - circ.c[1], p[0] - circ.c[0])):
            out.append(p)
    return out


def _circle_circle(c1: _Circ, c2: _Circ) -> list[Point2]:
    (x1, y1), (x2, y2) = c1.c, c2.c
    d = math.hypot(x2 - x1, y2 - y1)
    if d <= 1e-12 or d > c1.r + c2.r + 1e-9 or d < abs(c1.r - c2.r) - 1e-9:
        return []
    a = (c1.r * c1.r - c2.r * c2.r + d * d) / (2 * d)
    h = math.sqrt(max(c1.r * c1.r - a * a, 0.0))
    mx, my = x1 + a * (x2 - x1) / d, y1 + a * (y2 - y1) / d
    cand = {(mx + h * (y2 - y1) / d, my - h * (x2 - x1) / d), (mx - h * (y2 - y1) / d, my + h * (x2 - x1) / d)}
    out = []
    for p in cand:
        if c1.contains_angle(math.atan2(p[1] - y1, p[0] - x1)) and c2.contains_angle(math.atan2(p[1] - y2, p[0] - x2)):
            out.append(p)
    return out


def _intersect(p: _Seg | _Circ, q: _Seg | _Circ) -> list[Point2]:
    if isinstance(p, _Seg) and isinstance(q, _Seg):
        return _seg_seg(p, q)
    if isinstance(p, _Seg) and isinstance(q, _Circ):
        return _line_circle(p.a, p.b, q)
    if isinstance(p, _Circ) and isinstance(q, _Seg):
        return _line_circle(q.a, q.b, p)
    return _circle_circle(p, q)  # type: ignore[arg-type]


def intersections(sketch: Sketch, eid_a: str, eid_b: str) -> list[Point2]:
    """Intersection points of two sketch entities (ellipses / splines approximated by polylines)."""
    out: list[Point2] = []
    for p in _primitives(sketch, eid_a):
        for q in _primitives(sketch, eid_b):
            for pt in _intersect(p, q):
                if all(math.hypot(pt[0] - o[0], pt[1] - o[1]) > 1e-7 for o in out):
                    out.append(pt)
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _Ids:
    def __init__(self, sketch: Sketch) -> None:
        self.sketch = sketch
        self.taken: set[str] = set()

    def __call__(self, prefix: str) -> str:
        return _new_constraint_id(self.sketch, prefix, self.taken)


def _next_dimension_name(sketch: Sketch, extra: Iterable[str] = ()) -> str:
    names = {getattr(c, "name", None) for c in sketch.constraints} | set(extra)
    i = 1
    while f"d{i}" in names:
        i += 1
    return f"d{i}"


def _on_curve_constraint(sketch: Sketch, ids: _Ids, pid: str, cutter_id: str) -> SketchConstraint | None:
    ent = sketch.entities.get(cutter_id)
    if isinstance(ent, SketchLine):
        return PointOnLineConstraint(ids("c_pol"), pid, cutter_id)
    if isinstance(ent, (SketchCircle, SketchArc)):
        return PointOnCircleConstraint(ids("c_poc"), pid, cutter_id)
    return None  # ellipse / spline: no point-on constraint available


def _drop_measures_of(sketch: Sketch, eid: str) -> list[str]:
    """Remove constraints that measured an entity whose extent changes (length, Equal, Midpoint)."""
    dropped: list[str] = []
    kept: list[SketchConstraint] = []
    for c in sketch.constraints:
        ent_refs = constraint_references(c)[1]
        if eid in ent_refs and isinstance(c, (LineLengthConstraint, EqualConstraint, MidpointConstraint)):
            if isinstance(c, EqualConstraint) and not isinstance(sketch.entities.get(eid), SketchLine):
                kept.append(c)  # equal radii survive a trim
                continue
            dropped.append(c.id)
            continue
        kept.append(c)
    sketch.constraints = kept
    return dropped


def _point_users(sketch: Sketch, pid: str, *, exclude: str | None = None) -> list[str]:
    return [eid for eid in sketch.entities if eid != exclude and pid in sketch.entity_point_ids(eid)]


def _coincident_partners(sketch: Sketch, pid: str) -> set[str]:
    """Point ids joined to ``pid`` by Coincident constraints (transitively), excluding ``pid``."""
    group, todo = {pid}, [pid]
    while todo:
        cur = todo.pop()
        for c in sketch.constraints:
            if isinstance(c, CoincidentConstraint) and cur in (c.point_a_id, c.point_b_id):
                other = c.point_b_id if cur == c.point_a_id else c.point_a_id
                if other not in group:
                    group.add(other)
                    todo.append(other)
    group.discard(pid)
    return group


def _cuts(sketch: Sketch, eid: str) -> list[tuple[Point2, str]]:
    out: list[tuple[Point2, str]] = []
    for other in sketch.entities:
        if other == eid:
            continue
        for p in intersections(sketch, eid, other):
            out.append((p, other))
    return out


def _line_param(a: Point2, b: Point2, p: Point2) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    den = dx * dx + dy * dy
    if den <= 0.0:
        # a ValueError is a clean refusal in the edit pipeline (a ZeroDivisionError escaped it)
        raise ValueError("Zero-length line: nothing to trim or extend")
    return ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / den


def _arc_param(circ: _Circ, p: Point2) -> float:
    """0..1 along the arc's sweep from its start (values > 1 are outside the arc)."""
    ang = math.atan2(p[1] - circ.c[1], p[0] - circ.c[0])
    assert circ.sweep is not None
    rel = (ang - circ.a0) % _TAU if circ.sweep > 0 else (circ.a0 - ang) % _TAU
    if rel > abs(circ.sweep) + 1e-9 and rel > _TAU - 1e-9:
        rel = 0.0
    return rel / abs(circ.sweep)


# ---------------------------------------------------------------------------
# Trim / extend
# ---------------------------------------------------------------------------


def trim(sketch: Sketch, entity_id: str, pick: Point2) -> dict:
    """Remove the piece of ``entity_id`` between the intersections around ``pick`` (Fusion-style trim).
    With no intersection on either side the whole entity is deleted."""
    ent = sketch.entities.get(entity_id)
    if ent is None:
        raise ValueError("Nothing to trim there")
    if isinstance(ent, (SketchEllipse, SketchSpline)):
        raise ValueError("Trim works on lines, arcs and circles")
    ids = _Ids(sketch)
    cuts = _cuts(sketch, entity_id)
    new_cons: list[SketchConstraint] = []
    droppable: list[str] = []
    new_ents: list[str] = []

    def add_point_on(pid: str, cutter: str) -> None:
        c = _on_curve_constraint(sketch, ids, pid, cutter)
        if c is not None:
            new_cons.append(c)

    if isinstance(ent, SketchCircle):
        c = sketch.points[ent.center_id]
        angs = sorted({round(math.atan2(p[1] - c.y, p[0] - c.x) % _TAU, 12): (p, cutter) for p, cutter in cuts}.items())
        if len(angs) < 2:
            remove_from_sketch(sketch, [entity_id])
            return {"entity_ids": [], "constraint_ids": []}
        ap = math.atan2(pick[1] - c.y, pick[0] - c.x) % _TAU
        # (lo, hi): consecutive cut angles (cyclic) with lo <= ap < hi going counter-clockwise
        lo = hi = None
        for i in range(len(angs)):
            a_lo, a_hi = angs[i], angs[(i + 1) % len(angs)]
            span = (a_hi[0] - a_lo[0]) % _TAU or _TAU
            if (ap - a_lo[0]) % _TAU <= span:
                lo, hi = a_lo, a_hi
                break
        assert lo is not None and hi is not None
        (p_lo, cut_lo), (p_hi, cut_hi) = lo[1], hi[1]
        ps = sketch.add_point(*p_hi)
        pe = sketch.add_point(*p_lo)
        sketch.entities[entity_id] = SketchArc(
            id=entity_id, center_id=ent.center_id, start_id=ps.id, end_id=pe.id, ccw=True, construction=ent.construction
        )
        add_point_on(ps.id, cut_hi)
        add_point_on(pe.id, cut_lo)
        for cc in new_cons:
            sketch.add_constraint(cc)
        return {"entity_ids": [entity_id], "constraint_ids": [cc.id for cc in new_cons]}

    # Lines and arcs: parameters 0..1 from start to end
    if isinstance(ent, SketchLine):
        a, b = sketch.points[ent.start_id], sketch.points[ent.end_id]
        pa, pb = (a.x, a.y), (b.x, b.y)
        length = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        param = lambda p: _line_param(pa, pb, p)  # noqa: E731
        eps = 1e-6 / max(length, 1e-9)
    else:
        assert isinstance(ent, SketchArc)
        (cx, cy), r, a0, sweep = _arc_geometry(sketch, ent)
        circ = _Circ((cx, cy), r, a0, sweep)
        param = lambda p: _arc_param(circ, p)  # noqa: E731
        eps = 1e-6 / max(r * abs(sweep), 1e-9)
    tp = min(max(param(pick), 0.0), 1.0)
    inner = [(param(p), p, cutter) for p, cutter in cuts]
    inner = [x for x in inner if eps < x[0] < 1 - eps]
    lows = [x for x in inner if x[0] < tp]
    highs = [x for x in inner if x[0] > tp]
    lo = max(lows, key=lambda x: x[0]) if lows else None
    hi = min(highs, key=lambda x: x[0]) if highs else None
    if lo is None and hi is None:
        remove_from_sketch(sketch, [entity_id])
        return {"entity_ids": [], "constraint_ids": []}
    dropped = _drop_measures_of(sketch, entity_id)
    old_start, old_end = ent.start_id, ent.end_id
    if lo is None:
        assert hi is not None
        np_ = sketch.add_point(*hi[1])
        ent.start_id = np_.id
        add_point_on(np_.id, hi[2])
        _cleanup_point(sketch, old_start)
    elif hi is None:
        np_ = sketch.add_point(*lo[1])
        ent.end_id = np_.id
        add_point_on(np_.id, lo[2])
        _cleanup_point(sketch, old_end)
    else:
        p_lo = sketch.add_point(*lo[1])
        p_hi = sketch.add_point(*hi[1])
        ent.end_id = p_lo.id
        add_point_on(p_lo.id, lo[2])
        add_point_on(p_hi.id, hi[2])
        if isinstance(ent, SketchLine):
            piece = sketch.add_line(p_hi, old_end, construction=ent.construction)
            # keep the second piece collinear with the first
            new_cons.append(PointOnLineConstraint(ids("c_pol"), p_hi.id, entity_id))
            par = ParallelConstraint(ids("c_par"), piece.id, entity_id)
            new_cons.append(par)
            droppable.append(par.id)
            for c in list(sketch.constraints):
                if isinstance(c, (HorizontalConstraint, VerticalConstraint)) and c.line_id == entity_id:
                    copy = type(c)(ids("c_hv"), piece.id)
                    new_cons.append(copy)
                    droppable.append(copy.id)
        else:
            piece = sketch.add_arc(ent.center_id, p_hi, old_end, ccw=ent.ccw, construction=ent.construction)
            new_cons.append(EqualConstraint(ids("c_eq"), entity_id, piece.id))
        new_ents.append(piece.id)
    for cc in new_cons:
        sketch.add_constraint(cc)
    return {
        "entity_ids": [entity_id, *new_ents],
        "constraint_ids": [cc.id for cc in new_cons],
        "droppable": droppable,
        "dropped_measures": dropped,
    }


def _cleanup_point(sketch: Sketch, pid: str) -> None:
    """Drop a point (and its constraints) that no entity uses any more."""
    if pid == "origin" or _point_users(sketch, pid):
        return
    sketch.points.pop(pid, None)
    sketch.constraints = [c for c in sketch.constraints if pid not in constraint_references(c)[0]]


def extend(sketch: Sketch, entity_id: str, pick: Point2) -> dict:
    """Extend the end of a line / arc nearest ``pick`` to the closest curve it runs into."""
    ent = sketch.entities.get(entity_id)
    if not isinstance(ent, (SketchLine, SketchArc)):
        raise ValueError("Extend works on lines and arcs")
    pts = sketch.points
    s, e = pts[ent.start_id], pts[ent.end_id]
    at_end = math.hypot(pick[0] - e.x, pick[1] - e.y) <= math.hypot(pick[0] - s.x, pick[1] - s.y)
    pid = ent.end_id if at_end else ent.start_id
    if _point_users(sketch, pid, exclude=entity_id) or _coincident_partners(sketch, pid):
        raise ValueError("That end is connected to other geometry; only a free end can be extended")
    p0 = (pts[pid].x, pts[pid].y)
    best: tuple[float, Point2, str] | None = None
    if isinstance(ent, SketchLine):
        other = s if at_end else e
        dx, dy = p0[0] - other.x, p0[1] - other.y
        length = math.hypot(dx, dy)
        if length <= 1e-12:
            raise ValueError("Zero-length line")
        far = _bbox_diag(sketch) * 4 + 1000.0
        ray = _Seg(p0, (p0[0] + dx / length * far, p0[1] + dy / length * far))
        for oid in sketch.entities:
            if oid == entity_id:
                continue
            for prim in _primitives(sketch, oid):
                hits = _seg_seg(ray, prim) if isinstance(prim, _Seg) else _line_circle(ray.a, ray.b, prim)
                for h in hits:
                    d = math.hypot(h[0] - p0[0], h[1] - p0[1])
                    if d > 1e-6 and (best is None or d < best[0]):
                        best = (d, h, oid)
    else:
        (cx, cy), r, a0, sweep = _arc_geometry(sketch, ent)
        direction = 1.0 if (sweep > 0) == at_end else -1.0  # angular direction of travel past the end
        a_end = math.atan2(p0[1] - cy, p0[0] - cx)
        remaining = _TAU - abs(sweep)
        ext = _Circ((cx, cy), r, a_end, direction * remaining)
        for oid in sketch.entities:
            if oid == entity_id:
                continue
            for prim in _primitives(sketch, oid):
                hits = _line_circle(prim.a, prim.b, ext) if isinstance(prim, _Seg) else _circle_circle(ext, prim)
                for h in hits:
                    ang = math.atan2(h[1] - cy, h[0] - cx)
                    d = ((ang - a_end) % _TAU) if direction > 0 else ((a_end - ang) % _TAU)
                    if 1e-7 < d < remaining - 1e-9 and (best is None or d < best[0]):
                        best = (d, h, oid)
    if best is None:
        raise ValueError("Nothing to extend to")
    dropped = _drop_measures_of(sketch, entity_id)
    pts[pid].x, pts[pid].y = best[1]
    ids = _Ids(sketch)
    out: list[str] = []
    c = _on_curve_constraint(sketch, ids, pid, best[2])
    if c is not None:
        sketch.add_constraint(c)
        out.append(c.id)
    return {"entity_ids": [entity_id], "constraint_ids": out, "dropped_measures": dropped}


def _bbox_diag(sketch: Sketch) -> float:
    xs = [p.x for p in sketch.points.values()]
    ys = [p.y for p in sketch.points.values()]
    if not xs:
        return 1.0
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


# ---------------------------------------------------------------------------
# Fillet / chamfer
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Corner:
    l1: SketchLine
    l2: SketchLine
    c1: str  # corner end point id of l1
    c2: str  # corner end point id of l2 (same as c1, or joined by a Coincident constraint)
    p: Point2
    u1: Point2  # unit direction from the corner along l1
    u2: Point2
    len1: float
    len2: float


def find_corner(sketch: Sketch, point_id: str) -> _Corner:
    """The two lines meeting at ``point_id`` (directly or through Coincident constraints)."""
    if point_id not in sketch.points:
        raise ValueError("Pick a corner point")
    group = {point_id} | _coincident_partners(sketch, point_id)
    users: list[tuple[str, str]] = []  # (entity id, its corner point id)
    for eid, ent in sketch.entities.items():
        for pid in sketch.entity_point_ids(eid):
            if pid in group and not (isinstance(ent, (SketchCircle, SketchArc, SketchEllipse)) and pid == ent.center_id):
                users.append((eid, pid))
    lines = [(eid, pid) for eid, pid in users if isinstance(sketch.entities[eid], SketchLine) and not sketch.entities[eid].construction]
    if len(users) != 2 or len(lines) != 2:
        raise ValueError("A fillet / chamfer needs a corner where exactly two lines meet")
    (e1, c1), (e2, c2) = lines
    l1, l2 = sketch.entities[e1], sketch.entities[e2]
    assert isinstance(l1, SketchLine) and isinstance(l2, SketchLine)
    pts = sketch.points
    p = (pts[c1].x, pts[c1].y)

    def away(ln: SketchLine, corner: str) -> tuple[Point2, float]:
        other = pts[ln.end_id if corner == ln.start_id else ln.start_id]
        dx, dy = other.x - p[0], other.y - p[1]
        d = math.hypot(dx, dy)
        if d <= 1e-9:
            raise ValueError("Degenerate line at the corner")
        return (dx / d, dy / d), d

    u1, len1 = away(l1, c1)
    u2, len2 = away(l2, c2)
    return _Corner(l1, l2, c1, c2, p, u1, u2, len1, len2)


def _rewire_corner(sketch: Sketch, corner: _Corner, t1: str, t2: str, ids: _Ids) -> list[SketchConstraint]:
    """Detach both lines from the corner (onto t1 / t2); keep the corner as a virtual sharp on both lines.
    Line-length dimensions become distances from the virtual sharp to the far end."""
    for ln, c, t in ((corner.l1, corner.c1, t1), (corner.l2, corner.c2, t2)):
        far = ln.end_id if c == ln.start_id else ln.start_id
        if ln.start_id == c:
            ln.start_id = t
        else:
            ln.end_id = t
        sketch.constraints = [
            DistanceConstraint(k.id, c, far, k.length, name=k.name) if isinstance(k, LineLengthConstraint) and k.line_id == ln.id else k
            for k in sketch.constraints
        ]
    sketch.constraints = [
        k for k in sketch.constraints
        if not (isinstance(k, MidpointConstraint) and k.line_id in (corner.l1.id, corner.l2.id))
    ]
    return [
        PointOnLineConstraint(ids("c_pol"), corner.c1, corner.l1.id),
        PointOnLineConstraint(ids("c_pol"), corner.c2, corner.l2.id),
    ]


def _corner_half_angle(corner: _Corner) -> float:
    cos_t = max(-1.0, min(1.0, corner.u1[0] * corner.u2[0] + corner.u1[1] * corner.u2[1]))
    theta = math.acos(cos_t)
    if theta < 1e-3 or theta > math.pi - 1e-3:
        raise ValueError("The lines at that corner are (nearly) parallel")
    return theta / 2.0


def fillet(sketch: Sketch, point_id: str, radius_mm: float, *, name: str | None = None) -> dict:
    """Round the corner at ``point_id`` with a tangent arc of ``radius_mm`` (named Radius dimension)."""
    if not math.isfinite(radius_mm) or radius_mm <= 0.0:
        raise ValueError("Fillet radius must be positive")
    corner = find_corner(sketch, point_id)
    half = _corner_half_angle(corner)
    d = radius_mm / math.tan(half)
    if d >= min(corner.len1, corner.len2) - 1e-9:
        raise ValueError(f"Fillet radius {radius_mm:g} mm is too large for these lines")
    px, py = corner.p
    t1 = (px + d * corner.u1[0], py + d * corner.u1[1])
    t2 = (px + d * corner.u2[0], py + d * corner.u2[1])
    bx, by = corner.u1[0] + corner.u2[0], corner.u1[1] + corner.u2[1]
    bl = math.hypot(bx, by)
    h = radius_mm / math.sin(half)
    ctr = (px + h * bx / bl, py + h * by / bl)
    ids = _Ids(sketch)
    pt1, pt2, pc = sketch.add_point(*t1), sketch.add_point(*t2), sketch.add_point(*ctr)
    ccw = (t1[0] - ctr[0]) * (t2[1] - ctr[1]) - (t1[1] - ctr[1]) * (t2[0] - ctr[0]) > 0
    arc = sketch.add_arc(pc, pt1, pt2, ccw=ccw)
    cons = _rewire_corner(sketch, corner, pt1.id, pt2.id, ids)
    cons += [
        TangentConstraint(ids("c_tan"), corner.l1.id, arc.id),
        TangentConstraint(ids("c_tan"), corner.l2.id, arc.id),
        RadiusConstraint(ids("c_dim"), arc.id, Length.from_mm(radius_mm), name=name or _next_dimension_name(sketch)),
    ]
    for c in cons:
        sketch.add_constraint(c)
    return {"entity_ids": [arc.id], "constraint_ids": [c.id for c in cons]}


def chamfer(sketch: Sketch, point_id: str, distance_mm: float, *, names: Sequence[str] = ()) -> dict:
    """Cut the corner at ``point_id`` with a line ``distance_mm`` back along both lines (two named distances)."""
    if not math.isfinite(distance_mm) or distance_mm <= 0.0:
        raise ValueError("Chamfer distance must be positive")
    corner = find_corner(sketch, point_id)
    _corner_half_angle(corner)
    if distance_mm >= min(corner.len1, corner.len2) - 1e-9:
        raise ValueError(f"Chamfer distance {distance_mm:g} mm is too large for these lines")
    px, py = corner.p
    ids = _Ids(sketch)
    pt1 = sketch.add_point(px + distance_mm * corner.u1[0], py + distance_mm * corner.u1[1])
    pt2 = sketch.add_point(px + distance_mm * corner.u2[0], py + distance_mm * corner.u2[1])
    ch = sketch.add_line(pt1, pt2)
    cons = _rewire_corner(sketch, corner, pt1.id, pt2.id, ids)
    n1 = names[0] if len(names) > 0 else _next_dimension_name(sketch)
    n2 = names[1] if len(names) > 1 else _next_dimension_name(sketch, [n1])
    cons += [
        DistanceConstraint(ids("c_dim"), corner.c1, pt1.id, Length.from_mm(distance_mm), name=n1),
        DistanceConstraint(ids("c_dim"), corner.c2, pt2.id, Length.from_mm(distance_mm), name=n2),
    ]
    for c in cons:
        sketch.add_constraint(c)
    return {"entity_ids": [ch.id], "constraint_ids": [c.id for c in cons]}


# ---------------------------------------------------------------------------
# Offset
# ---------------------------------------------------------------------------


def chain_of(sketch: Sketch, entity_id: str) -> list[str]:
    """Entity ids connected to ``entity_id`` through shared / coincident end points (lines and arcs)."""
    def ends(eid: str) -> list[str]:
        ent = sketch.entities[eid]
        if isinstance(ent, (SketchLine, SketchArc)):
            return [ent.start_id, ent.end_id]
        return []

    def group(pid: str) -> set[str]:
        return {pid} | _coincident_partners(sketch, pid)

    ent0 = sketch.entities.get(entity_id)
    if ent0 is None or not isinstance(ent0, (SketchLine, SketchArc)) or ent0.construction:
        return [entity_id] if ent0 is not None else []
    seen = {entity_id}
    todo = [entity_id]
    while todo:
        cur = todo.pop()
        for pid in ends(cur):
            g = group(pid)
            for eid, ent in sketch.entities.items():
                if eid in seen or ent.construction or not isinstance(ent, (SketchLine, SketchArc)):
                    continue
                if set(ends(eid)) & g:
                    seen.add(eid)
                    todo.append(eid)
    return [eid for eid in sketch.entities if eid in seen]


def _order_chain(sketch: Sketch, eids: list[str]) -> tuple[list[tuple[str, bool]], bool]:
    """Order a connected set of lines / arcs head to tail: [(entity id, reversed?)], closed?"""
    def key(pid: str) -> str:
        grp = {pid} | _coincident_partners(sketch, pid)
        return min(grp)

    ends = {eid: (key(sketch.entities[eid].start_id), key(sketch.entities[eid].end_id)) for eid in eids}
    degree: dict[str, int] = {}
    for a, b in ends.values():
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    if any(v > 2 for v in degree.values()):
        raise ValueError("Offset needs a simple chain (no branches)")
    open_ends = [k for k, v in degree.items() if v == 1]
    closed = not open_ends
    start_key = open_ends[0] if open_ends else ends[eids[0]][0]
    order: list[tuple[str, bool]] = []
    remaining = set(eids)
    cur = start_key
    while remaining:
        nxt = next((e for e in eids if e in remaining and cur in ends[e]), None)
        if nxt is None:
            raise ValueError("Offset needs a connected chain")
        rev = ends[nxt][0] != cur
        order.append((nxt, rev))
        remaining.discard(nxt)
        cur = ends[nxt][0] if rev else ends[nxt][1]
    return order, closed


def offset(sketch: Sketch, entity_ids: Sequence[str], distance_mm: float, side_pt: Point2, *, name: str | None = None) -> dict:
    """Offset a chain of lines / arcs (or one circle) by ``distance_mm`` towards ``side_pt``."""
    if not math.isfinite(distance_mm) or distance_mm <= 0.0:
        raise ValueError("Offset distance must be positive")
    eids = [e for e in dict.fromkeys(entity_ids) if e in sketch.entities]
    if not eids:
        raise ValueError("Select geometry to offset")
    pts = sketch.points
    ids = _Ids(sketch)
    dim_name = name or _next_dimension_name(sketch)
    dist = Length.from_mm(distance_mm)

    if len(eids) == 1 and isinstance(sketch.entities[eids[0]], SketchCircle):
        src = sketch.entities[eids[0]]
        c = pts[src.center_id]
        outward = math.hypot(side_pt[0] - c.x, side_pt[1] - c.y) > src.radius
        r = src.radius + distance_mm if outward else src.radius - distance_mm
        if r <= 1e-6:
            raise ValueError("Offset distance is larger than the radius")
        new = sketch.add_circle(src.center_id, r, construction=src.construction)
        oc = OffsetConstraint(ids("c_off"), [(src.id, new.id)], dist, name=dim_name)
        sketch.add_constraint(oc)
        return {"entity_ids": [new.id], "constraint_ids": [oc.id]}

    for e in eids:
        if not isinstance(sketch.entities[e], (SketchLine, SketchArc)):
            raise ValueError("Offset works on a chain of lines and arcs, or on a single circle")
    order, closed = _order_chain(sketch, eids)

    # Side: sign of the pick relative to the nearest element's left normal (in chain direction)
    def left_normal_at(eid: str, rev: bool, p: Point2) -> tuple[Point2, float]:
        ent = sketch.entities[eid]
        if isinstance(ent, SketchLine):
            a, b = pts[ent.start_id], pts[ent.end_id]
            if rev:
                a, b = b, a
            dx, dy = b.x - a.x, b.y - a.y
            ln = math.hypot(dx, dy)
            n = (-dy / ln, dx / ln)
            return n, (p[0] - a.x) * n[0] + (p[1] - a.y) * n[1]
        c = pts[ent.center_id]
        r_vec = (p[0] - c.x, p[1] - c.y)
        rl = math.hypot(*r_vec) or 1.0
        travel_ccw = ent.ccw != rev
        inward = (-r_vec[0] / rl, -r_vec[1] / rl)
        n = inward if travel_ccw else (-inward[0], -inward[1])
        r_now = math.hypot(pts[ent.start_id].x - c.x, pts[ent.start_id].y - c.y)
        # signed distance along n from the curve
        return n, (r_now - rl) if travel_ccw else (rl - r_now)

    nearest = min(order, key=lambda er: distance_to_entity(sketch, er[0], side_pt))
    _, signed = left_normal_at(nearest[0], nearest[1], side_pt)
    sgn = 1.0 if signed >= 0 else -1.0
    off = sgn * distance_mm

    # Offset geometry per element, as (start, end) in chain direction + curve description
    shapes: list[dict] = []
    for eid, rev in order:
        ent = sketch.entities[eid]
        if isinstance(ent, SketchLine):
            a, b = pts[ent.start_id], pts[ent.end_id]
            if rev:
                a, b = b, a
            dx, dy = b.x - a.x, b.y - a.y
            ln = math.hypot(dx, dy)
            n = (-dy / ln, dx / ln)
            s = (a.x + off * n[0], a.y + off * n[1])
            e = (b.x + off * n[0], b.y + off * n[1])
            shapes.append({"kind": "line", "s": s, "e": e})
        else:
            c = pts[ent.center_id]
            sp, ep = pts[ent.start_id], pts[ent.end_id]
            if rev:
                sp, ep = ep, sp
            r = math.hypot(sp.x - c.x, sp.y - c.y)
            travel_ccw = ent.ccw != rev
            r2 = r - off if travel_ccw else r + off
            if r2 <= 1e-6:
                raise ValueError("Offset distance is larger than an arc radius")
            k = r2 / r
            shapes.append({
                "kind": "arc", "c": (c.x, c.y), "r": r2,
                "s": (c.x + (sp.x - c.x) * k, c.y + (sp.y - c.y) * k),
                "e": (c.x + (ep.x - c.x) * k, c.y + (ep.y - c.y) * k),
            })

    def joint(sa: dict, sb: dict) -> Point2:
        p, q = sa["e"], sb["s"]
        if math.hypot(p[0] - q[0], p[1] - q[1]) <= 1e-9:
            return p
        guess = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        cand: list[Point2] = []
        if sa["kind"] == "line" and sb["kind"] == "line":
            cand = _seg_seg(_Seg(sa["s"], sa["e"]), _Seg(sb["s"], sb["e"]), extend_s=True) or []
            if not cand:  # also extend the second line
                cand = _seg_seg(_Seg(sb["s"], sb["e"]), _Seg(sa["s"], sa["e"]), extend_s=True)
                if not cand:
                    big = _line_line_unbounded(sa["s"], sa["e"], sb["s"], sb["e"])
                    cand = [big] if big else []
        elif sa["kind"] == "line" or sb["kind"] == "line":
            ln, ar = (sa, sb) if sa["kind"] == "line" else (sb, sa)
            cand = _line_circle(ln["s"], ln["e"], _Circ(ar["c"], ar["r"]), bounded=False)
        else:
            cand = _circle_circle(_Circ(sa["c"], sa["r"]), _Circ(sb["c"], sb["r"]))
        if not cand:
            return guess
        return min(cand, key=lambda z: math.hypot(z[0] - guess[0], z[1] - guess[1]))

    n = len(shapes)
    joints: list[Point2] = []
    for i in range(n - 1):
        joints.append(joint(shapes[i], shapes[i + 1]))
    if closed:
        joints.append(joint(shapes[-1], shapes[0]))
    joint_pts = [sketch.add_point(*j) for j in joints]
    start_pt = joint_pts[-1] if closed else sketch.add_point(*shapes[0]["s"])
    end_pt = joint_pts[-1] if closed else sketch.add_point(*shapes[-1]["e"])

    new_ids: list[str] = []
    pairs: list[tuple[str, str]] = []
    cons: list[SketchConstraint] = []
    for i, ((eid, rev), shp) in enumerate(zip(order, shapes)):
        sp = start_pt if i == 0 else joint_pts[i - 1]
        ep = end_pt if (i == n - 1) else joint_pts[i]
        src = sketch.entities[eid]
        if shp["kind"] == "line":
            new = sketch.add_line(sp, ep, construction=src.construction)
            cons.append(ParallelConstraint(ids("c_par"), eid, new.id))
        else:
            assert isinstance(src, SketchArc)
            ccw = src.ccw != rev
            new = sketch.add_arc(src.center_id, sp, ep, ccw=ccw, construction=src.construction)
        new_ids.append(new.id)
        pairs.append((eid, new.id))
    cons.append(OffsetConstraint(ids("c_off"), pairs, dist, name=dim_name))
    for c in cons:
        sketch.add_constraint(c)
    return {"entity_ids": new_ids, "constraint_ids": [c.id for c in cons]}


def _line_line_unbounded(a: Point2, b: Point2, c: Point2, d: Point2) -> Point2 | None:
    rx, ry = b[0] - a[0], b[1] - a[1]
    qx, qy = d[0] - c[0], d[1] - c[1]
    den = rx * qy - ry * qx
    if abs(den) <= 1e-12:
        return None
    u = ((c[0] - a[0]) * qy - (c[1] - a[1]) * qx) / den
    return (a[0] + u * rx, a[1] + u * ry)


# ---------------------------------------------------------------------------
# Mirror / patterns / construction
# ---------------------------------------------------------------------------


def _copy_entities(
    sketch: Sketch, eids: Sequence[str], transform, *, share_fixed: bool = False, flip: bool = False
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Copy entities with transformed points. Returns (new entity ids, point map old->new, entity map)."""
    pmap: dict[str, str] = {}
    emap: dict[str, str] = {}

    def mp(pid: str) -> str:
        if pid not in pmap:
            p = sketch.points[pid]
            q = transform((p.x, p.y))
            if share_fixed and math.hypot(q[0] - p.x, q[1] - p.y) <= 1e-7:
                pmap[pid] = pid
            else:
                pmap[pid] = sketch.add_point(*q).id
        return pmap[pid]

    new_ids: list[str] = []
    for eid in eids:
        ent = sketch.entities[eid]
        if isinstance(ent, SketchLine):
            new = sketch.add_line(mp(ent.start_id), mp(ent.end_id), construction=ent.construction)
        elif isinstance(ent, SketchCircle):
            new = sketch.add_circle(mp(ent.center_id), ent.radius, construction=ent.construction)
        elif isinstance(ent, SketchArc):
            new = sketch.add_arc(mp(ent.center_id), mp(ent.start_id), mp(ent.end_id), ccw=ent.ccw != flip, construction=ent.construction)
        elif isinstance(ent, SketchEllipse):
            new = SketchEllipse(sketch._next_id("ellipse"), mp(ent.center_id), mp(ent.major_id), mp(ent.minor_id), ent.construction)
            sketch.entities[new.id] = new
        else:
            assert isinstance(ent, SketchSpline)
            new = sketch.add_spline([mp(p) for p in ent.control_point_ids], degree=ent.degree, closed=ent.closed, construction=ent.construction)
        new_ids.append(new.id)
        emap[eid] = new.id
    return new_ids, pmap, emap


def mirror(sketch: Sketch, entity_ids: Sequence[str], axis_line_id: str) -> dict:
    """Mirror entities about a line: Symmetric point pairs (points on the axis are shared) + Equal circles."""
    axis = sketch.entities.get(axis_line_id)
    if not isinstance(axis, SketchLine):
        raise ValueError("Pick a line as the mirror axis")
    eids = [e for e in dict.fromkeys(entity_ids) if e in sketch.entities and e != axis_line_id]
    if not eids:
        raise ValueError("Select geometry to mirror")
    a, b = sketch.points[axis.start_id], sketch.points[axis.end_id]
    dx, dy = b.x - a.x, b.y - a.y
    l2 = dx * dx + dy * dy
    if l2 <= 1e-18:
        raise ValueError("Degenerate mirror axis")

    def reflect(p: Point2) -> Point2:
        t = ((p[0] - a.x) * dx + (p[1] - a.y) * dy) / l2
        fx, fy = a.x + t * dx, a.y + t * dy
        return (2 * fx - p[0], 2 * fy - p[1])

    new_ids, pmap, emap = _copy_entities(sketch, eids, reflect, share_fixed=True, flip=True)
    ids = _Ids(sketch)
    cons: list[SketchConstraint] = []
    droppable: list[str] = []
    for old, new in pmap.items():
        if old != new:
            cons.append(SymmetricConstraint(ids("c_sym"), old, new, axis_line_id))
        elif old not in (axis.start_id, axis.end_id):
            # a point shared with its mirror image must stay on the axis (droppable: often already is)
            on_axis = PointOnLineConstraint(ids("c_pol"), old, axis_line_id)
            cons.append(on_axis)
            droppable.append(on_axis.id)
    for old, new in emap.items():
        if isinstance(sketch.entities[old], SketchCircle):
            cons.append(EqualConstraint(ids("c_eq"), old, new))
    for c in cons:
        sketch.add_constraint(c)
    return {"entity_ids": new_ids, "constraint_ids": [c.id for c in cons], "droppable": droppable}


def _equal_constraints(sketch: Sketch, emap: dict[str, str], ids: _Ids) -> list[SketchConstraint]:
    out: list[SketchConstraint] = []
    for old, new in emap.items():
        if isinstance(sketch.entities[old], (SketchLine, SketchCircle, SketchArc)):
            out.append(EqualConstraint(ids("c_eq"), old, new))
    return out


def linear_pattern(sketch: Sketch, entity_ids: Sequence[str], step: Point2, count: int) -> dict:
    """``count`` instances (the original included) spaced by ``step`` mm; copies get Equal constraints."""
    eids = [e for e in dict.fromkeys(entity_ids) if e in sketch.entities]
    if not eids:
        raise ValueError("Select geometry to pattern")
    if count < 2 or count > 500:
        raise ValueError("Pattern count must be 2 to 500")
    if math.hypot(*step) <= 1e-9:
        raise ValueError("Pattern spacing must be non-zero")
    ids = _Ids(sketch)
    new_all: list[str] = []
    cons: list[SketchConstraint] = []
    for k in range(1, count):
        ox, oy = step[0] * k, step[1] * k
        new_ids, _, emap = _copy_entities(sketch, eids, lambda p, ox=ox, oy=oy: (p[0] + ox, p[1] + oy))
        new_all += new_ids
        cons += _equal_constraints(sketch, emap, ids)
    for c in cons:
        sketch.add_constraint(c)
    return {"entity_ids": new_all, "constraint_ids": [c.id for c in cons]}


def circular_pattern(
    sketch: Sketch, entity_ids: Sequence[str], center: Point2, count: int, total_angle_deg: float = 360.0
) -> dict:
    """``count`` instances around ``center`` over ``total_angle_deg`` (360: evenly around a full turn)."""
    eids = [e for e in dict.fromkeys(entity_ids) if e in sketch.entities]
    if not eids:
        raise ValueError("Select geometry to pattern")
    if count < 2 or count > 500:
        raise ValueError("Pattern count must be 2 to 500")
    if abs(total_angle_deg) <= 1e-9 or abs(total_angle_deg) > 360.0 + 1e-9:
        raise ValueError("Pattern angle must be between 0 and 360 degrees")
    full = abs(abs(total_angle_deg) - 360.0) <= 1e-9
    step = math.radians(total_angle_deg) / (count if full else count - 1)
    cx, cy = center
    ids = _Ids(sketch)
    new_all: list[str] = []
    cons: list[SketchConstraint] = []
    for k in range(1, count):
        ca, sa = math.cos(step * k), math.sin(step * k)

        def rot(p: Point2, ca: float = ca, sa: float = sa) -> Point2:
            x, y = p[0] - cx, p[1] - cy
            return (cx + ca * x - sa * y, cy + sa * x + ca * y)

        new_ids, _, emap = _copy_entities(sketch, eids, rot, share_fixed=True)
        new_all += new_ids
        cons += _equal_constraints(sketch, emap, ids)
    for c in cons:
        sketch.add_constraint(c)
    return {"entity_ids": new_all, "constraint_ids": [c.id for c in cons]}


def toggle_construction(sketch: Sketch, entity_ids: Sequence[str]) -> dict:
    """Flip construction on the entities (a mixed selection becomes all construction)."""
    eids = [e for e in dict.fromkeys(entity_ids) if e in sketch.entities]
    if not eids:
        raise ValueError("Select geometry first")
    target = not all(sketch.entities[e].construction for e in eids)
    for e in eids:
        sketch.entities[e].construction = target
    return {"entity_ids": eids, "constraint_ids": []}

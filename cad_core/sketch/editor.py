"""GUI-free interactive sketch editing session (Phase 3A sketch mode).

``SketchEditSession`` owns a *working copy* of a ``Sketch`` on a ``SketchPlane``. The document is not
touched until ``build_feature`` is called at Finish Sketch, so Cancel simply drops the session.

Every edit (drawing a shape, adding / changing a dimension, deleting) runs through ``_apply_edit``:

1. snapshot the sketch,
2. mutate it (shape -> points + entities + generated constraints, see ``build_shape``),
3. run the existing bounded solver (``Sketch.solve``),
4. roll back to the snapshot when the solve is CONFLICTING (diverged / contradictory constraints) or, for
   manual dimensions, when the edit adds redundant equations; redundant *automatic* H/V constraints are
   dropped instead of rejecting the drawn shape,
5. commit the new state to the session's undo history.

Constraint generation rules (``build_shape``):

* Points within one shape are shared (rectangle corners, slot ends), so a shape is closed by construction.
* A click that snapped onto an existing sketch point adds a ``CoincidentConstraint`` to it.
* Line: Horizontal / Vertical when Shift forced it or the line came out exactly axis-aligned (snaps/grid).
* Rectangle: 2 Horizontal + 2 Vertical. Circle: none. 3-point arc: none (the solver keeps it circular).
* Slot: 2 side lines + 2 end arcs + 2 construction cap diameters; each center lies on its cap diameter
  (the arc keeps it equidistant -> midpoint) and both diameters / the second side line are perpendicular
  to the first side line: 5 DOF (two centers and the radius), tangent by construction. Shift on the axis
  adds Horizontal / Vertical on the first side line.
* Center rectangle: 4 lines with H/V + 2 construction diagonals; the center is the midpoint of one.
* Polygon: N lines whose vertices lie on a construction circle, all lines Equal (center, radius and
  rotation stay free). Ellipse: ``SketchEllipse`` (axes kept perpendicular by the solver).
* Tangent arc (polyline arc mode): Tangent to the segment it continues. Spline: through points.
* Modify operations (trim, extend, fillet, chamfer, offset, mirror, patterns) live in
  ``cad_core.sketch.modify``; manual constraints go through ``add_constraint`` (``CONSTRAINT_KINDS``).
* Inference (Phase 3A.5, ``cad_core.sketch.inference``): a click's ``inferred`` constraints become
  Midpoint / PointOnLine / PointOnCircle / Horizontal- or VerticalPoints on the new point, and Parallel /
  Perpendicular / Tangent on the new line. Like automatic H/V they are *droppable*: when one turns out
  redundant it is skipped instead of rejecting the shape.
* Typed values (``add_shape(typed=...)``, from the HUD) become named driving dimensions on the shape's
  roles (``BuiltShape.roles``): line length / angle to X, rectangle width / height, circle diameter, arc
  radius, slot length / width, ... -- in the same undo step as the shape.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from cad_core.modeling.features import SketchFeature
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch import draw_tools
from cad_core.sketch.constraints import (
    AngleConstraint,
    CoincidentConstraint,
    ConcentricConstraint,
    DiameterConstraint,
    DirectionAngleConstraint,
    DistanceConstraint,
    EqualConstraint,
    FixedPointConstraint,
    FixedRadiusConstraint,
    HorizontalConstraint,
    HorizontalDistanceConstraint,
    HorizontalPointsConstraint,
    LineLengthConstraint,
    MidpointConstraint,
    OffsetConstraint,
    ParallelConstraint,
    PerpendicularConstraint,
    PointLineDistanceConstraint,
    PointOnCircleConstraint,
    PointOnLineConstraint,
    RadiusConstraint,
    SketchConstraint,
    SymmetricConstraint,
    TangentConstraint,
    VerticalConstraint,
    VerticalDistanceConstraint,
    VerticalPointsConstraint,
)
from cad_core.sketch.drag import GRAB_BODY, GRAB_POINT, GRAB_RIM, DragFrame, DragGrab, DragSolver
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchEllipse, SketchLine, SketchSpline
from cad_core.sketch.inference import InferredConstraint
from cad_core.sketch.solver import ConstraintDiagnosis, DofAnalysis, Sketch, SolveResult, SolveStatus
from cad_core.undo import UndoHistory
from cad_core.units import Angle, Length

Point2 = tuple[float, float]

ORIGIN_POINT_ID = "origin"
# Drawn shapes smaller than this (mm) are rejected as accidental double-clicks.
MIN_SHAPE_SIZE_MM = 1e-3
# Edit acceptance guards (hardening): the solver calls a result CONFLICTING above 1e-4 mm, but an edit is
# only committed when the solve really converged -- a least-squares stop a few um short (e.g. a line being
# driven toward zero length) otherwise got accepted and the next solve moved geometry again.
ACCEPT_RESIDUAL_MM = 1e-6
# Coordinates beyond this (or non-finite) mean the edit ran away (e.g. a near-parallel offset miter).
MAX_COORD_MM = 1e6
CONSTRAINT_KINDS = (
    "coincident", "horizontal", "vertical", "parallel", "perpendicular", "tangent", "equal", "concentric",
    "midpoint", "fix", "symmetric",
)
DIMENSION_KINDS = ("line_length", "diameter", "radius", "distance", "point_line_distance", "angle")


# ---------------------------------------------------------------------------
# Value types exchanged with the tool state machine and the UI
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ClickInfo:
    """One resolved draw click in sketch-plane mm: where it landed and how it was snapped."""

    pos: Point2
    snap_point_id: str | None = None  # existing sketch point it snapped onto (-> coincident)
    hv: str | None = None  # "h" / "v" when Shift forced it horizontal / vertical to the previous click
    inferred: tuple[InferredConstraint, ...] = ()  # constraints from inference snaps (see build_shape)


@dataclass(frozen=True, slots=True)
class DimensionRequest:
    """A dimension the user picked: ``kind`` in DIMENSION_KINDS, ``refs`` = entity id or two point ids."""

    kind: str
    refs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EditOutcome:
    ok: bool
    message: str
    entity_ids: tuple[str, ...] = ()
    constraint_ids: tuple[str, ...] = ()
    dropped_constraint_ids: tuple[str, ...] = ()
    solve: SolveResult | None = None
    # Constraints the solver blamed for a rolled-back edit (``Sketch.diagnose``), in sketch order
    conflict_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SketchSnapshot:
    """Canonical JSON of the sketch; equality ignores the label (for ``UndoHistory``)."""

    data: str
    label: str = field(default="", compare=False)


@dataclass(slots=True)
class BuiltShape:
    """Result of ``build_shape``: what was added to the sketch and the constraints generated for it."""

    point_ids: list[str]
    entity_ids: list[str]
    constraints: list[SketchConstraint]
    auto_hv_ids: list[str]  # generated H/V (and inferred) constraints that may be dropped if redundant
    roles: dict[str, str] = field(default_factory=dict)  # e.g. "line", "bottom", "circle" -> id (typed dims)


# ---------------------------------------------------------------------------
# Constraint reference bookkeeping
# ---------------------------------------------------------------------------


def constraint_references(c: SketchConstraint) -> tuple[set[str], set[str]]:
    """(point ids, entity ids) a constraint refers to directly."""
    if isinstance(c, CoincidentConstraint):
        return {c.point_a_id, c.point_b_id}, set()
    if isinstance(c, FixedPointConstraint):
        return {c.point_id}, set()
    if isinstance(c, (HorizontalConstraint, VerticalConstraint, LineLengthConstraint)):
        return set(), {c.line_id}
    if isinstance(c, (PerpendicularConstraint, ParallelConstraint, AngleConstraint)):
        return set(), {c.line_a_id, c.line_b_id}
    if isinstance(c, (TangentConstraint, EqualConstraint, ConcentricConstraint)):
        return set(), {c.entity_a_id, c.entity_b_id}
    if isinstance(c, PointOnLineConstraint):
        return {c.point_id}, {c.line_id}
    if isinstance(c, PointOnCircleConstraint):
        return {c.point_id}, {c.circle_or_arc_id}
    if isinstance(c, (DistanceConstraint, HorizontalDistanceConstraint, VerticalDistanceConstraint)):
        return {c.point_a_id, c.point_b_id}, set()
    if isinstance(c, (RadiusConstraint, DiameterConstraint, FixedRadiusConstraint)):
        return set(), {c.entity_id}
    if isinstance(c, (HorizontalPointsConstraint, VerticalPointsConstraint)):
        return {c.point_a_id, c.point_b_id}, set()
    if isinstance(c, (MidpointConstraint, PointLineDistanceConstraint)):
        return {c.point_id}, {c.line_id}
    if isinstance(c, SymmetricConstraint):
        return {c.point_a_id, c.point_b_id}, {c.line_id}
    if isinstance(c, DirectionAngleConstraint):
        return set(), {c.line_id}
    if isinstance(c, OffsetConstraint):
        return set(), {eid for pair in c.pairs for eid in pair}
    return set(), set()


def dimension_value_mm(c: SketchConstraint) -> float | None:
    """Driving value of a length-type dimensional constraint in mm (None for non-length constraints)."""
    if isinstance(
        c,
        (DistanceConstraint, HorizontalDistanceConstraint, VerticalDistanceConstraint, PointLineDistanceConstraint, OffsetConstraint),
    ):
        return c.distance.mm
    if isinstance(c, LineLengthConstraint):
        return c.length.mm
    if isinstance(c, RadiusConstraint):
        return c.radius.mm
    if isinstance(c, DiameterConstraint):
        return c.diameter.mm
    return None


_CONSTRAINT_TITLES: dict[type, str] = {
    CoincidentConstraint: "Coincident",
    FixedPointConstraint: "Fix",
    FixedRadiusConstraint: "Fix radius",
    HorizontalConstraint: "Horizontal",
    VerticalConstraint: "Vertical",
    HorizontalPointsConstraint: "Horizontal (points)",
    VerticalPointsConstraint: "Vertical (points)",
    PerpendicularConstraint: "Perpendicular",
    ParallelConstraint: "Parallel",
    TangentConstraint: "Tangent",
    EqualConstraint: "Equal",
    ConcentricConstraint: "Concentric",
    PointOnLineConstraint: "Point on line",
    PointOnCircleConstraint: "Point on curve",
    MidpointConstraint: "Midpoint",
    SymmetricConstraint: "Symmetric",
    DistanceConstraint: "Distance",
    LineLengthConstraint: "Length",
    HorizontalDistanceConstraint: "Horizontal distance",
    VerticalDistanceConstraint: "Vertical distance",
    PointLineDistanceConstraint: "Point-line distance",
    OffsetConstraint: "Offset",
    RadiusConstraint: "Radius",
    DiameterConstraint: "Diameter",
    AngleConstraint: "Angle",
    DirectionAngleConstraint: "Angle to X axis",
}


def describe_constraint(c: SketchConstraint) -> str:
    """Short human-readable name, e.g. ``Horizontal (line_3)`` or ``Length d2 = 40 mm`` (values in mm)."""
    title = _CONSTRAINT_TITLES.get(type(c), type(c).__name__)
    value = dimension_value_mm(c)
    name = getattr(c, "name", None)
    if value is not None:
        return f"{title} {name or c.id} = {value:g} mm"
    if isinstance(c, (AngleConstraint, DirectionAngleConstraint)):
        return f"{title} {name or c.id} = {c.angle.degrees:g} deg"
    pts, ents = constraint_references(c)
    refs = ", ".join(sorted(ents) + sorted(pts))
    return f"{title} ({refs})" if refs else title


def dimension_value(c: SketchConstraint) -> tuple[float, str] | None:
    """(driving value, "length" | "angle") of any dimensional constraint: mm for lengths, degrees for angles."""
    mm = dimension_value_mm(c)
    if mm is not None:
        return mm, "length"
    if isinstance(c, (AngleConstraint, DirectionAngleConstraint)):
        return c.angle.degrees, "angle"
    return None


def _new_constraint_id(sketch: Sketch, prefix: str, taken: set[str]) -> str:
    existing = {c.id for c in sketch.constraints} | taken
    while True:
        cid = sketch._next_id(prefix)
        if cid not in existing:
            taken.add(cid)
            return cid


# ---------------------------------------------------------------------------
# Shape -> entities + constraints
# ---------------------------------------------------------------------------


def build_shape(
    sketch: Sketch, kind: str, clicks: Sequence[ClickInfo], params: Mapping[str, float] | None = None
) -> BuiltShape:
    """Add the points/entities of a completed draw-tool shape to ``sketch``; return them plus the generated
    constraints (not yet added). Raises ValueError for degenerate input. See the module docstring.

    ``params``: shape parameters that are not dimensions -- ``sides`` (polygon, default 6) and ``closed``
    (spline, 1 = closed)."""
    params = params or {}
    tool = kind.strip().lower()
    if tool not in draw_tools.SKETCH_TOOL_STEPS:
        raise ValueError(f"Unsupported draw tool: {kind!r}")
    need = draw_tools.draw_points_required(tool)
    if tool == "spline":
        if len(clicks) < need:
            raise ValueError(f"Spline needs at least {need} points, got {len(clicks)}.")
    elif len(clicks) != need:
        raise ValueError(f"{tool.replace('_', ' ').title()} needs {need} points, got {len(clicks)}.")
    if tool == "polyline":
        tool = "line"
    pts = [(float(c.pos[0]), float(c.pos[1])) for c in clicks]
    taken: set[str] = set()
    constraints: list[SketchConstraint] = []
    auto_hv: list[str] = []

    def coincide(new_pid: str, click: ClickInfo) -> None:
        if click.snap_point_id and click.snap_point_id in sketch.points and click.snap_point_id != new_pid:
            constraints.append(CoincidentConstraint(_new_constraint_id(sketch, "c_coin", taken), new_pid, click.snap_point_id))

    def hv(line_id: str, which: str) -> None:
        if which == "h":
            cid = _new_constraint_id(sketch, "c_h", taken)
            constraints.append(HorizontalConstraint(cid, line_id))
        else:
            cid = _new_constraint_id(sketch, "c_v", taken)
            constraints.append(VerticalConstraint(cid, line_id))
        auto_hv.append(cid)

    def inferred(new_pid: str, click: ClickInfo, segment_id: str | None = None) -> None:
        """Constraints from the click's inference snaps (point scope on new_pid, segment scope on segment_id)."""
        for ic in click.inferred:
            c: SketchConstraint | None = None
            if ic.scope == "segment":
                if segment_id is None or ic.ref not in sketch.entities:
                    continue
                if ic.kind == "parallel":
                    c = ParallelConstraint(_new_constraint_id(sketch, "c_par", taken), segment_id, ic.ref)
                elif ic.kind == "perpendicular":
                    c = PerpendicularConstraint(_new_constraint_id(sketch, "c_perp", taken), segment_id, ic.ref)
                elif ic.kind == "tangent":
                    c = TangentConstraint(_new_constraint_id(sketch, "c_tan", taken), segment_id, ic.ref)
            elif ic.kind == "midpoint" and isinstance(sketch.entities.get(ic.ref), SketchLine):
                c = MidpointConstraint(_new_constraint_id(sketch, "c_mid", taken), new_pid, ic.ref)
            elif ic.kind == "on_curve":
                ent = sketch.entities.get(ic.ref)
                if isinstance(ent, SketchLine):
                    c = PointOnLineConstraint(_new_constraint_id(sketch, "c_pol", taken), new_pid, ic.ref)
                elif isinstance(ent, (SketchCircle, SketchArc)):
                    c = PointOnCircleConstraint(_new_constraint_id(sketch, "c_poc", taken), new_pid, ic.ref)
            elif ic.kind in ("align_h", "align_v") and ic.ref in sketch.points:
                cls = HorizontalPointsConstraint if ic.kind == "align_h" else VerticalPointsConstraint
                c = cls(_new_constraint_id(sketch, "c_al", taken), new_pid, ic.ref)
            if c is not None:
                constraints.append(c)
                auto_hv.append(c.id)

    if tool == "line":
        if draw_tools.dist(pts[0], pts[1]) < MIN_SHAPE_SIZE_MM:
            raise ValueError("Line is too short.")
        p0 = sketch.add_point(*pts[0])
        p1 = sketch.add_point(*pts[1])
        ln = sketch.add_line(p0, p1)
        coincide(p0.id, clicks[0])
        coincide(p1.id, clicks[1])
        inferred(p0.id, clicks[0])
        inferred(p1.id, clicks[1], ln.id)
        direction = clicks[1].hv
        if direction is None:
            if abs(pts[1][1] - pts[0][1]) <= 1e-9:
                direction = "h"
            elif abs(pts[1][0] - pts[0][0]) <= 1e-9:
                direction = "v"
        if direction:
            hv(ln.id, direction)
        return BuiltShape([p0.id, p1.id], [ln.id], constraints, auto_hv, {"line": ln.id})

    if tool == "rectangle":
        (ax, ay), (cx, cy) = pts
        if abs(cx - ax) < MIN_SHAPE_SIZE_MM or abs(cy - ay) < MIN_SHAPE_SIZE_MM:
            raise ValueError("Rectangle needs a non-zero width and height.")
        a = sketch.add_point(ax, ay)
        b = sketch.add_point(cx, ay)
        c = sketch.add_point(cx, cy)
        d = sketch.add_point(ax, cy)
        lines = [sketch.add_line(a, b), sketch.add_line(b, c), sketch.add_line(c, d), sketch.add_line(d, a)]
        coincide(a.id, clicks[0])
        coincide(c.id, clicks[1])
        inferred(a.id, clicks[0])
        inferred(c.id, clicks[1])
        constraints.append(HorizontalConstraint(_new_constraint_id(sketch, "c_h", taken), lines[0].id))
        constraints.append(VerticalConstraint(_new_constraint_id(sketch, "c_v", taken), lines[1].id))
        constraints.append(HorizontalConstraint(_new_constraint_id(sketch, "c_h", taken), lines[2].id))
        constraints.append(VerticalConstraint(_new_constraint_id(sketch, "c_v", taken), lines[3].id))
        roles = {"bottom": lines[0].id, "right": lines[1].id, "width": lines[0].id, "height": lines[1].id}
        return BuiltShape([a.id, b.id, c.id, d.id], [ln.id for ln in lines], constraints, auto_hv, roles)

    if tool == "circle":
        r = draw_tools.dist(pts[0], pts[1])
        if r < MIN_SHAPE_SIZE_MM:
            raise ValueError("Circle radius is too small.")
        ctr = sketch.add_point(*pts[0])
        circ = sketch.add_circle(ctr, r)
        coincide(ctr.id, clicks[0])
        inferred(ctr.id, clicks[0])
        return BuiltShape([ctr.id], [circ.id], constraints, auto_hv, {"circle": circ.id, "diameter": circ.id})

    if tool == "arc":
        start, end, through = pts
        if draw_tools.dist(start, end) < MIN_SHAPE_SIZE_MM:
            raise ValueError("Arc start and end points coincide.")
        circ = draw_tools.circumcircle_3pts(start, through, end)
        if circ is None or draw_tools.point_to_line_distance(through, start, end) < MIN_SHAPE_SIZE_MM:
            raise ValueError("Arc points are collinear; click a pass-through point off the chord.")
        cx, cy, _ = circ
        ccw = draw_tools.passes_through_ccw((cx, cy), start, through, end)
        ctr = sketch.add_point(cx, cy)
        ps = sketch.add_point(*start)
        pe = sketch.add_point(*end)
        arc = sketch.add_arc(ctr, ps, pe, ccw=ccw)
        coincide(ps.id, clicks[0])
        coincide(pe.id, clicks[1])
        inferred(ps.id, clicks[0])
        inferred(pe.id, clicks[1])
        return BuiltShape([ctr.id, ps.id, pe.id], [arc.id], constraints, auto_hv, {"arc": arc.id, "radius": arc.id})

    if tool == "center_rectangle":
        if abs(pts[1][0] - pts[0][0]) < MIN_SHAPE_SIZE_MM / 2 or abs(pts[1][1] - pts[0][1]) < MIN_SHAPE_SIZE_MM / 2:
            raise ValueError("Rectangle needs a non-zero width and height.")
        corners = draw_tools.center_rectangle_corners(pts[0], pts[1])
        ctr = sketch.add_point(*pts[0])
        a, b, c, d = (sketch.add_point(*q) for q in corners)
        lines = [sketch.add_line(a, b), sketch.add_line(b, c), sketch.add_line(c, d), sketch.add_line(d, a)]
        # Construction diagonals; the center is the midpoint of one (the other then passes through it too)
        diag1 = sketch.add_line(a, c, construction=True)
        diag2 = sketch.add_line(b, d, construction=True)
        clicked = min((a, b, c, d), key=lambda q: math.hypot(q.x - pts[1][0], q.y - pts[1][1]))
        coincide(ctr.id, clicks[0])
        coincide(clicked.id, clicks[1])
        inferred(ctr.id, clicks[0])
        inferred(clicked.id, clicks[1])
        constraints.append(HorizontalConstraint(_new_constraint_id(sketch, "c_h", taken), lines[0].id))
        constraints.append(VerticalConstraint(_new_constraint_id(sketch, "c_v", taken), lines[1].id))
        constraints.append(HorizontalConstraint(_new_constraint_id(sketch, "c_h", taken), lines[2].id))
        constraints.append(VerticalConstraint(_new_constraint_id(sketch, "c_v", taken), lines[3].id))
        constraints.append(MidpointConstraint(_new_constraint_id(sketch, "c_mid", taken), ctr.id, diag1.id))
        roles = {"bottom": lines[0].id, "right": lines[1].id, "width": lines[0].id, "height": lines[1].id, "center": ctr.id}
        return BuiltShape(
            [ctr.id, a.id, b.id, c.id, d.id], [*(ln.id for ln in lines), diag1.id, diag2.id], constraints, auto_hv, roles
        )

    if tool == "polygon":
        sides = int(params.get("sides", 6))
        if sides < 3 or sides > 64:
            raise ValueError("A polygon needs 3 to 64 sides.")
        r = draw_tools.dist(pts[0], pts[1])
        if r < MIN_SHAPE_SIZE_MM:
            raise ValueError("Polygon is too small.")
        ctr = sketch.add_point(*pts[0])
        circ = sketch.add_circle(ctr, r, construction=True)
        verts = [sketch.add_point(*q) for q in draw_tools.regular_polygon_points(pts[0], pts[1], sides)]
        lines = [sketch.add_line(verts[k], verts[(k + 1) % sides]) for k in range(sides)]
        coincide(ctr.id, clicks[0])
        coincide(verts[0].id, clicks[1])
        inferred(ctr.id, clicks[0])
        inferred(verts[0].id, clicks[1])
        for v in verts:
            constraints.append(PointOnCircleConstraint(_new_constraint_id(sketch, "c_poc", taken), v.id, circ.id))
        for ln in lines[1:]:
            constraints.append(EqualConstraint(_new_constraint_id(sketch, "c_eq", taken), lines[0].id, ln.id))
        return BuiltShape(
            [ctr.id, *(v.id for v in verts)], [circ.id, *(ln.id for ln in lines)], constraints, auto_hv,
            {"diameter": circ.id, "center": ctr.id},
        )

    if tool == "ellipse":
        a_len = draw_tools.dist(pts[0], pts[1])
        minor_pt = draw_tools.ellipse_minor_point(pts[0], pts[1], pts[2])
        if a_len < MIN_SHAPE_SIZE_MM or draw_tools.dist(pts[0], minor_pt) < MIN_SHAPE_SIZE_MM / 2:
            raise ValueError("Ellipse is too small.")
        ctr = sketch.add_point(*pts[0])
        maj = sketch.add_point(*pts[1])
        mnr = sketch.add_point(*minor_pt)
        ell = SketchEllipse(id=sketch._next_id("ellipse"), center_id=ctr.id, major_id=maj.id, minor_id=mnr.id)
        sketch.entities[ell.id] = ell
        coincide(ctr.id, clicks[0])
        coincide(maj.id, clicks[1])
        inferred(ctr.id, clicks[0])
        inferred(maj.id, clicks[1])
        return BuiltShape([ctr.id, maj.id, mnr.id], [ell.id], constraints, auto_hv, {"center": ctr.id, "major": maj.id, "minor": mnr.id})

    if tool == "tangent_arc":
        # Polyline arc mode: leaves the previous segment tangentially (click 0 carries the tangent reference)
        ref = next((ic.ref for ic in clicks[0].inferred if ic.kind == "tangent" and ic.scope == "segment"), None)
        anchor = clicks[0].snap_point_id
        if ref is None or anchor is None or ref not in sketch.entities:
            raise ValueError("A tangent arc must continue from the end of a line or an arc.")
        tdir = segment_exit_direction(sketch, ref, anchor)
        if tdir is None:
            raise ValueError("A tangent arc must continue from the end of a line or an arc.")
        res = draw_tools.tangent_arc_center(pts[0], tdir, pts[1])
        if res is None or draw_tools.dist(pts[0], pts[1]) < MIN_SHAPE_SIZE_MM:
            raise ValueError("The end point is straight ahead; draw a line instead.")
        (cx, cy), ccw = res
        ctr = sketch.add_point(cx, cy)
        ps = sketch.add_point(*pts[0])
        pe = sketch.add_point(*pts[1])
        arc = sketch.add_arc(ctr, ps, pe, ccw=ccw)
        coincide(ps.id, clicks[0])
        coincide(pe.id, clicks[1])
        inferred(pe.id, clicks[1])
        constraints.append(TangentConstraint(_new_constraint_id(sketch, "c_tan", taken), ref, arc.id))
        return BuiltShape([ctr.id, ps.id, pe.id], [arc.id], constraints, auto_hv, {"arc": arc.id, "radius": arc.id})

    if tool == "spline":
        closed = bool(params.get("closed", 0.0))
        if closed and len(clicks) < 3:
            raise ValueError("A closed spline needs at least 3 points.")
        for i in range(1, len(pts)):
            if draw_tools.dist(pts[i - 1], pts[i]) < MIN_SHAPE_SIZE_MM / 10:
                raise ValueError("Spline points must be distinct.")
        sp_pts = [sketch.add_point(*q) for q in pts]
        for q, click in zip(sp_pts, clicks):
            coincide(q.id, click)
            inferred(q.id, click)
        spl = sketch.add_spline(sp_pts, degree=3, closed=closed)
        return BuiltShape([q.id for q in sp_pts], [spl.id], constraints, auto_hv, {})

    # Slot: cap centers c1, c2 and a side point setting the half width
    c1_pt, c2_pt, side = pts
    if draw_tools.dist(c1_pt, c2_pt) < MIN_SHAPE_SIZE_MM:
        raise ValueError("Slot centers coincide.")
    half_w = draw_tools.point_to_line_distance(side, c1_pt, c2_pt)
    if 2.0 * half_w < MIN_SHAPE_SIZE_MM:
        raise ValueError("Slot width is too small.")
    p1, p2, p3, p4, _ = draw_tools.slot_corner_points(c1_pt, c2_pt, half_w)
    c1 = sketch.add_point(*c1_pt)
    c2 = sketch.add_point(*c2_pt)
    q1, q2, q3, q4 = (sketch.add_point(*p) for p in (p1, p2, p3, p4))
    l1 = sketch.add_line(q1, q2)
    a1 = sketch.add_arc(c2, q2, q3, ccw=True)
    l2 = sketch.add_line(q3, q4)
    a2 = sketch.add_arc(c1, q4, q1, ccw=True)
    # Construction cap diameters (q2-q3 through c2, q4-q1 through c1). They make the slot a *regular*
    # constraint system: line/arc distance tangency is singular exactly at the tangent point (a double
    # root), which would hide the true DOF. They are also handy targets for a slot-width dimension.
    e2 = sketch.add_line(q2, q3, construction=True)
    e1 = sketch.add_line(q4, q1, construction=True)
    coincide(c1.id, clicks[0])
    coincide(c2.id, clicks[1])
    inferred(c1.id, clicks[0])
    inferred(c2.id, clicks[1])
    constraints.append(PointOnLineConstraint(_new_constraint_id(sketch, "c_pol", taken), c2.id, e2.id))
    constraints.append(PointOnLineConstraint(_new_constraint_id(sketch, "c_pol", taken), c1.id, e1.id))
    constraints.append(PerpendicularConstraint(_new_constraint_id(sketch, "c_perp", taken), l1.id, e2.id))
    constraints.append(PerpendicularConstraint(_new_constraint_id(sketch, "c_perp", taken), l1.id, e1.id))
    constraints.append(PerpendicularConstraint(_new_constraint_id(sketch, "c_perp", taken), l2.id, e2.id))
    if clicks[1].hv:
        hv(l1.id, clicks[1].hv)
    return BuiltShape(
        [c1.id, c2.id, q1.id, q2.id, q3.id, q4.id],
        [l1.id, a1.id, l2.id, a2.id, e2.id, e1.id],
        constraints,
        auto_hv,
        {"c1": c1.id, "c2": c2.id, "cap": e2.id},
    )


def remove_from_sketch(sketch: Sketch, entity_ids: Iterable[str] = (), constraint_ids: Iterable[str] = ()) -> None:
    """Remove entities (with their constraints and now-unused points) and constraints, in place.

    Points no entity uses any more are dropped with every constraint on them; so are entity-less helper
    points (e.g. a fillet's virtual sharp) whose last constraint went away. The origin always stays."""
    sk = sketch
    ent_sel = {e for e in entity_ids if e in sk.entities}
    con_sel = set(constraint_ids)
    candidates: set[str] = set()
    for eid in ent_sel:
        candidates.update(sk.entity_point_ids(eid))
        del sk.entities[eid]
    used: set[str] = {ORIGIN_POINT_ID}
    for eid in sk.entities:
        used.update(sk.entity_point_ids(eid))
    dead_pts = {pid for pid in candidates if pid not in used}
    kept: list[SketchConstraint] = []
    for c in sk.constraints:
        p_refs, e_refs = constraint_references(c)
        if c.id in con_sel or (p_refs & dead_pts) or (e_refs & ent_sel):
            candidates.update(p_refs - used)
            continue
        kept.append(c)
    referenced = set().union(*(constraint_references(c)[0] for c in kept)) if kept else set()
    dead_pts |= {pid for pid in candidates if pid not in used and pid not in referenced}
    for pid in dead_pts:
        sk.points.pop(pid, None)
    sk.constraints = [c for c in kept if not (constraint_references(c)[0] & dead_pts)]


# ---------------------------------------------------------------------------
# Geometry queries on a sketch
# ---------------------------------------------------------------------------


def _curve_sizes(sketch: Sketch) -> dict[str, float]:
    """Size (mm) of each line / circle / arc: line length, circle / arc radius."""
    out: dict[str, float] = {}
    pts = sketch.points
    for eid, ent in sketch.entities.items():
        try:
            if isinstance(ent, SketchLine):
                a, b = pts[ent.start_id], pts[ent.end_id]
                out[eid] = math.hypot(b.x - a.x, b.y - a.y)
            elif isinstance(ent, SketchCircle):
                out[eid] = abs(float(ent.radius))
            elif isinstance(ent, SketchArc):
                c, s = pts[ent.center_id], pts[ent.start_id]
                out[eid] = math.hypot(s.x - c.x, s.y - c.y)
        except KeyError:
            continue  # a dangling reference is reported elsewhere
    return out


def _invalid_result(
    sketch: Sketch, res: SolveResult, sizes_before: Mapping[str, float], residual_ok: float = ACCEPT_RESIDUAL_MM
) -> str:
    """Why a solved edit must not be committed ("" when it is fine)."""
    for p in sketch.points.values():
        if not (math.isfinite(p.x) and math.isfinite(p.y)) or max(abs(p.x), abs(p.y)) > MAX_COORD_MM:
            return "the geometry ran away (a point went off to infinity)"
    if not math.isfinite(res.max_residual_mm) or res.max_residual_mm > residual_ok * (1.0 + 1e-6):
        return f"the solver did not converge (residual {res.max_residual_mm:.3g} mm)"
    for eid, size in _curve_sizes(sketch).items():
        if not math.isfinite(size):
            return "the geometry ran away (a size became infinite)"
        was = sizes_before.get(eid)
        if size < MIN_SHAPE_SIZE_MM and (was is None or was >= MIN_SHAPE_SIZE_MM):
            return f"it would shrink {eid} to zero size"
    return ""


def segment_exit_direction(sketch: Sketch, entity_id: str, point_id: str) -> Point2 | None:
    """Unit direction in which a path leaving ``entity_id`` at its end ``point_id`` continues smoothly
    (lines: away from the other end; arcs: along the tangent, continuing the arc's travel). None when
    ``point_id`` is not an end of the entity."""
    ent = sketch.entities.get(entity_id)
    pts = sketch.points
    if isinstance(ent, SketchLine):
        if point_id == ent.end_id:
            a, b = pts[ent.start_id], pts[ent.end_id]
        elif point_id == ent.start_id:
            a, b = pts[ent.end_id], pts[ent.start_id]
        else:
            return None
        d = math.hypot(b.x - a.x, b.y - a.y)
        return ((b.x - a.x) / d, (b.y - a.y) / d) if d > 1e-12 else None
    if isinstance(ent, SketchArc):
        c = pts[ent.center_id]
        if point_id not in (ent.start_id, ent.end_id):
            return None
        p = pts[point_id]
        rx, ry = p.x - c.x, p.y - c.y
        r = math.hypot(rx, ry)
        if r <= 1e-12:
            return None
        tx, ty = (-ry / r, rx / r) if ent.ccw else (ry / r, -rx / r)  # travel direction at p
        return (tx, ty) if point_id == ent.end_id else (-tx, -ty)
    return None


def _arc_geometry(sketch: Sketch, arc: SketchArc) -> tuple[Point2, float, float, float]:
    """(center, radius, start angle, signed sweep) of an arc; sweep > 0 is CCW."""
    c = sketch.points[arc.center_id]
    s = sketch.points[arc.start_id]
    e = sketch.points[arc.end_id]
    r = math.hypot(s.x - c.x, s.y - c.y)
    a0 = math.atan2(s.y - c.y, s.x - c.x)
    a1 = math.atan2(e.y - c.y, e.x - c.x)
    if arc.ccw:
        sweep = (a1 - a0) % (2.0 * math.pi) or 2.0 * math.pi
    else:
        sweep = -((a0 - a1) % (2.0 * math.pi) or 2.0 * math.pi)
    return (c.x, c.y), r, a0, sweep


def entity_polyline(sketch: Sketch, entity_id: str, steps: int = 48) -> list[Point2]:
    """Sampled 2D polyline of an entity in sketch mm (for display and picking)."""
    ent = sketch.entities[entity_id]
    if isinstance(ent, SketchLine):
        a, b = sketch.points[ent.start_id], sketch.points[ent.end_id]
        return [(a.x, a.y), (b.x, b.y)]
    if isinstance(ent, SketchCircle):
        c = sketch.points[ent.center_id]
        n = max(steps, 24) + 24
        return [(c.x + ent.radius * math.cos(2 * math.pi * i / n), c.y + ent.radius * math.sin(2 * math.pi * i / n)) for i in range(n + 1)]
    if isinstance(ent, SketchArc):
        (cx, cy), r, a0, sweep = _arc_geometry(sketch, ent)
        return [(cx + r * math.cos(a0 + sweep * i / steps), cy + r * math.sin(a0 + sweep * i / steps)) for i in range(steps + 1)]
    if isinstance(ent, SketchEllipse):
        c, m, n_pt = sketch.points[ent.center_id], sketch.points[ent.major_id], sketch.points[ent.minor_id]
        ux, uy = m.x - c.x, m.y - c.y
        a = math.hypot(ux, uy)
        b = math.hypot(n_pt.x - c.x, n_pt.y - c.y)
        if a <= 1e-12:
            return [(c.x, c.y)]
        ux, uy = ux / a, uy / a
        n = max(steps, 24) + 24
        out = []
        for i in range(n + 1):
            t = 2 * math.pi * i / n
            ca, sa = a * math.cos(t), b * math.sin(t)
            out.append((c.x + ca * ux - sa * uy, c.y + ca * uy + sa * ux))
        return out
    pts = [sketch.points[pid] for pid in ent.control_point_ids]
    poly = [(p.x, p.y) for p in pts]
    if ent.closed and poly:
        poly.append(poly[0])
    return poly


def distance_to_entity(sketch: Sketch, entity_id: str, p: Point2) -> float:
    """Distance (mm) from a sketch-plane point to an entity's curve."""
    ent = sketch.entities[entity_id]
    if isinstance(ent, SketchLine):
        a, b = sketch.points[ent.start_id], sketch.points[ent.end_id]
        return draw_tools.point_to_segment_distance(p, (a.x, a.y), (b.x, b.y))
    if isinstance(ent, SketchCircle):
        c = sketch.points[ent.center_id]
        return abs(math.hypot(p[0] - c.x, p[1] - c.y) - ent.radius)
    if isinstance(ent, SketchArc):
        (cx, cy), r, a0, sweep = _arc_geometry(sketch, ent)
        ang = math.atan2(p[1] - cy, p[0] - cx)
        rel = (ang - a0) % (2 * math.pi) if sweep > 0 else (a0 - ang) % (2 * math.pi)
        if rel <= abs(sweep):
            return abs(math.hypot(p[0] - cx, p[1] - cy) - r)
        s, e = sketch.points[ent.start_id], sketch.points[ent.end_id]
        return min(math.hypot(p[0] - s.x, p[1] - s.y), math.hypot(p[0] - e.x, p[1] - e.y))
    poly = entity_polyline(sketch, entity_id)
    return min(draw_tools.point_to_segment_distance(p, poly[i], poly[i + 1]) for i in range(len(poly) - 1)) if len(poly) > 1 else float("inf")


# ---------------------------------------------------------------------------
# Editing session
# ---------------------------------------------------------------------------


class SketchEditSession:
    """Working copy of one sketch being edited in sketch mode, with solve/rollback and undo/redo."""

    def __init__(
        self,
        plane: SketchPlane,
        sketch: Sketch | None = None,
        *,
        feature_id: str | None = None,
        name: str = "Sketch",
        max_nfev: int = 300,
    ) -> None:
        self.plane = plane
        self.feature_id = feature_id  # None -> Finish creates a new SketchFeature
        self.name = name
        self.max_nfev = int(max_nfev)
        if sketch is None:
            self.sketch = Sketch(id=feature_id or "sketch", name=name)
        else:
            self.sketch = Sketch.from_dict(json.loads(json.dumps(sketch.to_dict())))
        # Fixed origin point: a snap target that anchors geometry (coincident -> fully constrained).
        if ORIGIN_POINT_ID not in self.sketch.points:
            self.sketch.add_point(0.0, 0.0, fixed=True, point_id=ORIGIN_POINT_ID)
        self._dof: DofAnalysis | None = None
        # Bumped on every change of the sketch geometry / topology (snap indexes are cached per revision)
        self.revision = 0
        self.last_solve: SolveResult | None = None
        self._drag: DragSolver | None = None
        self._drag_before: SketchSnapshot | None = None
        if self.sketch.constraints:
            self.last_solve = self.sketch.solve(max_nfev=self.max_nfev)
        self.history: UndoHistory[SketchSnapshot] = UndoHistory(self.snapshot("Open Sketch"))
        self._initial = self.history.current

    # -- snapshots / undo ---------------------------------------------------

    def snapshot(self, label: str = "") -> SketchSnapshot:
        return SketchSnapshot(json.dumps(self.sketch.to_dict(), sort_keys=True), label)

    def _touch(self) -> None:
        """The sketch changed: drop the cached DOF analysis and bump the revision."""
        self._dof = None
        self.revision += 1

    def _restore(self, snap: SketchSnapshot) -> None:
        self.sketch = Sketch.from_dict(json.loads(snap.data))
        self._touch()

    @property
    def dirty(self) -> bool:
        return self.snapshot() != self._initial

    def undo(self) -> bool:
        state = self.history.undo()
        if state is None:
            return False
        self._restore(state)
        return True

    def redo(self) -> bool:
        state = self.history.redo()
        if state is None:
            return False
        self._restore(state)
        return True

    # -- analysis -------------------------------------------------------------

    def dof_analysis(self) -> DofAnalysis:
        if self._dof is None:
            self._dof = self.sketch.analyze_dof()
        return self._dof

    def constrained_entity_ids(self) -> set[str]:
        return self.sketch.fully_constrained_entity_ids(self.dof_analysis())

    def dimensions(self) -> list[SketchConstraint]:
        """Length-type dimensional constraints in creation order."""
        return [c for c in self.sketch.constraints if dimension_value_mm(c) is not None]

    def all_dimensions(self) -> list[SketchConstraint]:
        """Every dimensional constraint (lengths and angles) in creation order."""
        return [c for c in self.sketch.constraints if dimension_value(c) is not None]

    def snap_points(self) -> list[tuple[str, Point2]]:
        """Snap targets in deterministic order: the origin, then entity endpoints and centers."""
        out: list[tuple[str, Point2]] = []
        seen: set[str] = set()

        def add(pid: str) -> None:
            if pid in seen or pid not in self.sketch.points:
                return
            seen.add(pid)
            p = self.sketch.points[pid]
            out.append((pid, (p.x, p.y)))

        add(ORIGIN_POINT_ID)
        for ent in self.sketch.entities.values():
            if isinstance(ent, SketchLine):
                add(ent.start_id)
                add(ent.end_id)
            elif isinstance(ent, SketchArc):
                add(ent.start_id)
                add(ent.end_id)
                add(ent.center_id)
            elif isinstance(ent, SketchCircle):
                add(ent.center_id)
            elif isinstance(ent, SketchEllipse):
                add(ent.center_id)
                add(ent.major_id)
                add(ent.minor_id)
            elif isinstance(ent, SketchSpline) and ent.control_point_ids and not ent.closed:
                add(ent.control_point_ids[0])
                add(ent.control_point_ids[-1])
        return out

    def nearest_point(self, p: Point2, tol_mm: float) -> tuple[str, Point2] | None:
        """Closest snap point within ``tol_mm`` (ties -> first in ``snap_points`` order)."""
        best: tuple[str, Point2] | None = None
        best_d = float("inf")
        for pid, q in self.snap_points():
            d = math.hypot(q[0] - p[0], q[1] - p[1])
            if d <= tol_mm and d < best_d:
                best, best_d = (pid, q), d
        return best

    def distance_to(self, entity_id: str, p: Point2) -> float:
        return distance_to_entity(self.sketch, entity_id, p)

    def nearest_entity(self, p: Point2, tol_mm: float) -> str | None:
        best: str | None = None
        best_d = float("inf")
        for eid in self.sketch.entities:
            d = distance_to_entity(self.sketch, eid, p)
            if d <= tol_mm and d < best_d:
                best, best_d = eid, d
        return best

    def dimension_anchor(self, c: SketchConstraint) -> Point2:
        """Where a dimension's label is drawn (sketch mm)."""
        pts_ids, ent_ids = constraint_references(c)
        sk = self.sketch
        if isinstance(c, LineLengthConstraint) and c.line_id in sk.entities:
            ln = sk.entities[c.line_id]
            a, b = sk.points[ln.start_id], sk.points[ln.end_id]
            return ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)
        if isinstance(c, (DiameterConstraint, RadiusConstraint)) and c.entity_id in sk.entities:
            ent = sk.entities[c.entity_id]
            ctr = sk.points[ent.center_id]
            if isinstance(ent, SketchCircle):
                r = ent.radius
            else:
                s = sk.points[ent.start_id]
                r = math.hypot(s.x - ctr.x, s.y - ctr.y)
            return (ctr.x + r * math.sqrt(0.5), ctr.y + r * math.sqrt(0.5))
        if isinstance(c, (AngleConstraint, DirectionAngleConstraint)):
            # beside the (first) line, a little past its midpoint toward the vertex side
            ln = sk.entities.get(c.line_a_id if isinstance(c, AngleConstraint) else c.line_id)
            if isinstance(ln, SketchLine):
                a, b = sk.points[ln.start_id], sk.points[ln.end_id]
                return (a.x + 0.3 * (b.x - a.x), a.y + 0.3 * (b.y - a.y))
        if isinstance(c, OffsetConstraint) and c.pairs:
            src, off = c.pairs[0]
            if src in sk.entities and off in sk.entities:
                pa = entity_polyline(sk, src, steps=8)
                pb = entity_polyline(sk, off, steps=8)
                qa, qb = pa[len(pa) // 2], pb[len(pb) // 2]
                return ((qa[0] + qb[0]) / 2, (qa[1] + qb[1]) / 2)
        coords = [(sk.points[pid].x, sk.points[pid].y) for pid in sorted(pts_ids) if pid in sk.points]
        for eid in sorted(ent_ids):
            if eid in sk.entities:
                coords.extend((sk.points[q].x, sk.points[q].y) for q in sk.entity_point_ids(eid))
        if coords:
            return (sum(q[0] for q in coords) / len(coords), sum(q[1] for q in coords) / len(coords))
        return (0.0, 0.0)

    def current_measure_mm(self, request: DimensionRequest) -> float:
        """The geometry's current value for a dimension request (what the dimension starts at): mm, or
        degrees for an ``angle`` request (the unsigned 0..180 angle between the two lines)."""
        sk = self.sketch
        if request.kind == "angle":
            la, lb = sk.entities[request.refs[0]], sk.entities[request.refs[1]]
            if not isinstance(la, SketchLine) or not isinstance(lb, SketchLine):
                raise ValueError("Angle dimensions need two lines")
            a1, a2 = sk.points[la.start_id], sk.points[la.end_id]
            b1, b2 = sk.points[lb.start_id], sk.points[lb.end_id]
            dax, day, dbx, dby = a2.x - a1.x, a2.y - a1.y, b2.x - b1.x, b2.y - b1.y
            return math.degrees(math.atan2(abs(dax * dby - day * dbx), dax * dbx + day * dby))
        if request.kind == "point_line_distance":
            p = sk.points[request.refs[0]]
            ln = sk.entities[request.refs[1]]
            if not isinstance(ln, SketchLine):
                raise ValueError("Point-to-line distances need a point and a line")
            a, b = sk.points[ln.start_id], sk.points[ln.end_id]
            return draw_tools.point_to_line_distance((p.x, p.y), (a.x, a.y), (b.x, b.y))
        if request.kind == "line_length":
            ln = sk.entities[request.refs[0]]
            assert isinstance(ln, SketchLine)
            a, b = sk.points[ln.start_id], sk.points[ln.end_id]
            return math.hypot(b.x - a.x, b.y - a.y)
        if request.kind in ("diameter", "radius"):
            ent = sk.entities[request.refs[0]]
            if isinstance(ent, SketchCircle):
                r = ent.radius
            elif isinstance(ent, SketchArc):
                c, s = sk.points[ent.center_id], sk.points[ent.start_id]
                r = math.hypot(s.x - c.x, s.y - c.y)
            else:
                raise ValueError("Diameter/radius dimensions need a circle or an arc")
            return 2.0 * r if request.kind == "diameter" else r
        if request.kind == "distance":
            a, b = sk.points[request.refs[0]], sk.points[request.refs[1]]
            return math.hypot(b.x - a.x, b.y - a.y)
        raise ValueError(f"Unknown dimension kind: {request.kind!r}")

    def next_dimension_name(self) -> str:
        names = {getattr(c, "name", None) for c in self.sketch.constraints}
        i = 1
        while f"d{i}" in names:
            i += 1
        return f"d{i}"

    # -- the edit pipeline ------------------------------------------------------

    def _redundancy(self) -> int:
        return self.dof_analysis().redundant_equations

    def _apply_edit(
        self,
        label: str,
        mutate,
        *,
        reject_redundant: bool,
    ) -> EditOutcome:
        before = self.snapshot()
        redundant_before = self._redundancy()
        sizes_before = _curve_sizes(self.sketch)
        # a sketch stored at a looser residual (older saves, imports: anything under the 1e-4 mm CONFLICTING
        # threshold) stays editable: an edit is refused only when it makes the residual worse than that
        prev = self.last_solve.max_residual_mm if self.last_solve is not None else 0.0
        residual_ok = max(ACCEPT_RESIDUAL_MM, prev if math.isfinite(prev) else 0.0)
        try:
            info = mutate()
        except (ValueError, KeyError) as exc:
            self._restore(before)
            return EditOutcome(False, f"{label} failed: {exc}")
        try:
            return self._finish_edit(label, before, info, reject_redundant, redundant_before, sizes_before, residual_ok)
        except (ValueError, KeyError) as exc:
            # e.g. a constraint whose references do not fit it, caught only when its equations are compiled
            self._restore(before)
            return EditOutcome(False, f"{label} failed: {exc}")

    def _finish_edit(
        self,
        label: str,
        before: SketchSnapshot,
        info: dict,
        reject_redundant: bool,
        redundant_before: int,
        sizes_before: Mapping[str, float],
        residual_ok: float,
    ) -> EditOutcome:
        """Solve the mutated sketch, then commit it or restore ``before`` (see ``_apply_edit``)."""
        entity_ids: tuple[str, ...] = tuple(info.get("entity_ids", ()))
        constraint_ids: list[str] = list(info.get("constraint_ids", ()))
        droppable: list[str] = list(info.get("droppable", ()))
        dropped: list[str] = []

        self._touch()
        res = self.sketch.solve(max_nfev=self.max_nfev)
        if res.status == SolveStatus.CONFLICTING:
            # At the solver's best compromise, before rolling back; then shrunk to a minimal core (capped)
            diag = self.sketch.diagnose()
            diag = self.sketch.minimize_diagnosis(diag, focus_ids=constraint_ids)
            blame = self._blame(diag)  # names come from the edited sketch (incl. the new constraint)
            self._restore(before)
            return EditOutcome(
                False,
                f"{label} rolled back: the solver could not satisfy the constraints ({res.message}).{blame}",
                solve=res,
                conflict_ids=diag.constraint_ids,
            )

        # A "solution" that is not really one is rolled back like a conflict: not converged, runaway or
        # non-finite coordinates, or an existing curve shrunk to nothing (a zero-length line is both
        # horizontal and vertical, so the solver can satisfy Vertical on a horizontal line that way).
        bad = _invalid_result(self.sketch, res, sizes_before, residual_ok)
        if bad:
            self._restore(before)
            return EditOutcome(False, f"{label} rolled back: {bad}.", solve=res)

        # Redundant automatic constraints are dropped (newest first) instead of rejecting the edit.
        while droppable and self._redundancy() > redundant_before:
            cid = droppable.pop()
            self.sketch.constraints = [c for c in self.sketch.constraints if c.id != cid]
            dropped.append(cid)
            if cid in constraint_ids:
                constraint_ids.remove(cid)
            self._touch()
        if reject_redundant and self._redundancy() > redundant_before:
            diag = self.sketch.diagnose(focus_ids=constraint_ids)
            diag = self.sketch.minimize_diagnosis(diag, focus_ids=constraint_ids)
            blame = self._blame(diag)
            self._restore(before)
            return EditOutcome(
                False,
                f"{label} rolled back: it would over-constrain the sketch (redundant with existing constraints).{blame}",
                solve=res,
                conflict_ids=diag.constraint_ids,
            )

        self.last_solve = self.sketch.last_solve
        self.history.commit(self.snapshot(label))
        return EditOutcome(
            True,
            f"{label}: {res.message}",
            entity_ids=entity_ids,
            constraint_ids=tuple(constraint_ids),
            dropped_constraint_ids=tuple(dropped),
            solve=self.sketch.last_solve,
        )

    def _blame(self, diag: ConstraintDiagnosis) -> str:
        """' Conflicting: A, B, C.' naming the diagnosed constraints (empty when none were found)."""
        by_id = {c.id: c for c in self.sketch.constraints}
        names = [describe_constraint(by_id[cid]) for cid in diag.constraint_ids if cid in by_id]
        if not names:
            return ""
        what = "Conflicting" if diag.kind == "conflict" else "Redundant with"
        return f" {what}: {', '.join(names)}."

    # -- drag-solve ---------------------------------------------------------------

    def grab_at(self, p: Point2, tol_mm: float) -> DragGrab | None:
        """What a Select-mode drag starting at ``p`` would move: the nearest defining point (endpoints,
        centers, spline points), else the nearest curve -- a circle / arc rim (radius) or a whole line /
        ellipse / spline. None when nothing is within ``tol_mm``."""
        sk = self.sketch
        best: str | None = None
        best_d = float("inf")
        for eid in sk.entities:
            for pid in sk.entity_point_ids(eid):
                q = sk.points[pid]
                d = math.hypot(q.x - p[0], q.y - p[1])
                if d <= tol_mm and d < best_d:
                    best, best_d = pid, d
        if best is not None:
            return DragGrab(GRAB_POINT, best)
        eid = self.nearest_entity(p, tol_mm)
        if eid is None:
            return None
        ent = sk.entities[eid]
        if isinstance(ent, (SketchCircle, SketchArc)):
            return DragGrab(GRAB_RIM, eid)
        return DragGrab(GRAB_BODY, eid)

    @property
    def dragging(self) -> bool:
        return self._drag is not None

    def begin_drag(self, grab: DragGrab, start_uv: Point2) -> bool:
        """Start dragging ``grab`` from ``start_uv``. False when it cannot move at all (fixed geometry)."""
        self.cancel_drag()
        solver = DragSolver(self.sketch, grab, start_uv)
        if not solver.active:
            return False
        self._drag = solver
        self._drag_before = self.snapshot()
        return True

    def drag_to(self, uv: Point2) -> DragFrame | None:
        """One drag frame; the sketch is updated in place when the frame is accepted."""
        if self._drag is None:
            return None
        frame = self._drag.move(uv)
        if frame.moved:
            self._touch()
        return frame

    def end_drag(self) -> EditOutcome | None:
        """Finish the drag: one undo step ("Drag") when something moved; refreshes the solve status."""
        if self._drag is None:
            return None
        self._drag = None
        before, self._drag_before = self._drag_before, None
        self._touch()
        if before is not None and self.snapshot() == before:
            return EditOutcome(True, "Drag: nothing moved.", solve=self.last_solve)
        res = self.sketch.solve(max_nfev=self.max_nfev)
        self.last_solve = res
        self.history.commit(self.snapshot("Drag"))
        return EditOutcome(True, f"Drag: {res.message}", solve=res)

    def cancel_drag(self) -> bool:
        """Esc during a drag: restore the sketch as it was when the drag started."""
        if self._drag is None:
            return False
        self._drag = None
        if self._drag_before is not None:
            self._restore(self._drag_before)
        self._drag_before = None
        return True

    # -- edits -------------------------------------------------------------------

    def add_shape(self, kind: str, clicks: Sequence[ClickInfo], typed: Mapping[str, float] | None = None) -> EditOutcome:
        """Draw a shape from resolved clicks. ``typed`` (HUD values: lengths in mm, angles in degrees) become
        named driving dimensions of the shape in the same undo step; the whole edit rolls back if they
        cannot be satisfied."""
        def mutate() -> dict:
            built = build_shape(self.sketch, kind, clicks, typed)
            for c in built.constraints:
                self.sketch.add_constraint(c)
            dims = self._typed_dimensions(built, typed or {})
            return {
                "entity_ids": built.entity_ids,
                "constraint_ids": [c.id for c in built.constraints] + dims,
                "droppable": built.auto_hv_ids,
            }

        return self._apply_edit(f"Draw {kind.replace('_', ' ').title()}", mutate, reject_redundant=False)

    def _typed_dimensions(self, built: BuiltShape, typed: Mapping[str, float]) -> list[str]:
        """Add one named dimension per typed value on the shape's role; returns the constraint ids."""
        sk = self.sketch
        roles = built.roles
        out: list[str] = []

        def add(c: SketchConstraint) -> None:
            sk.add_constraint(c)
            out.append(c.id)

        def cid() -> str:
            return _new_constraint_id(sk, "c_dim", set())

        for key, value in typed.items():
            if key in ("sides", "closed"):
                continue  # shape parameters, not dimensions
            if key == "angle" and "line" in roles:
                add(DirectionAngleConstraint(cid(), roles["line"], Angle.from_degrees(float(value)), name=self.next_dimension_name()))
                continue
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"Typed {key} must be positive")
            val = Length.from_mm(float(value))
            name = self.next_dimension_name()
            if key == "length" and "line" in roles:
                add(LineLengthConstraint(cid(), roles["line"], val, name=name))
            elif key in ("width", "height") and key in roles:
                add(LineLengthConstraint(cid(), roles[key], val, name=name))
            elif key == "diameter" and "diameter" in roles:
                add(DiameterConstraint(cid(), roles["diameter"], val, name=name))
            elif key == "radius" and "radius" in roles:
                add(RadiusConstraint(cid(), roles["radius"], val, name=name))
            elif key == "length" and "c1" in roles:
                add(DistanceConstraint(cid(), roles["c1"], roles["c2"], val, name=name))
            elif key == "width" and "cap" in roles:
                add(LineLengthConstraint(cid(), roles["cap"], val, name=name))
            elif key in ("major", "minor") and key in roles:
                add(DistanceConstraint(cid(), roles["center"], roles[key], val, name=name))
        return out

    def add_dimension(self, request: DimensionRequest, value_mm: float | None = None, *, name: str | None = None) -> EditOutcome:
        """Add a driving dimension. It starts at the current measure (no jump), then is set to ``value_mm``."""
        label = f"Dimension ({request.kind.replace('_', ' ')})"

        def mutate() -> dict:
            if request.kind not in DIMENSION_KINDS:
                raise ValueError(f"Unknown dimension kind {request.kind!r}")
            for ref in request.refs:
                if ref not in self.sketch.entities and ref not in self.sketch.points:
                    raise KeyError(f"Unknown sketch reference {ref!r}")
            target = self.current_measure_mm(request) if value_mm is None else float(value_mm)
            if not math.isfinite(target) or target <= 0.0:
                raise ValueError("Dimension value must be positive")
            cid = _new_constraint_id(self.sketch, "c_dim", set())
            dim_name = name or self.next_dimension_name()
            val = Length.from_mm(target)
            if request.kind == "angle":
                if target >= 180.0:
                    raise ValueError("Angle must be between 0 and 180 degrees")
                c: SketchConstraint = AngleConstraint(cid, request.refs[0], request.refs[1], Angle.from_degrees(target), name=dim_name)
                self.sketch.add_constraint(c)
                return {"constraint_ids": [cid]}
            if request.kind == "point_line_distance":
                if request.refs[0] not in self.sketch.points or not isinstance(self.sketch.entities.get(request.refs[1]), SketchLine):
                    raise ValueError("Point-to-line distances need a point and a line")
                c = PointLineDistanceConstraint(cid, request.refs[0], request.refs[1], val, name=dim_name)
                self.sketch.add_constraint(c)
                return {"constraint_ids": [cid]}
            if request.kind == "line_length":
                ent = self.sketch.entities[request.refs[0]]
                if not isinstance(ent, SketchLine):
                    raise ValueError("Length dimensions need a line")
                c = LineLengthConstraint(cid, ent.id, val, name=dim_name)
            elif request.kind == "diameter":
                ent = self.sketch.entities[request.refs[0]]
                if not isinstance(ent, (SketchCircle, SketchArc)):
                    raise ValueError("Diameter dimensions need a circle or an arc")
                c = DiameterConstraint(cid, ent.id, val, name=dim_name)
            elif request.kind == "radius":
                ent = self.sketch.entities[request.refs[0]]
                if not isinstance(ent, (SketchCircle, SketchArc)):
                    raise ValueError("Radius dimensions need a circle or an arc")
                c = RadiusConstraint(cid, ent.id, val, name=dim_name)
            else:
                if len(request.refs) != 2 or request.refs[0] == request.refs[1]:
                    raise ValueError("Distance dimensions need two different points")
                c = DistanceConstraint(cid, request.refs[0], request.refs[1], val, name=dim_name)
            self.sketch.add_constraint(c)
            return {"constraint_ids": [cid]}

        return self._apply_edit(label, mutate, reject_redundant=True)

    def set_dimension_value(self, name_or_id: str, value_mm: float) -> EditOutcome:
        """Change a dimension's value: mm for lengths, degrees for angle dimensions."""
        def mutate() -> dict:
            if not math.isfinite(value_mm):
                raise ValueError("Dimension value must be a number")
            target = next(
                (c for c in self.sketch.constraints if c.id == name_or_id or getattr(c, "name", None) == name_or_id), None
            )
            # an "angle to X" may be 0 or negative (as typed in the HUD); lengths and between-lines angles not
            if not isinstance(target, DirectionAngleConstraint) and value_mm <= 0.0:
                raise ValueError("Dimension value must be positive")
            if isinstance(target, (AngleConstraint, DirectionAngleConstraint)):
                if isinstance(target, AngleConstraint) and value_mm >= 180.0:
                    raise ValueError("Angle must be between 0 and 180 degrees")
                value: Length | Angle = Angle.from_degrees(float(value_mm))
            else:
                value = Length.from_mm(float(value_mm))
            if not self.sketch.set_dimension(name_or_id, value):
                raise KeyError(f"No dimension {name_or_id!r}")
            return {}

        return self._apply_edit(f"Set {name_or_id}", mutate, reject_redundant=False)

    def delete(self, entity_ids: Iterable[str] = (), constraint_ids: Iterable[str] = ()) -> EditOutcome:
        """Delete entities (with their constraints and now-unused points) and/or constraints."""
        ent_sel = {e for e in entity_ids if e in self.sketch.entities}
        con_sel = set(constraint_ids)

        def mutate() -> dict:
            if not ent_sel and not any(c.id in con_sel for c in self.sketch.constraints):
                raise ValueError("Nothing selected")
            remove_from_sketch(self.sketch, ent_sel, con_sel)
            return {}

        return self._apply_edit("Delete", mutate, reject_redundant=False)

    # -- modify operations (cad_core.sketch.modify) ------------------------------------

    def _modify(self, label: str, fn, *args, **kwargs) -> EditOutcome:
        from cad_core.sketch import modify  # modify builds on this module's helpers

        dropped: list[str] = []

        def mutate() -> dict:
            info = getattr(modify, fn)(self.sketch, *args, **kwargs)
            dropped.extend(info.get("dropped_measures", ()))
            return info

        out = self._apply_edit(label, mutate, reject_redundant=False)
        if out.ok and dropped:
            n = len(dropped)
            return EditOutcome(
                out.ok, f"{out.message} ({n} dimension{'s' if n > 1 else ''} on the changed geometry removed)",
                out.entity_ids, out.constraint_ids, out.dropped_constraint_ids, out.solve, out.conflict_ids,
            )
        return out

    def trim(self, entity_id: str, pick: Point2) -> EditOutcome:
        return self._modify("Trim", "trim", entity_id, pick)

    def extend(self, entity_id: str, pick: Point2) -> EditOutcome:
        return self._modify("Extend", "extend", entity_id, pick)

    def fillet(self, point_id: str, radius_mm: float) -> EditOutcome:
        return self._modify("Fillet", "fillet", point_id, radius_mm, name=self.next_dimension_name())

    def chamfer(self, point_id: str, distance_mm: float) -> EditOutcome:
        return self._modify("Chamfer", "chamfer", point_id, distance_mm)

    def offset(self, entity_ids: Iterable[str], distance_mm: float, side_pt: Point2) -> EditOutcome:
        return self._modify("Offset", "offset", list(entity_ids), distance_mm, side_pt, name=self.next_dimension_name())

    def mirror(self, entity_ids: Iterable[str], axis_line_id: str) -> EditOutcome:
        return self._modify("Mirror", "mirror", list(entity_ids), axis_line_id)

    def linear_pattern(self, entity_ids: Iterable[str], step: Point2, count: int) -> EditOutcome:
        return self._modify("Linear Pattern", "linear_pattern", list(entity_ids), step, int(count))

    def circular_pattern(
        self, entity_ids: Iterable[str], center: Point2, count: int, total_angle_deg: float = 360.0
    ) -> EditOutcome:
        return self._modify("Circular Pattern", "circular_pattern", list(entity_ids), center, int(count), total_angle_deg)

    def toggle_construction(self, entity_ids: Iterable[str]) -> EditOutcome:
        return self._modify("Construction", "toggle_construction", list(entity_ids))

    def chain_of(self, entity_id: str) -> list[str]:
        """Lines / arcs connected end-to-end with ``entity_id`` (what Offset uses without a selection)."""
        from cad_core.sketch import modify

        return modify.chain_of(self.sketch, entity_id)

    # -- manual constraints ----------------------------------------------------------

    def add_constraint(self, kind: str, refs: Sequence[str]) -> EditOutcome:
        """Apply a geometric constraint to selected points / entities (``CONSTRAINT_KINDS``).

        coincident: 2 points | point + line / circle / arc (point on curve); horizontal / vertical: lines |
        2 points; parallel / perpendicular: 2+ lines; tangent: line / circle / arc pairs; equal: 2+ lines or
        2+ circles / arcs; concentric: 2+ circles / arcs / ellipses; midpoint: point + line; fix: points
        and / or entities (all their points); symmetric: 2 points + line, or 2 lines / circles + line.
        Redundant or conflicting constraints are rejected and named, like dimensions."""
        k = kind.strip().lower()
        if k not in CONSTRAINT_KINDS:
            return EditOutcome(False, f"Unknown constraint {kind!r}")
        label = k.title()

        def mutate() -> dict:
            cons = self._constraints_for(k, list(refs))
            for c in cons:
                self.sketch.add_constraint(c)
            return {"constraint_ids": [c.id for c in cons]}

        return self._apply_edit(label, mutate, reject_redundant=True)

    def _constraints_for(self, kind: str, refs: list[str]) -> list[SketchConstraint]:
        sk = self.sketch
        taken: set[str] = set()
        pts = [r for r in refs if r in sk.points]
        ents = [r for r in refs if r in sk.entities]
        if len(pts) + len(ents) != len(refs):
            raise KeyError("Unknown selection")
        lines = [e for e in ents if isinstance(sk.entities[e], SketchLine)]
        curves = [e for e in ents if isinstance(sk.entities[e], (SketchCircle, SketchArc))]

        def cid(prefix: str) -> str:
            return _new_constraint_id(sk, prefix, taken)

        def chain(cls, items: list[str], prefix: str) -> list[SketchConstraint]:
            return [cls(cid(prefix), items[0], other) for other in items[1:]]

        if kind == "coincident":
            if len(pts) == 2 and not ents:
                return [CoincidentConstraint(cid("c_co"), pts[0], pts[1])]
            if len(pts) == 1 and len(ents) == 1:
                if lines:
                    return [PointOnLineConstraint(cid("c_pol"), pts[0], lines[0])]
                if curves:
                    return [PointOnCircleConstraint(cid("c_poc"), pts[0], curves[0])]
            raise ValueError("Coincident needs two points, or a point and a line / circle / arc")
        if kind in ("horizontal", "vertical"):
            if lines and not pts and len(lines) == len(ents):
                cls = HorizontalConstraint if kind == "horizontal" else VerticalConstraint
                return [cls(cid("c_hv"), ln) for ln in lines]
            if len(pts) == 2 and not ents:
                cls2 = HorizontalPointsConstraint if kind == "horizontal" else VerticalPointsConstraint
                return [cls2(cid("c_hv"), pts[0], pts[1])]
            raise ValueError(f"{kind.title()} needs lines, or two points")
        if kind in ("parallel", "perpendicular"):
            if len(lines) >= 2 and len(lines) == len(refs):
                if kind == "parallel":
                    return chain(ParallelConstraint, lines, "c_par")
                if len(lines) == 2:
                    return [PerpendicularConstraint(cid("c_perp"), lines[0], lines[1])]
            raise ValueError(f"{kind.title()} needs two lines" + (" or more" if kind == "parallel" else ""))
        if kind == "tangent":
            if len(ents) == 2 and not pts and (curves and len(lines) + len(curves) == 2):
                return [TangentConstraint(cid("c_tan"), ents[0], ents[1])]
            raise ValueError("Tangent needs a line and a circle / arc, or two circles / arcs")
        if kind == "equal":
            if not pts and len(ents) >= 2 and (len(lines) == len(ents) or len(curves) == len(ents)):
                return chain(EqualConstraint, ents, "c_eq")
            raise ValueError("Equal needs two or more lines, or two or more circles / arcs")
        if kind == "concentric":
            centered = [e for e in ents if hasattr(sk.entities[e], "center_id")]
            if not pts and len(centered) >= 2 and len(centered) == len(ents):
                return chain(ConcentricConstraint, centered, "c_conc")
            raise ValueError("Concentric needs two or more circles / arcs / ellipses")
        if kind == "midpoint":
            if len(pts) == 1 and len(lines) == 1 and len(ents) == 1:
                return [MidpointConstraint(cid("c_mid"), pts[0], lines[0])]
            raise ValueError("Midpoint needs a point and a line")
        if kind == "fix":
            ids: list[str] = list(pts)
            for e in ents:
                ids.extend(sk.entity_point_ids(e))
            ids = list(dict.fromkeys(ids))
            if not ids:
                raise ValueError("Fix needs points or geometry")
            fixed: list[SketchConstraint] = [
                FixedPointConstraint(cid("c_fix"), pid, sk.points[pid].x, sk.points[pid].y) for pid in ids
            ]
            # a circle's size is its radius variable, not a point: lock it too (else Fix leaves it resizable)
            for e in dict.fromkeys(ents):
                ent = sk.entities[e]
                if isinstance(ent, SketchCircle):
                    fixed.append(FixedRadiusConstraint(cid("c_fix"), e, float(ent.radius)))
            return fixed
        # symmetric
        if len(pts) == 2 and len(lines) == 1 and len(ents) == 1:
            return [SymmetricConstraint(cid("c_sym"), pts[0], pts[1], lines[0])]
        if not pts and len(ents) == 3 and lines and ents[-1] in lines:
            axis = ents[-1]
            a, b = ents[0], ents[1]
            ea, eb = sk.entities[a], sk.entities[b]
            if isinstance(ea, SketchLine) and isinstance(eb, SketchLine):
                # pair each end of a with the nearer end of b's mirror image
                pa = [ea.start_id, ea.end_id]
                pb = [eb.start_id, eb.end_id]
                ax_ln = sk.entities[axis]
                a0, a1 = sk.points[ax_ln.start_id], sk.points[ax_ln.end_id]
                dx, dy = a1.x - a0.x, a1.y - a0.y
                l2 = dx * dx + dy * dy or 1.0

                def refl(pid: str) -> Point2:
                    q = sk.points[pid]
                    t = ((q.x - a0.x) * dx + (q.y - a0.y) * dy) / l2
                    return (2 * (a0.x + t * dx) - q.x, 2 * (a0.y + t * dy) - q.y)

                def d(p1: str, p2: str) -> float:
                    r = refl(p1)
                    return math.hypot(r[0] - sk.points[p2].x, r[1] - sk.points[p2].y)

                straight = d(pa[0], pb[0]) + d(pa[1], pb[1])
                crossed = d(pa[0], pb[1]) + d(pa[1], pb[0])
                if crossed < straight:
                    pb.reverse()
                return [SymmetricConstraint(cid("c_sym"), pa[i], pb[i], axis) for i in range(2)]
            if isinstance(ea, (SketchCircle, SketchArc)) and isinstance(eb, (SketchCircle, SketchArc)):
                return [
                    SymmetricConstraint(cid("c_sym"), ea.center_id, eb.center_id, axis),
                    EqualConstraint(cid("c_eq"), a, b),
                ]
        raise ValueError("Symmetric needs two points (or two lines / two circles) and then the axis line")

    # -- finish ---------------------------------------------------------------------

    def build_feature(self, feature_id: str, name: str | None = None) -> SketchFeature:
        """The finished ``SketchFeature`` (a copy; the unreferenced helper origin point is dropped)."""
        sk = Sketch.from_dict(json.loads(json.dumps(self.sketch.to_dict())))
        sk.id = feature_id
        sk.name = name or self.name
        referenced: set[str] = set()
        for eid in sk.entities:
            referenced.update(sk.entity_point_ids(eid))
        for c in sk.constraints:
            referenced.update(constraint_references(c)[0])
        if ORIGIN_POINT_ID in sk.points and ORIGIN_POINT_ID not in referenced:
            del sk.points[ORIGIN_POINT_ID]
        return SketchFeature(id=feature_id, name=name or self.name, plane=self.plane, sketch=sk)

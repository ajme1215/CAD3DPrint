"""Deterministic 2D geometric and dimensional constraint solver."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import numpy as np
from scipy.optimize import least_squares

from cad_core.sketch.constraints import (
    AngleConstraint,
    CoincidentConstraint,
    ConcentricConstraint,
    DiameterConstraint,
    DimensionalConstraint,
    DistanceConstraint,
    EqualConstraint,
    FixedPointConstraint,
    HorizontalConstraint,
    HorizontalDistanceConstraint,
    ParallelConstraint,
    PerpendicularConstraint,
    PointOnCircleConstraint,
    PointOnLineConstraint,
    RadiusConstraint,
    SketchConstraint,
    TangentConstraint,
    VerticalConstraint,
    VerticalDistanceConstraint,
    LineLengthConstraint,
    constraint_from_dict,
)
from cad_core.sketch.entities import (
    SketchArc,
    SketchCircle,
    SketchEntity,
    SketchLine,
    SketchPoint,
    SketchSpline,
    entity_from_dict,
)
from cad_core.units import Angle, Length


class SolveStatus(str, Enum):
    """Constraint system solve outcome."""

    FULLY_CONSTRAINED = "fully_constrained"
    UNDER_CONSTRAINED = "under_constrained"
    OVER_CONSTRAINED = "over_constrained"
    CONFLICTING = "conflicting"


@dataclass(frozen=True, slots=True)
class SolveResult:
    """Summary returned by the deterministic 2D sketch solver."""

    status: SolveStatus
    dof: int
    max_residual_mm: float
    iterations: int
    message: str

    @property
    def is_valid(self) -> bool:
        return self.status != SolveStatus.CONFLICTING


@dataclass(frozen=True, slots=True)
class DofAnalysis:
    """Result of ``Sketch.analyze_dof``: remaining DOF and which variables can still move."""

    dof: int
    free_point_ids: frozenset[str]
    free_radius_ids: frozenset[str]
    n_variables: int
    rank: int
    n_equations: int = 0

    @property
    def fully_constrained(self) -> bool:
        return self.dof == 0

    @property
    def redundant_equations(self) -> int:
        """Equations beyond the Jacobian rank (redundant or conflicting constraints)."""
        return max(0, self.n_equations - self.rank)


@dataclass(slots=True)
class _SolverSystem:
    """Variables (point x/y pairs, then circle radii), bounds and residual function of a sketch."""

    pt_index: dict[str, int]
    rad_index: dict[str, int]
    q0: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    residuals: Callable[[np.ndarray], np.ndarray]
    n_all_free_vars: int


@dataclass
class Sketch:
    """Parametric 2D sketch container with deterministic SciPy solver."""

    id: str = "sketch"
    name: str = "Sketch"
    points: dict[str, SketchPoint] = field(default_factory=dict)
    entities: dict[str, SketchEntity] = field(default_factory=dict)
    constraints: list[SketchConstraint] = field(default_factory=list)
    last_solve: SolveResult | None = None
    _id_counter: int = 0

    def _next_id(self, prefix: str) -> str:
        self._id_counter += 1
        candidate = f"{prefix}_{self._id_counter}"
        while candidate in self.points or candidate in self.entities:
            self._id_counter += 1
            candidate = f"{prefix}_{self._id_counter}"
        return candidate

    def add_point(self, x: float, y: float, *, fixed: bool = False, point_id: str | None = None) -> SketchPoint:
        pid = point_id or self._next_id("pt")
        pt = SketchPoint(id=pid, x=float(x), y=float(y), fixed=fixed)
        self.points[pid] = pt
        return pt

    def add_line(
        self, start: str | SketchPoint, end: str | SketchPoint, *, construction: bool = False, entity_id: str | None = None
    ) -> SketchLine:
        sid = start.id if isinstance(start, SketchPoint) else start
        eid = end.id if isinstance(end, SketchPoint) else end
        lid = entity_id or self._next_id("line")
        line = SketchLine(id=lid, start_id=sid, end_id=eid, construction=construction)
        self.entities[lid] = line
        return line

    def add_circle(
        self, center: str | SketchPoint, radius: float, *, construction: bool = False, entity_id: str | None = None
    ) -> SketchCircle:
        cid = center.id if isinstance(center, SketchPoint) else center
        eid = entity_id or self._next_id("circle")
        circle = SketchCircle(id=eid, center_id=cid, radius=float(radius), construction=construction)
        self.entities[eid] = circle
        return circle

    def add_arc(
        self,
        center: str | SketchPoint,
        start: str | SketchPoint,
        end: str | SketchPoint,
        *,
        ccw: bool = True,
        construction: bool = False,
        entity_id: str | None = None,
    ) -> SketchArc:
        cid = center.id if isinstance(center, SketchPoint) else center
        sid = start.id if isinstance(start, SketchPoint) else start
        eid = end.id if isinstance(end, SketchPoint) else end
        aid = entity_id or self._next_id("arc")
        arc = SketchArc(id=aid, center_id=cid, start_id=sid, end_id=eid, ccw=ccw, construction=construction)
        self.entities[aid] = arc
        return arc

    def add_spline(
        self,
        control_points: list[str | SketchPoint],
        *,
        degree: int = 3,
        closed: bool = False,
        construction: bool = False,
        entity_id: str | None = None,
    ) -> SketchSpline:
        pids = [p.id if isinstance(p, SketchPoint) else p for p in control_points]
        sid = entity_id or self._next_id("spline")
        spline = SketchSpline(id=sid, control_point_ids=pids, degree=degree, closed=closed, construction=construction)
        self.entities[sid] = spline
        return spline

    def add_constraint(self, constraint: SketchConstraint) -> SketchConstraint:
        self.constraints.append(constraint)
        return constraint

    def add_rectangle(
        self,
        x0: float,
        y0: float,
        width: float,
        height: float,
        *,
        fix_origin: bool = True,
        width_name: str | None = None,
        height_name: str | None = None,
        construction: bool = False,
    ) -> tuple[list[SketchPoint], list[SketchLine]]:
        """Create a closed 4-line rectangle with clean non-redundant constraints."""
        p0 = self.add_point(x0, y0, fixed=fix_origin)
        p1 = self.add_point(x0 + width, y0)
        p2 = self.add_point(x0 + width, y0 + height)
        p3 = self.add_point(x0, y0 + height)

        l_bottom = self.add_line(p0, p1, construction=construction)
        l_right = self.add_line(p1, p2, construction=construction)
        l_top = self.add_line(p2, p3, construction=construction)
        l_left = self.add_line(p3, p0, construction=construction)

        self.add_constraint(HorizontalConstraint(self._next_id("c_h"), l_bottom.id))
        self.add_constraint(HorizontalConstraint(self._next_id("c_h"), l_top.id))
        self.add_constraint(VerticalConstraint(self._next_id("c_v"), l_right.id))
        self.add_constraint(VerticalConstraint(self._next_id("c_v"), l_left.id))

        self.add_constraint(
            HorizontalDistanceConstraint(
                self._next_id("c_w"), p0.id, p1.id, Length.from_mm(width), name=width_name
            )
        )
        self.add_constraint(
            VerticalDistanceConstraint(
                self._next_id("c_ht"), p0.id, p3.id, Length.from_mm(height), name=height_name
            )
        )
        return [p0, p1, p2, p3], [l_bottom, l_right, l_top, l_left]

    def get_named_dimensions(self) -> list[DimensionalConstraint]:
        """Return all dimensional constraints that carry a parameter name."""
        dims: list[DimensionalConstraint] = []
        for c in self.constraints:
            if isinstance(
                c,
                (
                    DistanceConstraint,
                    LineLengthConstraint,
                    HorizontalDistanceConstraint,
                    VerticalDistanceConstraint,
                    RadiusConstraint,
                    DiameterConstraint,
                    AngleConstraint,
                ),
            ) and c.name:
                dims.append(c)
        return dims

    def get_dimension_value(self, name_or_id: str) -> Length | Angle | None:
        for c in self.constraints:
            c_name = getattr(c, "name", None)
            if c.id == name_or_id or (c_name and c_name == name_or_id):
                if isinstance(c, (DistanceConstraint, HorizontalDistanceConstraint, VerticalDistanceConstraint)):
                    return c.distance
                if isinstance(c, LineLengthConstraint):
                    return c.length
                if isinstance(c, RadiusConstraint):
                    return c.radius
                if isinstance(c, DiameterConstraint):
                    return c.diameter
                if isinstance(c, AngleConstraint):
                    return c.angle
        return None

    def set_dimension(self, name_or_id: str, value: Length | Angle | float) -> bool:
        """Update a dimensional constraint value by name or constraint id."""
        for c in self.constraints:
            c_name = getattr(c, "name", None)
            if c.id == name_or_id or (c_name and c_name == name_or_id):
                if isinstance(c, (DistanceConstraint, HorizontalDistanceConstraint, VerticalDistanceConstraint)):
                    c.distance = value if isinstance(value, Length) else Length.from_mm(float(value))
                    return True
                if isinstance(c, LineLengthConstraint):
                    c.length = value if isinstance(value, Length) else Length.from_mm(float(value))
                    return True
                if isinstance(c, RadiusConstraint):
                    c.radius = value if isinstance(value, Length) else Length.from_mm(float(value))
                    return True
                if isinstance(c, DiameterConstraint):
                    c.diameter = value if isinstance(value, Length) else Length.from_mm(float(value))
                    return True
                if isinstance(c, AngleConstraint):
                    c.angle = value if isinstance(value, Angle) else Angle.from_degrees(float(value))
                    return True
        return False

    def _collect_active_ids(self) -> tuple[set[str], set[str]]:
        """Collect point and circle IDs referenced by constraints or arcs."""
        active_pts: set[str] = set()
        active_circles: set[str] = set()

        def _touch_entity(eid: str) -> None:
            ent = self.entities.get(eid)
            if isinstance(ent, SketchLine):
                active_pts.add(ent.start_id)
                active_pts.add(ent.end_id)
            elif isinstance(ent, SketchCircle):
                active_pts.add(ent.center_id)
                active_circles.add(ent.id)
            elif isinstance(ent, SketchArc):
                active_pts.add(ent.center_id)
                active_pts.add(ent.start_id)
                active_pts.add(ent.end_id)
            elif isinstance(ent, SketchSpline):
                active_pts.update(ent.control_point_ids)

        for ent in self.entities.values():
            if isinstance(ent, SketchArc):
                active_pts.add(ent.center_id)
                active_pts.add(ent.start_id)
                active_pts.add(ent.end_id)

        for c in self.constraints:
            if isinstance(c, CoincidentConstraint):
                active_pts.add(c.point_a_id)
                active_pts.add(c.point_b_id)
            elif isinstance(c, FixedPointConstraint):
                active_pts.add(c.point_id)
            elif isinstance(c, (HorizontalConstraint, VerticalConstraint, LineLengthConstraint)):
                _touch_entity(c.line_id)
            elif isinstance(c, (PerpendicularConstraint, ParallelConstraint, AngleConstraint)):
                _touch_entity(c.line_a_id)
                _touch_entity(c.line_b_id)
            elif isinstance(c, (TangentConstraint, EqualConstraint, ConcentricConstraint)):
                _touch_entity(c.entity_a_id)
                _touch_entity(c.entity_b_id)
            elif isinstance(c, PointOnLineConstraint):
                active_pts.add(c.point_id)
                _touch_entity(c.line_id)
            elif isinstance(c, PointOnCircleConstraint):
                active_pts.add(c.point_id)
                _touch_entity(c.circle_or_arc_id)
            elif isinstance(c, (DistanceConstraint, HorizontalDistanceConstraint, VerticalDistanceConstraint)):
                active_pts.add(c.point_a_id)
                active_pts.add(c.point_b_id)
            elif isinstance(c, (RadiusConstraint, DiameterConstraint)):
                _touch_entity(c.entity_id)

        return active_pts, active_circles

    def _build_system(self, *, active_only: bool = True) -> _SolverSystem:
        """Assemble the solver's variable vector, bounds and residual function.

        With ``active_only`` (the solver's default) only points / circle radii referenced by a constraint or
        an arc are variables (active-variable pruning); ``analyze_dof`` passes False to see every free
        variable.
        """
        all_free_pts = sorted(pid for pid, pt in self.points.items() if not pt.fixed)
        all_free_circles = sorted(
            eid for eid, ent in self.entities.items() if isinstance(ent, SketchCircle)
        )
        n_all_free_vars = 2 * len(all_free_pts) + len(all_free_circles)

        active_pt_ids, active_circle_ids = self._collect_active_ids()
        free_pt_ids = [pid for pid in all_free_pts if not active_only or pid in active_pt_ids]
        free_circle_ids = [cid for cid in all_free_circles if not active_only or cid in active_circle_ids]

        pt_index: dict[str, int] = {}
        x0_list: list[float] = []
        lb_list: list[float] = []
        ub_list: list[float] = []

        for pid in free_pt_ids:
            pt = self.points[pid]
            pt_index[pid] = len(x0_list)
            x0_list.extend([pt.x, pt.y])
            lb_list.extend([-np.inf, -np.inf])
            ub_list.extend([np.inf, np.inf])

        rad_index: dict[str, int] = {}
        for cid in free_circle_ids:
            circle = self.entities[cid]
            assert isinstance(circle, SketchCircle)
            rad_index[cid] = len(x0_list)
            x0_list.append(max(circle.radius, 1e-3))
            lb_list.append(1e-4)
            ub_list.append(np.inf)

        # Precompute branch choice for circle-circle tangency based on initial guess
        tangent_cc_external: dict[str, bool] = {}
        for c in self.constraints:
            if isinstance(c, TangentConstraint):
                ea = self.entities.get(c.entity_a_id)
                eb = self.entities.get(c.entity_b_id)
                if isinstance(ea, (SketchCircle, SketchArc)) and isinstance(eb, (SketchCircle, SketchArc)):
                    ca = self.points[ea.center_id]
                    cb = self.points[eb.center_id]
                    ra = ea.radius if isinstance(ea, SketchCircle) else math.hypot(
                        self.points[ea.start_id].x - ca.x, self.points[ea.start_id].y - ca.y
                    )
                    rb = eb.radius if isinstance(eb, SketchCircle) else math.hypot(
                        self.points[eb.start_id].x - cb.x, self.points[eb.start_id].y - cb.y
                    )
                    dist = math.hypot(cb.x - ca.x, cb.y - ca.y)
                    tangent_cc_external[c.id] = abs(dist - (ra + rb)) <= abs(dist - abs(ra - rb))

        def get_pt(pid: str, q: np.ndarray) -> tuple[float, float]:
            if pid in pt_index:
                i = pt_index[pid]
                return float(q[i]), float(q[i + 1])
            pt = self.points[pid]
            return pt.x, pt.y

        def get_radius(ent: SketchCircle | SketchArc, q: np.ndarray) -> float:
            if isinstance(ent, SketchCircle):
                if ent.id in rad_index:
                    return float(q[rad_index[ent.id]])
                return ent.radius
            cx, cy = get_pt(ent.center_id, q)
            sx, sy = get_pt(ent.start_id, q)
            return math.hypot(sx - cx, sy - cy)

        def residuals(q: np.ndarray) -> np.ndarray:
            res: list[float] = []

            # Implicit arc constraint: start and end lie on equal radius from center
            for ent in self.entities.values():
                if isinstance(ent, SketchArc):
                    cx, cy = get_pt(ent.center_id, q)
                    sx, sy = get_pt(ent.start_id, q)
                    ex, ey = get_pt(ent.end_id, q)
                    res.append(math.hypot(sx - cx, sy - cy) - math.hypot(ex - cx, ey - cy))

            for c in self.constraints:
                if isinstance(c, CoincidentConstraint):
                    ax, ay = get_pt(c.point_a_id, q)
                    bx, by = get_pt(c.point_b_id, q)
                    res.extend([ax - bx, ay - by])

                elif isinstance(c, FixedPointConstraint):
                    px, py = get_pt(c.point_id, q)
                    res.extend([px - c.x, py - c.y])

                elif isinstance(c, HorizontalConstraint):
                    line = self.entities[c.line_id]
                    assert isinstance(line, SketchLine)
                    _, y1 = get_pt(line.start_id, q)
                    _, y2 = get_pt(line.end_id, q)
                    res.append(y2 - y1)

                elif isinstance(c, VerticalConstraint):
                    line = self.entities[c.line_id]
                    assert isinstance(line, SketchLine)
                    x1, _ = get_pt(line.start_id, q)
                    x2, _ = get_pt(line.end_id, q)
                    res.append(x2 - x1)

                elif isinstance(c, PerpendicularConstraint):
                    la = self.entities[c.line_a_id]
                    lb = self.entities[c.line_b_id]
                    assert isinstance(la, SketchLine) and isinstance(lb, SketchLine)
                    ax1, ay1 = get_pt(la.start_id, q)
                    ax2, ay2 = get_pt(la.end_id, q)
                    bx1, by1 = get_pt(lb.start_id, q)
                    bx2, by2 = get_pt(lb.end_id, q)
                    dax, day = ax2 - ax1, ay2 - ay1
                    dbx, dby = bx2 - bx1, by2 - by1
                    la_len = max(math.hypot(dax, day), 1e-6)
                    lb_len = max(math.hypot(dbx, dby), 1e-6)
                    res.append(10.0 * (dax * dbx + day * dby) / (la_len * lb_len))

                elif isinstance(c, ParallelConstraint):
                    la = self.entities[c.line_a_id]
                    lb = self.entities[c.line_b_id]
                    assert isinstance(la, SketchLine) and isinstance(lb, SketchLine)
                    ax1, ay1 = get_pt(la.start_id, q)
                    ax2, ay2 = get_pt(la.end_id, q)
                    bx1, by1 = get_pt(lb.start_id, q)
                    bx2, by2 = get_pt(lb.end_id, q)
                    dax, day = ax2 - ax1, ay2 - ay1
                    dbx, dby = bx2 - bx1, by2 - by1
                    la_len = max(math.hypot(dax, day), 1e-6)
                    lb_len = max(math.hypot(dbx, dby), 1e-6)
                    res.append(10.0 * (dax * dby - day * dbx) / (la_len * lb_len))

                elif isinstance(c, TangentConstraint):
                    ea = self.entities[c.entity_a_id]
                    eb = self.entities[c.entity_b_id]
                    if isinstance(ea, SketchLine) and isinstance(eb, (SketchCircle, SketchArc)):
                        line, circ = ea, eb
                        x1, y1 = get_pt(line.start_id, q)
                        x2, y2 = get_pt(line.end_id, q)
                        cx, cy = get_pt(circ.center_id, q)
                        r = get_radius(circ, q)
                        dx, dy = x2 - x1, y2 - y1
                        llen = max(math.hypot(dx, dy), 1e-6)
                        dist = abs(dx * (cy - y1) - dy * (cx - x1)) / llen
                        res.append(dist - r)
                    elif isinstance(eb, SketchLine) and isinstance(ea, (SketchCircle, SketchArc)):
                        line, circ = eb, ea
                        x1, y1 = get_pt(line.start_id, q)
                        x2, y2 = get_pt(line.end_id, q)
                        cx, cy = get_pt(circ.center_id, q)
                        r = get_radius(circ, q)
                        dx, dy = x2 - x1, y2 - y1
                        llen = max(math.hypot(dx, dy), 1e-6)
                        dist = abs(dx * (cy - y1) - dy * (cx - x1)) / llen
                        res.append(dist - r)
                    elif isinstance(ea, (SketchCircle, SketchArc)) and isinstance(eb, (SketchCircle, SketchArc)):
                        cax, cay = get_pt(ea.center_id, q)
                        cbx, cby = get_pt(eb.center_id, q)
                        ra = get_radius(ea, q)
                        rb = get_radius(eb, q)
                        dist = math.hypot(cbx - cax, cby - cay)
                        target = (ra + rb) if tangent_cc_external.get(c.id, True) else abs(ra - rb)
                        res.append(dist - target)

                elif isinstance(c, EqualConstraint):
                    ea = self.entities[c.entity_a_id]
                    eb = self.entities[c.entity_b_id]
                    if isinstance(ea, SketchLine) and isinstance(eb, SketchLine):
                        ax1, ay1 = get_pt(ea.start_id, q)
                        ax2, ay2 = get_pt(ea.end_id, q)
                        bx1, by1 = get_pt(eb.start_id, q)
                        bx2, by2 = get_pt(eb.end_id, q)
                        res.append(math.hypot(ax2 - ax1, ay2 - ay1) - math.hypot(bx2 - bx1, by2 - by1))
                    elif isinstance(ea, (SketchCircle, SketchArc)) and isinstance(eb, (SketchCircle, SketchArc)):
                        res.append(get_radius(ea, q) - get_radius(eb, q))

                elif isinstance(c, ConcentricConstraint):
                    ea = self.entities[c.entity_a_id]
                    eb = self.entities[c.entity_b_id]
                    assert isinstance(ea, (SketchCircle, SketchArc)) and isinstance(eb, (SketchCircle, SketchArc))
                    cax, cay = get_pt(ea.center_id, q)
                    cbx, cby = get_pt(eb.center_id, q)
                    res.extend([cax - cbx, cay - cby])

                elif isinstance(c, PointOnLineConstraint):
                    px, py = get_pt(c.point_id, q)
                    line = self.entities[c.line_id]
                    assert isinstance(line, SketchLine)
                    x1, y1 = get_pt(line.start_id, q)
                    x2, y2 = get_pt(line.end_id, q)
                    dx, dy = x2 - x1, y2 - y1
                    llen = max(math.hypot(dx, dy), 1e-6)
                    res.append((dx * (py - y1) - dy * (px - x1)) / llen)

                elif isinstance(c, PointOnCircleConstraint):
                    px, py = get_pt(c.point_id, q)
                    circ = self.entities[c.circle_or_arc_id]
                    assert isinstance(circ, (SketchCircle, SketchArc))
                    cx, cy = get_pt(circ.center_id, q)
                    r = get_radius(circ, q)
                    res.append(math.hypot(px - cx, py - cy) - r)

                elif isinstance(c, DistanceConstraint):
                    ax, ay = get_pt(c.point_a_id, q)
                    bx, by = get_pt(c.point_b_id, q)
                    res.append(math.hypot(bx - ax, by - ay) - c.distance.mm)

                elif isinstance(c, LineLengthConstraint):
                    line = self.entities[c.line_id]
                    assert isinstance(line, SketchLine)
                    x1, y1 = get_pt(line.start_id, q)
                    x2, y2 = get_pt(line.end_id, q)
                    res.append(math.hypot(x2 - x1, y2 - y1) - c.length.mm)

                elif isinstance(c, HorizontalDistanceConstraint):
                    ax, _ = get_pt(c.point_a_id, q)
                    bx, _ = get_pt(c.point_b_id, q)
                    res.append((bx - ax) - c.distance.mm)

                elif isinstance(c, VerticalDistanceConstraint):
                    _, ay = get_pt(c.point_a_id, q)
                    _, by = get_pt(c.point_b_id, q)
                    res.append((by - ay) - c.distance.mm)

                elif isinstance(c, RadiusConstraint):
                    ent = self.entities[c.entity_id]
                    assert isinstance(ent, (SketchCircle, SketchArc))
                    res.append(get_radius(ent, q) - c.radius.mm)

                elif isinstance(c, DiameterConstraint):
                    ent = self.entities[c.entity_id]
                    assert isinstance(ent, (SketchCircle, SketchArc))
                    res.append(2.0 * get_radius(ent, q) - c.diameter.mm)

                elif isinstance(c, AngleConstraint):
                    la = self.entities[c.line_a_id]
                    lb = self.entities[c.line_b_id]
                    assert isinstance(la, SketchLine) and isinstance(lb, SketchLine)
                    ax1, ay1 = get_pt(la.start_id, q)
                    ax2, ay2 = get_pt(la.end_id, q)
                    bx1, by1 = get_pt(lb.start_id, q)
                    bx2, by2 = get_pt(lb.end_id, q)
                    dax, day = ax2 - ax1, ay2 - ay1
                    dbx, dby = bx2 - bx1, by2 - by1
                    la_len = max(math.hypot(dax, day), 1e-6)
                    lb_len = max(math.hypot(dbx, dby), 1e-6)
                    ux, uy = dax / la_len, day / la_len
                    vx, vy = dbx / lb_len, dby / lb_len
                    dot = max(-1.0, min(1.0, ux * vx + uy * vy))
                    cross = abs(ux * vy - uy * vx)
                    theta = math.atan2(cross, dot)
                    res.append(10.0 * (theta - c.angle.radians))

            return np.asarray(res, dtype=np.float64)

        return _SolverSystem(
            pt_index=pt_index,
            rad_index=rad_index,
            q0=np.asarray(x0_list, dtype=np.float64),
            lb=np.asarray(lb_list, dtype=np.float64),
            ub=np.asarray(ub_list, dtype=np.float64),
            residuals=residuals,
            n_all_free_vars=n_all_free_vars,
        )

    def solve(self, *, max_nfev: int = 300, fallback_on_diverge: bool = True) -> SolveResult:
        """Solve the 2D constraint system deterministically via SciPy least_squares."""
        system = self._build_system()
        pt_index, rad_index = system.pt_index, system.rad_index
        residuals = system.residuals
        n_all_free_vars = system.n_all_free_vars

        q0 = system.q0.copy()
        n_vars = len(q0)

        if n_vars == 0:
            r0 = residuals(q0)
            max_res = float(np.max(np.abs(r0))) if r0.size else 0.0
            if max_res > 1e-4:
                status = SolveStatus.CONFLICTING
                msg = f"Conflicting constraints (max residual {max_res:.4g} mm)"
            elif n_all_free_vars > 0:
                status = SolveStatus.UNDER_CONSTRAINED
                msg = f"Under-constrained ({n_all_free_vars} DOF remaining)"
            else:
                status = SolveStatus.FULLY_CONSTRAINED
                msg = "Fully constrained (0 DOF)"
            result = SolveResult(
                status=status,
                dof=n_all_free_vars,
                max_residual_mm=max_res,
                iterations=0,
                message=msg,
            )
            self.last_solve = result
            return result

        r_init = residuals(q0)
        if r_init.size == 0:
            result = SolveResult(
                status=SolveStatus.UNDER_CONSTRAINED,
                dof=n_all_free_vars,
                max_residual_mm=0.0,
                iterations=0,
                message=f"No constraints ({n_all_free_vars} DOF)",
            )
            self.last_solve = result
            return result

        max_res_init = float(np.max(np.abs(r_init)))
        if max_res_init <= 1e-9:
            # Already satisfied: compute rank cheaply without running optimizer iterations
            if n_vars <= 60:
                eps = 1e-7
                jac = np.zeros((r_init.size, n_vars), dtype=np.float64)
                for j in range(n_vars):
                    qp = q0.copy()
                    qp[j] += eps
                    jac[:, j] = (residuals(qp) - r_init) / eps
                s = np.linalg.svd(jac, compute_uv=False)
                tol = 1e-7 * max(float(s[0]), 1.0) if s.size > 0 else 1e-7
                rank = int(np.sum(s > tol))
            else:
                rank = min(n_vars, int(r_init.size))
            dof = (n_all_free_vars - n_vars) + max(0, n_vars - rank)
            n_eqs = int(r_init.size)
            if dof > 0:
                status = SolveStatus.UNDER_CONSTRAINED
                msg = f"Under-constrained ({dof} DOF remaining)"
            elif n_eqs > rank:
                status = SolveStatus.OVER_CONSTRAINED
                msg = f"Over-constrained (0 DOF, {n_eqs - rank} redundant equation(s))"
            else:
                status = SolveStatus.FULLY_CONSTRAINED
                msg = "Fully constrained (0 DOF)"
            result = SolveResult(
                status=status,
                dof=dof,
                max_residual_mm=max_res_init,
                iterations=0,
                message=msg,
            )
            self.last_solve = result
            return result

        effective_nfev = max(1, int(max_nfev))
        ls_res = least_squares(
            residuals,
            q0,
            bounds=(system.lb, system.ub),
            method="trf",
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=effective_nfev,
        )

        q_sol = ls_res.x
        r_final = residuals(q_sol)
        max_res = float(np.max(np.abs(r_final))) if r_final.size else 0.0

        # Restore pre-solve coordinates if solver diverged
        if fallback_on_diverge and max_res > max_res_init + 1e-6:
            q_sol = q0
            max_res = max_res_init

        # Write solved (or restored) values back to sketch points and circles
        for pid, idx in pt_index.items():
            self.points[pid].x = float(q_sol[idx])
            self.points[pid].y = float(q_sol[idx + 1])
        for cid, idx in rad_index.items():
            circle = self.entities[cid]
            assert isinstance(circle, SketchCircle)
            circle.radius = float(q_sol[idx])

        # Exact DOF via Jacobian singular values
        jac = ls_res.jac
        if jac.size > 0:
            s = np.linalg.svd(jac, compute_uv=False)
            tol = 1e-7 * max(float(s[0]), 1.0) if s.size > 0 else 1e-7
            rank = int(np.sum(s > tol))
        else:
            rank = 0
        dof = (n_all_free_vars - n_vars) + max(0, n_vars - rank)
        n_eqs = int(r_final.size)

        if max_res > 1e-4:
            status = SolveStatus.CONFLICTING
            msg = f"Conflicting constraints (max residual {max_res:.4g} mm)"
        elif dof > 0:
            status = SolveStatus.UNDER_CONSTRAINED
            msg = f"Under-constrained ({dof} DOF remaining)"
        elif n_eqs > rank:
            status = SolveStatus.OVER_CONSTRAINED
            msg = f"Over-constrained (0 DOF, {n_eqs - rank} redundant equation(s))"
        else:
            status = SolveStatus.FULLY_CONSTRAINED
            msg = "Fully constrained (0 DOF)"

        result = SolveResult(
            status=status,
            dof=dof,
            max_residual_mm=max_res,
            iterations=int(ls_res.nfev),
            message=msg,
        )
        self.last_solve = result
        return result

    def analyze_dof(self, *, tol: float = 1e-6) -> DofAnalysis:
        """Per-variable degree-of-freedom analysis at the current (solved) geometry.

        Builds the Jacobian of every constraint residual with respect to *every* free variable (point
        x/y and circle radii, no active-variable pruning) by central differences, and takes its null
        space via SVD. A variable is still free when it has a component in the null space: it can move
        (to first order) without violating any constraint. ``dof`` = variables - rank, which matches
        ``solve()``'s DOF. Points marked ``fixed`` are not variables and count as constrained.
        Does not modify the sketch.
        """
        system = self._build_system(active_only=False)
        n_vars = int(system.q0.size)
        if n_vars == 0:
            return DofAnalysis(
                dof=0, free_point_ids=frozenset(), free_radius_ids=frozenset(), n_variables=0, rank=0, n_equations=0
            )
        q0 = system.q0
        r0 = system.residuals(q0)
        if r0.size == 0:
            free_vars = np.ones(n_vars, dtype=bool)
            rank = 0
        else:
            eps = 1e-6
            jac = np.zeros((r0.size, n_vars), dtype=np.float64)
            for j in range(n_vars):
                qp = q0.copy()
                qm = q0.copy()
                qp[j] += eps
                qm[j] -= eps
                jac[:, j] = (system.residuals(qp) - system.residuals(qm)) / (2.0 * eps)
            _, s_vals, vt = np.linalg.svd(jac, full_matrices=True)
            s_tol = 1e-7 * max(float(s_vals[0]) if s_vals.size else 1.0, 1.0)
            rank = int(np.sum(s_vals > s_tol))
            null_basis = vt[rank:, :]  # rows span the null space
            if null_basis.shape[0] == 0:
                free_vars = np.zeros(n_vars, dtype=bool)
            else:
                free_vars = np.linalg.norm(null_basis, axis=0) > tol
        free_pts = {pid for pid, idx in system.pt_index.items() if free_vars[idx] or free_vars[idx + 1]}
        free_rad = {cid for cid, idx in system.rad_index.items() if free_vars[idx]}
        return DofAnalysis(
            dof=n_vars - rank,
            free_point_ids=frozenset(free_pts),
            free_radius_ids=frozenset(free_rad),
            n_variables=n_vars,
            rank=rank,
            n_equations=int(r0.size),
        )

    def entity_point_ids(self, entity_id: str) -> list[str]:
        """Sketch point IDs an entity is defined by (endpoints, center, spline control points)."""
        ent = self.entities[entity_id]
        if isinstance(ent, SketchLine):
            return [ent.start_id, ent.end_id]
        if isinstance(ent, SketchCircle):
            return [ent.center_id]
        if isinstance(ent, SketchArc):
            return [ent.center_id, ent.start_id, ent.end_id]
        return list(ent.control_point_ids)

    def fully_constrained_entity_ids(self, analysis: DofAnalysis | None = None) -> set[str]:
        """Entities whose every defining point (and radius, for circles) is fixed by the constraints."""
        dof = analysis if analysis is not None else self.analyze_dof()
        out: set[str] = set()
        for eid, ent in self.entities.items():
            if any(pid in dof.free_point_ids for pid in self.entity_point_ids(eid)):
                continue
            if isinstance(ent, SketchCircle) and eid in dof.free_radius_ids:
                continue
            out.add(eid)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "points": [p.to_dict() for p in self.points.values()],
            "entities": [e.to_dict() for e in self.entities.values()],
            "constraints": [c.to_dict() for c in self.constraints],
            "_id_counter": self._id_counter,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Sketch:
        sk = cls(
            id=data.get("id", "sketch"),
            name=data.get("name", "Sketch"),
            _id_counter=int(data.get("_id_counter", 0)),
        )
        for pdata in data.get("points", []):
            p = SketchPoint.from_dict(pdata)
            sk.points[p.id] = p
        for edata in data.get("entities", []):
            e = entity_from_dict(edata)
            sk.entities[e.id] = e
        for cdata in data.get("constraints", []):
            sk.constraints.append(constraint_from_dict(cdata))
        return sk

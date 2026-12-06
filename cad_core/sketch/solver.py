"""Deterministic 2D geometric and dimensional constraint solver."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable

import numpy as np
from numpy.linalg import LinAlgError
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg import lstsq as scipy_lstsq
from scipy.optimize import least_squares

from cad_core.sketch.constraints import (
    DIMENSIONAL_TYPES,
    AngleConstraint,
    CoincidentConstraint,
    ConcentricConstraint,
    DiameterConstraint,
    DimensionalConstraint,
    DirectionAngleConstraint,
    DistanceConstraint,
    EqualConstraint,
    FixedPointConstraint,
    FixedRadiusConstraint,
    HorizontalConstraint,
    HorizontalDistanceConstraint,
    HorizontalPointsConstraint,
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
    LineLengthConstraint,
    constraint_from_dict,
)
from cad_core.sketch.entities import (
    SketchArc,
    SketchCircle,
    SketchEllipse,
    SketchEntity,
    SketchLine,
    SketchPoint,
    SketchSpline,
    entity_from_dict,
)
from cad_core.sketch.equations import IMPLICIT_PREFIX, CompiledEquations, compile_equations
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
    """Variables (point x/y pairs, then circle radii), bounds, residual function and exact Jacobian of a sketch."""

    pt_index: dict[str, int]
    rad_index: dict[str, int]
    q0: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    residuals: Callable[[np.ndarray], np.ndarray]
    n_all_free_vars: int
    equations: CompiledEquations | None = None

    def evaluate(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(residuals, analytic Jacobian) at ``q``."""
        assert self.equations is not None
        return self.equations.evaluate(q)

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        assert self.equations is not None
        return self.equations.jacobian(q)


@dataclass(frozen=True, slots=True)
class ConstraintDiagnosis:
    """Result of ``Sketch.diagnose``: which constraints conflict or are redundant (ids in sketch order)."""

    kind: str  # "ok" | "conflict" | "redundant"
    constraint_ids: tuple[str, ...] = ()
    implicit_owners: tuple[str, ...] = ()  # "~arc:<id>" / "~ellipse:<id>" entity equations involved
    max_residual_mm: float = 0.0
    minimal: bool = False  # True when ``Sketch.minimize_diagnosis`` reduced the set to a minimal core

    @property
    def ok(self) -> bool:
        return self.kind == "ok"


def _min_norm_step(jac: np.ndarray, r: np.ndarray, w_inv: np.ndarray | None) -> np.ndarray:
    """Minimum (weighted) norm solution dq of J dq = -r: dq = -D J^T (J D J^T + mu I)^-1 r, D = W^-1.

    The small Tikhonov term mu (relative 1e-12) keeps rank-deficient (redundant) systems factorizable; its
    bias is far below the Newton tolerance and is removed by the next iteration. Falls back to an exact
    QR-based least-squares solve (LAPACK gelsy) if the Cholesky factorization fails. The normal-equations
    form is ~4x faster than an SVD-based ``lstsq`` on typical sketch systems (measured on 210 x 240).
    """
    jd = jac if w_inv is None else jac * w_inv
    a = jd @ jac.T
    diag = a.diagonal()
    mu = 1e-12 * max(float(diag.max()) if diag.size else 1.0, 1.0)
    a[np.diag_indices_from(a)] += mu
    try:
        factor = cho_factor(a, check_finite=False)
        y = cho_solve(factor, r, check_finite=False)
        step = -(jd.T @ y)
        if np.all(np.isfinite(step)):
            return step
    except LinAlgError:
        pass
    if w_inv is None:
        return -scipy_lstsq(jac, r, lapack_driver="gelsy", check_finite=False)[0]
    sw = np.sqrt(w_inv)
    return -sw * scipy_lstsq(jac * sw, r, lapack_driver="gelsy", check_finite=False)[0]


def newton_project(
    evaluate: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    q0: np.ndarray,
    *,
    residuals: Callable[[np.ndarray], np.ndarray] | None = None,
    lb: np.ndarray | None = None,
    ub: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    max_iter: int = 25,
    tol: float = 1e-10,
) -> tuple[np.ndarray, bool, int, float]:
    """Project ``q0`` onto the constraint set r(q) = 0 with damped minimum-norm Newton steps.

    Each step is the minimum (weighted) norm solution of J dq = -r, so variables the constraints do not
    need to change stay where they are; with ``weights`` (per variable, > 0) heavily weighted variables move
    least -- the drag solver uses that to keep the dragged geometry under the cursor. A weight of ``inf``
    locks a variable completely. Steps are halved (up to 5 times) until the residual norm decreases, then
    clipped to the bounds; the line search uses ``residuals`` (cheaper, no Jacobian) when given.

    Returns (q, converged, iterations, max |r|). ``converged`` means max |r| <= ``tol`` (mm); otherwise the
    best iterate is returned and the caller decides what to do (the solver falls back to least_squares,
    the drag solver keeps the previous frame).
    """
    q = np.array(q0, dtype=np.float64, copy=True)
    r, jac = evaluate(q)
    if r.size == 0:
        return q, True, 0, 0.0
    res_fn = residuals if residuals is not None else (lambda x: evaluate(x)[0])
    max_res = float(np.max(np.abs(r)))
    w_inv = None if weights is None else 1.0 / np.asarray(weights, dtype=np.float64)
    for it in range(max_iter):
        if max_res <= tol:
            return q, True, it, max_res
        step = _min_norm_step(jac, r, w_inv)
        norm0 = float(r @ r)
        alpha = 1.0
        accepted = False
        for _ in range(6):
            q_new = q + alpha * step
            if lb is not None and ub is not None:
                q_new = np.clip(q_new, lb, ub)
            r_new = res_fn(q_new)
            if float(r_new @ r_new) < norm0:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return q, False, it + 1, max_res
        q = q_new
        r, jac = evaluate(q)
        max_res = float(np.max(np.abs(r)))
    return q, max_res <= tol, max_iter, max_res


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
            if isinstance(c, DIMENSIONAL_TYPES) and c.name:
                dims.append(c)
        return dims

    def get_dimension_value(self, name_or_id: str) -> Length | Angle | None:
        for c in self.constraints:
            c_name = getattr(c, "name", None)
            if c.id == name_or_id or (c_name and c_name == name_or_id):
                if isinstance(
                    c,
                    (
                        DistanceConstraint,
                        HorizontalDistanceConstraint,
                        VerticalDistanceConstraint,
                        PointLineDistanceConstraint,
                        OffsetConstraint,
                    ),
                ):
                    return c.distance
                if isinstance(c, LineLengthConstraint):
                    return c.length
                if isinstance(c, RadiusConstraint):
                    return c.radius
                if isinstance(c, DiameterConstraint):
                    return c.diameter
                if isinstance(c, (AngleConstraint, DirectionAngleConstraint)):
                    return c.angle
        return None

    def set_dimension(self, name_or_id: str, value: Length | Angle | float) -> bool:
        """Update a dimensional constraint value by name or constraint id."""
        for c in self.constraints:
            c_name = getattr(c, "name", None)
            if c.id == name_or_id or (c_name and c_name == name_or_id):
                if isinstance(
                    c,
                    (
                        DistanceConstraint,
                        HorizontalDistanceConstraint,
                        VerticalDistanceConstraint,
                        PointLineDistanceConstraint,
                        OffsetConstraint,
                    ),
                ):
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
                if isinstance(c, (AngleConstraint, DirectionAngleConstraint)):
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
            elif isinstance(ent, SketchEllipse):
                active_pts.update((ent.center_id, ent.major_id, ent.minor_id))

        for ent in self.entities.values():
            if isinstance(ent, SketchArc):
                active_pts.add(ent.center_id)
                active_pts.add(ent.start_id)
                active_pts.add(ent.end_id)
            elif isinstance(ent, SketchEllipse):
                # Implicit perpendicular-axes equation, like an arc's equal radii
                active_pts.update((ent.center_id, ent.major_id, ent.minor_id))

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
            elif isinstance(c, (RadiusConstraint, DiameterConstraint, FixedRadiusConstraint)):
                _touch_entity(c.entity_id)
            elif isinstance(c, (HorizontalPointsConstraint, VerticalPointsConstraint)):
                active_pts.add(c.point_a_id)
                active_pts.add(c.point_b_id)
            elif isinstance(c, (MidpointConstraint, PointLineDistanceConstraint)):
                active_pts.add(c.point_id)
                _touch_entity(c.line_id)
            elif isinstance(c, SymmetricConstraint):
                active_pts.add(c.point_a_id)
                active_pts.add(c.point_b_id)
                _touch_entity(c.line_id)
            elif isinstance(c, DirectionAngleConstraint):
                _touch_entity(c.line_id)
            elif isinstance(c, OffsetConstraint):
                for src_id, off_id in c.pairs:
                    _touch_entity(src_id)
                    _touch_entity(off_id)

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

        # Residuals + exact Jacobian (cad_core.sketch.equations). The circle-circle tangency branch
        # (external / internal) is still chosen from the current geometry at build time.
        n_vars = len(x0_list)
        equations = compile_equations(self, pt_index, rad_index, n_vars)

        return _SolverSystem(
            pt_index=pt_index,
            rad_index=rad_index,
            q0=np.asarray(x0_list, dtype=np.float64),
            lb=np.asarray(lb_list, dtype=np.float64),
            ub=np.asarray(ub_list, dtype=np.float64),
            residuals=equations.residuals,
            n_all_free_vars=n_all_free_vars,
            equations=equations,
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
            # (exact Jacobian, so this is affordable for any sketch size)
            jac = system.jacobian(q0)
            s = np.linalg.svd(jac, compute_uv=False)
            tol = 1e-7 * max(float(s[0]), 1.0) if s.size > 0 else 1e-7
            rank = int(np.sum(s > tol))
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
        # Fast path: damped minimum-norm Newton (converges in a few steps and moves the geometry as little
        # as possible). SciPy's "trf" crawls on rank-deficient (under-constrained) systems -- ~40 function
        # evaluations for a single nudged point -- so it is kept as the robust fallback for systems the
        # Newton iteration cannot satisfy (conflicts, far-off starting points).
        q_newton, converged, n_newton, _ = newton_project(
            system.evaluate, q0, residuals=residuals, lb=system.lb, ub=system.ub, max_iter=min(25, effective_nfev)
        )
        if converged:
            q_sol = q_newton
            nfev = n_newton
        else:
            ls_res = least_squares(
                residuals,
                q0,
                jac=lambda q: system.jacobian(q),
                bounds=(system.lb, system.ub),
                method="trf",
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
                max_nfev=effective_nfev,
            )
            q_sol = ls_res.x
            nfev = n_newton + int(ls_res.nfev)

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

        # Exact DOF via Jacobian singular values (at the written-back solution)
        jac = system.jacobian(q_sol)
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
            iterations=int(nfev),
            message=msg,
        )
        self.last_solve = result
        return result

    def analyze_dof(self, *, tol: float = 1e-6) -> DofAnalysis:
        """Per-variable degree-of-freedom analysis at the current (solved) geometry.

        Builds the Jacobian of every constraint residual with respect to *every* free variable (point
        x/y and circle radii, no active-variable pruning) from the exact derivatives, and takes its null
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
            jac = system.jacobian(q0)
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
        if isinstance(ent, SketchEllipse):
            return [ent.center_id, ent.major_id, ent.minor_id]
        return list(ent.control_point_ids)

    def diagnose(self, focus_ids: Iterable[str] | None = None, *, conflict_tol_mm: float = 1e-4) -> ConstraintDiagnosis:
        """Name the constraints behind a conflict or a redundancy, at the current geometry.

        Works on the exact Jacobian J and residuals r of the active system. Rows that are linearly
        dependent on other rows span J's *left null space* (U[:, rank:] of the SVD).

        * **Conflict** (max |r| > ``conflict_tol_mm``, e.g. after a failed solve that left the least-squares
          compromise in place): at a least-squares optimum r itself lies in the left null space, so the rows
          carrying r's component there are the ones fighting each other. If the geometry is not at an
          optimum (the solver fell back to the pre-solve state) the rows with non-zero residuals are used.
        * **Redundancy** (r ~ 0 but rank-deficient rows): the rows that take part in a dependency. With
          ``focus_ids`` only the dependencies involving those constraints are reported (e.g. "this new
          dimension duplicates ... "); without, every dependent row.

        Returns constraint ids in sketch order; implicit entity equations are reported separately.
        """
        system = self._build_system()
        q = system.q0
        if system.equations is None or system.equations.n_rows == 0:
            return ConstraintDiagnosis("ok")
        r, jac = system.evaluate(q)
        owners = system.equations.row_owner
        max_res = float(np.max(np.abs(r))) if r.size else 0.0
        if jac.shape[1] == 0:
            left_null = np.eye(r.size)
        else:
            u, s_vals, _ = np.linalg.svd(jac, full_matrices=True)
            s_tol = 1e-7 * max(float(s_vals[0]) if s_vals.size else 1.0, 1.0)
            rank = int(np.sum(s_vals > s_tol))
            left_null = u[:, rank:]

        involved_rows: set[int] = set()
        if max_res > conflict_tol_mm:
            kind = "conflict"
            w = left_null @ (left_null.T @ r) if left_null.shape[1] else np.zeros_like(r)
            if float(np.linalg.norm(w)) < 0.5 * float(np.linalg.norm(r)):
                w = r  # not at a least-squares optimum: fall back to the residuals themselves
            w_max = float(np.max(np.abs(w)))
            involved_rows = {i for i in range(r.size) if abs(w[i]) > 1e-3 * w_max}
        elif left_null.shape[1] > 0:
            kind = "redundant"
            if focus_ids is not None:
                focus = set(focus_ids)
                focus_rows = [i for i, o in enumerate(owners) if o in focus]
                if focus_rows:
                    # Project the focus rows' unit vectors onto the left null space: rows that share a
                    # dependency with the focus constraints get non-zero weight.
                    v = left_null @ left_null[focus_rows, :].T
                    col_max = np.max(np.abs(v), axis=0)
                    for j in range(v.shape[1]):
                        if col_max[j] > 1e-6:
                            involved_rows.update(int(i) for i in np.nonzero(np.abs(v[:, j]) > 1e-3 * col_max[j])[0])
            else:
                norms = np.linalg.norm(left_null, axis=1)
                involved_rows = {i for i in range(r.size) if norms[i] > 1e-6}
            if not involved_rows:
                return ConstraintDiagnosis("ok", max_residual_mm=max_res)
        else:
            return ConstraintDiagnosis("ok", max_residual_mm=max_res)

        involved_owners = {owners[i] for i in involved_rows}
        ids = tuple(c.id for c in self.constraints if c.id in involved_owners)
        implicit = tuple(sorted(o for o in involved_owners if o.startswith(IMPLICIT_PREFIX)))
        return ConstraintDiagnosis(kind, ids, implicit, max_res)

    def _connected_constraint_ids(self, system: _SolverSystem, seed_ids: set[str]) -> list[str]:
        """Constraint ids (sketch order) connected to ``seed_ids`` through shared variables."""
        eqs = system.equations
        if eqs is None or eqs.n_rows == 0:
            return [c.id for c in self.constraints if c.id in seed_ids]
        _, jac = eqs.evaluate(system.q0)
        nz = jac != 0.0
        owners = eqs.row_owner
        rows = [i for i, o in enumerate(owners) if o in seed_ids]
        seen_rows: set[int] = set(rows)
        cols: set[int] = set()
        while rows:
            new_cols = set(np.nonzero(nz[rows, :].any(axis=0))[0].tolist()) - cols
            if not new_cols:
                break
            cols |= new_cols
            nxt = set(np.nonzero(nz[:, sorted(new_cols)].any(axis=1))[0].tolist()) - seen_rows
            seen_rows |= nxt
            rows = sorted(nxt)
        keep = {owners[i] for i in seen_rows} | seed_ids
        return [c.id for c in self.constraints if c.id in keep]

    def minimize_diagnosis(
        self,
        diag: ConstraintDiagnosis,
        *,
        focus_ids: Iterable[str] = (),
        budget_s: float = 0.05,
    ) -> ConstraintDiagnosis:
        """Shrink a diagnosis to a *minimal* set (deletion filter): drop each candidate in turn and keep it
        out when the rest still conflicts (or, for a redundancy, the focus constraints are still redundant).

        Every remaining constraint is then necessary: removing any one of them resolves the problem. Only
        the candidate subset (plus implicit entity equations) is tested, starting from the current geometry,
        never modifying the sketch. Older constraints are tried first and ``focus_ids`` (the edit being
        rolled back) last, so the core prefers to name the new constraint.

        The linear diagnosis can miss a constraint that only matters non-linearly (e.g. Horizontal +
        distance 20 + horizontal distance 15: at the least-squares compromise the line is exactly
        horizontal, so the Horizontal row has zero residual and no first-order weight). So a conflict set is
        first checked to conflict *on its own*; if it does not, the candidates are widened to every
        constraint connected to them (through shared variables) before filtering.

        Meant for rollbacks, not per drag frame: when the work exceeds ``budget_s`` the unminimized set is
        returned (the widened one if widening was needed, else the original diagnosis).
        """
        if diag.kind not in ("conflict", "redundant") or len(diag.constraint_ids) <= 1:
            return diag
        focus = [cid for cid in diag.constraint_ids if cid in set(focus_ids)]
        if diag.kind == "redundant" and not focus:
            return diag
        t_end = time.perf_counter() + float(budget_s)
        base = self._build_system()
        pt_index, rad_index, n_vars = base.pt_index, base.rad_index, int(base.q0.size)
        implicit = set(diag.implicit_owners)

        def compiled(ids: list[str]):
            return compile_equations(self, pt_index, rad_index, n_vars, only_owners=set(ids) | implicit)

        def still_conflicting(ids: list[str]) -> bool:
            eqs = compiled(ids)
            _, ok, _, _ = newton_project(eqs.evaluate, base.q0, residuals=eqs.residuals, lb=base.lb, ub=base.ub, max_iter=15)
            if ok:
                return False
            ls = least_squares(
                eqs.residuals, base.q0, jac=eqs.jacobian, bounds=(base.lb, base.ub), method="trf", max_nfev=60
            )
            return float(np.max(np.abs(eqs.residuals(ls.x)))) > 1e-4

        def rank(eqs, owners_ok=None) -> int:
            _, jac = eqs.evaluate(base.q0)
            if owners_ok is not None:
                jac = jac[[i for i, o in enumerate(eqs.row_owner) if owners_ok(o)], :]
            if jac.size == 0:
                return 0
            sv = np.linalg.svd(jac, compute_uv=False)
            return int(np.sum(sv > 1e-7 * max(float(sv[0]), 1.0)))

        def still_redundant(ids: list[str]) -> bool:
            eqs = compiled(ids)
            focus_set = set(focus)
            n_focus_rows = sum(1 for o in eqs.row_owner if o in focus_set)
            return rank(eqs) < rank(eqs, lambda o: o not in focus_set) + n_focus_rows

        test = still_conflicting if diag.kind == "conflict" else still_redundant
        core = list(diag.constraint_ids)
        fallback = diag
        if diag.kind == "conflict" and not still_conflicting(core):
            core = self._connected_constraint_ids(base, set(core))
            # the widened set can reach arcs / ellipses the first diagnosis did not: keep their implicit
            # equations in every trial (alone they are always satisfiable, so they never fake a conflict)
            implicit |= {o for o in base.equations.row_owner if str(o).startswith(IMPLICIT_PREFIX)}
            fallback = ConstraintDiagnosis(diag.kind, tuple(core), diag.implicit_owners, diag.max_residual_mm)
            if time.perf_counter() > t_end or not still_conflicting(core):
                return fallback
        order = [cid for cid in core if cid not in focus] + focus
        for cid in order:
            if time.perf_counter() > t_end:
                return fallback
            if diag.kind == "redundant" and cid in focus:
                continue  # the focus constraints define the redundancy being explained
            trial = [c for c in core if c != cid]
            if trial and test(trial):
                core = trial
        if time.perf_counter() > t_end:
            return fallback
        kept = set(core)
        return ConstraintDiagnosis(
            diag.kind,
            tuple(c.id for c in self.constraints if c.id in kept),
            diag.implicit_owners,
            diag.max_residual_mm,
            minimal=True,
        )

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

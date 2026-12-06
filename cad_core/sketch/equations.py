"""Compiled sketch constraint equations with exact (analytic) first derivatives.

``compile_equations`` turns a ``Sketch``'s implicit entity equations (arc: equal start / end radii, ellipse:
perpendicular semi-axes) and its constraints into a flat list of small *term* functions. One call to
``CompiledEquations.evaluate(q)`` returns the residual vector **and** the dense Jacobian dr/dq, built from
hand-derived partial derivatives instead of finite differences: one residual pass per Jacobian instead of
one per variable, which is what makes interactive drag-solving affordable.

Every residual row records its *owner* (the constraint id, or ``"~arc:<id>"`` / ``"~ellipse:<id>"`` for an
implicit entity equation) so the solver can name the constraints involved in a conflict.

Variables (``q``) are the free point coordinates (x, y at ``pt_index[pid]``, ``+1``) followed by free circle
radii (``rad_index``); points / radii without an index are constants taken from the sketch at compile time.

Residual conventions match the solver's original definitions (lengths in mm; angle-type residuals scaled by
10 so they weigh like lengths). Two tangency forms were added because the distance form ``|dist| - r`` is
singular (a double root) exactly at a tangent contact that is also a shared endpoint:

* line + arc sharing an endpoint T (same point id, or tied by a CoincidentConstraint): the radius is
  perpendicular to the line at T, ``(T - C) . d / |d| = 0``;
* arc + arc sharing an endpoint T: the centers and T are collinear, ``(T - Ca) x (T - Cb) / |T - Ca| = 0``.

Both are regular (non-zero gradient) at the solution; anything else keeps the distance form.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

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
    SymmetricConstraint,
    TangentConstraint,
    VerticalConstraint,
    VerticalDistanceConstraint,
    VerticalPointsConstraint,
)
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchEllipse, SketchLine

if TYPE_CHECKING:  # pragma: no cover
    from cad_core.sketch.solver import Sketch

IMPLICIT_PREFIX = "~"
_EPS_LEN = 1e-6  # length clamp used by the original residuals (a clamped length has zero derivative)

# A point handle is (column of x in q or -1, constant x, constant y); a radius handle (column or -1, constant r).
PointHandle = tuple[int, float, float]
RadiusHandle = tuple[int, float]


# ---------------------------------------------------------------------------
# Emitters: collect residuals (and, for _Emit, Jacobian triplets)
# ---------------------------------------------------------------------------


class _EmitResidualOnly:
    __slots__ = ("res",)

    def __init__(self) -> None:
        self.res: list[float] = []

    def row(self, value: float) -> int:
        self.res.append(value)
        return len(self.res) - 1

    def gp(self, row: int, p: PointHandle, gx: float, gy: float) -> None:
        pass

    def gv(self, row: int, col: int, g: float) -> None:
        pass


class _Emit(_EmitResidualOnly):
    __slots__ = ("rows", "cols", "vals")

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[int] = []
        self.cols: list[int] = []
        self.vals: list[float] = []

    def gp(self, row: int, p: PointHandle, gx: float, gy: float) -> None:
        ix = p[0]
        if ix >= 0:
            self.rows.append(row)
            self.cols.append(ix)
            self.vals.append(gx)
            self.rows.append(row)
            self.cols.append(ix + 1)
            self.vals.append(gy)

    def gv(self, row: int, col: int, g: float) -> None:
        if col >= 0:
            self.rows.append(row)
            self.cols.append(col)
            self.vals.append(g)


def _xy(q: list[float], p: PointHandle) -> tuple[float, float]:
    ix = p[0]
    if ix >= 0:
        return q[ix], q[ix + 1]
    return p[1], p[2]


def _sign(v: float) -> float:
    return 1.0 if v >= 0.0 else -1.0


# ---------------------------------------------------------------------------
# Radius references: a circle radius variable, or |start - center| of an arc
# ---------------------------------------------------------------------------

# ("c", RadiusHandle) | ("a", center PointHandle, start PointHandle)
RadiusRef = tuple


def _radius(q: list[float], ref: RadiusRef) -> tuple[float, tuple[float, float]]:
    """(radius, unit vector start - center) -- the unit vector is only meaningful for arcs."""
    if ref[0] == "c":
        h = ref[1]
        return (q[h[0]] if h[0] >= 0 else h[1]), (0.0, 0.0)
    cx, cy = _xy(q, ref[1])
    sx, sy = _xy(q, ref[2])
    r = math.hypot(sx - cx, sy - cy)
    if r <= 1e-12:
        return r, (0.0, 0.0)
    return r, ((sx - cx) / r, (sy - cy) / r)


def _emit_radius(e: _EmitResidualOnly, row: int, ref: RadiusRef, unit: tuple[float, float], scale: float) -> None:
    if ref[0] == "c":
        e.gv(row, ref[1][0], scale)
        return
    ux, uy = unit
    e.gp(row, ref[2], scale * ux, scale * uy)
    e.gp(row, ref[1], -scale * ux, -scale * uy)


# ---------------------------------------------------------------------------
# Shared geometric kernels
# ---------------------------------------------------------------------------


def _signed_dist(q: list[float], p: PointHandle, a: PointHandle, b: PointHandle):
    """Signed distance of p from the line a->b and its gradients (gP, gA, gB) -- the solver's original
    ``(dx * (py - ay) - dy * (px - ax)) / L`` with L clamped at 1e-6."""
    px, py = _xy(q, p)
    ax, ay = _xy(q, a)
    bx, by = _xy(q, b)
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    clamped = length < _EPS_LEN
    if clamped:
        length = _EPS_LEN
    cr = dx * (py - ay) - dy * (px - ax)
    s = cr / length
    # d s / d d (through cr and L)
    gdx = (py - ay) / length
    gdy = -(px - ax) / length
    if not clamped:
        gdx -= s * dx / (length * length)
        gdy -= s * dy / (length * length)
    g_p = (-dy / length, dx / length)
    g_a = (dy / length - gdx, -dx / length - gdy)
    g_b = (gdx, gdy)
    return s, g_p, g_a, g_b


def _emit_sd(e: _EmitResidualOnly, row: int, p: PointHandle, a: PointHandle, b: PointHandle, g, scale: float) -> None:
    g_p, g_a, g_b = g
    e.gp(row, p, scale * g_p[0], scale * g_p[1])
    e.gp(row, a, scale * g_a[0], scale * g_a[1])
    e.gp(row, b, scale * g_b[0], scale * g_b[1])


def _dir(q: list[float], a: PointHandle, b: PointHandle) -> tuple[float, float, float, bool]:
    ax, ay = _xy(q, a)
    bx, by = _xy(q, b)
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < _EPS_LEN:
        return dx, dy, _EPS_LEN, True
    return dx, dy, length, False


def _emit_dir(e: _EmitResidualOnly, row: int, a: PointHandle, b: PointHandle, gx: float, gy: float) -> None:
    """Emit a gradient taken with respect to the direction vector d = b - a."""
    e.gp(row, b, gx, gy)
    e.gp(row, a, -gx, -gy)


# ---------------------------------------------------------------------------
# Terms (one function per equation family). Signature: (q, emitter, *args)
# ---------------------------------------------------------------------------


def _t_arc(q, e, c, s, en):
    cx, cy = _xy(q, c)
    sx, sy = _xy(q, s)
    ex, ey = _xy(q, en)
    a = math.hypot(sx - cx, sy - cy)
    b = math.hypot(ex - cx, ey - cy)
    row = e.row(a - b)
    ua = ((sx - cx) / a, (sy - cy) / a) if a > 1e-12 else (0.0, 0.0)
    ub = ((ex - cx) / b, (ey - cy) / b) if b > 1e-12 else (0.0, 0.0)
    e.gp(row, s, ua[0], ua[1])
    e.gp(row, en, -ub[0], -ub[1])
    e.gp(row, c, -ua[0] + ub[0], -ua[1] + ub[1])


def _t_ellipse(q, e, c, m, n):
    cx, cy = _xy(q, c)
    mx, my = _xy(q, m)
    nx, ny = _xy(q, n)
    ax, ay = mx - cx, my - cy
    bx, by = nx - cx, ny - cy
    la = math.hypot(ax, ay)
    clamped = la < _EPS_LEN
    if clamped:
        la = _EPS_LEN
    r = (ax * bx + ay * by) / la
    row = e.row(r)
    gax, gay = bx / la, by / la
    if not clamped:
        gax -= r * ax / (la * la)
        gay -= r * ay / (la * la)
    gbx, gby = ax / la, ay / la
    e.gp(row, m, gax, gay)
    e.gp(row, n, gbx, gby)
    e.gp(row, c, -gax - gbx, -gay - gby)


def _t_coincident(q, e, a, b):
    ax, ay = _xy(q, a)
    bx, by = _xy(q, b)
    r0 = e.row(ax - bx)
    e.gp(r0, a, 1.0, 0.0)
    e.gp(r0, b, -1.0, 0.0)
    r1 = e.row(ay - by)
    e.gp(r1, a, 0.0, 1.0)
    e.gp(r1, b, 0.0, -1.0)


def _t_fixed(q, e, p, x, y):
    px, py = _xy(q, p)
    r0 = e.row(px - x)
    e.gp(r0, p, 1.0, 0.0)
    r1 = e.row(py - y)
    e.gp(r1, p, 0.0, 1.0)


def _t_dy(q, e, a, b, offset):
    """y_b - y_a - offset (Horizontal line, horizontal points, vertical distance)."""
    _, ay = _xy(q, a)
    _, by = _xy(q, b)
    row = e.row(by - ay - offset)
    e.gp(row, b, 0.0, 1.0)
    e.gp(row, a, 0.0, -1.0)


def _t_dx(q, e, a, b, offset):
    """x_b - x_a - offset (Vertical line, vertical points, horizontal distance)."""
    ax, _ = _xy(q, a)
    bx, _ = _xy(q, b)
    row = e.row(bx - ax - offset)
    e.gp(row, b, 1.0, 0.0)
    e.gp(row, a, -1.0, 0.0)


def _t_pair(q, e, a1, a2, b1, b2, kind):
    """Perpendicular (10 cos) / parallel (10 sin) of two lines, normalized by both lengths."""
    dax, day, la, ca = _dir(q, a1, a2)
    dbx, dby, lb, cb = _dir(q, b1, b2)
    inv = 1.0 / (la * lb)
    if kind == "perp":
        f = dax * dbx + day * dby
        fa = (dbx, dby)
        fb = (dax, day)
    else:
        f = dax * dby - day * dbx
        fa = (dby, -dbx)
        fb = (-day, dax)
    row = e.row(10.0 * f * inv)
    gax, gay = fa[0] * inv, fa[1] * inv
    gbx, gby = fb[0] * inv, fb[1] * inv
    if not ca:
        gax -= f * inv * dax / (la * la)
        gay -= f * inv * day / (la * la)
    if not cb:
        gbx -= f * inv * dbx / (lb * lb)
        gby -= f * inv * dby / (lb * lb)
    _emit_dir(e, row, a1, a2, 10.0 * gax, 10.0 * gay)
    _emit_dir(e, row, b1, b2, 10.0 * gbx, 10.0 * gby)


def _t_angle(q, e, a1, a2, b1, b2, target_rad):
    dax, day, _, _ = _dir(q, a1, a2)
    dbx, dby, _, _ = _dir(q, b1, b2)
    c = dax * dby - day * dbx
    f = dax * dbx + day * dby
    y = abs(c)
    theta = math.atan2(y, f)
    row = e.row(10.0 * (theta - target_rad))
    den = f * f + y * y
    if den <= 1e-300:
        return
    dth_dc = _sign(c) * f / den
    dth_df = -y / den
    _emit_dir(e, row, a1, a2, 10.0 * (dth_dc * dby + dth_df * dbx), 10.0 * (-dth_dc * dbx + dth_df * dby))
    _emit_dir(e, row, b1, b2, 10.0 * (-dth_dc * day + dth_df * dax), 10.0 * (dth_dc * dax + dth_df * day))


def _t_direction(q, e, a, b, cos_t, sin_t):
    """10 * sin(line angle - target): zero when the line runs along the target direction (either way)."""
    dx, dy, length, clamped = _dir(q, a, b)
    c = cos_t * dy - sin_t * dx
    row = e.row(10.0 * c / length)
    gx, gy = -sin_t / length, cos_t / length
    if not clamped:
        gx -= c * dx / length**3
        gy -= c * dy / length**3
    _emit_dir(e, row, a, b, 10.0 * gx, 10.0 * gy)


def _t_tangent_line_circle(q, e, a, b, center, rref):
    """|signed distance of the center from the line| - r (the solver's original tangency)."""
    s, g_p, g_a, g_b = _signed_dist(q, center, a, b)
    r, unit = _radius(q, rref)
    row = e.row(abs(s) - r)
    sg = _sign(s)
    _emit_sd(e, row, center, a, b, (g_p, g_a, g_b), sg)
    _emit_radius(e, row, rref, unit, -1.0)


def _t_tangent_line_arc_at(q, e, a, b, t, c):
    """(T - C) . d / |d| = 0: the radius at the shared endpoint T is perpendicular to the line a->b."""
    tx, ty = _xy(q, t)
    cx, cy = _xy(q, c)
    vx, vy = tx - cx, ty - cy
    dx, dy, length, clamped = _dir(q, a, b)
    r = (vx * dx + vy * dy) / length
    row = e.row(r)
    gvx, gvy = dx / length, dy / length
    gdx, gdy = vx / length, vy / length
    if not clamped:
        gdx -= r * dx / (length * length)
        gdy -= r * dy / (length * length)
    e.gp(row, t, gvx, gvy)
    e.gp(row, c, -gvx, -gvy)
    _emit_dir(e, row, a, b, gdx, gdy)


def _t_tangent_arcs_at(q, e, t, ca, cb):
    """(T - Ca) x (T - Cb) / |T - Ca| = 0: both centers on the common normal through the shared endpoint T."""
    tx, ty = _xy(q, t)
    ax, ay = _xy(q, ca)
    bx, by = _xy(q, cb)
    vax, vay = tx - ax, ty - ay
    vbx, vby = tx - bx, ty - by
    la = math.hypot(vax, vay)
    clamped = la < _EPS_LEN
    if clamped:
        la = _EPS_LEN
    c = vax * vby - vay * vbx
    r = c / la
    row = e.row(r)
    gvax, gvay = vby / la, -vbx / la
    if not clamped:
        gvax -= r * vax / (la * la)
        gvay -= r * vay / (la * la)
    gvbx, gvby = -vay / la, vax / la
    e.gp(row, t, gvax + gvbx, gvay + gvby)
    e.gp(row, ca, -gvax, -gvay)
    e.gp(row, cb, -gvbx, -gvby)


def _t_tangent_circles(q, e, ca, ra_ref, cb, rb_ref, external):
    ax, ay = _xy(q, ca)
    bx, by = _xy(q, cb)
    dist = math.hypot(bx - ax, by - ay)
    ra, ua = _radius(q, ra_ref)
    rb, ub = _radius(q, rb_ref)
    if external:
        target = ra + rb
        sa, sb = 1.0, 1.0
    else:
        diff = ra - rb
        target = abs(diff)
        sa, sb = _sign(diff), -_sign(diff)
    row = e.row(dist - target)
    if dist > 1e-12:
        ux, uy = (bx - ax) / dist, (by - ay) / dist
        e.gp(row, cb, ux, uy)
        e.gp(row, ca, -ux, -uy)
    _emit_radius(e, row, ra_ref, ua, -sa)
    _emit_radius(e, row, rb_ref, ub, -sb)


def _t_equal_lines(q, e, a1, a2, b1, b2):
    dax, day, la, ca = _dir(q, a1, a2)
    dbx, dby, lb, cb = _dir(q, b1, b2)
    # The original residual uses unclamped hypot lengths
    la_raw = math.hypot(dax, day)
    lb_raw = math.hypot(dbx, dby)
    row = e.row(la_raw - lb_raw)
    if la_raw > 1e-12:
        _emit_dir(e, row, a1, a2, dax / la_raw, day / la_raw)
    if lb_raw > 1e-12:
        _emit_dir(e, row, b1, b2, -dbx / lb_raw, -dby / lb_raw)


def _t_equal_radii(q, e, ra_ref, rb_ref):
    ra, ua = _radius(q, ra_ref)
    rb, ub = _radius(q, rb_ref)
    row = e.row(ra - rb)
    _emit_radius(e, row, ra_ref, ua, 1.0)
    _emit_radius(e, row, rb_ref, ub, -1.0)


def _t_point_on_line(q, e, p, a, b):
    s, g_p, g_a, g_b = _signed_dist(q, p, a, b)
    row = e.row(s)
    _emit_sd(e, row, p, a, b, (g_p, g_a, g_b), 1.0)


def _t_point_line_distance(q, e, p, a, b, dist):
    s, g_p, g_a, g_b = _signed_dist(q, p, a, b)
    row = e.row(abs(s) - dist)
    _emit_sd(e, row, p, a, b, (g_p, g_a, g_b), _sign(s))


def _t_point_on_circle(q, e, p, c, rref):
    px, py = _xy(q, p)
    cx, cy = _xy(q, c)
    d = math.hypot(px - cx, py - cy)
    r, unit = _radius(q, rref)
    row = e.row(d - r)
    if d > 1e-12:
        ux, uy = (px - cx) / d, (py - cy) / d
        e.gp(row, p, ux, uy)
        e.gp(row, c, -ux, -uy)
    _emit_radius(e, row, rref, unit, -1.0)


def _t_distance(q, e, a, b, dist):
    ax, ay = _xy(q, a)
    bx, by = _xy(q, b)
    d = math.hypot(bx - ax, by - ay)
    row = e.row(d - dist)
    if d > 1e-12:
        ux, uy = (bx - ax) / d, (by - ay) / d
        e.gp(row, b, ux, uy)
        e.gp(row, a, -ux, -uy)


def _t_radius_value(q, e, rref, scale, value):
    """scale * r - value (Radius: scale 1, Diameter: scale 2, FixedRadius: scale 1)."""
    r, unit = _radius(q, rref)
    row = e.row(scale * r - value)
    _emit_radius(e, row, rref, unit, scale)


def _t_midpoint(q, e, p, a, b):
    px, py = _xy(q, p)
    ax, ay = _xy(q, a)
    bx, by = _xy(q, b)
    r0 = e.row(px - 0.5 * (ax + bx))
    e.gp(r0, p, 1.0, 0.0)
    e.gp(r0, a, -0.5, 0.0)
    e.gp(r0, b, -0.5, 0.0)
    r1 = e.row(py - 0.5 * (ay + by))
    e.gp(r1, p, 0.0, 1.0)
    e.gp(r1, a, 0.0, -0.5)
    e.gp(r1, b, 0.0, -0.5)


def _t_symmetric(q, e, p1, p2, a, b):
    x1, y1 = _xy(q, p1)
    x2, y2 = _xy(q, p2)
    # 1) the midpoint of p1-p2 lies on the line (signed distance, via a constant midpoint handle)
    mid: PointHandle = (-1, 0.5 * (x1 + x2), 0.5 * (y1 + y2))
    s, g_m, g_a, g_b = _signed_dist(q, mid, a, b)
    r0 = e.row(s)
    e.gp(r0, p1, 0.5 * g_m[0], 0.5 * g_m[1])
    e.gp(r0, p2, 0.5 * g_m[0], 0.5 * g_m[1])
    e.gp(r0, a, g_a[0], g_a[1])
    e.gp(r0, b, g_b[0], g_b[1])
    # 2) p1-p2 is perpendicular to the line: (p2 - p1) . d / |d| = 0
    vx, vy = x2 - x1, y2 - y1
    dx, dy, length, clamped = _dir(q, a, b)
    r = (vx * dx + vy * dy) / length
    r1 = e.row(r)
    gvx, gvy = dx / length, dy / length
    gdx, gdy = vx / length, vy / length
    if not clamped:
        gdx -= r * dx / (length * length)
        gdy -= r * dy / (length * length)
    e.gp(r1, p2, gvx, gvy)
    e.gp(r1, p1, -gvx, -gvy)
    _emit_dir(e, r1, a, b, gdx, gdy)


def _t_radius_difference(q, e, src_ref, off_ref, dist):
    """|r_off - r_src| - dist (offset of concentric circles / arcs)."""
    rs, us = _radius(q, src_ref)
    ro, uo = _radius(q, off_ref)
    diff = ro - rs
    row = e.row(abs(diff) - dist)
    sg = _sign(diff)
    _emit_radius(e, row, off_ref, uo, sg)
    _emit_radius(e, row, src_ref, us, -sg)


# ---------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CompiledEquations:
    """A sketch's equations as term functions over the variable vector ``q`` (see module docstring)."""

    n_vars: int
    terms: list[tuple[Callable[..., None], tuple[Any, ...]]]
    row_owner: list[str]

    @property
    def n_rows(self) -> int:
        return len(self.row_owner)

    def residuals(self, q: np.ndarray) -> np.ndarray:
        ql = q.tolist()
        e = _EmitResidualOnly()
        for fn, args in self.terms:
            fn(ql, e, *args)
        return np.asarray(e.res, dtype=np.float64)

    def evaluate(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(residuals, dense Jacobian of shape (rows, n_vars))."""
        ql = q.tolist()
        e = _Emit()
        for fn, args in self.terms:
            fn(ql, e, *args)
        r = np.asarray(e.res, dtype=np.float64)
        jac = np.zeros((r.size, self.n_vars), dtype=np.float64)
        if e.rows:
            np.add.at(jac, (np.asarray(e.rows, dtype=np.intp), np.asarray(e.cols, dtype=np.intp)), np.asarray(e.vals))
        return r, jac

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        return self.evaluate(q)[1]


class _Coincidence:
    """Union-find over point ids joined by CoincidentConstraints (to detect shared endpoints)."""

    def __init__(self, pairs: list[tuple[str, str]]) -> None:
        self.parent: dict[str, str] = {}
        for a, b in pairs:
            ra, rb = self.find(a), self.find(b)
            if ra != rb:
                self.parent[ra] = rb

    def find(self, pid: str) -> str:
        root = pid
        while self.parent.get(root, root) != root:
            root = self.parent[root]
        while self.parent.get(pid, pid) != root:
            nxt = self.parent[pid]
            self.parent[pid] = root
            pid = nxt
        return root

    def same(self, a: str, b: str) -> bool:
        return a == b or self.find(a) == self.find(b)


def compile_equations(
    sketch: Sketch,
    pt_index: dict[str, int],
    rad_index: dict[str, int],
    n_vars: int,
    *,
    only_owners: set[str] | None = None,
) -> CompiledEquations:
    """Compile ``sketch`` into term functions over the variables described by ``pt_index`` / ``rad_index``.

    ``only_owners`` restricts the system to those equation owners (constraint ids / implicit owners); the
    drag solver uses it to solve just the connected part of the sketch around the dragged geometry.

    Raises ``KeyError`` for references to unknown points / entities and ``ValueError`` for constraints that
    do not apply to the referenced entity types (as evaluating the old residuals did).
    """
    points = sketch.points
    entities = sketch.entities

    def ph(pid: str) -> PointHandle:
        pt = points[pid]
        return (pt_index.get(pid, -1), pt.x, pt.y)

    def rref(eid: str) -> RadiusRef:
        ent = entities[eid]
        if isinstance(ent, SketchCircle):
            return ("c", (rad_index.get(eid, -1), ent.radius))
        if isinstance(ent, SketchArc):
            return ("a", ph(ent.center_id), ph(ent.start_id))
        raise ValueError(f"{eid!r} is not a circle or an arc")

    def line(eid: str) -> SketchLine:
        ent = entities[eid]
        if not isinstance(ent, SketchLine):
            raise ValueError(f"{eid!r} is not a line")
        return ent

    def radius_now(eid: str) -> float:
        ent = entities[eid]
        if isinstance(ent, SketchCircle):
            return ent.radius
        c, s = points[ent.center_id], points[ent.start_id]
        return math.hypot(s.x - c.x, s.y - c.y)

    coin = _Coincidence([(c.point_a_id, c.point_b_id) for c in sketch.constraints if isinstance(c, CoincidentConstraint)])

    terms: list[tuple[Callable[..., None], tuple[Any, ...]]] = []
    owners: list[tuple[str, int]] = []  # (owner, number of rows) per term, filled while compiling

    def add(owner: str, rows: int, fn: Callable[..., None], *args: Any) -> None:
        if only_owners is not None and owner not in only_owners:
            return
        terms.append((fn, args))
        owners.append((owner, rows))

    # Implicit entity equations
    for ent in entities.values():
        if isinstance(ent, SketchArc):
            add(f"{IMPLICIT_PREFIX}arc:{ent.id}", 1, _t_arc, ph(ent.center_id), ph(ent.start_id), ph(ent.end_id))
        elif isinstance(ent, SketchEllipse):
            add(f"{IMPLICIT_PREFIX}ellipse:{ent.id}", 1, _t_ellipse, ph(ent.center_id), ph(ent.major_id), ph(ent.minor_id))

    for c in sketch.constraints:
        cid = c.id
        if isinstance(c, CoincidentConstraint):
            add(cid, 2, _t_coincident, ph(c.point_a_id), ph(c.point_b_id))
        elif isinstance(c, FixedPointConstraint):
            add(cid, 2, _t_fixed, ph(c.point_id), float(c.x), float(c.y))
        elif isinstance(c, HorizontalConstraint):
            ln = line(c.line_id)
            add(cid, 1, _t_dy, ph(ln.start_id), ph(ln.end_id), 0.0)
        elif isinstance(c, VerticalConstraint):
            ln = line(c.line_id)
            add(cid, 1, _t_dx, ph(ln.start_id), ph(ln.end_id), 0.0)
        elif isinstance(c, HorizontalPointsConstraint):
            add(cid, 1, _t_dy, ph(c.point_a_id), ph(c.point_b_id), 0.0)
        elif isinstance(c, VerticalPointsConstraint):
            add(cid, 1, _t_dx, ph(c.point_a_id), ph(c.point_b_id), 0.0)
        elif isinstance(c, (PerpendicularConstraint, ParallelConstraint)):
            la, lb = line(c.line_a_id), line(c.line_b_id)
            kind = "perp" if isinstance(c, PerpendicularConstraint) else "par"
            add(cid, 1, _t_pair, ph(la.start_id), ph(la.end_id), ph(lb.start_id), ph(lb.end_id), kind)
        elif isinstance(c, AngleConstraint):
            la, lb = line(c.line_a_id), line(c.line_b_id)
            add(cid, 1, _t_angle, ph(la.start_id), ph(la.end_id), ph(lb.start_id), ph(lb.end_id), c.angle.radians)
        elif isinstance(c, DirectionAngleConstraint):
            ln = line(c.line_id)
            t = c.angle.radians
            add(cid, 1, _t_direction, ph(ln.start_id), ph(ln.end_id), math.cos(t), math.sin(t))
        elif isinstance(c, TangentConstraint):
            ea, eb = entities[c.entity_a_id], entities[c.entity_b_id]
            if isinstance(eb, SketchLine) and isinstance(ea, (SketchCircle, SketchArc)):
                ea, eb = eb, ea
            if isinstance(ea, SketchLine) and isinstance(eb, (SketchCircle, SketchArc)):
                shared = None
                if isinstance(eb, SketchArc):
                    for t_id in (eb.start_id, eb.end_id):
                        if coin.same(t_id, ea.start_id) or coin.same(t_id, ea.end_id):
                            shared = t_id
                            break
                if shared is not None:
                    add(cid, 1, _t_tangent_line_arc_at, ph(ea.start_id), ph(ea.end_id), ph(shared), ph(eb.center_id))
                else:
                    add(cid, 1, _t_tangent_line_circle, ph(ea.start_id), ph(ea.end_id), ph(eb.center_id), rref(eb.id))
            elif isinstance(ea, (SketchCircle, SketchArc)) and isinstance(eb, (SketchCircle, SketchArc)):
                shared = None
                if isinstance(ea, SketchArc) and isinstance(eb, SketchArc):
                    for t_id in (ea.start_id, ea.end_id):
                        if any(coin.same(t_id, u) for u in (eb.start_id, eb.end_id)):
                            shared = t_id
                            break
                if shared is not None:
                    add(cid, 1, _t_tangent_arcs_at, ph(shared), ph(ea.center_id), ph(eb.center_id))
                else:
                    ca, cb = points[ea.center_id], points[eb.center_id]
                    ra, rb = radius_now(ea.id), radius_now(eb.id)
                    dist = math.hypot(cb.x - ca.x, cb.y - ca.y)
                    external = abs(dist - (ra + rb)) <= abs(dist - abs(ra - rb))
                    add(cid, 1, _t_tangent_circles, ph(ea.center_id), rref(ea.id), ph(eb.center_id), rref(eb.id), external)
            else:
                raise ValueError(f"Tangent {cid!r} needs a line and a circle/arc, or two circles/arcs")
        elif isinstance(c, EqualConstraint):
            ea, eb = entities[c.entity_a_id], entities[c.entity_b_id]
            if isinstance(ea, SketchLine) and isinstance(eb, SketchLine):
                add(cid, 1, _t_equal_lines, ph(ea.start_id), ph(ea.end_id), ph(eb.start_id), ph(eb.end_id))
            elif isinstance(ea, (SketchCircle, SketchArc)) and isinstance(eb, (SketchCircle, SketchArc)):
                add(cid, 1, _t_equal_radii, rref(ea.id), rref(eb.id))
        elif isinstance(c, ConcentricConstraint):
            ea, eb = entities[c.entity_a_id], entities[c.entity_b_id]
            if not hasattr(ea, "center_id") or not hasattr(eb, "center_id"):
                raise ValueError(f"Concentric {cid!r} needs two entities with centers")
            add(cid, 2, _t_coincident, ph(ea.center_id), ph(eb.center_id))
        elif isinstance(c, PointOnLineConstraint):
            ln = line(c.line_id)
            add(cid, 1, _t_point_on_line, ph(c.point_id), ph(ln.start_id), ph(ln.end_id))
        elif isinstance(c, PointOnCircleConstraint):
            ent = entities[c.circle_or_arc_id]
            add(cid, 1, _t_point_on_circle, ph(c.point_id), ph(ent.center_id), rref(ent.id))
        elif isinstance(c, PointLineDistanceConstraint):
            ln = line(c.line_id)
            add(cid, 1, _t_point_line_distance, ph(c.point_id), ph(ln.start_id), ph(ln.end_id), c.distance.mm)
        elif isinstance(c, DistanceConstraint):
            add(cid, 1, _t_distance, ph(c.point_a_id), ph(c.point_b_id), c.distance.mm)
        elif isinstance(c, LineLengthConstraint):
            ln = line(c.line_id)
            add(cid, 1, _t_distance, ph(ln.start_id), ph(ln.end_id), c.length.mm)
        elif isinstance(c, HorizontalDistanceConstraint):
            add(cid, 1, _t_dx, ph(c.point_a_id), ph(c.point_b_id), c.distance.mm)
        elif isinstance(c, VerticalDistanceConstraint):
            add(cid, 1, _t_dy, ph(c.point_a_id), ph(c.point_b_id), c.distance.mm)
        elif isinstance(c, RadiusConstraint):
            add(cid, 1, _t_radius_value, rref(c.entity_id), 1.0, c.radius.mm)
        elif isinstance(c, DiameterConstraint):
            add(cid, 1, _t_radius_value, rref(c.entity_id), 2.0, c.diameter.mm)
        elif isinstance(c, FixedRadiusConstraint):
            add(cid, 1, _t_radius_value, rref(c.entity_id), 1.0, float(c.radius))
        elif isinstance(c, MidpointConstraint):
            ln = line(c.line_id)
            add(cid, 2, _t_midpoint, ph(c.point_id), ph(ln.start_id), ph(ln.end_id))
        elif isinstance(c, SymmetricConstraint):
            ln = line(c.line_id)
            add(cid, 2, _t_symmetric, ph(c.point_a_id), ph(c.point_b_id), ph(ln.start_id), ph(ln.end_id))
        elif isinstance(c, OffsetConstraint):
            for src_id, off_id in c.pairs:
                src, off = entities[src_id], entities[off_id]
                if isinstance(src, SketchLine) and isinstance(off, SketchLine):
                    add(cid, 1, _t_point_line_distance, ph(off.start_id), ph(src.start_id), ph(src.end_id), c.distance.mm)
                elif isinstance(src, (SketchCircle, SketchArc)) and isinstance(off, (SketchCircle, SketchArc)):
                    add(cid, 1, _t_radius_difference, rref(src_id), rref(off_id), c.distance.mm)
                else:
                    raise ValueError(f"Offset {cid!r}: pair ({src_id!r}, {off_id!r}) mixes lines and curves")

    row_owner: list[str] = []
    for owner, rows in owners:
        row_owner.extend([owner] * rows)
    return CompiledEquations(n_vars=n_vars, terms=terms, row_owner=row_owner)


def numeric_jacobian(eqs: CompiledEquations, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of ``eqs`` at ``q`` (reference for testing the analytic derivatives)."""
    r0 = eqs.residuals(q)
    jac = np.zeros((r0.size, q.size), dtype=np.float64)
    for j in range(q.size):
        qp = q.copy()
        qm = q.copy()
        qp[j] += eps
        qm[j] -= eps
        jac[:, j] = (eqs.residuals(qp) - eqs.residuals(qm)) / (2.0 * eps)
    return jac

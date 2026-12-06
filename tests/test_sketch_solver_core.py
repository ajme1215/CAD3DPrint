"""Phase 3A.5 step 1: exact Jacobians, new constraints, tangency at shared endpoints, conflict diagnosis,
the minimum-norm Newton fast path and drag-solve (all GUI-free)."""

from __future__ import annotations

import json
import math
import statistics

import numpy as np
import pytest

from cad_core.modeling.planes import SketchPlane
from cad_core.sketch import (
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
    Sketch,
    SketchEllipse,
    SolveStatus,
    SymmetricConstraint,
    TangentConstraint,
    VerticalConstraint,
    VerticalDistanceConstraint,
    VerticalPointsConstraint,
)
from cad_core.sketch.drag import GRAB_BODY, GRAB_POINT, GRAB_RIM, DragGrab
from cad_core.sketch.editor import ClickInfo, DimensionRequest, SketchEditSession, describe_constraint
from cad_core.sketch.entities import SketchLine
from cad_core.sketch.equations import numeric_jacobian
from cad_core.units import Angle, Length

MM = Length.from_mm


# ---------------------------------------------------------------------------
# Analytic vs numeric Jacobian, one case per equation family
# ---------------------------------------------------------------------------


def _two_lines(sk: Sketch):
    a = sk.add_line(sk.add_point(0.3, 0.7), sk.add_point(9.1, 2.3))
    b = sk.add_line(sk.add_point(1.1, -4.2), sk.add_point(3.7, 6.4))
    return a, b


def _arc(sk: Sketch, c=(2.0, 1.0), r=5.0, a0=0.3, a1=1.9):
    ctr = sk.add_point(*c)
    s = sk.add_point(c[0] + r * math.cos(a0), c[1] + r * math.sin(a0))
    # end slightly off the circle so the implicit residual is non-zero
    e = sk.add_point(c[0] + (r + 0.13) * math.cos(a1), c[1] + (r + 0.13) * math.sin(a1))
    return sk.add_arc(ctr, s, e)


def _case_arc():
    sk = Sketch()
    _arc(sk)
    return sk


def _case_ellipse():
    sk = Sketch()
    c, m, n = sk.add_point(1.0, 2.0), sk.add_point(8.0, 3.5), sk.add_point(0.2, 5.9)
    sk.entities["el"] = SketchEllipse("el", c.id, m.id, n.id)
    return sk


def _case_points(kind):
    def build():
        sk = Sketch()
        a, b = sk.add_point(1.3, 2.1), sk.add_point(7.9, -3.4)
        if kind == "coincident":
            sk.add_constraint(CoincidentConstraint("c", a.id, b.id))
        elif kind == "fixed_point":
            sk.add_constraint(FixedPointConstraint("c", a.id, 0.5, 0.25))
        elif kind == "horizontal_points":
            sk.add_constraint(HorizontalPointsConstraint("c", a.id, b.id))
        elif kind == "vertical_points":
            sk.add_constraint(VerticalPointsConstraint("c", a.id, b.id))
        elif kind == "distance":
            sk.add_constraint(DistanceConstraint("c", a.id, b.id, MM(4.0)))
        elif kind == "horizontal_distance":
            sk.add_constraint(HorizontalDistanceConstraint("c", a.id, b.id, MM(4.0)))
        elif kind == "vertical_distance":
            sk.add_constraint(VerticalDistanceConstraint("c", a.id, b.id, MM(4.0)))
        return sk

    return build


def _case_line(kind):
    def build():
        sk = Sketch()
        ln = sk.add_line(sk.add_point(0.3, 0.7), sk.add_point(9.1, 2.3))
        p = sk.add_point(4.4, 6.6)
        if kind == "horizontal":
            sk.add_constraint(HorizontalConstraint("c", ln.id))
        elif kind == "vertical":
            sk.add_constraint(VerticalConstraint("c", ln.id))
        elif kind == "line_length":
            sk.add_constraint(LineLengthConstraint("c", ln.id, MM(5.0)))
        elif kind == "direction_angle":
            sk.add_constraint(DirectionAngleConstraint("c", ln.id, Angle.from_degrees(35.0)))
        elif kind == "point_on_line":
            sk.add_constraint(PointOnLineConstraint("c", p.id, ln.id))
        elif kind == "point_line_distance":
            sk.add_constraint(PointLineDistanceConstraint("c", p.id, ln.id, MM(2.0)))
        elif kind == "midpoint":
            sk.add_constraint(MidpointConstraint("c", p.id, ln.id))
        elif kind == "symmetric":
            p2 = sk.add_point(-2.2, 3.9)
            sk.add_constraint(SymmetricConstraint("c", p.id, p2.id, ln.id))
        return sk

    return build


def _case_pair(kind):
    def build():
        sk = Sketch()
        a, b = _two_lines(sk)
        if kind == "perpendicular":
            sk.add_constraint(PerpendicularConstraint("c", a.id, b.id))
        elif kind == "parallel":
            sk.add_constraint(ParallelConstraint("c", a.id, b.id))
        elif kind == "angle":
            sk.add_constraint(AngleConstraint("c", a.id, b.id, Angle.from_degrees(50.0)))
        elif kind == "equal_lines":
            sk.add_constraint(EqualConstraint("c", a.id, b.id))
        elif kind == "offset_lines":
            sk.add_constraint(OffsetConstraint("c", [(a.id, b.id)], MM(3.0)))
        return sk

    return build


def _case_curves(kind):
    def build():
        sk = Sketch()
        circ = sk.add_circle(sk.add_point(-6.0, 1.5), 3.3)
        arc = _arc(sk)
        if kind == "tangent_circles_external":
            c2 = sk.add_circle(sk.add_point(1.0, 2.0), 2.1)
            sk.add_constraint(TangentConstraint("c", circ.id, c2.id))
        elif kind == "tangent_circles_internal":
            c2 = sk.add_circle(sk.add_point(-5.0, 1.0), 1.2)
            sk.add_constraint(TangentConstraint("c", circ.id, c2.id))
        elif kind == "tangent_circle_arc":
            sk.add_constraint(TangentConstraint("c", circ.id, arc.id))
        elif kind == "equal_radii":
            sk.add_constraint(EqualConstraint("c", circ.id, arc.id))
        elif kind == "concentric":
            sk.add_constraint(ConcentricConstraint("c", circ.id, arc.id))
        elif kind == "point_on_circle":
            p = sk.add_point(-1.0, 4.0)
            sk.add_constraint(PointOnCircleConstraint("c", p.id, arc.id))
        elif kind == "radius_arc":
            sk.add_constraint(RadiusConstraint("c", arc.id, MM(4.0)))
        elif kind == "diameter_circle":
            sk.add_constraint(DiameterConstraint("c", circ.id, MM(4.0)))
        elif kind == "fixed_radius":
            sk.add_constraint(FixedRadiusConstraint("c", circ.id, 2.5))
        elif kind == "offset_curves":
            sk.add_constraint(OffsetConstraint("c", [(circ.id, arc.id)], MM(1.0)))
        return sk

    return build


def _case_tangent_line_circle():
    sk = Sketch()
    ln = sk.add_line(sk.add_point(-3.0, -1.0), sk.add_point(8.0, 1.5))
    circ = sk.add_circle(sk.add_point(2.0, 6.0), 3.0)
    sk.add_constraint(TangentConstraint("c", ln.id, circ.id))
    return sk


def _case_tangent_line_arc_distance():
    sk = Sketch()
    arc = _arc(sk)
    ln = sk.add_line(sk.add_point(-3.0, -6.0), sk.add_point(12.0, -4.5))
    sk.add_constraint(TangentConstraint("c", arc.id, ln.id))
    return sk


def _case_tangent_line_arc_shared():
    sk = Sketch()
    arc = _arc(sk)
    ln = sk.add_line(sk.add_point(14.0, -3.0), sk.add_point(6.8, 2.6))  # end near the arc start
    sk.add_constraint(CoincidentConstraint("co", ln.end_id, arc.start_id))
    sk.add_constraint(TangentConstraint("c", ln.id, arc.id))
    return sk


def _case_tangent_arcs_shared():
    sk = Sketch()
    a1 = _arc(sk)
    c2 = sk.add_point(12.0, 3.0)
    e2 = sk.add_point(15.0, 7.0)
    a2 = sk.add_arc(c2, a1.start_id, e2)  # shares the point id
    sk.add_constraint(TangentConstraint("c", a1.id, a2.id))
    return sk


JACOBIAN_CASES = {
    "arc (implicit)": _case_arc,
    "ellipse (implicit)": _case_ellipse,
    "coincident": _case_points("coincident"),
    "fixed point": _case_points("fixed_point"),
    "horizontal points": _case_points("horizontal_points"),
    "vertical points": _case_points("vertical_points"),
    "distance": _case_points("distance"),
    "horizontal distance": _case_points("horizontal_distance"),
    "vertical distance": _case_points("vertical_distance"),
    "horizontal": _case_line("horizontal"),
    "vertical": _case_line("vertical"),
    "line length": _case_line("line_length"),
    "direction angle": _case_line("direction_angle"),
    "point on line": _case_line("point_on_line"),
    "point-line distance": _case_line("point_line_distance"),
    "midpoint": _case_line("midpoint"),
    "symmetric": _case_line("symmetric"),
    "perpendicular": _case_pair("perpendicular"),
    "parallel": _case_pair("parallel"),
    "angle": _case_pair("angle"),
    "equal (lines)": _case_pair("equal_lines"),
    "offset (lines)": _case_pair("offset_lines"),
    "tangent line-circle": _case_tangent_line_circle,
    "tangent line-arc (distance)": _case_tangent_line_arc_distance,
    "tangent line-arc (shared end)": _case_tangent_line_arc_shared,
    "tangent arc-arc (shared end)": _case_tangent_arcs_shared,
    "tangent circles (external)": _case_curves("tangent_circles_external"),
    "tangent circles (internal)": _case_curves("tangent_circles_internal"),
    "tangent circle-arc": _case_curves("tangent_circle_arc"),
    "equal (radii)": _case_curves("equal_radii"),
    "concentric": _case_curves("concentric"),
    "point on circle/arc": _case_curves("point_on_circle"),
    "radius (arc)": _case_curves("radius_arc"),
    "diameter (circle)": _case_curves("diameter_circle"),
    "fixed radius": _case_curves("fixed_radius"),
    "offset (curves)": _case_curves("offset_curves"),
}


def jacobian_error(sk: Sketch) -> tuple[float, int, int]:
    """(max |analytic - central difference|, rows, variables) over every free variable of ``sk``."""
    system = sk._build_system(active_only=False)
    eqs = system.equations
    _, jac = eqs.evaluate(system.q0)
    num = numeric_jacobian(eqs, system.q0)
    return float(np.max(np.abs(jac - num))) if jac.size else 0.0, jac.shape[0], jac.shape[1]


@pytest.mark.parametrize("case", sorted(JACOBIAN_CASES))
def test_analytic_jacobian_matches_central_differences(case):
    sk = JACOBIAN_CASES[case]()
    err, rows, nvars = jacobian_error(sk)
    assert rows >= 1 and nvars >= 2
    assert err < 1e-6, f"{case}: max |J_analytic - J_numeric| = {err:.3g}"


def test_jacobian_owner_rows_and_tangent_form_selection():
    sk = _case_tangent_line_arc_shared()
    system = sk._build_system()
    owners = system.equations.row_owner
    assert owners.count("co") == 2 and owners.count("c") == 1
    assert any(o.startswith("~arc:") for o in owners)
    # The shared-endpoint form is used: it is regular, so the solved sketch has the expected DOF
    # (line 4 + arc 6 variables - arc 1 - coincident 2 - tangent 1 = 6)
    assert sk.solve().is_valid
    assert sk.analyze_dof().dof == 6


# ---------------------------------------------------------------------------
# New constraints solve to the right geometry
# ---------------------------------------------------------------------------


def test_new_constraints_solve_to_expected_geometry():
    sk = Sketch()
    o = sk.add_point(0.0, 0.0, fixed=True)
    axis_end = sk.add_point(10.0, 0.4)
    axis = sk.add_line(o, axis_end)
    sk.add_constraint(HorizontalConstraint("ax_h", axis.id))
    sk.add_constraint(LineLengthConstraint("ax_len", axis.id, MM(10.0)))
    # midpoint
    m = sk.add_point(4.0, 1.0)
    sk.add_constraint(MidpointConstraint("mid", m.id, axis.id))
    # symmetric about the axis
    p1, p2 = sk.add_point(3.0, 4.0), sk.add_point(3.5, -3.0)
    sk.add_constraint(SymmetricConstraint("sym", p1.id, p2.id, axis.id))
    # horizontal / vertical points
    h1, h2 = sk.add_point(-5.0, 7.0), sk.add_point(-1.0, 7.8)
    sk.add_constraint(HorizontalPointsConstraint("hp", h1.id, h2.id))
    v1, v2 = sk.add_point(-8.0, 1.0), sk.add_point(-8.6, 9.0)
    sk.add_constraint(VerticalPointsConstraint("vp", v1.id, v2.id))
    # direction angle 30 deg
    la = sk.add_line(sk.add_point(20.0, 0.0), sk.add_point(28.0, 6.0))
    sk.add_constraint(DirectionAngleConstraint("dir", la.id, Angle.from_degrees(30.0)))
    # point-line distance 2.5 from the axis
    pd = sk.add_point(6.0, 3.1)
    sk.add_constraint(PointLineDistanceConstraint("pld", pd.id, axis.id, MM(2.5)))
    # fixed radius
    circ = sk.add_circle(sk.add_point(40.0, 0.0), 3.0)
    sk.add_constraint(FixedRadiusConstraint("fr", circ.id, 4.25))
    # offset: concentric circle 1.5 outside
    circ2 = sk.add_circle(sk.add_point(40.3, 0.2), 5.0)
    sk.add_constraint(ConcentricConstraint("conc", circ.id, circ2.id))
    sk.add_constraint(OffsetConstraint("off", [(circ.id, circ2.id)], MM(1.5)))
    # ellipse: perpendicular semi-axes
    ec, em, en = sk.add_point(60.0, 0.0), sk.add_point(66.0, 1.0), sk.add_point(60.5, 3.0)
    sk.entities["el"] = SketchEllipse("el", ec.id, em.id, en.id)

    res = sk.solve()
    assert res.is_valid, res.message
    assert res.max_residual_mm < 1e-8
    assert (m.x, m.y) == pytest.approx((5.0, 0.0), abs=1e-7)
    assert p1.x == pytest.approx(p2.x, abs=1e-7) and p1.y == pytest.approx(-p2.y, abs=1e-7)
    assert h1.y == pytest.approx(h2.y, abs=1e-8) and v1.x == pytest.approx(v2.x, abs=1e-8)
    a = sk.points[la.start_id]
    b = sk.points[la.end_id]
    assert math.degrees(math.atan2(b.y - a.y, b.x - a.x)) % 180.0 == pytest.approx(30.0, abs=1e-6)
    assert abs(pd.y) == pytest.approx(2.5, abs=1e-8)
    assert circ.radius == pytest.approx(4.25, abs=1e-8)
    assert circ2.radius == pytest.approx(5.75, abs=1e-8)
    dot = (em.x - ec.x) * (en.x - ec.x) + (em.y - ec.y) * (en.y - ec.y)
    assert dot == pytest.approx(0.0, abs=1e-7)


def test_offset_constraint_with_parallel_lines_and_dimension_edit():
    sk = Sketch()
    src = sk.add_line(sk.add_point(0.0, 0.0, fixed=True), sk.add_point(10.0, 0.0, fixed=True))
    off = sk.add_line(sk.add_point(0.5, 2.0), sk.add_point(9.5, 2.6))
    sk.add_constraint(ParallelConstraint("par", src.id, off.id))
    sk.add_constraint(OffsetConstraint("off", [(src.id, off.id)], MM(3.0), name="o1"))
    assert sk.solve().is_valid
    assert sk.points[off.start_id].y == pytest.approx(3.0, abs=1e-8)
    assert sk.points[off.end_id].y == pytest.approx(3.0, abs=1e-8)
    assert sk.set_dimension("o1", MM(4.5))
    assert sk.get_dimension_value("o1").mm == pytest.approx(4.5)
    assert sk.solve().is_valid
    assert sk.points[off.end_id].y == pytest.approx(4.5, abs=1e-8)


def test_new_types_json_round_trip():
    sk = Sketch()
    o = sk.add_point(0.0, 0.0, fixed=True)
    a = sk.add_line(o, sk.add_point(5.0, 0.0))
    b = sk.add_line(sk.add_point(0.0, 2.0), sk.add_point(5.0, 2.0))
    c = sk.add_circle(sk.add_point(9.0, 9.0), 2.0)
    p = sk.add_point(1.0, 1.0)
    ec, em, en = sk.add_point(20.0, 0.0), sk.add_point(25.0, 0.0), sk.add_point(20.0, 2.0)
    sk.entities["el"] = SketchEllipse("el", ec.id, em.id, en.id, construction=True)
    for con in (
        MidpointConstraint("m", p.id, a.id),
        SymmetricConstraint("s", p.id, o.id, b.id),
        HorizontalPointsConstraint("hp", p.id, o.id),
        VerticalPointsConstraint("vp", p.id, o.id),
        FixedRadiusConstraint("fr", c.id, 2.0),
        DirectionAngleConstraint("da", a.id, Angle.from_degrees(0.0), name="d9"),
        PointLineDistanceConstraint("pld", p.id, a.id, MM(1.0), name="d8"),
        OffsetConstraint("of", [(a.id, b.id)], MM(2.0), name="d7"),
    ):
        sk.add_constraint(con)
    data = json.loads(json.dumps(sk.to_dict()))
    sk2 = Sketch.from_dict(data)
    assert sk2.to_dict() == sk.to_dict()
    assert isinstance(sk2.entities["el"], SketchEllipse) and sk2.entities["el"].construction
    assert {d.name for d in sk2.get_named_dimensions()} == {"d7", "d8", "d9"}


# ---------------------------------------------------------------------------
# Conflict / redundancy diagnosis
# ---------------------------------------------------------------------------


def test_diagnose_names_conflicting_constraints_only():
    sk = Sketch()
    p0 = sk.add_point(0.0, 0.0, fixed=True)
    p1 = sk.add_point(10.0, 0.0)
    l0 = sk.add_line(p0, p1)
    sk.add_constraint(HorizontalConstraint("h", l0.id))
    sk.add_constraint(DistanceConstraint("d1", p0.id, p1.id, MM(20.0)))
    sk.add_constraint(DistanceConstraint("d2", p0.id, p1.id, MM(30.0)))
    assert sk.solve().status == SolveStatus.CONFLICTING
    diag = sk.diagnose()
    assert diag.kind == "conflict"
    assert diag.constraint_ids == ("d1", "d2")


def test_diagnose_redundancy_focus_names_the_duplicated_constraints():
    sk = Sketch()
    pts, lines = sk.add_rectangle(0.0, 0.0, 40.0, 20.0)
    bottom, right, top, left = lines
    sk.add_constraint(ParallelConstraint("par", bottom.id, top.id))  # duplicates the two horizontals
    assert sk.solve().is_valid
    diag = sk.diagnose(focus_ids=["par"])
    assert diag.kind == "redundant"
    h_ids = {c.id for c in sk.constraints if isinstance(c, HorizontalConstraint)}
    v_ids = {c.id for c in sk.constraints if isinstance(c, VerticalConstraint)}
    assert "par" in diag.constraint_ids
    assert h_ids <= set(diag.constraint_ids)
    assert not (v_ids & set(diag.constraint_ids))
    assert sk.diagnose(focus_ids=[next(iter(v_ids))]).kind == "ok"  # a vertical is not redundant


def test_editor_rollback_reports_and_names_conflicts():
    s = SketchEditSession(SketchPlane.XY())
    out = s.add_shape("rectangle", [ClickInfo((0.0, 0.0), snap_point_id="origin"), ClickInfo((20.0, 10.0))])
    assert out.ok
    lines = [e for e in s.sketch.entities.values() if isinstance(e, SketchLine)]
    assert s.add_dimension(DimensionRequest("line_length", (lines[0].id,)), 30.0).ok
    assert s.add_dimension(DimensionRequest("line_length", (lines[1].id,)), 20.0).ok
    corner = s.sketch.entities[lines[1].id].end_id
    before = s.snapshot()
    out = s.add_dimension(DimensionRequest("distance", (corner, "origin")), 5.0)
    assert not out.ok and "rolled back" in out.message
    assert "Conflicting:" in out.message and "Distance d3 = 5 mm" in out.message and "Length d1 = 30 mm" in out.message
    assert out.conflict_ids and out.conflict_ids[-1].startswith("c_dim")
    assert s.snapshot() == before
    # A redundant manual dimension names what it duplicates
    # A redundant manual dimension (top = bottom length, already implied) names what it duplicates
    out = s.add_dimension(DimensionRequest("line_length", (lines[2].id,)), 30.0)
    assert not out.ok and "Redundant with:" in out.message
    d1 = next(c for c in s.sketch.constraints if getattr(c, "name", None) == "d1")
    assert d1.id in out.conflict_ids and describe_constraint(d1) in out.message


# ---------------------------------------------------------------------------
# Newton fast path
# ---------------------------------------------------------------------------


def test_newton_fast_path_converges_fast_and_moves_minimum():
    s = SketchEditSession(SketchPlane.XY())
    for i in range(5):
        s.add_shape("rectangle", [ClickInfo((i * 30.0, 0.0)), ClickInfo((i * 30.0 + 20.0, 10.0))])
    sk = s.sketch
    snap = {pid: (p.x, p.y) for pid, p in sk.points.items()}
    pid = next(p for p in sk.points if p != "origin")
    sk.points[pid].x += 0.7
    res = sk.solve()
    assert res.is_valid and res.iterations <= 3
    moved = {k for k, (x, y) in snap.items() if math.hypot(sk.points[k].x - x, sk.points[k].y - y) > 1e-9}
    # only the nudged point and its V-partner can be involved; the other 4 rectangles are untouched
    first_rect = {p for p in list(sk.points)[1:5]}
    assert moved <= first_rect


def test_solver_speed_regression_guard():
    """30 dimensioned rectangles + circles: changing every width re-solves fast (was ~0.9 s before 3A.5)."""
    import time

    s = SketchEditSession(SketchPlane.XY())
    for i in range(30):
        s.add_shape("rectangle", [ClickInfo((i * 30.0, 0.0)), ClickInfo((i * 30.0 + 20.0, 10.0))])
        s.add_shape("circle", [ClickInfo((i * 30.0 + 10.0, 5.0)), ClickInfo((i * 30.0 + 13.0, 5.0))])
    sk = s.sketch
    for i, ln in enumerate([e for e in sk.entities.values() if isinstance(e, SketchLine)]):
        if i % 4 in (0, 1):
            assert s.add_dimension(DimensionRequest("line_length", (ln.id,))).ok
    for c in sk.constraints:
        if isinstance(c, LineLengthConstraint):
            c.length = MM(c.length.mm + 1.5)
    t0 = time.perf_counter()
    res = sk.solve()
    elapsed = time.perf_counter() - t0
    assert res.is_valid
    assert elapsed < 0.25, f"solve took {elapsed * 1e3:.1f} ms"


# ---------------------------------------------------------------------------
# Drag-solve
# ---------------------------------------------------------------------------


def _anchored_rectangle(w=20.0, h=10.0) -> tuple[SketchEditSession, list[SketchLine]]:
    s = SketchEditSession(SketchPlane.XY())
    out = s.add_shape("rectangle", [ClickInfo((0.0, 0.0), snap_point_id="origin"), ClickInfo((w, h))])
    assert out.ok
    return s, [s.sketch.entities[e] for e in out.entity_ids]


def test_drag_free_corner_lands_under_cursor_and_keeps_constraints():
    s, (bottom, right, top, left) = _anchored_rectangle()
    sk = s.sketch
    corner = right.end_id
    grab = s.grab_at((20.1, 9.9), 0.5)
    assert grab == DragGrab(GRAB_POINT, corner)
    assert s.begin_drag(grab, (20.0, 10.0))
    for t in ((22.0, 11.0), (27.5, 16.0), (30.0, 20.0)):
        frame = s.drag_to(t)
        assert frame.ok and frame.moved and not frame.partial
    c = sk.points[corner]
    assert (c.x, c.y) == pytest.approx((30.0, 20.0), abs=1e-9)  # exactly under the cursor
    for ln, kind in ((bottom, "h"), (top, "h"), (right, "v"), (left, "v")):
        a, b = sk.points[ln.start_id], sk.points[ln.end_id]
        assert (b.y - a.y if kind == "h" else b.x - a.x) == pytest.approx(0.0, abs=1e-9)
    start = sk.points[bottom.start_id]
    assert (start.x, start.y) == pytest.approx((0.0, 0.0), abs=1e-12)  # anchored corner did not move
    out = s.end_drag()
    assert out.ok and s.dirty
    assert s.history.current.label == "Drag"
    assert s.undo()  # one undo step restores the pre-drag rectangle
    c = s.sketch.points[corner]
    assert (c.x, c.y) == pytest.approx((20.0, 10.0))
    assert s.history.current.label.startswith("Draw Rectangle")


def test_drag_fully_constrained_geometry_stays_put_and_adds_no_undo_step():
    s, (bottom, right, top, left) = _anchored_rectangle()
    assert s.add_dimension(DimensionRequest("line_length", (bottom.id,)), 30.0).ok
    assert s.add_dimension(DimensionRequest("line_length", (right.id,)), 20.0).ok
    assert s.dof_analysis().dof == 0
    snap = s.snapshot()
    corner = right.end_id
    assert s.begin_drag(DragGrab(GRAB_POINT, corner), (30.0, 20.0))
    frame = s.drag_to((45.0, 33.0))
    assert frame.ok and not frame.moved
    out = s.end_drag()
    assert "nothing moved" in out.message
    assert s.snapshot() == snap
    # whole-line drag of a fully constrained line: same
    assert s.begin_drag(DragGrab(GRAB_BODY, top.id), (15.0, 20.0))
    assert not s.drag_to((18.0, 25.0)).moved
    s.end_drag()
    assert s.snapshot() == snap


def test_drag_keeps_dimension_and_moves_along_the_allowed_path():
    s = SketchEditSession(SketchPlane.XY())
    out = s.add_shape("line", [ClickInfo((0.0, 0.0), snap_point_id="origin"), ClickInfo((10.0, 3.0))])
    ln = s.sketch.entities[out.entity_ids[0]]
    assert s.add_dimension(DimensionRequest("line_length", (ln.id,)), 10.0).ok
    end = ln.end_id
    assert s.begin_drag(s.grab_at((s.sketch.points[end].x, s.sketch.points[end].y), 0.5), (9.6, 2.9))
    for t in ((8.0, 6.0), (2.0, 12.0), (-9.0, 5.0)):
        frame = s.drag_to(t)
        assert frame.ok
        p = s.sketch.points[end]
        assert math.hypot(p.x, p.y) == pytest.approx(10.0, abs=1e-8)  # length dimension holds
    p = s.sketch.points[end]
    assert math.atan2(p.y, p.x) == pytest.approx(math.atan2(5.0, -9.0), abs=0.05)  # follows the cursor direction
    s.end_drag()


def test_drag_circle_rim_and_center_and_dimensioned_radius():
    s = SketchEditSession(SketchPlane.XY())
    out = s.add_shape("circle", [ClickInfo((50.0, 0.0)), ClickInfo((55.0, 0.0))])
    cid = out.entity_ids[0]
    circ = s.sketch.entities[cid]
    assert s.grab_at((55.1, 0.0), 0.5) == DragGrab(GRAB_RIM, cid)
    assert s.begin_drag(DragGrab(GRAB_RIM, cid), (55.0, 0.0))
    assert s.drag_to((50.0, 8.0)).ok
    s.end_drag()
    assert circ.radius == pytest.approx(8.0)
    assert s.grab_at((50.0, 0.1), 0.5) == DragGrab(GRAB_POINT, circ.center_id)
    assert s.begin_drag(DragGrab(GRAB_POINT, circ.center_id), (50.0, 0.0))
    s.drag_to((53.0, -4.0))
    s.end_drag()
    c = s.sketch.points[circ.center_id]
    assert (c.x, c.y, circ.radius) == pytest.approx((53.0, -4.0, 8.0))
    assert s.add_dimension(DimensionRequest("diameter", (cid,)), 10.0).ok
    assert s.begin_drag(DragGrab(GRAB_RIM, cid), (61.0, -4.0))
    frame = s.drag_to((70.0, -4.0))
    s.end_drag()
    assert frame.ok and circ.radius == pytest.approx(5.0)


def test_drag_arc_rim_changes_radius_and_keeps_tangent_line():
    sk = Sketch()
    o = sk.add_point(0.0, 0.0, fixed=True)
    t = sk.add_point(10.0, 0.0)
    ln = sk.add_line(o, t)
    ctr = sk.add_point(10.0, 5.0)
    e = sk.add_point(15.0, 5.0)
    arc = sk.add_arc(ctr, t, e)
    sk.add_constraint(HorizontalConstraint("h", ln.id))
    sk.add_constraint(LineLengthConstraint("len", ln.id, MM(10.0)))
    sk.add_constraint(TangentConstraint("tan", ln.id, arc.id))
    s = SketchEditSession(SketchPlane.XY(), sk)
    assert s.begin_drag(DragGrab(GRAB_RIM, arc.id), (15.0, 5.0))
    assert s.drag_to((18.0, 8.0)).ok
    s.end_drag()
    sk = s.sketch
    c, st, en = sk.points[arc.center_id], sk.points[arc.start_id], sk.points[arc.end_id]
    r = math.hypot(st.x - c.x, st.y - c.y)
    assert r == pytest.approx(math.hypot(en.x - c.x, en.y - c.y), abs=1e-8)
    assert r > 6.0  # grew toward the cursor
    assert c.x == pytest.approx(10.0, abs=1e-8)  # tangency: center straight above the tangent point
    assert (st.x, st.y) == pytest.approx((10.0, 0.0), abs=1e-8)


def test_drag_cancel_restores_and_component_is_local():
    s = SketchEditSession(SketchPlane.XY())
    s.add_shape("rectangle", [ClickInfo((0.0, 0.0)), ClickInfo((20.0, 10.0))])
    out = s.add_shape("rectangle", [ClickInfo((50.0, 0.0)), ClickInfo((70.0, 10.0))])
    snap = s.snapshot()
    other = {pid: (p.x, p.y) for pid, p in s.sketch.points.items() if p.x < 30.0}
    line = s.sketch.entities[out.entity_ids[0]]
    assert s.begin_drag(DragGrab(GRAB_BODY, line.id), (60.0, 0.0))
    assert s._drag.q.size == 8  # only the second rectangle's 4 points are solved
    assert s.drag_to((60.0, -3.0)).moved
    assert all((s.sketch.points[k].x, s.sketch.points[k].y) == v for k, v in other.items())
    assert s.cancel_drag()
    assert s.snapshot() == snap


def test_drag_frame_time_budget_on_connected_sketch():
    """30 rectangles chained into one connected component (240 variables): per-frame time stays interactive."""
    s = SketchEditSession(SketchPlane.XY())
    prev, x = "origin", 0.0
    for i in range(30):
        out = s.add_shape("rectangle", [ClickInfo((x, 0.0), snap_point_id=prev), ClickInfo((x + 20.0, 10.0 + i % 3))])
        assert out.ok
        right = s.sketch.entities[out.entity_ids[1]]
        assert s.add_dimension(DimensionRequest("line_length", (right.id,))).ok
        prev = s.sketch.entities[out.entity_ids[0]].end_id
        x += 20.0
    top = s.sketch.entities[out.entity_ids[2]]
    p = s.sketch.points[top.start_id]
    x0, y0 = p.x, p.y
    assert s.begin_drag(DragGrab(GRAB_POINT, top.start_id), (x0, y0))
    assert s._drag.q.size == 240
    times = []
    for k in range(40):
        frame = s.drag_to((x0 + 0.4 * k, y0 + 0.2 * k))
        assert frame.ok
        times.append(frame.elapsed_ms)
    s.end_drag()
    res = s.sketch.solve()
    assert res.is_valid and res.max_residual_mm < 1e-8
    # Budget is ~8 ms/frame (measured ~2 ms); the bound is loose so a busy machine does not fail it.
    assert statistics.median(times) < 25.0, f"median drag frame {statistics.median(times):.1f} ms"


def test_isolated_unconstrained_line_drags_freely():
    s = SketchEditSession(SketchPlane.XY())
    out = s.add_shape("line", [ClickInfo((5.0, 5.0)), ClickInfo((15.0, 7.0))])
    ln = s.sketch.entities[out.entity_ids[0]]
    assert s.grab_at((10.0, 6.0), 0.5) == DragGrab(GRAB_BODY, ln.id)
    assert s.begin_drag(DragGrab(GRAB_BODY, ln.id), (10.0, 6.0))
    assert s.drag_to((12.0, 1.0)).moved
    s.end_drag()
    a, b = s.sketch.points[ln.start_id], s.sketch.points[ln.end_id]
    assert (a.x, a.y, b.x, b.y) == pytest.approx((7.0, 0.0, 17.0, 2.0))


def test_fixed_point_cannot_be_dragged():
    s = SketchEditSession(SketchPlane.XY())
    assert not s.begin_drag(DragGrab(GRAB_POINT, "origin"), (0.0, 0.0))
    assert not s.dragging


def test_minimal_conflict_core_drops_innocent_constraints_and_respects_budget():
    s, (bottom, right, top, left) = _anchored_rectangle()
    assert s.add_dimension(DimensionRequest("line_length", (bottom.id,)), 30.0).ok
    assert s.add_dimension(DimensionRequest("line_length", (right.id,)), 20.0).ok
    corner = right.end_id
    out = s.add_dimension(DimensionRequest("distance", (corner, "origin")), 5.0)
    assert not out.ok
    kinds = sorted(type(c).__name__ for c in s.sketch.constraints if c.id in out.conflict_ids)
    # |corner| >= 30 - 20 = 10 > 5 needs only the anchor, both lengths and the new distance: H/V are innocent
    assert len(out.conflict_ids) == 4
    assert "HorizontalConstraint" not in kinds and "VerticalConstraint" not in kinds
    assert out.conflict_ids[-1].startswith("c_dim")

    # Directly on the sketch: the full set first, then the minimal core; a zero budget returns the full set
    sk = Sketch()
    p0 = sk.add_point(0.0, 0.0, fixed=True)
    p1 = sk.add_point(10.0, 0.5)
    ln = sk.add_line(p0, p1)
    sk.add_constraint(HorizontalConstraint("h", ln.id))
    sk.add_constraint(DistanceConstraint("d1", p0.id, p1.id, MM(20.0)))
    # 15 mm across with a 20 mm length is only possible if the line tilts, which H forbids: all 3 needed
    sk.add_constraint(HorizontalDistanceConstraint("hd", p0.id, p1.id, MM(15.0)))
    p_free = sk.add_point(50.0, 50.0)
    ln2 = sk.add_line(p0, p_free)
    sk.add_constraint(VerticalConstraint("innocent", ln2.id))  # unrelated, consistent
    assert not sk.solve().is_valid
    full = sk.diagnose()
    # The linear diagnosis misses H (zero residual and no first-order weight at the compromise) ...
    assert set(full.constraint_ids) == {"d1", "hd"}
    # ... the minimal pass verifies {d1, hd} does not conflict alone, widens to the connected constraints
    # and filters: all three are needed, the unrelated vertical is not.
    core = sk.minimize_diagnosis(full, focus_ids=["hd"])
    assert core.minimal and set(core.constraint_ids) == {"h", "d1", "hd"}
    # Over budget: the verified (widened) set is reported unminimized
    capped = sk.minimize_diagnosis(full, budget_s=0.0)
    assert not capped.minimal and set(capped.constraint_ids) == {"h", "d1", "hd"}

    # A pair that conflicts on its own: the horizontal constraint is dropped from the core
    sk2 = Sketch()
    a0 = sk2.add_point(0.0, 0.0, fixed=True)
    a1 = sk2.add_point(10.0, 0.5)
    l2 = sk2.add_line(a0, a1)
    sk2.add_constraint(HorizontalConstraint("h", l2.id))
    sk2.add_constraint(DistanceConstraint("d1", a0.id, a1.id, MM(20.0)))
    sk2.add_constraint(HorizontalDistanceConstraint("hd", a0.id, a1.id, MM(30.0)))
    assert not sk2.solve().is_valid
    core2 = sk2.minimize_diagnosis(sk2.diagnose(), focus_ids=["hd"])
    assert set(core2.constraint_ids) == {"d1", "hd"}


def test_minimal_redundancy_core():
    sk = Sketch()
    pts, lines = sk.add_rectangle(0.0, 0.0, 40.0, 20.0)
    bottom, right, top, left = lines
    sk.add_constraint(ParallelConstraint("par", bottom.id, top.id))
    assert sk.solve().is_valid
    full = sk.diagnose(focus_ids=["par"])
    core = sk.minimize_diagnosis(full, focus_ids=["par"])
    assert core.minimal
    # "par" is implied by the two horizontals (removing either breaks the dependency)
    h_ids = {c.id for c in sk.constraints if isinstance(c, HorizontalConstraint)}
    assert set(core.constraint_ids) == h_ids | {"par"}

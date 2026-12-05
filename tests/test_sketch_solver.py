"""Tests for deterministic 2D sketch constraint solver and OCCT wire/face builder."""

import math
import pytest
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

from cad_core.modeling.planes import SketchPlane
from cad_core.sketch import (
    AngleConstraint,
    CoincidentConstraint,
    DiameterConstraint,
    DistanceConstraint,
    EqualConstraint,
    HorizontalConstraint,
    ParallelConstraint,
    PerpendicularConstraint,
    RadiusConstraint,
    Sketch,
    SolveStatus,
    TangentConstraint,
    VerticalConstraint,
    sketch_to_faces,
)
from cad_core.units import Angle, Length


def _face_area(face) -> float:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return float(props.Mass())


def test_rectangle_fully_constrained_and_dof():
    sk = Sketch(name="Rect")
    sk.add_rectangle(0.0, 0.0, 60.0, 40.0, width_name="w", height_name="h")
    res = sk.solve()
    assert res.status == SolveStatus.FULLY_CONSTRAINED
    assert res.dof == 0
    assert res.max_residual_mm < 1e-8

    sk.set_dimension("w", Length.from_mm(85.0))
    res2 = sk.solve()
    assert res2.status == SolveStatus.FULLY_CONSTRAINED
    faces = sketch_to_faces(sk, SketchPlane.XY())
    assert len(faces) == 1
    assert _face_area(faces[0]) == pytest.approx(85.0 * 40.0, rel=1e-4)


def test_under_constrained_reports_positive_dof():
    sk = Sketch()
    p0 = sk.add_point(0.0, 0.0, fixed=True)
    p1 = sk.add_point(10.0, 2.0)
    l0 = sk.add_line(p0, p1)
    sk.add_constraint(HorizontalConstraint("h", l0.id))
    res = sk.solve()
    assert res.status == SolveStatus.UNDER_CONSTRAINED
    assert res.dof == 1


def test_conflicting_constraints_detected():
    sk = Sketch()
    p0 = sk.add_point(0.0, 0.0, fixed=True)
    p1 = sk.add_point(10.0, 0.0)
    l0 = sk.add_line(p0, p1)
    sk.add_constraint(HorizontalConstraint("h", l0.id))
    sk.add_constraint(DistanceConstraint("d1", p0.id, p1.id, Length.from_mm(20.0)))
    sk.add_constraint(DistanceConstraint("d2", p0.id, p1.id, Length.from_mm(30.0)))
    res = sk.solve()
    assert res.status == SolveStatus.CONFLICTING
    assert not res.is_valid


def test_perpendicular_parallel_angle_and_tangent_constraints():
    sk = Sketch()
    p0 = sk.add_point(0.0, 0.0, fixed=True)
    p1 = sk.add_point(30.0, 1.0)
    p2 = sk.add_point(29.0, 20.0)
    p3 = sk.add_point(1.0, 22.0)
    l0 = sk.add_line(p0, p1)
    l1 = sk.add_line(p1, p2)
    l2 = sk.add_line(p2, p3)
    l3 = sk.add_line(p3, p0)

    sk.add_constraint(HorizontalConstraint("h0", l0.id))
    sk.add_constraint(PerpendicularConstraint("perp", l0.id, l1.id))
    sk.add_constraint(ParallelConstraint("par", l0.id, l2.id))
    sk.add_constraint(AngleConstraint("ang", l0.id, l3.id, Angle.from_degrees(90.0)))
    sk.add_constraint(DistanceConstraint("w", p0.id, p1.id, Length.from_mm(40.0)))
    sk.add_constraint(DistanceConstraint("h", p1.id, p2.id, Length.from_mm(20.0)))
    sk.add_constraint(EqualConstraint("eq_top_bot", l0.id, l2.id))

    res = sk.solve()
    assert res.is_valid
    assert res.max_residual_mm < 1e-6
    assert abs(p2.x - 40.0) < 1e-4
    assert abs(p2.y - 20.0) < 1e-4

    # Tangent line to circle test
    sk2 = Sketch()
    c_pt = sk2.add_point(0.0, 10.0, fixed=True)
    circ = sk2.add_circle(c_pt, 5.0)
    sk2.add_constraint(RadiusConstraint("r", circ.id, Length.from_mm(10.0)))

    a0 = sk2.add_point(-20.0, 3.0)
    a1 = sk2.add_point(20.0, 2.0)
    ln = sk2.add_line(a0, a1)
    sk2.add_constraint(HorizontalConstraint("lh", ln.id))
    sk2.add_constraint(TangentConstraint("tan", ln.id, circ.id))
    res_tan = sk2.solve()
    assert res_tan.is_valid
    assert abs(a0.y - 0.0) < 1e-4 or abs(a0.y - 20.0) < 1e-4


def test_face_with_circular_hole_and_arc_and_spline():
    sk = Sketch()
    sk.add_rectangle(0.0, 0.0, 50.0, 30.0)
    hc = sk.add_point(25.0, 15.0, fixed=True)
    hole = sk.add_circle(hc, 5.0)
    sk.add_constraint(DiameterConstraint("hd", hole.id, Length.from_mm(10.0)))

    faces = sketch_to_faces(sk, SketchPlane.XY())
    assert len(faces) == 1
    expected = 50.0 * 30.0 - math.pi * 5.0 ** 2
    assert _face_area(faces[0]) == pytest.approx(expected, rel=1e-3)

    # Closed spline + arc face test
    sk_arc = Sketch()
    p0 = sk_arc.add_point(0.0, 0.0, fixed=True)
    p1 = sk_arc.add_point(20.0, 0.0, fixed=True)
    pc = sk_arc.add_point(10.0, 0.0, fixed=True)
    sk_arc.add_line(p0, p1)
    sk_arc.add_arc(pc, p1, p0, ccw=True)
    faces_arc = sketch_to_faces(sk_arc, SketchPlane.XY())
    assert len(faces_arc) == 1
    assert _face_area(faces_arc[0]) == pytest.approx(0.5 * math.pi * 10.0 ** 2, rel=1e-3)

    sk_sp = Sketch()
    pts = [
        sk_sp.add_point(0.0, 0.0, fixed=True),
        sk_sp.add_point(20.0, 2.0, fixed=True),
        sk_sp.add_point(22.0, 15.0, fixed=True),
        sk_sp.add_point(2.0, 14.0, fixed=True),
    ]
    sk_sp.add_spline(pts, degree=3, closed=True)
    faces_sp = sketch_to_faces(sk_sp, SketchPlane.XY())
    assert len(faces_sp) == 1
    assert _face_area(faces_sp[0]) > 200.0

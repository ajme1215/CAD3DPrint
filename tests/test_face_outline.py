"""Corners and middle of a flat side (docs/AI_HELPER_PLAN.md, step 3)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeWire, BRepBuilderAPI_Transform
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Elips, gp_Pnt, gp_Trsf, gp_Vec

from cad_core.modeling.face_outline import face_outline, faces_looking
from cad_core.modeling.operations import get_indexed_edges, inspect_edge

TOP = (0, 0, 1)


def prism(points, high=10.0):
    poly = BRepBuilderAPI_MakePolygon()
    for x, y in points:
        poly.Add(gp_Pnt(x, y, 0))
    poly.Close()
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(poly.Wire()).Face(), gp_Vec(0, 0, high)).Shape()


def box(x, y, z, w, d, h):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), w, d, h).Shape()


def rod(x, y, z, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), r, h).Shape()


def cut(a, b):
    return BRepAlgoAPI_Cut(a, b).Shape()


def join(a, b):
    return BRepAlgoAPI_Fuse(a, b).Shape()


def upright(shape):
    return [e for i, e in enumerate(get_indexed_edges(shape)) if inspect_edge(shape, i).curve_type == "Line" and abs(_way(shape, i)[2]) > 0.99]


def _way(shape, i):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopoDS import TopoDS

    d = BRepAdaptor_Curve(TopoDS.Edge_s(get_indexed_edges(shape)[i])).Line().Direction()
    return d.X(), d.Y(), d.Z()


def softened(shape, size, tool=BRepFilletAPI_MakeFillet, count=None):
    make = tool(shape)
    for e in upright(shape)[:count]:
        make.Add(size, e)
    return make.Shape()


def outline(shape, way=TOP):
    (face,) = faces_looking(shape, way)
    return face_outline(shape, face)


def world(o, uvs):
    return sorted(tuple(round(float(v), 6) + 0.0 for v in o.plane.to_3d_tuple(*uv)) for uv in uvs)


def spots(shape, distance, way=TOP):
    o = outline(shape, way)
    return world(o, [c.inside(distance) for c in o.corners])


PLATE = [(0, 0), (60, 0), (60, 40), (0, 40)]
FOUR = [(5, 5, 10), (5, 35, 10), (55, 5, 10), (55, 35, 10)]


def test_a_plate():
    assert spots(prism(PLATE), 5) == FOUR
    o = outline(prism(PLATE))
    assert o.evenly and o.middle == pytest.approx((30, 20)) and o.odd == 0


@pytest.mark.parametrize("way, corners", [((0, 0, -1), 0), ((1, 0, 0), 60), ((-1, 0, 0), 0), ((0, -1, 0), 0), ((0, 1, 0), 40)])
def test_every_side_of_a_plate(way, corners):
    shape = prism(PLATE)
    at = np.array(spots(shape, 2, way))
    axis = int(np.argmax(np.abs(way)))
    size = np.array([60, 40, 10])
    assert len(at) == 4 and (at[:, axis] == corners).all()
    for k in {0, 1, 2} - {axis}:
        assert sorted(at[:, k]) == [2, 2, size[k] - 2, size[k] - 2]


def test_rounded_and_beveled_corners_count_as_what_they_were_made_from():
    assert spots(softened(prism(PLATE), 6), 5) == FOUR
    assert spots(softened(prism(PLATE), 6, BRepFilletAPI_MakeChamfer), 5) == FOUR
    assert spots(softened(prism(PLATE), 4, count=1), 5) == FOUR
    assert spots(softened(prism(PLATE), 4, BRepFilletAPI_MakeChamfer, count=3), 5) == FOUR
    assert outline(softened(prism(PLATE), 6)).evenly


def test_an_octagon_has_eight_corners_and_a_slot_and_a_disc_none():
    ring = [(20 * math.cos(math.radians(45 * k)), 20 * math.sin(math.radians(45 * k))) for k in range(8)]
    assert len(outline(prism(ring)).corners) == 8
    assert outline(rod(3, 4, 0, 20, 5)).corners == () and outline(rod(3, 4, 0, 20, 5)).middle == pytest.approx((3, 4))
    slot = join(join(box(0, 0, 0, 40, 20, 5), rod(0, 10, 0, 10, 5)), rod(40, 10, 0, 10, 5))
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    one = ShapeUpgrade_UnifySameDomain(slot)
    one.Build()
    o = outline(one.Shape())
    assert o.corners == () and o.odd == 0 and o.evenly and o.middle == pytest.approx((20, 10))


def test_only_corners_that_point_out():
    l_shape = prism([(0, 0), (50, 0), (50, 15), (15, 15), (15, 50), (0, 50)])
    assert spots(l_shape, 3) == [(3, 3, 10), (3, 47, 10), (12, 47, 10), (47, 3, 10), (47, 12, 10)]
    assert not outline(l_shape).evenly
    notch = cut(prism(PLATE), box(25, 30, -1, 10, 20, 20))
    assert len(outline(notch).corners) == 6 and not outline(notch).evenly


def test_corners_that_are_not_square():
    way = outline(prism([(0, 0), (60, 0), (45, 30), (15, 30)]))
    assert len(way.corners) == 4 and not way.evenly
    for c in way.corners:
        p = np.array(c.inside(4))
        for d in (c.before, c.after):
            rel = p - np.array(c.at)
            assert d[0] * rel[1] - d[1] * rel[0] == pytest.approx(4)  # 4 mm to the left of both edges


def test_holes_in_the_side_change_nothing():
    shape = cut(cut(prism(PLATE), rod(10, 10, -1, 4, 30)), box(40, 20, -1, 8, 8, 30))
    assert spots(shape, 5) == FOUR and outline(shape).middle == pytest.approx((30, 20)) and outline(shape).evenly


def test_a_straight_edge_in_pieces_is_one():
    shape = prism([(0, 0), (20, 0), (45, 0), (60, 0), (60, 40), (0, 40), (0, 13)])
    assert spots(shape, 5) == FOUR and outline(shape).evenly


def test_a_corner_at_a_curve_is_counted_apart():
    half = cut(rod(0, 0, 0, 20, 5), box(-30, -30, -1, 60, 30, 20))
    o = outline(half)
    assert o.corners == () and o.odd == 2 and not o.evenly


def test_an_ellipse():
    edge = BRepBuilderAPI_MakeEdge(gp_Elips(gp_Ax2(gp_Pnt(5, 6, 0), gp_Dir(0, 0, 1)), 20, 10)).Edge()
    shape = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(edge).Wire()).Face(), gp_Vec(0, 0, 4)).Shape()
    o = outline(shape)
    assert o.corners == () and o.evenly and o.middle == pytest.approx((5, 6), abs=1e-6)


def test_a_turned_part_and_a_mirrored_one():
    turn = gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(3, 2, 1), gp_Dir(1, 2, 3)), 0.7)
    mirror = gp_Trsf()
    mirror.SetMirror(gp_Ax2(gp_Pnt(1, 0, 0), gp_Dir(1, 0.3, 0)))
    for move in (turn, mirror):
        shape = BRepBuilderAPI_Transform(prism(PLATE), move, True).Shape()
        up = gp_Vec(0, 0, 1).Transformed(move)
        got = np.array(spots(shape, 5, (up.X(), up.Y(), up.Z())))
        want = np.array([(p.X(), p.Y(), p.Z()) for p in (gp_Pnt(*q).Transformed(move) for q in FOUR)])
        assert max(np.linalg.norm(got - w, axis=1).min() for w in want) < 1e-5 and len(got) == 4


def test_which_faces_look_up():
    plate = prism(PLATE)
    assert len(faces_looking(join(plate, box(20, 10, 10, 10, 10, 10)), TOP)) == 2  # a block on a plate
    assert len(faces_looking(prism([(0, 0), (50, 0), (50, 15), (15, 15), (15, 50), (0, 50)]), (0, 1, 0))) == 2  # an angle bracket
    assert len(faces_looking(cut(plate, box(5, 5, 3, 50, 30, 20)), TOP)) == 2  # an open box: the rim and the floor
    drilled = cut(plate, rod(30, 20, 5, 4, 20))
    assert len(faces_looking(drilled, TOP)) == 1  # the floor of a hole is not meant
    assert len(faces_looking(cut(drilled, rod(30, 20, 7, 8, 20)), TOP)) == 1  # nor the ledge in a stepped one
    assert faces_looking(rod(0, 0, 0, 5, 5), (1, 0, 0)) == []
    assert len(faces_looking(cut(plate, box(10, -5, 3, 40, 50, 4)), TOP)) == 1  # the floor of a tunnel is not seen from above
    short_roof = cut(cut(plate, box(10, -5, 3, 60, 50, 4)), box(40, -5, 3, 30, 50, 20))
    assert len(faces_looking(short_roof, TOP)) == 2  # here a part of the floor is

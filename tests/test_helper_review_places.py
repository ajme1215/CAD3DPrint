"""What the review of 2026-12-25 found in the places: questions without an answer, a recess that breaks out below, left on the back."""

from __future__ import annotations

import pytest

from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.gp import gp_Pnt, gp_Vec
from assistant.order import EVENLY, THROUGH, Order, Place
from cad_core.modeling import face_outline as outline_module
from cad_core.modeling import operations
from cad_core.modeling.face_outline import face_outline
from cad_core.modeling.feature_edit import SolidFeatureSession
from cad_core.modeling.hole_fit import HoleRoom
from tests.test_face_outline import PLATE, box, cut, prism, rod
from tests.test_helper_places import at, look
from tests.test_helper_rows_edges_heads import row
from tests.test_tools_core import face_at, plate

LONG = [(0, 0), (100, 0), (100, 20), (0, 20)]
MID = {"place": Place.MIDDLE, "middle_ok": True}


@pytest.mark.parametrize("order, shape", [
    (row(count=2, size=25.0, spacing=40.0), prism(LONG)),  # wider than the plate
    (row(count=10, size=12.0, spacing=EVENLY), prism(LONG)),  # too many
    (row(count=2, edge=10.0, edge_of="left", edge2=10.0, edge2_of="front"), cut(prism(PLATE), rod(10, 10, -1, 4, 20))),  # the first place is taken
])
def test_b1_the_question_can_be_answered(order, shape):
    q = look(order, shape).question
    after = [look(order.typed(q.key, str(v)) if q.key == "how_many" else order.with_size(q.key, v / 2), shape) for v in range(2, 50)]
    assert any(f.centers or f.question.key != q.key for f in after), q.text


def test_b2_the_recess_breaks_out_below():
    step = cut(prism(PLATE), box(33, -1, -1, 40, 50, 8))  # 10 thick, 3 thick from x = 33 on; the recess reaches to x = 36
    order = Order(size=5.0, depth=THROUGH, rim="counterbore", rim_width=12.0, rim_depth=5.0, **MID)
    assert look(order, step).question is not None


def test_b2_must_not_go_through_a_slanted_underside():
    poly = BRepBuilderAPI_MakePolygon()
    for x, z in [(0, 0), (60, 18), (60, 20), (0, 20)]:
        poly.Add(gp_Pnt(x, 0, z))
    poly.Close()
    wedge = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(poly.Wire()).Face(), gp_Vec(0, 40, 0)).Shape()
    assert look(Order(size=10.0, depth=10.5, blind=True, **MID), wedge).question is not None  # 9.5 thick at the rim


def test_b3_left_on_the_back_side():
    order = Order(size=2.0, depth=3.0, place=Place.FROM_ONE_EDGE, edge=4.0, edge_of="left", edge2=3.0, edge2_of="top", side="back")
    found = look(order, prism(PLATE))
    assert found.question is not None or found.notes or at(found) == [(56, 40, 7)]


def test_b4_the_note_says_the_size_that_is_made():
    order = Order(depth=THROUGH, rim="counterbore", place=Place.MIDDLE).with_screw("M5").typed("rim_depth", "3")
    assert not any("5.4 mm deep" in n for n in order.notes)


def test_b5_a_typed_recess_stays():
    s = SolidFeatureSession(plate(holes=()), "hole")
    s.set_placement_face(face_at(s.pick_shape(), z=10))
    s.set_fields(hole_type="counterbore", extent="through_all")
    s.apply_preset("#12", "normal")
    s.set_fields(cbore_diameter=11.5, cbore_depth=6.0)
    s.apply_preset("#12", "close")
    assert (s.feature.cbore_diameter.mm, s.feature.cbore_depth.mm) == (11.5, 6.0)


def test_b6_evenly_means_the_same_room_at_both_ends():
    tab = prism([(0, 0), (80, 0), (80, 10), (60, 10), (60, 40), (0, 40)])  # 60 wide where the row is
    found = look(row(count=3, spacing=EVENLY, edge=25.0, edge_of="front", size=4.0, middle_ok=True), tab)
    assert found.question is not None or at(found) == [(15, 25, 10), (30, 25, 10), (45, 25, 10)]


SLOT = cut(prism(PLATE), box(5, 15, -1, 50, 10, 20))  # 60 x 40 with a slot along its middle


@pytest.mark.parametrize("order, shape", [
    (row(count=3, spacing=15.0), SLOT),
    (row(count=4, spacing=15.0, edge=20.0, edge_of="front"), SLOT),
    (row(count=2, size=60.0, spacing=70.0), prism(LONG)),
    (row(count=2, size=5.0, rim="counterbore", rim_width=22.0, rim_depth=2.0, spacing=40.0), prism(LONG)),
    (Order(size=25.0, depth=THROUGH, place=Place.FROM_ONE_EDGE, edge=10.0, edge_of="left", edge2=10.0, edge2_of="front"), prism(LONG)),
    (Order(size=25.0, depth=THROUGH, place=Place.EACH_CORNER, edge=8.0), prism(LONG)),
    (Order(size=5.0, depth=THROUGH, place=Place.EACH_CORNER, edge=45.0), prism(PLATE)),
])
def test_answers_always_lead_to_holes(order, shape):
    """Whatever is asked, some answer brings it further, and at the end there are holes that fit."""
    tries = [0.5, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40]
    for _ in range(6):
        found = look(order, shape)
        if found.centers:
            return
        q = [*order.questions(), found.question][0]
        nexts = [order.choose(q, k) for k in range(len(q.choices))]
        nexts += [order.typed(q.key, str(v)) for v in tries if q.key in ("edge", "edge2", "size", "spacing") or q.key == "how_many" and v == int(v) >= 2 or q.key == "rim_width" and v > order.size]
        assert nexts, q
        asked = {o: look(o, shape) for o in nexts}
        order = next((o for o, f in asked.items() if f.centers), None) or next(o for o, f in asked.items() if [*o.questions(), f.question][0].key != q.key)
    raise AssertionError("still no holes")


@pytest.mark.parametrize("choice, x", [(0, 56), (1, 4)])
def test_left_on_the_back_is_asked(choice, x):
    order = Order(size=2.0, depth=3.0, place=Place.FROM_ONE_EDGE, edge=4.0, edge_of="left", edge2=3.0, edge2_of="top", side="back")
    question = look(order, prism(PLATE)).question
    assert question.key == "seen_from" and at(look(order.choose(question, choice), prism(PLATE))) == [(x, 40, 7)]
    assert look(Order(size=2.0, depth=3.0, place=Place.FROM_ONE_EDGE, edge=4.0, edge_of="top", edge2_of="middle", side="back"), prism(PLATE)).centers  # not needed here


def test_the_panel_warns_of_a_recess_that_breaks_out_below():
    step = cut(prism(PLATE), box(33, -1, -1, 40, 50, 8))
    room = HoleRoom(step, face_outline(step, face_at(step, z=10)).plane, (0.0, 0.0, -1.0), 1e7, 6.0, 2.5)
    x, y = room.plane.to_local((30.0, 20.0, 10.0))
    assert room.thickness((x, y)) == pytest.approx(10) and room.thickness((x, y), 6.0) == pytest.approx(3)
    assert room.head_breaks_out((x, y), 5.0, straight=True) and not room.head_breaks_out((x, y), 1.5, straight=True)
    assert room.head_breaks_out((x, y), 6.5, straight=False) and not room.head_breaks_out((x, y), 3.5, straight=False)  # only as wide as 4.25 half way down


def test_finding_the_sides_lists_the_faces_once(monkeypatch):
    """It was done again for every face: a second for a part with 900 of them, at every answer."""
    calls = []
    real = outline_module.get_indexed_faces
    monkeypatch.setattr(outline_module, "get_indexed_faces", lambda shape: (calls.append(1), real(shape))[1])
    monkeypatch.setattr(operations, "get_indexed_faces", lambda shape: (calls.append(1), real(shape))[1])
    part = prism(PLATE)
    for k in range(8):
        part = cut(part, rod(5 + 5 * k, 30, -1, 1, 20))
    part = cut(part, box(20, 5, 5, 10, 5, 10))
    assert len(outline_module.faces_looking(part, (0, 0, 1))) == 2  # the top and the floor of the pocket
    assert len(calls) <= 2

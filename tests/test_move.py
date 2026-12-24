"""Move: the whole part is turned and shifted, and what was picked on it stays on the same place of it."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from OCP.BRepAdaptor import BRepAdaptor_Curve

from cad_core import Length, PartDocument, Sketch, SketchFeature, SketchPlane
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.feature_edit import SolidFeatureSession
from cad_core.modeling.features import (
    BooleanFeature,
    BooleanOp,
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    HoleFeature,
    OperationType,
)
from cad_core.modeling.face_picks import face_pick
from cad_core.modeling.lay_flat import choose, standing
from cad_core.modeling.operations import _volume, analyze_shape, boolean_common, get_indexed_edges, get_indexed_faces, inspect_edge, inspect_face
from cad_core.modeling.placement import Placement
from cad_core.modeling.references import FaceRef
from cad_core.modeling.size_links import SizeRef
from cad_core.modeling.sizes import change_sizes, list_sizes, name_size, type_name_value, type_size
from cad_core.modeling.tool_edit import MSG_TOOL_INPUT, ToolSession
from cad_core.modeling.tool_features import MirrorFeature, MoveFeature
from cad_core.units import Angle
from tests.test_kernel_review import Part
from tests.test_lay_flat import box_of
from tests.test_thread_core import bolt, round_at
from tests.test_tools_core import edge_at, face_at, plate, reloaded, status

mm = Length.from_mm

#: Two Moves that have nothing in common: every pick is made after the first and must be right after the second
FIRST = dict(dx=30.0, dy=-12.0, dz=7.0, rx=0.0, ry=90.0, rz=0.0)
SECOND = dict(dx=-55.0, dy=4.0, dz=21.0, rx=25.0, ry=-40.0, rz=110.0)


def move(doc: PartDocument, **fields) -> str:
    s = ToolSession(doc, "move")
    res = s.update(**fields)
    assert res.ok, res.message
    fid, label = s.commit(doc)
    assert label.startswith("Add Move")
    assert doc.rebuild().success, [x.message for x in doc.last_build.feature_statuses]
    return fid


def change(doc: PartDocument, fid: str, **fields) -> None:
    s = ToolSession(doc, "move", feature_id=fid)
    res = s.update(**fields)
    assert res.ok, res.message
    s.commit(doc)
    build = doc.rebuild()
    assert build.success, [x.message for x in build.feature_statuses]
    assert not [x.warning for x in build.feature_statuses if x.warning]


def place_of(doc: PartDocument) -> Placement:
    return doc.last_build.places["body:Main"]


def same_body(a, b) -> None:
    """The same shape at the same place."""
    va, vb = _volume(a), _volume(b)
    assert va == pytest.approx(vb, rel=1e-6)
    assert _volume(boolean_common(a, b)) == pytest.approx(va, rel=1e-5)
    assert len(get_indexed_faces(a)) == len(get_indexed_faces(b))


# ---- Where the part goes --------------------------------------------------------------------------------------


def test_it_is_shifted_and_turned_about_its_middle():
    doc = plate(holes=())  # X 0..40, Y 0..20, Z 0..10
    fid = move(doc, dx=5.0, dy=-3.0, dz=2.0)
    lo, hi = box_of(doc.last_build.shape)
    assert lo == pytest.approx([5, -3, 2], abs=1e-6) and hi == pytest.approx([45, 17, 12], abs=1e-6)
    change(doc, fid, dx=0.0, dy=0.0, dz=0.0, rz=90.0)
    lo, hi = box_of(doc.last_build.shape)
    assert lo == pytest.approx([10, -10, 0], abs=1e-6) and hi == pytest.approx([30, 30, 10], abs=1e-6)


@pytest.mark.parametrize("field, corner", [("rx", (40, 0, 0)), ("ry", (0, 20, 0)), ("rz", (0, 0, 10))])
def test_a_turn_is_against_the_clock_about_the_origin(field, corner):
    """Seen from the tip of the arrow: X goes to Y, Y to Z, Z to X. The far corner on the axis stays."""
    doc = plate(holes=())
    move(doc, about="origin", **{field: 90.0})
    lo, hi = box_of(doc.last_build.shape)
    want = {"rx": ([0, -10, 0], [40, 0, 20]), "ry": ([0, 0, -40], [10, 20, 0]), "rz": ([-20, 0, 0], [0, 40, 10])}[field]
    assert lo == pytest.approx(want[0], abs=1e-6) and hi == pytest.approx(want[1], abs=1e-6)
    assert place_of(doc).point(corner) == pytest.approx(corner)


def test_the_turns_come_in_the_order_x_y_z_and_then_the_shift():
    doc = plate(holes=())
    move(doc, about="origin", rx=90.0, rz=90.0, dx=100.0)
    # X: (0, 20, 0) -> (0, 0, 20); Z leaves it there; then 100 along X
    assert place_of(doc).point((0, 20, 0)) == pytest.approx((100, 0, 20))
    assert place_of(doc).point((40, 0, 0)) == pytest.approx((100, 40, 0))


def test_the_part_keeps_its_size_and_a_turn_there_and_back_is_exact():
    doc = plate()
    before = analyze_shape(doc.last_build.shape)
    move(doc, **SECOND)
    after = analyze_shape(doc.last_build.shape)
    assert after.volume_mm3 == pytest.approx(before.volume_mm3) and after.surface_area_mm2 == pytest.approx(before.surface_area_mm2)
    doc = plate()
    for _ in range(4):
        move(doc, rx=90.0)
    assert box_of(doc.last_build.shape)[0].tolist() == pytest.approx([0, 0, 0], abs=1e-6)
    assert place_of(doc).stays


def test_nothing_typed_is_a_hint_and_a_click_on_the_part_does_nothing():
    doc = plate()
    s = ToolSession(doc, "move")
    assert s.missing_input() == MSG_TOOL_INPUT["move"]
    for click in (s.click_face, s.click_edge):
        with pytest.raises(FeatureError, match="nothing to pick"):
            click(0)
    fid = move(doc, dx=5.0)
    change(doc, fid, dx=0.0)  # a Move that was there may be set to nothing
    assert status(doc, fid).message == "Not moved: every number is 0"
    doc = PartDocument(name="Empty")
    s = ToolSession(doc, "move")
    assert not s.update(dx=5.0).ok


# ---- What was made on the moved part --------------------------------------------------------------------------


def _face_sketch(doc, face: int, circles):
    """A sketch on a face of the part, like the window starts it."""
    build, n = doc.last_build, len(doc.features)
    plane, ref = SketchPlane.from_shape_face(build.shape, face), build.face_ref(face)
    ref = dataclasses.replace(ref, fallback_plane=plane) if ref is not None else FaceRef.fixed(plane, build.put_at(face))
    sk = Sketch(id=f"sk_{n}", name=f"Sketch {n}")
    for world, r in circles:
        u, v = plane.to_local(world)
        sk.add_circle(sk.add_point(float(u), float(v)), r)
    doc.add_feature(SketchFeature(sk.id, sk.name, plane, sk, face_ref=ref))
    return sk.id


def _on_part(doc, *point) -> tuple[float, float, float]:
    """A place of the plate as drawn, where it is now."""
    return doc.last_build.places.get("body:Main", Placement()).point(point)


def _middle(doc, i) -> np.ndarray:
    return np.array(inspect_face(doc.last_build.shape, i).centroid_mm)


def _face(doc, *point) -> int:
    """The face of the plate as drawn with its middle at ``point``."""
    want = _on_part(doc, *point)
    i = min(range(len(get_indexed_faces(doc.last_build.shape))), key=lambda i: math.dist(_middle(doc, i), want))
    assert math.dist(_middle(doc, i), want) < 1e-6
    return i


def _edge(doc, *point) -> int:
    return edge_at(doc.last_build.shape, *_on_part(doc, *point))


def _boss(doc):
    sid = _face_sketch(doc, _face(doc, 20, 10, 10), [(_on_part(doc, 8, 6, 10), 3.0)])
    doc.add_feature(ExtrudeFeature("boss", "Boss", sid, mm(5.0)))


def _pocket(doc):
    sid = _face_sketch(doc, _face(doc, 40, 10, 5), [(_on_part(doc, 40, 6, 5), 3.0)])
    doc.add_feature(ExtrudeFeature("cut", "Cut", sid, mm(6.0), OperationType.CUT, ExtrudeDirection.REVERSE))


def _hole(doc):
    s = SolidFeatureSession(doc, "hole")
    s.set_placement_face(_face(doc, 20, 10, 10))
    s.add_center_world(_on_part(doc, 12, 7, 10))
    s.set_fields(extent=ExtrudeExtent.THROUGH_ALL.value)
    assert s.update().ok, s.last_preview.message
    s.commit(doc)


def _rounded(kind):
    def make(doc):
        s = SolidFeatureSession(doc, kind)
        s.toggle_edge(_edge(doc, 20, 0, 10))
        s.toggle_edge(_edge(doc, 40, 0, 5))
        assert s.update().ok, s.last_preview.message
        s.commit(doc)

    return make


def _tool(kind, click, **fields):
    def make(doc):
        s = ToolSession(doc, kind)
        for how, point in click:
            (s.click_edge if how == "edge" else s.click_face)((_edge if how == "edge" else _face)(doc, *point))
        res = s.update(**fields)
        assert res.ok, res.message
        s.commit(doc)

    return make


def _up_to(doc):
    """From the bottom face of the plate to the plane of its top: a slab beside it, so the target face counts."""
    top = _face(doc, 20, 10, 10)
    sid = _face_sketch(doc, _face(doc, 20, 10, 0), [(_on_part(doc, 40, 10, 0), 4.0)])
    feat = ExtrudeFeature("up", "Up", sid, mm(1.0), extent=ExtrudeExtent.UP_TO_FACE, up_to_face=doc.last_build.face_ref(top))
    doc.add_feature(feat)


def _on_a_chamfer(doc):
    """A sketch on a face that no feature is known to have made."""
    _rounded("chamfer")(doc)
    doc.rebuild()
    shape = doc.last_build.shape
    faces = range(len(get_indexed_faces(shape)))
    i = next(i for i in faces if doc.last_build.face_ref(i) is None and inspect_face(shape, i).surface_type == "Plane")
    sid = _face_sketch(doc, i, [(_middle(doc, i), 0.3)])
    doc.add_feature(ExtrudeFeature("pin", "Pin", sid, mm(4.0)))


STEPS = {
    "boss": _boss,
    "pocket": _pocket,
    "hole": _hole,
    "fillet": _rounded("fillet"),
    "chamfer": _rounded("chamfer"),
    "shell": _tool("shell", [("face", (20, 10, 10))], thickness=1.5),
    "mirror": _tool("mirror", [("face", (40, 10, 5))]),
    "pattern along an edge": _tool("linear_pattern", [("edge", (20, 0, 0))], sources=[], spacing=30.0, count=2),
    "text": _tool("text", [("face", (20, 10, 10))], text="M3"),
    "up to a face": _up_to,
    "on a chamfer": _on_a_chamfer,
}


@pytest.mark.parametrize("name", STEPS)
def test_what_is_made_on_the_moved_part_goes_along_when_the_move_changes(name):
    doc = plate(holes=())
    fid = move(doc, **FIRST)
    STEPS[name](doc)
    build = doc.rebuild()
    assert build.success, [s.message for s in build.feature_statuses]
    before, first = build.shape, place_of(doc)
    change(doc, fid, **SECOND)
    same_body(first.inverse().then(place_of(doc)).shape(before), doc.last_build.shape)
    # and again when the Move is switched off, comes back after a reload, or is deleted
    doc.set_suppressed(fid, True)
    assert doc.rebuild().success
    same_body(first.inverse().shape(before), doc.last_build.shape)
    doc = reloaded(doc)
    doc.set_suppressed(fid, False)
    assert doc.rebuild().success
    same_body(first.inverse().then(place_of(doc)).shape(before), doc.last_build.shape)
    doc.remove_feature(fid)
    assert doc.rebuild().success
    same_body(first.inverse().shape(before), doc.last_build.shape)


@pytest.mark.parametrize("name", ["boss", "hole", "fillet", "shell", "text", "on a chamfer"])
def test_a_move_that_was_switched_off_when_the_rest_was_made(name):
    doc = plate(holes=())
    fid = move(doc, **SECOND)
    doc.set_suppressed(fid, True)
    doc.rebuild()
    STEPS[name](doc)
    before = doc.rebuild().shape
    doc.set_suppressed(fid, False)
    assert doc.rebuild().success
    same_body(place_of(doc).shape(before), doc.last_build.shape)


@pytest.mark.parametrize("name", ["boss", "hole", "fillet", "chamfer", "shell", "up to a face"])
def test_the_part_may_still_grow_under_the_move(name):
    """The same steps with and without a Move, then a change in the first sketch's extrude."""
    plain, turned = plate(holes=()), plate(holes=())
    move(turned, **SECOND, about="origin")
    for doc in (plain, turned):
        STEPS[name](doc)
        doc.get_feature("ext_1").distance = mm(16.0)
        assert doc.rebuild().success, [s.message for s in doc.last_build.feature_statuses]
    same_body(place_of(turned).shape(plain.last_build.shape), turned.last_build.shape)


# ---- What was made on something that was made on the moved part ------------------------------------------------


def _outline(doc, face: int, corners):
    """A sketch of straight lines on a face; ``corners``: places of the plate as drawn."""
    sid = _face_sketch(doc, face, [])
    feat = doc.get_feature(sid)
    ids = [feat.sketch.add_point(*map(float, feat.plane.to_local(_on_part(doc, *c)))) for c in corners]
    for a, b in zip(ids, ids[1:] + ids[:1]):
        feat.sketch.add_line(a, b)
    return sid


def _block(doc):
    """A block on the top of the plate, X 6..18, Y 5..13, Z 10..15, not in its middle."""
    sid = _outline(doc, _face(doc, 20, 10, 10), [(6, 5, 10), (18, 5, 10), (18, 13, 10), (6, 13, 10)])
    doc.add_feature(ExtrudeFeature("block", "Block", sid, mm(5.0)))


def _pin_at(face, center, r=1.0):
    def make(doc):
        sid = _face_sketch(doc, _face(doc, *face), [(_on_part(doc, *center), r)])
        doc.add_feature(ExtrudeFeature("pin", "Pin", sid, mm(4.0)))

    return make


def _hole_in_block(doc):
    s = SolidFeatureSession(doc, "hole")
    s.set_placement_face(_face(doc, 12, 9, 15))
    s.add_center_world(_on_part(doc, 8, 7, 15))
    s.set_fields(extent=ExtrudeExtent.THROUGH_ALL.value)
    assert s.update().ok, s.last_preview.message
    s.commit(doc)


def _pin_on_a_plane(doc):
    _tool("plane", [("face", (12, 9, 15))], offset=2.0)(doc)
    doc.rebuild()
    fid = doc.features[-1].id
    plane = doc.last_build.tool_planes[fid]
    sk = Sketch(id="on_plane", name="On plane")
    u, v = plane.to_local(_on_part(doc, 8, 7, 17))
    sk.add_circle(sk.add_point(float(u), float(v)), 1.0)
    doc.add_feature(SketchFeature(sk.id, sk.name, plane, sk, face_ref=FaceRef(fid, "plane", plane)))
    doc.add_feature(ExtrudeFeature("pin", "Pin", sk.id, mm(4.0), direction=ExtrudeDirection.REVERSE))


def _chamfer_one_piece(doc):
    """The edge of the block is cut in two by a slot; one of the two is chamfered."""
    sid = _outline(doc, _face(doc, 12, 9, 15), [(9, 4, 15), (11, 4, 15), (11, 14, 15), (9, 14, 15)])
    doc.add_feature(ExtrudeFeature("slot", "Slot", sid, mm(5.0), OperationType.CUT, ExtrudeDirection.REVERSE))
    doc.rebuild()
    s = SolidFeatureSession(doc, "chamfer")
    s.toggle_edge(_edge(doc, 7.5, 5, 15))
    assert s.update(distance=0.5).ok, s.last_preview.message
    s.commit(doc)


ON_THE_BLOCK = {
    "pin on its top": _pin_at((12, 9, 15), (8, 7, 15)),
    "pin on its side": _pin_at((18, 9, 12.5), (18, 7, 13)),
    "hole": _hole_in_block,
    "text": _tool("text", [("face", (12, 9, 15))], text="F", height=4.0),
    "pin on a plane over it": _pin_on_a_plane,
    "pattern along its edge": _tool("linear_pattern", [("edge", (12, 5, 15))], sources=["block"], spacing=14.0, count=2),
    "chamfer on one piece of its edge": _chamfer_one_piece,
}


@pytest.mark.parametrize("name", ON_THE_BLOCK)
def test_what_is_made_on_something_that_was_made_on_the_moved_part_goes_along_too(name):
    doc = plate(holes=())
    fid = move(doc, **FIRST)
    _block(doc)
    doc.rebuild()
    ON_THE_BLOCK[name](doc)
    build = doc.rebuild()
    assert build.success, [s.message for s in build.feature_statuses]
    before, first = build.shape, place_of(doc)
    for turned in (dict(FIRST, dx=99.0), dict(FIRST, rx=180.0), SECOND):  # along the top, half round, anything
        change(doc, fid, **turned)
        same_body(first.inverse().then(place_of(doc)).shape(before), doc.last_build.shape)
    doc = reloaded(doc)
    doc.remove_feature(fid)
    assert doc.rebuild().success
    same_body(first.inverse().shape(before), doc.last_build.shape)


def test_copies_about_a_round_edge_go_the_same_way_round():
    doc = plate(holes=((20.0, 10.0),), dia=6.0)
    fid = move(doc, **FIRST)
    _boss(doc)
    doc.rebuild()
    s = ToolSession(doc, "circular_pattern", source_ids=["boss"])
    shape = s.pick_shape()
    rim = [i for i in s.pickable_edge_indices() if inspect_edge(shape, i).radius_mm == pytest.approx(3.0)]
    top = _on_part(doc, 20, 10, 10)
    s.click_edge(next(i for i in rim if math.dist(_center(shape, i), top) < 1e-6))
    assert s.update(angle=30.0, count=2).ok, s.last_preview.message
    s.commit(doc)
    before, first = doc.rebuild().shape, place_of(doc)
    for turned in (dict(FIRST, rx=180.0), dict(FIRST, ry=-90.0), SECOND):
        change(doc, fid, **turned)
        same_body(first.inverse().then(place_of(doc)).shape(before), doc.last_build.shape)


def _center(shape, i) -> np.ndarray:
    c = BRepAdaptor_Curve(get_indexed_edges(shape)[i]).Circle().Location()
    return np.array([c.X(), c.Y(), c.Z()])


@pytest.mark.parametrize("how", ["switched off", "deleted"])
@pytest.mark.parametrize("name", ["pin on its top", "pin on a plane over it", "mirror about its side", "up to its top"])
def test_when_the_step_under_it_is_gone_it_still_goes_along(name, how):
    """The place it was picked at is a place on the part, not one in the room."""
    more = {
        "mirror about its side": _tool("mirror", [("face", (18, 9, 12.5))]),
        "up to its top": lambda doc: _up_to_the_block(doc),
    }
    doc = plate(holes=())
    fid = move(doc, **FIRST)
    _block(doc)
    doc.rebuild()
    {**ON_THE_BLOCK, **more}[name](doc)
    doc.rebuild()
    if how == "deleted":
        doc.remove_feature("block")
    else:
        doc.set_suppressed("block", True)
    build = doc.rebuild()
    assert build.success and any(s.warning for s in build.feature_statuses)
    before, first = build.shape, place_of(doc)
    doc = reloaded(doc)
    doc.get_feature(fid).dx, doc.get_feature(fid).rz = mm(77.0), Angle.from_degrees(90.0)
    assert doc.rebuild().success
    same_body(first.inverse().then(place_of(doc)).shape(before), doc.last_build.shape)


def _up_to_the_block(doc):
    """A slab beside the plate, from the plane of its bottom to that of the top of the block."""
    top = doc.last_build.face_ref(_face(doc, 12, 9, 15))
    sid = _face_sketch(doc, _face(doc, 20, 10, 0), [(_on_part(doc, 40, 10, 0), 4.0)])
    doc.add_feature(ExtrudeFeature("up", "Up", sid, mm(1.0), extent=ExtrudeExtent.UP_TO_FACE, up_to_face=top))


# ---- What was not moved stays -----------------------------------------------------------------------------------


def _beside_the_part():
    """The plate moved, then a bar from an origin plane with a row of holes 10 mm apart."""
    doc = plate(holes=())
    fid = move(doc, dx=5.0)
    sk = Sketch(id="bar_sk", name="Bar sketch")
    sk.add_rectangle(0.0, 18.0, 50.0, 20.0)
    doc.add_feature(SketchFeature(sk.id, sk.name, SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("bar", "Bar", sk.id, mm(30.0)))
    dots = Sketch(id="dots", name="Dots")
    for x in (10.0, 20.0, 30.0, 40.0):
        dots.add_point(x, 30.0)
    doc.add_feature(SketchFeature(dots.id, dots.name, SketchPlane.XY(offset_z=30.0), dots))
    doc.add_feature(HoleFeature("holes", "Holes", "dots", mm(4.0), extent=ExtrudeExtent.THROUGH_ALL))
    assert doc.rebuild().success
    return doc, fid


def test_something_on_a_chamfer_of_a_part_that_was_not_moved_stays_there():
    doc, fid = _beside_the_part()
    s = SolidFeatureSession(doc, "chamfer")
    s.toggle_edge(edge_at(s.pick_shape(), 25, 38, 30))
    assert s.update(distance=5.0).ok, s.last_preview.message
    s.commit(doc)
    shape = doc.rebuild().shape
    slope = next(i for i in range(len(get_indexed_faces(shape))) if 0.1 < abs((inspect_face(shape, i).normal or (0, 0, 0))[2]) < 0.9)
    doc.lay_flat = choose(doc.last_build, slope)
    stood = standing(doc.last_build, doc.lay_flat)
    sid = _face_sketch(doc, slope, [(_middle(doc, slope), 1.0)])
    doc.add_feature(ExtrudeFeature("pin", "Pin", sid, mm(4.0)))
    doc.rebuild()
    pin = _middle(doc, round_at(doc.last_build.shape, 1.0))
    doc.get_feature(fid).dy = mm(-3.0)
    assert doc.rebuild().success
    assert _middle(doc, round_at(doc.last_build.shape, 1.0)) == pytest.approx(pin)
    doc.remove_feature("pin")
    assert standing(doc.rebuild(), doc.lay_flat).turn == stood.turn


def test_a_measured_hole_of_a_part_that_was_not_moved_is_not_taken_for_the_next_one():
    doc, fid = _beside_the_part()
    s = ToolSession(doc, "measure")
    shape = s.pick_shape()
    walls = [i for i in range(len(get_indexed_faces(shape))) if inspect_face(shape, i).radius_mm == pytest.approx(2.0)]
    s.click_face(next(i for i in walls if inspect_face(shape, i).centroid_mm[0] == pytest.approx(20.0)))
    s.click_face(face_at(shape, x=0))
    assert s.update().ok
    s.commit(doc)
    want = [m.rows for m in doc.rebuild().measurements.values()]
    doc.get_feature(fid).dx = mm(15.0)
    assert doc.rebuild().success
    assert [m.rows for m in doc.last_build.measurements.values()] == want


def test_a_thread_on_a_body_that_was_moved_before_it_was_joined():
    p = Part()
    p.block(0, 10, rects=[(0, 0, 40, 20)])
    p.add(ExtrudeFeature, p.sketch(0, circles=[(60, 10, 4)]), mm(25.0), OperationType.NEW_BODY, body_name="Pin")
    p.add(MoveFeature, dx=mm(-40.0), body_name="Pin")
    p.add(BooleanFeature, BooleanOp.UNION, "Main", "Pin")
    assert p.ok()
    s = ToolSession(p.doc, "thread")
    s.click_face(round_at(s.pick_shape(), 4.0))
    assert s.update().ok, s.last_preview.message
    s.commit(p.doc)
    assert reloaded(p.doc).rebuild().success


def test_a_damaged_place_is_said_in_plain_words():
    doc = plate(holes=())
    move(doc, **FIRST)
    _boss(doc)
    doc.rebuild()
    data = doc.to_dict()
    next(f for f in data["features"] if f.get("face_ref"))["face_ref"]["put"]["turn"] = [[0.0] * 3] * 3
    with pytest.raises(ValueError, match="The file is damaged"):
        PartDocument.from_dict(data)


def test_a_step_before_the_move_can_still_be_edited():
    doc = plate(holes=())
    STEPS["fillet"](doc)
    doc.rebuild()
    fid = next(f.id for f in doc.features if f.name.startswith("Fillet"))
    move(doc, **SECOND)
    s = SolidFeatureSession(doc, "fillet", feature_id=fid)
    assert len(s.picked_edge_indices()) == 2
    assert s.update(radius=2.0).ok
    s.commit(doc)
    plain = plate(holes=())
    STEPS["fillet"](plain)
    plain.features[-1].radius = mm(2.0)
    plain.rebuild()
    same_body(place_of(doc).shape(plain.last_build.shape), doc.rebuild().shape)


def test_copies_of_what_was_made_before_the_move_are_made_on_the_part():
    """A hole and a boss from before the Move, repeated after it."""
    doc = plate(holes=((10.0, 10.0),))
    fid = move(doc, **FIRST)
    s = ToolSession(doc, "linear_pattern", source_ids=["hole_1"])
    s.click_edge(_edge(doc, 20, 0, 0))
    assert s.update(spacing=20.0, count=2).ok, s.last_preview.message
    pattern, _ = s.commit(doc)
    assert not doc.rebuild().feature_statuses[-1].warning
    first, before = place_of(doc), doc.last_build.shape
    same_body(first.shape(plate().last_build.shape), before)
    change(doc, fid, **SECOND)
    same_body(place_of(doc).shape(plate().last_build.shape), doc.last_build.shape)
    # a second Move after the pattern, and a copy of the copy
    again = move(doc, rz=30.0, dx=3.0)
    s = ToolSession(doc, "mirror", source_ids=[pattern])
    s.click_face(_face(doc, 20, 0, 5))
    assert s.update().ok
    change(doc, again, dx=0.0, rz=0.0)


def test_a_thread_on_a_moved_rod_goes_along():
    doc = bolt()
    fid = move(doc, **FIRST)
    s = ToolSession(doc, "thread")
    s.click_face(round_at(s.pick_shape(), 4.0))
    assert s.update().ok, s.last_preview.message
    assert s.feature.face.made_by == "ext_2"
    s.commit(doc)
    before, first = doc.rebuild().shape, place_of(doc)
    volume = _volume(before)
    change(doc, fid, **SECOND)
    moved = first.inverse().then(place_of(doc)).shape(before)
    assert _volume(doc.last_build.shape) == pytest.approx(volume, rel=1e-6)
    assert np.array(box_of(doc.last_build.shape)) == pytest.approx(np.array(box_of(moved)), abs=0.05)
    # the rod is drawn somewhere else: the thread follows its sketch, through the Move
    p = next(iter(doc.get_feature("sk_2").sketch.points.values()))
    p.x += 2.0
    assert doc.rebuild().success and _volume(doc.last_build.shape) == pytest.approx(volume, rel=1e-6)


def test_what_was_added_from_an_origin_plane_after_the_move_stays_where_it_is():
    """Such a step was never on the part: the part moves, the step does not, and neither does a hole in it."""
    p = Part()
    p.block(0, 10, rects=[(0, 0, 40, 20)])
    p.build()
    fid = move(p.doc, dz=2.0)
    p.block(12, 8, rects=[(0, 0, 10, 10)])
    p.build()
    top = face_at(p.built.shape, z=20)
    sid = _face_sketch(p.doc, top, [((4, 4, 20), 1.0)])
    p.doc.add_feature(HoleFeature("h", "Hole", sid, mm(2.0), extent=ExtrudeExtent.BLIND, depth=mm(5.0), direction=ExtrudeDirection.REVERSE))
    assert p.ok()
    s = ToolSession(p.doc, "measure")
    s.click_face(round_at(s.pick_shape(), 1.0))
    mea, _ = s.commit(p.doc)
    change(p.doc, fid, dz=2.0, dx=3.0)
    assert p.doc.get_feature(sid).plane.to_3d_tuple(*p.doc.get_feature(sid).plane.to_local((4, 4, 20))) == pytest.approx((4, 4, 20))
    centre = _middle(p.doc, round_at(p.doc.last_build.shape, 1.0))
    assert centre[:2] == pytest.approx([4, 4], abs=1e-6)
    assert p.doc.last_build.measurements[mea].rows


def test_two_bodies_move_on_their_own_and_together_after_they_are_joined():
    p = Part()
    p.block(0, 10, rects=[(0, 0, 40, 20)])
    p.add(ExtrudeFeature, p.sketch(0, rects=[(60, 0, 10, 10)]), mm(5.0), OperationType.NEW_BODY, body_name="Pin")
    p.add(MoveFeature, dx=mm(-50.0), dz=mm(8.0), body_name="Pin")
    p.add(BooleanFeature, BooleanOp.UNION, "Main", "Pin")
    assert p.ok()
    assert box_of(p.built.shape)[1].tolist() == pytest.approx([40, 20, 13])
    top = face_at(p.built.shape, z=13)
    sid = _face_sketch(p.doc, top, [((14, 4, 13), 1.0)])
    p.doc.add_feature(ExtrudeFeature("b", "B", sid, mm(2.0)))
    assert p.ok()
    p.doc.features[4].dx = mm(-45.0)  # the Pin's own Move
    assert p.ok() and box_of(p.built.shape)[1].tolist() == pytest.approx([40, 20, 15])
    tip = _middle(p.doc, face_at(p.built.shape, z=15))
    assert tip[:2] == pytest.approx([19, 4], abs=1e-6)


# ---- Sizes, saving, printing ----------------------------------------------------------------------------------


def test_the_distances_are_sizes_with_names_and_formulas():
    doc = plate(holes=())
    fid = move(doc, dx=5.0)
    rows = {r.label: r.mm for r in list_sizes(doc) if r.ref.feature_id == fid}
    assert rows == {"Move X": 5.0, "Move Y": 0.0, "Move Z": 0.0}
    assert change_sizes(doc, {SizeRef(fid, "dx"): -7.5}).ok
    assert box_of(doc.rebuild().shape)[0].tolist() == pytest.approx([-7.5, 0, 0], abs=1e-6)
    assert name_size(doc, SizeRef("ext_1", "distance"), "height").ok
    assert type_size(doc, SizeRef(fid, "dz"), "height / 2", "mm").ok
    assert doc.get_feature(fid).dz.mm == pytest.approx(5.0)
    assert type_name_value(doc, "height", "30", "mm").ok
    assert doc.get_feature(fid).dz.mm == pytest.approx(15.0)
    assert type_size(doc, SizeRef(fid, "dz"), "0", "mm").ok


def test_it_is_saved_and_a_part_without_a_move_is_saved_as_before(tmp_path):
    doc = plate(holes=())
    STEPS["fillet"](doc)
    doc.rebuild()
    assert "'put'" not in str(doc.to_dict())
    doc = plate(holes=())
    move(doc, **SECOND)
    STEPS["boss"](doc)
    doc.rebuild()
    assert "'put'" in str(doc.to_dict())
    again = PartDocument.load_json(doc.save_json(tmp_path / "m.cadproj.json"))
    assert again.features[2] == doc.features[2] and isinstance(again.features[2], MoveFeature)
    assert [f.face_ref.put for f in again.features if getattr(f, "face_ref", None)] == [doc.features[3].face_ref.put]
    same_body(again.rebuild().shape, doc.last_build.shape)


@pytest.mark.parametrize("known", [True, False])
def test_the_part_still_stands_on_the_chosen_face(known):
    """Also on a side that no feature is known to have made: a mirrored one."""
    p = Part()
    p.block(0, 10, rects=[(0, 0, 40, 20)])
    p.add(MirrorFeature, FaceRef.fixed(SketchPlane.YZ()))
    build = p.build()
    face = face_at(build.shape, x=40 if known else -40)
    assert (build.face_ref(face) is not None) == known
    p.doc.lay_flat = face_pick(build.shape, face, build.face_refs, build.put_at(face))
    fid = move(p.doc, **SECOND)
    for _ in range(2):
        build = p.doc.last_build
        low = standing(build, p.doc.lay_flat).points(np.array([_on_part(p.doc, 40, 0, 0), _on_part(p.doc, -40, 0, 0)]))[:, 2]
        assert low == pytest.approx([0, 80] if known else [80, 0], abs=1e-6)
        change(p.doc, fid, **FIRST)


def test_a_new_body_in_place_of_the_old_one_was_not_moved():
    p = Part()
    p.block(0, 10, rects=[(0, 0, 40, 20)])
    p.add(MoveFeature, dx=mm(5.0))
    p.add(ExtrudeFeature, p.sketch(0, rects=[(0, 0, 10, 10)]), mm(5.0), OperationType.NEW_BODY)
    assert p.ok()
    face = face_at(p.built.shape, z=5)
    assert p.built.put_at(face).place.stays
    assert p.built.face_ref(face).put is None


def test_an_unknown_middle_is_refused():
    with pytest.raises(ValueError):
        MoveFeature("m", "Move", about="corner")

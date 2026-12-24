"""Lay Flat without the window: the part stands on a chosen face, the design stays as it is."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest
from OCP.STEPControl import STEPControl_Reader

from cad_core import PartDocument, tessellate_shape
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.face_picks import face_pick
from cad_core.modeling.features import ExtrudeDirection, ExtrudeFeature, OperationType
from cad_core.modeling.lay_flat import choose, stand_on, standing
from cad_core.modeling.operations import analyze_shape, get_indexed_faces, inspect_face
from cad_core.modeling.placement import Placement
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import FaceRef
from cad_core.modeling.tool_features import MirrorFeature
from cad_core.units import Length
from print_export.better_side import better_side, support_places
from print_export.exporters import export_3mf, export_step, export_stl
from print_export.print_checks import Limits, check_part
from tests.test_kernel_review import Part
from tests.test_print_checks import _box, _ledge, _side_view, _slope
from tests.test_thread_core import _checked, bolt
from tests.test_tools_core import face_at, plate, reloaded, round_face_at

mm = Length.from_mm


def box_of(shape) -> tuple[np.ndarray, np.ndarray]:
    m = analyze_shape(shape)
    return np.array(m.bbox_min_mm), np.array(m.bbox_max_mm)


def built(part) -> PartDocument:
    doc = part.doc if isinstance(part, Part) else part
    assert doc.rebuild().success, [s.message for s in doc.last_build.feature_statuses]
    return doc


def lay(doc, face: int) -> Placement:
    doc.lay_flat = choose(doc.last_build, face)
    return standing(doc.last_build, doc.lay_flat)


def leaning_face(shape) -> int:
    for i in range(len(get_indexed_faces(shape))):
        info = inspect_face(shape, i)
        if info.surface_type == "Plane" and 0.01 < abs(info.normal[2]) < 0.99:
            return i
    raise AssertionError("no such face")


# ---- Standing on a face ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("where, size", [
    ({"z": 0}, (40, 20, 10)), ({"z": 10}, (40, 20, 10)), ({"x": 0}, (10, 20, 40)), ({"x": 40}, (10, 20, 40)),
    ({"y": 0}, (40, 10, 20)), ({"y": 20}, (40, 10, 20)),
])
def test_the_chosen_side_is_down_and_nothing_is_stretched(where, size):
    doc = plate()
    shape = doc.last_build.shape
    face = face_at(shape, **where)
    move = lay(doc, face)
    put = move.shape(shape)
    low, high = box_of(put)
    assert high - low == pytest.approx(size, abs=1e-5) and low[2] == pytest.approx(0, abs=1e-5)
    info = inspect_face(put, face)
    assert info.normal == pytest.approx((0, 0, -1), abs=1e-9) and info.centroid_mm[2] == pytest.approx(0, abs=1e-9)
    assert (low + high)[:2] / 2 == pytest.approx((20, 10), abs=1e-5)  # it stays over the same place
    assert analyze_shape(put).volume_mm3 == pytest.approx(analyze_shape(shape).volume_mm3, rel=1e-9)
    assert set(np.abs(move.turn).ravel()) == {0.0, 1.0}  # quarter turns have whole numbers
    assert box_of(doc.last_build.shape)[1] == pytest.approx((40, 20, 10), abs=1e-5)  # the design has not moved


def test_a_leaning_face_lies_flat_and_the_meshes_go_with_the_shape():
    doc = built(_slope(30))
    shape = doc.last_build.shape
    display, mesh = tessellate_shape(shape)
    move = lay(doc, leaning_face(shape))
    assert box_of(move.shape(shape))[0][2] == pytest.approx(0, abs=1e-5)
    again = tessellate_shape(move.shape(shape))
    put_display, put_mesh = move.meshes(display, mesh)
    assert np.allclose(put_mesh.vertices, again[1].vertices, atol=1e-9) and (put_mesh.triangles == again[1].triangles).all()
    assert np.allclose(put_display.normals, again[0].normals, atol=1e-9)
    assert (put_display.face_ids == again[0].face_ids).all() and np.allclose(put_display.edge_points, again[0].edge_points, atol=1e-9)
    points = np.array([[1.0, 2.0, 3.0], [-4.0, 0.0, 9.5]])
    assert np.allclose(move.inverse().points(move.points(points)), points, atol=1e-12)


# ---- Faces it cannot stand on ----------------------------------------------------------------------------------


def test_a_round_face_and_one_the_part_sticks_out_past_are_refused():
    doc = plate()
    with pytest.raises(FeatureError, match="flat"):
        stand_on(doc.last_build.shape, round_face_at(doc.last_build.shape, 10, 10))
    step = built(_ledge(8))
    with pytest.raises(FeatureError, match="lower"):
        stand_on(step.last_build.shape, face_at(step.last_build.shape, z=10))


def test_one_of_two_feet_is_enough():
    doc = built(_side_view([(0, 0), (5, 0), (5, 10), (25, 10), (25, 0), (30, 0), (30, 14), (0, 14)]))
    assert stand_on(doc.last_build.shape, face_at(doc.last_build.shape, z=0)).stays


# ---- It follows the design, and says when it cannot ------------------------------------------------------------


def test_it_follows_the_face_when_the_part_grows():
    doc = plate()
    lay(doc, face_at(doc.last_build.shape, z=10))
    doc.get_feature("ext_1").distance = mm(25)
    doc.rebuild()
    low, high = box_of(standing(doc.last_build, doc.lay_flat).shape(doc.last_build.shape))
    assert (low[2], high[2]) == pytest.approx((0, 25), abs=1e-5)


def test_a_removed_face_is_said_and_no_other_is_taken():
    p = _box(40, 20, 10)
    top = p.block(10, 5, rects=[(0, 0, 20, 20)])
    doc = built(p)
    lay(doc, face_at(doc.last_build.shape, z=15))
    doc.set_suppressed(top.id, True)
    doc.rebuild()
    with pytest.raises(FeatureError, match="could not be found again"):
        standing(doc.last_build, doc.lay_flat)
    doc.set_suppressed(top.id, False)
    doc.rebuild()
    assert standing(doc.last_build, doc.lay_flat).turns


def test_something_that_reaches_lower_now_is_said():
    p = _box(40, 20, 10)
    doc = built(p)
    lay(doc, face_at(doc.last_build.shape, z=10))
    p.block(10, 5, rects=[(5, 5, 10, 10)])
    doc.rebuild()
    with pytest.raises(FeatureError, match="lower"):
        standing(doc.last_build, doc.lay_flat)


def test_a_slot_through_the_middle_of_the_face_does_not_matter():
    p = _box(40, 20, 10)
    doc = built(p)
    move = lay(doc, face_at(doc.last_build.shape, z=0))
    p.add(ExtrudeFeature, p.sketch(0, rects=[(18, -1, 4, 22)]), mm(3), operation=OperationType.CUT)
    built(p)
    assert standing(doc.last_build, doc.lay_flat) == move


def test_a_mirrored_side_is_found_by_its_place_until_it_is_gone():
    p = _box(20, 20, 10)
    p.doc.add_feature(MirrorFeature("mir", "mir", FaceRef.fixed(SketchPlane.YZ())))
    doc = built(p)
    face = face_at(doc.last_build.shape, x=-20)
    assert doc.last_build.face_ref(face) is None
    lay(doc, face)
    doc = reloaded(doc)
    doc.rebuild()
    assert standing(doc.last_build, doc.lay_flat).turn[2] == pytest.approx((1, 0, 0))
    doc.remove_feature("mir")
    doc.rebuild()
    with pytest.raises(FeatureError, match="could not be found again"):
        standing(doc.last_build, doc.lay_flat)


def test_a_face_at_the_same_place_that_looks_the_other_way_is_another_one():
    p = _box(20, 20, 10)
    block = p.doc.features[-1]
    block.direction = ExtrudeDirection.REVERSE  # below Z = 0: the top is there
    doc = built(p)
    pick = face_pick(doc.last_build.shape, face_at(doc.last_build.shape, z=0), {})  # known by its place only
    block.direction = ExtrudeDirection.NORMAL  # above: now the bottom is there
    doc.rebuild()
    doc.last_build.face_refs = {}
    with pytest.raises(FeatureError, match="could not be found again"):
        standing(doc.last_build, pick)


# ---- Files -----------------------------------------------------------------------------------------------------


def test_it_is_saved_with_the_part_and_a_part_without_it_is_saved_as_before(tmp_path):
    doc = plate()
    before = doc.to_dict()
    assert "lay_flat" not in before and standing(doc.last_build, None).stays
    move = lay(doc, face_at(doc.last_build.shape, x=40))
    again = PartDocument.load_json(doc.save_json(tmp_path / "part.cadproj.json"))
    assert json.dumps(again.to_dict()) == json.dumps(doc.to_dict())
    assert {k: v for k, v in again.to_dict().items() if k != "lay_flat"} == before  # not a step of the history
    again.rebuild()
    assert standing(again.last_build, again.lay_flat) == move


def test_files_for_the_printer_stand_and_step_does_not(tmp_path):
    doc = plate()
    shape = doc.last_build.shape
    put = lay(doc, face_at(shape, x=0)).shape(shape)
    export_stl(put, tmp_path / "p.stl")
    raw = np.frombuffer((tmp_path / "p.stl").read_bytes()[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    points = raw["v"].reshape(-1, 3)
    assert np.ptp(points, axis=0) == pytest.approx((10, 20, 40), abs=1e-3) and points[:, 2].min() == pytest.approx(0, abs=1e-5)
    assert export_3mf(put, tmp_path / "p.3mf").validation.is_print_ready
    export_step(shape, tmp_path / "p.step")
    reader = STEPControl_Reader()
    reader.ReadFile(str(tmp_path / "p.step"))
    reader.TransferRoots()
    low, high = box_of(reader.OneShape())
    assert high - low == pytest.approx((40, 20, 10), abs=1e-4)


# ---- A better side ---------------------------------------------------------------------------------------------


def _side(part, limits=Limits()):
    """(the shape, what the check finds as it is drawn, the suggestion)"""
    shape = built(part).last_build.shape
    display, mesh = tessellate_shape(shape)
    now = check_part(shape, display, mesh, limits)
    return shape, now, better_side(shape, display, mesh, limits, now)


def _checked_on(shape, face: int, limits=Limits()):
    put = stand_on(shape, face).shape(shape)
    return check_part(put, *tessellate_shape(put), limits)


def test_a_ledge_is_better_upside_down():
    shape, now, side = _side(_ledge(8))
    assert support_places(now) == 1 and side.places == 0 and support_places(_checked_on(shape, side.face)) == 0


def test_a_good_part_gets_no_suggestion():
    assert _side(_box())[2] is None


def test_a_part_that_is_bad_on_every_side_gets_no_suggestion():
    """A cube with a wide plate on each of its six sides, like a spool in every direction."""
    p = Part()
    p.block(0, 40, rects=[(10, 10, 20, 20)])
    p.block(0, 5, rects=[(0, 0, 40, 40)])
    p.block(35, 5, rects=[(0, 0, 40, 40)])
    shape, now, side = _side(p)
    assert support_places(now) == 1
    others = [support_places(_checked_on(shape, face_at(shape, **w))) for w in ({"z": 40}, {"x": 0}, {"x": 40}, {"y": 0}, {"y": 40})]
    assert min(others) >= 1 and side is None


def test_a_side_it_would_fall_over_on_is_not_suggested():
    """A mushroom that leans over: its only side without an overhang is one it cannot stand on."""
    shape, _now, side = _side(_side_view([(0, 0), (10, 0), (10, 40), (60, 40), (60, 44), (0, 44)]))
    assert side is not None and inspect_face(shape, side.face).normal != pytest.approx((1, 0, 0))


def test_a_part_too_tall_is_laid_down():
    limits = Limits(bed_z_mm=50)
    shape, now, side = _side(_box(20, 20, 100), limits)
    assert [p.kind for p in now] == ["lay_down"] and side.places == 0 and _checked_on(shape, side.face, limits) == []


def test_a_lying_bolt_is_stood_on_its_head_in_a_moment():
    doc = bolt(length=12.0)
    _checked(doc, 4.0)  # puts the thread on it
    shape = doc.last_build.shape
    lying = stand_on(shape, face_at(shape, x=8)).shape(shape)
    display, mesh = tessellate_shape(lying)
    now = check_part(lying, display, mesh, Limits())
    start = time.perf_counter()
    side = better_side(lying, display, mesh, Limits(), now)
    took = time.perf_counter() - start
    assert support_places(now) > 0 and side.places == 0 and took < 8.0, took
    assert abs(inspect_face(lying, side.face).normal[2]) < 1e-6


# ---- Found by the review ---------------------------------------------------------------------------------------


def _down(doc) -> list[float]:
    """What of the design looks down now."""
    return (np.array(standing(doc.last_build, doc.lay_flat).inverse().direction((0, 0, -1))).round(6) + 0.0).tolist()


def _again(doc) -> PartDocument:
    doc.rebuild()
    return doc


def test_a_side_that_several_steps_share_is_found_when_one_of_them_goes():
    p = Part()
    p.block(0, 10, rects=[(0, 0, 40, 20)])
    tower = p.block(0, 30, rects=[(40, 0, 10, 20)])
    doc = built(p)
    lay(doc, face_at(doc.last_build.shape, y=0))
    tower.suppressed = True
    assert _down(_again(doc)) == [0, -1, 0]
    tower.suppressed = False
    doc.remove_feature(tower.id)
    assert _down(_again(doc)) == [0, -1, 0]


@pytest.mark.parametrize("first", [True, False])
def test_the_bottom_may_become_part_of_a_larger_one_and_back(first):
    p = Part()
    p.block(0, 10, rects=[(0, 0, 40, 20)])
    doc = built(p)
    if first:
        lay(doc, face_at(doc.last_build.shape, z=0))
    larger = p.block(0, 5, rects=[(-10, -10, 60, 40)])
    built(p)
    if not first:
        lay(doc, face_at(doc.last_build.shape, z=0))
    assert _down(doc) == [0, 0, -1]
    larger.suppressed = True
    assert _down(_again(doc)) == [0, 0, -1]


def test_a_top_that_was_widened_goes_on_growing():
    p = Part()
    box = p.block(0, 10, rects=[(0, 0, 40, 20)])
    doc = built(p)
    lay(doc, face_at(doc.last_build.shape, z=10))
    box.distance = mm(25)
    other = p.block(0, 25, rects=[(40, 0, 10, 20)])
    assert _down(_again(doc)) == [0, 0, 1]
    box.distance = other.distance = mm(12)
    assert _down(_again(doc)) == [0, 0, 1]
    lay(doc, face_at(doc.last_build.shape, z=12))  # chosen while both make it
    box.distance = other.distance = mm(9)
    assert _down(_again(doc)) == [0, 0, 1]


def test_a_new_step_with_the_number_of_a_deleted_one_is_not_the_chosen_face():
    p = Part()
    p.block(0, 10, rects=[(0, 0, 40, 20)])
    boss = p.block(10, 6, rects=[(5, 5, 8, 8)])
    doc = built(p)
    lay(doc, face_at(doc.last_build.shape, z=16))
    doc.remove_feature(boss.id)
    with pytest.raises(FeatureError, match="could not be found again"):
        standing(doc.rebuild(), doc.lay_flat)
    new = p.block(0, 30, rects=[(60, 0, 20, 20)])
    new.id = boss.id
    with pytest.raises(FeatureError, match="could not be found again"):
        standing(doc.rebuild(), doc.lay_flat)


def test_nothing_is_left_to_stand_when_every_step_is_deleted():
    doc = plate(holes=())
    lay(doc, face_at(doc.last_build.shape, x=0))
    doc.remove_feature("ext_1")
    assert doc.lay_flat is None


def test_a_top_that_leans_a_hair_can_be_stood_on():
    part = _side_view([(0, 0), (100, 0), (100, 10 + 100 * np.tan(np.radians(0.05))), (0, 10)])
    doc = built(part)
    shape = doc.last_build.shape
    top = max(range(len(get_indexed_faces(shape))), key=lambda i: inspect_face(shape, i).normal[2])
    put = stand_on(shape, top)
    assert np.linalg.det(np.array(put.turn)) == pytest.approx(1, abs=1e-12)
    assert np.array(put.turn) @ np.array(put.turn).T == pytest.approx(np.eye(3), abs=1e-12)
    assert box_of(put.shape(shape))[0][2] == pytest.approx(0, abs=1e-5)


def test_a_side_with_fewer_but_much_larger_overhangs_is_not_better():
    """A hose fitting on its flange: two small barbs. On its tip only one place hangs over, but that is the whole flange."""
    p = Part()
    p.block(0, 4, circles=[(0, 0, 20)])
    p.block(4, 26, circles=[(0, 0, 6)])
    for z in (14, 24):
        p.block(z, 3, circles=[(0, 0, 9.5)])
    _shape, now, side = _side(p)
    assert support_places(now) == 2 and (side is None or side.places == 0)


def test_a_side_with_more_but_much_smaller_overhangs_is_better():
    """A plate with a boss on each side: now the whole plate hangs over."""
    p = Part()
    p.block(0, 3, rects=[(0, 0, 100, 60)])
    p.block(3, 8, rects=[(45, 25, 10, 10)])
    p.block(-8, 8, rects=[(45, 25, 10, 10)])
    p.block(-8, 8, rects=[(0, 0, 100, 12)])
    shape, now, side = _side(p)
    assert support_places(now) == 1 and side is not None and abs(inspect_face(shape, side.face).normal[2]) < 0.01


def test_a_thin_card_is_not_stood_on_its_edge():
    p = Part()
    p.block(0, 1.6, rects=[(0, 0, 100, 100)])
    for z in (1.6, -1.5):
        p.block(z, 1.5, rects=[(20, 20, 30, 8)])
    shape, _now, side = _side(p)
    assert side is None or abs(inspect_face(shape, side.face).normal[2]) > 0.99


def test_a_long_thread_takes_a_moment():
    doc = bolt(length=60.0, head=0)
    _checked(doc, 4.0)
    shape = doc.last_build.shape
    display, mesh = tessellate_shape(shape)
    lying = Placement.of([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], np.zeros(3))
    put = lying.meshes(display, mesh)
    now = check_part(lying.shape(shape), *put, Limits())
    start = time.process_time()  # not the clock: other programs may be busy
    side = better_side(lying.shape(shape), *put, Limits(), now)
    assert side is not None and side.places == 0
    lay(doc, face_at(shape, z=0))
    standing(doc.last_build, doc.lay_flat, mesh)
    assert time.process_time() - start < 5.0  # it was more than 15 s

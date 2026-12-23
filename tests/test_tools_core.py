"""Stage 2 tools without the window: Measure, ... on a 40 x 20 x 10 plate (exact numbers worked out by hand)."""

import json
import math

import pytest

from cad_core import Length, PartDocument, Sketch, SketchFeature, SketchPlane
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.features import ExtrudeExtent, ExtrudeFeature, HoleFeature, MeasureFeature, OperationType
from cad_core.modeling.operations import get_indexed_edges, get_indexed_faces, inspect_edge, inspect_face
from cad_core.modeling.references import FaceRef
from cad_core.modeling.tool_edit import ToolSession


def plate(*, holes=((10.0, 10.0), (30.0, 10.0)), dia: float = 4.0) -> PartDocument:
    """Sketch 1 + Extrude 1 (X 0..40, Y 0..20, Z 0..10) and through holes at ``holes``."""
    doc = PartDocument(name="Plate")
    sk = Sketch(id="sk_1", name="Sketch 1")
    sk.add_rectangle(0.0, 0.0, 40.0, 20.0)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("ext_1", "Extrude 1", "sk_1", Length.from_mm(10.0)))
    if holes:
        sk2 = Sketch(id="sk_2", name="Sketch 2")
        for x, y in holes:
            sk2.add_circle(sk2.add_point(x, y), 1.0)
        doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(10.0), sk2))
        doc.add_feature(HoleFeature("hole_1", "Hole 1", "sk_2", Length.from_mm(dia), extent=ExtrudeExtent.THROUGH_ALL))
    assert doc.rebuild().success
    return doc


def face_at(shape, *, x=None, y=None, z=None) -> int:
    """The flat face lying in the plane X = x / Y = y / Z = z."""
    axis, value = next((i, v) for i, v in enumerate((x, y, z)) if v is not None)
    for i in range(len(get_indexed_faces(shape))):
        info = inspect_face(shape, i)
        if info.surface_type == "Plane" and abs(info.normal[axis]) > 0.999 and abs(info.centroid_mm[axis] - value) < 1e-6:
            return i
    raise AssertionError("face not found")


def round_face_at(shape, x: float, y: float) -> int:
    for i in range(len(get_indexed_faces(shape))):
        info = inspect_face(shape, i)
        if info.surface_type == "Cylinder" and math.dist(info.centroid_mm[:2], (x, y)) < 1e-6:
            return i
    raise AssertionError("round face not found")


def edge_at(shape, *mid) -> int:
    """The straight edge whose middle is at ``mid``."""
    for i in range(len(get_indexed_edges(shape))):
        e = inspect_edge(shape, i)
        if e.curve_type == "Line" and math.dist([(a + b) / 2 for a, b in zip(e.start_mm, e.end_mm)], mid) < 1e-6:
            return i
    raise AssertionError("edge not found")


def rim_at(shape, x: float, y: float, z: float) -> int:
    for i in range(len(get_indexed_edges(shape))):
        e = inspect_edge(shape, i)
        if e.curve_type == "Circle/Arc" and abs(e.start_mm[2] - z) < 1e-6:
            if abs(math.dist(e.start_mm[:2], (x, y)) - e.radius_mm) < 1e-6:
                return i
    raise AssertionError("rim not found")


def reloaded(doc: PartDocument) -> PartDocument:
    return PartDocument.from_dict(json.loads(json.dumps(doc.to_dict())))


def status(doc: PartDocument, fid: str):
    return next(s for s in doc.last_build.feature_statuses if s.feature_id == fid)


# -- Measure -----------------------------------------------------------------------------------------------------------


def _measured(doc: PartDocument, *clicks) -> dict[str, float]:
    s = ToolSession(doc, "measure")
    for kind, index in clicks:
        assert (s.click_edge if kind == "edge" else s.click_face)(index)
    res = s.update()
    assert res.ok, res.message
    return {r.label: r.value for r in s.measurement().rows}


def test_measure_one_edge_or_face():
    doc = plate()
    shape = doc.last_build.shape
    assert _measured(doc, ("edge", edge_at(shape, 20, 0, 0))) == pytest.approx({"Length": 40.0})
    assert _measured(doc, ("edge", rim_at(shape, 10, 10, 10))) == pytest.approx(
        {"Diameter": 4.0, "Circumference": 4 * math.pi}
    )
    assert _measured(doc, ("face", face_at(shape, z=10))) == pytest.approx({"Area": 800 - 8 * math.pi})
    assert _measured(doc, ("face", round_face_at(shape, 10, 10))) == pytest.approx(
        {"Diameter": 4.0, "Area": 40 * math.pi}
    )


def test_measure_between_two_picks():
    doc = plate()
    shape = doc.last_build.shape
    top, bottom = ("face", face_at(shape, z=10)), ("face", face_at(shape, z=0))
    left, front = ("face", face_at(shape, x=0)), ("edge", edge_at(shape, 20, 0, 10))
    hole_1, hole_2 = ("face", round_face_at(shape, 10, 10)), ("face", round_face_at(shape, 30, 10))
    assert _measured(doc, top, bottom) == pytest.approx({"Distance": 10.0})
    assert _measured(doc, hole_1, hole_2) == pytest.approx({"Between centres": 20.0, "Closest distance": 16.0})
    assert _measured(doc, hole_2, left) == pytest.approx({"From centre": 30.0, "Closest distance": 28.0})
    assert _measured(doc, ("edge", rim_at(shape, 10, 10, 10)), front) == pytest.approx(
        {"From centre": 10.0, "Closest distance": 8.0}
    )
    assert _measured(doc, top, left) == pytest.approx({"Angle": 90.0, "Closest distance": 0.0})
    assert _measured(doc, left, front) == pytest.approx({"Angle": 90.0, "Closest distance": 0.0})
    # parallel, but not opposite each other: both the gap and the closest points
    far = ("edge", edge_at(shape, 40, 10, 0))
    assert _measured(doc, ("edge", edge_at(shape, 0, 10, 10)), far) == pytest.approx({"Distance": math.hypot(40, 10)})


def test_measure_click_again_takes_away_and_a_third_click_starts_again():
    doc = plate()
    shape = doc.last_build.shape
    s = ToolSession(doc, "measure")
    assert not s.update().ok and "Click an edge or a face" in s.last_preview.message
    top, bottom, left = face_at(shape, z=10), face_at(shape, z=0), face_at(shape, x=0)
    assert s.click_face(top) and s.click_face(bottom) and not s.click_face(top)
    assert s.pick_labels() == ["Extrude 1 start cap"]
    assert s.click_face(top) and s.click_face(left)
    assert s.pick_labels() == ["Extrude 1 side face (Line 8)"]


def test_measure_follows_the_model_and_says_when_a_pick_is_gone():
    doc = plate()
    shape = doc.last_build.shape
    s = ToolSession(doc, "measure")
    s.click_face(face_at(shape, z=10))
    s.click_face(face_at(shape, z=0))
    fid, label = s.commit(doc)
    assert (fid, label) == ("mea_1", "Add Measure 1")
    doc.get_feature("ext_1").distance = Length.from_mm(25.0)
    build = doc.rebuild()
    assert build.success and build.measurements[fid].rows[0].value == pytest.approx(25.0)
    s = ToolSession(doc, "measure")
    s.click_face(round_face_at(doc.last_build.shape, 10, 10))
    fid2, _ = s.commit(doc)
    doc.get_feature("hole_1").diameter = Length.from_mm(6.0)
    build = doc.rebuild()
    assert fid2 not in build.measurements  # never another face instead
    assert "not there any more" in status(doc, fid2).message
    assert build.metrics is not None and build.measurements[fid].rows[0].value == pytest.approx(25.0)


def test_measure_leaves_the_body_alone_and_survives_save_and_reload(tmp_path):
    doc = plate()
    volume = doc.last_build.metrics.volume_mm3
    s = ToolSession(doc, "measure")
    s.click_edge(rim_at(doc.last_build.shape, 10, 10, 10))
    s.click_edge(edge_at(doc.last_build.shape, 20, 0, 10))
    fid, _ = s.commit(doc)
    before = doc.rebuild()
    assert before.metrics.volume_mm3 == pytest.approx(volume)
    again = PartDocument.load_json(doc.save_json(tmp_path / "m.cadproj.json"))
    assert again.to_dict() == doc.to_dict() and isinstance(again.get_feature(fid), MeasureFeature)
    assert again.rebuild().measurements[fid] == before.measurements[fid]


def test_measure_refuses_a_seam():
    doc = plate()
    s = ToolSession(doc, "measure")
    seams = set(range(len(get_indexed_edges(s.pick_shape())))) - set(s.pickable_edge_indices())
    with pytest.raises(FeatureError):
        s.click_edge(seams.pop())


# -- Mirror ------------------------------------------------------------------------------------------------------------


def _bbox(doc: PartDocument) -> tuple:
    m = doc.last_build.metrics
    return (*m.bbox_min_mm, *m.bbox_max_mm)


PLATE = 40.0 * 20.0 * 10.0
HOLE = math.pi * 4.0 * 10.0  # a 4 mm hole through the plate


def _round_faces(doc: PartDocument) -> set[tuple[float, float]]:
    shape = doc.last_build.shape
    infos = [inspect_face(shape, i) for i in range(len(get_indexed_faces(shape)))]
    return {tuple(round(c, 6) for c in i.centroid_mm[:2]) for i in infos if i.surface_type == "Cylinder"}


def test_mirror_whole_body_about_an_origin_plane_and_about_a_face():
    doc = plate()
    s = ToolSession(doc, "mirror")  # YZ, whole body
    assert s.update().ok and not s.last_preview.warnings
    s.commit(doc)
    m = doc.rebuild().metrics
    assert m.is_valid and m.volume_mm3 == pytest.approx(2 * (PLATE - 2 * HOLE))
    assert _bbox(doc) == pytest.approx((-40, 0, 0, 40, 20, 10), abs=1e-6)
    assert _round_faces(doc) == {(10.0, 10.0), (30.0, 10.0), (-10.0, 10.0), (-30.0, 10.0)}

    doc = plate()
    s = ToolSession(doc, "mirror")
    s.click_face(face_at(s.pick_shape(), x=40))
    assert s.plane_choices()[-1][0].startswith("Face: Extrude 1 side face")
    s.commit(doc)
    assert doc.rebuild().success and _bbox(doc) == pytest.approx((0, 0, 0, 80, 20, 10), abs=1e-6)


def test_mirror_follows_the_face_it_was_made_about():
    doc = plate()
    s = ToolSession(doc, "mirror")
    s.click_face(face_at(s.pick_shape(), z=10))
    s.commit(doc)
    assert doc.rebuild().success and _bbox(doc)[5] == pytest.approx(20.0, abs=1e-6)
    doc.get_feature("ext_1").distance = Length.from_mm(13.0)
    doc.rebuild()
    assert _bbox(doc)[5] == pytest.approx(26.0, abs=1e-6)


def test_mirror_a_hole_only():
    doc = plate(holes=((10.0, 10.0),))
    s = ToolSession(doc, "mirror", source_ids=["hole_1"])
    assert s.source_choices() == [("ext_1", "Extrude 1", False), ("hole_1", "Hole 1", True)]
    s.set_fields(plane=FaceRef.fixed(SketchPlane.YZ(20.0)))
    assert s.update().ok and s.last_preview.feature_status.message == "Mirrored Hole 1"
    s.commit(doc)
    m = doc.rebuild().metrics
    assert m.is_valid and m.volume_mm3 == pytest.approx(PLATE - 2 * HOLE)
    assert _round_faces(doc) == {(10.0, 10.0), (30.0, 10.0)}
    # the copy changes with the hole
    doc.get_feature("hole_1").diameter = Length.from_mm(6.0)
    assert doc.rebuild().metrics.volume_mm3 == pytest.approx(PLATE - 2 * math.pi * 9 * 10)


def test_mirror_warns_when_the_copy_misses_or_falls_apart():
    doc = plate(holes=((10.0, 10.0),))
    s = ToolSession(doc, "mirror", source_ids=["hole_1"])  # about YZ: the copy is at X = -10, outside
    assert s.update().warnings == ["the copies cut nothing (they miss the body)"]
    s = ToolSession(doc, "mirror")
    s.set_fields(plane=FaceRef.fixed(SketchPlane.YZ(-5.0)))
    assert s.update().warnings == ["the part is 2 separate pieces now"]


def test_mirror_says_why_a_source_cannot_be_copied():
    doc = plate()
    s = ToolSession(doc, "mirror", source_ids=["hole_1"])
    fid, _ = s.commit(doc)
    doc.set_suppressed("hole_1", True)
    doc.rebuild()
    assert status(doc, fid).message == "Nothing to copy: Hole 1 is suppressed"
    doc.remove_feature("hole_1")
    doc.rebuild()
    assert status(doc, fid).message == "Nothing to copy: hole_1 was deleted"
    assert ToolSession(doc, "mirror", feature_id=fid).source_choices()[-1] == ("hole_1", "hole_1 (missing)", True)


def test_mirror_of_a_through_all_cut_goes_through_the_longer_side_too():
    """The cut goes 40 mm along +X. Its copy goes along -X, where the body is 80 mm long."""
    doc = plate(holes=())
    sk = Sketch(id="sk_c", name="Cut")
    sk.add_circle(sk.add_point(10.0, 5.0), 2.0)
    doc.add_feature(SketchFeature("sk_c", "Cut", SketchPlane.YZ(), sk))
    doc.add_feature(ExtrudeFeature("ext_c", "Cut", "sk_c", Length.from_mm(1.0), operation=OperationType.CUT,
                                   extent=ExtrudeExtent.THROUGH_ALL))
    block = Sketch(id="sk_b", name="Block")
    block.add_rectangle(-80.0, 0.0, 80.0, 20.0)
    doc.add_feature(SketchFeature("sk_b", "Block", SketchPlane.XY(), block))
    doc.add_feature(ExtrudeFeature("ext_b", "Block", "sk_b", Length.from_mm(10.0), operation=OperationType.ADD))
    assert doc.rebuild().success
    assert doc.last_build.metrics.volume_mm3 == pytest.approx(3 * PLATE - HOLE * 4)
    ToolSession(doc, "mirror", source_ids=["ext_c"]).commit(doc)
    assert doc.rebuild().metrics.volume_mm3 == pytest.approx(3 * PLATE - HOLE * 12)


def test_mirror_survives_save_and_reload(tmp_path):
    doc = plate()
    s = ToolSession(doc, "mirror", source_ids=["ext_1", "hole_1"])
    s.click_face(face_at(s.pick_shape(), x=0))
    s.commit(doc)
    vol = doc.rebuild().metrics.volume_mm3
    assert vol == pytest.approx(2 * (PLATE - 2 * HOLE))
    again = PartDocument.load_json(doc.save_json(tmp_path / "m.cadproj.json"))
    assert again.to_dict() == doc.to_dict() and again.rebuild().metrics.volume_mm3 == pytest.approx(vol)


# -- Linear Pattern ----------------------------------------------------------------------------------------------------


def test_linear_pattern_of_a_hole_along_an_axis():
    doc = plate(holes=((5.0, 5.0),))
    s = ToolSession(doc, "linear_pattern")
    assert s.feature.sources == ["hole_1"]  # the feature made last
    s.set_fields(count=4, spacing=10.0)
    assert s.update().ok and not s.last_preview.warnings
    assert s.last_preview.feature_status.message == "4 x Hole 1, 10.000 mm apart"
    s.commit(doc)
    m = doc.rebuild().metrics
    assert m.is_valid and m.volume_mm3 == pytest.approx(PLATE - 4 * HOLE)
    assert _round_faces(doc) == {(5.0, 5.0), (15.0, 5.0), (25.0, 5.0), (35.0, 5.0)}


def test_linear_pattern_of_a_pattern_makes_a_grid():
    doc = plate(holes=((5.0, 5.0),))
    s = ToolSession(doc, "linear_pattern")
    s.set_fields(count=4, spacing=10.0)
    s.commit(doc)
    doc.rebuild()
    s = ToolSession(doc, "linear_pattern")
    assert s.feature.sources == ["lin_1"]
    s.set_fields(axis="Y", count=2, spacing=10.0)
    s.commit(doc)
    assert doc.rebuild().metrics.volume_mm3 == pytest.approx(PLATE - 8 * HOLE)
    assert _round_faces(doc) == {(5.0 + 10 * i, 5.0 + 10 * j) for i in range(4) for j in range(2)}


def test_linear_pattern_along_a_clicked_edge_and_reversed():
    doc = plate(holes=((10.0, 5.0),))
    s = ToolSession(doc, "linear_pattern")
    with pytest.raises(FeatureError, match="click a straight edge"):
        s.click_edge(rim_at(s.pick_shape(), 10, 5, 10))
    s.click_edge(edge_at(s.pick_shape(), 0, 10, 10))  # along Y
    assert s.feature.axis == "edge" and s.pattern_axis_choices()[-1][0].startswith("Edge: Extrude 1")
    s.set_fields(count=2, spacing=10.0)
    s.update()
    if s.used_axis()[1][1] < 0:  # which way an edge runs is up to the kernel: Reverse turns it round
        s.set_fields(reverse=True)
    fid, _ = s.commit(doc)
    doc.rebuild()
    assert _round_faces(doc) == {(10.0, 5.0), (10.0, 15.0)}
    feat = doc.get_feature(fid)
    feat.reverse = not feat.reverse
    build = doc.rebuild()
    assert status(doc, fid).warning == "the copies cut nothing (they miss the body)" and build.success


def test_linear_pattern_warns_about_copies_beside_the_body():
    doc = plate(holes=((5.0, 5.0),))
    s = ToolSession(doc, "linear_pattern")
    s.set_fields(count=6, spacing=10.0)
    assert s.update().warnings == ["2 of 5 copies miss the body"]


def test_copies_that_land_on_open_places_are_not_called_beside_the_body():
    doc = plate()  # holes at X = 10 and 30
    s = ToolSession(doc, "mirror", source_ids=["hole_1"])
    s.set_fields(plane=FaceRef.fixed(SketchPlane.YZ(20.0)))  # each copy falls on the other hole
    assert s.update().warnings == ["the copies cut nothing (there is no material where they land)"]


def test_linear_pattern_of_the_whole_body_and_bad_numbers():
    doc = plate(holes=())
    s = ToolSession(doc, "linear_pattern")
    s.set_fields(sources=[], axis="Z", count=3, spacing=10.0)
    s.commit(doc)
    assert doc.rebuild().metrics.volume_mm3 == pytest.approx(3 * PLATE) and _bbox(doc)[5] == pytest.approx(30, abs=1e-6)
    s = ToolSession(doc, "linear_pattern", feature_id="lin_1")
    s.set_fields(spacing=0.0)
    assert not s.update().ok and "greater than zero" in s.last_preview.message
    s.set_fields(spacing=1.0, count=1)
    assert not s.update().ok and "2 to 200" in s.last_preview.message
    s.set_fields(count=2, axis="edge")
    assert not s.update().ok and "Click an edge" in s.last_preview.message


def test_linear_pattern_adds_and_cuts_in_the_order_of_the_history():
    """A boss with a hole through it: every copy has its hole."""
    doc = plate(holes=())
    for fid, r, op in (("a", 4.0, OperationType.ADD), ("b", 2.0, OperationType.CUT)):
        sk = Sketch(id=f"sk_{fid}", name=fid)
        sk.add_circle(sk.add_point(5.0, 10.0), r)
        doc.add_feature(SketchFeature(f"sk_{fid}", fid, SketchPlane.XY(10.0), sk))
        doc.add_feature(ExtrudeFeature(f"ext_{fid}", fid, f"sk_{fid}", Length.from_mm(5.0), operation=op))
    doc.rebuild()
    s = ToolSession(doc, "linear_pattern", source_ids=["ext_a", "ext_b"])
    s.set_fields(count=3, spacing=12.0)
    s.commit(doc)
    assert doc.rebuild().metrics.volume_mm3 == pytest.approx(PLATE + 3 * math.pi * (16 - 4) * 5)


def test_linear_pattern_survives_save_and_reload(tmp_path):
    doc = plate(holes=((5.0, 5.0),))
    s = ToolSession(doc, "linear_pattern")
    s.click_edge(edge_at(s.pick_shape(), 20, 0, 0))
    s.set_fields(count=3, spacing=7.123456)
    s.commit(doc)
    vol = doc.rebuild().metrics.volume_mm3
    again = PartDocument.load_json(doc.save_json(tmp_path / "m.cadproj.json"))
    assert again.to_dict() == doc.to_dict() and again.rebuild().metrics.volume_mm3 == pytest.approx(vol)


# -- Circular Pattern --------------------------------------------------------------------------------------------------


def disc(*, hole_at=(15.0, 0.0)) -> PartDocument:
    """A disc of radius 20 and height 10 about Z, with a bore of radius 5 and one 4 mm through hole."""
    doc = PartDocument(name="Disc")
    sk = Sketch(id="sk_1", name="Sketch 1")
    centre = sk.add_point(0.0, 0.0)
    sk.add_circle(centre, 20.0)
    sk.add_circle(centre, 5.0)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("ext_1", "Extrude 1", "sk_1", Length.from_mm(10.0)))
    sk2 = Sketch(id="sk_2", name="Sketch 2")
    sk2.add_circle(sk2.add_point(*hole_at), 1.0)
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(10.0), sk2))
    doc.add_feature(HoleFeature("hole_1", "Hole 1", "sk_2", Length.from_mm(4.0), extent=ExtrudeExtent.THROUGH_ALL))
    assert doc.rebuild().success
    return doc


DISC = math.pi * (400 - 25) * 10


def _angles(doc: PartDocument) -> list[float]:
    """Where the small holes are, as angles about Z."""
    return sorted(round(math.degrees(math.atan2(y, x)) % 360.0, 4) for x, y in _round_faces(doc) if math.hypot(x, y) > 1)


def test_circular_pattern_full_turn_is_even():
    doc = disc()
    s = ToolSession(doc, "circular_pattern")
    assert s.feature.sources == ["hole_1"] and s.feature.axis == "Z"
    s.set_fields(count=6)
    assert s.update().ok and not s.last_preview.warnings
    s.commit(doc)
    m = doc.rebuild().metrics
    assert m.is_valid and m.volume_mm3 == pytest.approx(DISC - 6 * HOLE)
    assert _angles(doc) == pytest.approx([0, 60, 120, 180, 240, 300])


def test_circular_pattern_part_of_a_turn_goes_from_first_to_last_and_reverses():
    doc = disc()
    s = ToolSession(doc, "circular_pattern")
    s.set_fields(count=4, angle=90.0)
    fid, _ = s.commit(doc)
    doc.rebuild()
    assert _angles(doc) == pytest.approx([0, 30, 60, 90])
    doc.get_feature(fid).reverse = True
    doc.rebuild()
    assert _angles(doc) == pytest.approx([0, 270, 300, 330])


def test_circular_pattern_about_the_centre_of_a_round_edge():
    doc = plate(holes=((30.0, 10.0),), dia=2.0)
    sk = Sketch(id="sk_3", name="Sketch 3")
    sk.add_circle(sk.add_point(35.0, 10.0), 1.0)
    doc.add_feature(SketchFeature("sk_3", "Sketch 3", SketchPlane.XY(10.0), sk))
    doc.add_feature(HoleFeature("hole_2", "Hole 2", "sk_3", Length.from_mm(2.0), extent=ExtrudeExtent.THROUGH_ALL))
    assert doc.rebuild().success
    s = ToolSession(doc, "circular_pattern", source_ids=["hole_2"])
    s.click_edge(rim_at(s.pick_shape(), 30, 10, 10))
    s.set_fields(count=4)
    s.commit(doc)
    assert doc.rebuild().success
    assert _round_faces(doc) == {(30.0, 10.0), (35.0, 10.0), (30.0, 15.0), (25.0, 10.0), (30.0, 5.0)}


def test_circular_pattern_turns_a_through_all_cut_that_would_be_too_short():
    """A slot cut along X through the 20 mm wide side of a 20 x 80 plate goes 80 mm when it is turned by 90 degrees."""
    doc = PartDocument(name="Bar")
    sk = Sketch(id="sk_1", name="Sketch 1")
    sk.add_rectangle(-10.0, -40.0, 20.0, 80.0)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("ext_1", "Extrude 1", "sk_1", Length.from_mm(10.0)))
    sk = Sketch(id="sk_c", name="Cut")
    sk.add_circle(sk.add_point(0.0, 5.0), 2.0)
    doc.add_feature(SketchFeature("sk_c", "Cut", SketchPlane.YZ(), sk))
    doc.add_feature(ExtrudeFeature("ext_c", "Cut", "sk_c", Length.from_mm(1.0), operation=OperationType.CUT,
                                   extent=ExtrudeExtent.THROUGH_ALL))
    assert doc.rebuild().metrics.volume_mm3 == pytest.approx(16000 - math.pi * 4 * 10)
    s = ToolSession(doc, "circular_pattern", source_ids=["ext_c"])
    s.set_fields(count=2, angle=90.0)
    s.commit(doc)
    doc.rebuild()
    shape = doc.last_build.shape
    ends = [inspect_edge(shape, i) for i in range(len(get_indexed_edges(shape)))]
    assert any(e.curve_type == "Circle/Arc" and abs(e.start_mm[1] - 40.0) < 1e-6 for e in ends)  # out at Y = 40


def test_circular_pattern_bad_numbers_and_save(tmp_path):
    doc = disc()
    s = ToolSession(doc, "circular_pattern")
    s.set_fields(angle=0.0)
    assert not s.update().ok and "at most 360" in s.last_preview.message
    s.set_fields(angle=123.456, count=3)
    s.commit(doc)
    vol = doc.rebuild().metrics.volume_mm3
    again = PartDocument.load_json(doc.save_json(tmp_path / "m.cadproj.json"))
    assert again.to_dict() == doc.to_dict() and again.rebuild().metrics.volume_mm3 == pytest.approx(vol)


# -- Shell -------------------------------------------------------------------------------------------------------------


def _shelled(doc: PartDocument, wall: float, **faces) -> ToolSession:
    s = ToolSession(doc, "shell")
    s.set_fields(thickness=wall)
    for axis, value in faces.items():
        assert s.click_face(face_at(s.pick_shape(), **{axis: value}))
    return s


def test_shell_a_box_open_at_the_top_or_at_two_sides():
    doc = plate(holes=())
    s = ToolSession(doc, "shell")
    assert not s.update().ok and "leave open" in s.last_preview.message
    _shelled(doc, 2.0, z=10.0).commit(doc)
    m = doc.rebuild().metrics
    assert m.is_valid and m.volume_mm3 == pytest.approx(PLATE - 36 * 16 * 8)
    assert _bbox(doc) == pytest.approx((0, 0, 0, 40, 20, 10), abs=1e-6)  # the outside stays
    doc = plate(holes=())
    _shelled(doc, 2.0, z=10.0, x=0.0).commit(doc)
    assert doc.rebuild().metrics.volume_mm3 == pytest.approx(PLATE - 38 * 16 * 8)


def test_shell_keeps_walls_around_holes_and_in_round_corners():
    doc = plate()
    s = _shelled(doc, 2.0, z=10.0)
    assert s.update().ok
    # the hollow goes round a 2 mm wall about each hole
    assert s.last_preview.build.metrics.volume_mm3 == pytest.approx(
        PLATE - 2 * HOLE - (36 * 16 - 2 * math.pi * 16) * 8
    )
    doc = plate(holes=())
    from cad_core.modeling.features import EdgeSelector, FilletFeature

    doc.add_feature(FilletFeature("fil_1", "Fillet 1", Length.from_mm(3.0), EdgeSelector.VERTICAL_EDGES))
    doc.rebuild()
    s = _shelled(doc, 3.0, z=10.0)  # exactly as thick as the corners are round
    assert s.update().ok, s.last_preview.message
    corners = (4 - math.pi) * 9 * 10
    assert s.last_preview.build.metrics.volume_mm3 == pytest.approx(PLATE - corners - 34 * 14 * 7, rel=1e-3)


@pytest.mark.parametrize("wall", [10.0, 12.0, 50.0])
def test_shell_too_thick_is_refused_and_leaves_the_part_alone(wall):
    doc = plate(holes=())
    s = _shelled(doc, wall, z=10.0)
    assert not s.update().ok and "Could not hollow" in s.last_preview.message
    assert s.last_preview.build.metrics.volume_mm3 == pytest.approx(PLATE)


def _rounded_box_volume(x: float, y: float, z: float, r: float) -> float:
    a, b, c = x - 2 * r, y - 2 * r, z - 2 * r
    return a * b * c + 2 * r * (a * b + b * c + a * c) + math.pi * r * r * (a + b + c) + 4 / 3 * math.pi * r**3


def _rounded_plate(selector: str, radius: float, **kw) -> PartDocument:
    from cad_core.modeling.features import EdgeSelector, FilletFeature

    doc = plate(holes=kw.pop("holes", ()))
    doc.add_feature(FilletFeature("fil_1", "Fillet 1", Length.from_mm(radius), EdgeSelector[selector], **kw))
    assert doc.rebuild().success
    return doc


@pytest.mark.parametrize("wall", [1.0, 2.0, 3.0])
def test_shell_a_box_with_every_edge_rounded(wall, tmp_path):
    """Thinner than, as thick as and thicker than the 2 mm rounds. The opening keeps a whole wall to the rounded edge."""
    doc = _rounded_plate("ALL_EDGES", 2.0)
    outside = _rounded_box_volume(40, 20, 10, 2.0)
    assert doc.last_build.metrics.volume_mm3 == pytest.approx(outside, rel=1e-6)
    s = _shelled(doc, wall, z=10.0)
    assert s.update().ok, s.last_preview.message
    s.commit(doc)
    m = doc.rebuild().metrics
    inside = _rounded_box_volume(40 - 2 * wall, 20 - 2 * wall, 10 - 2 * wall, max(0.0, 2.0 - wall))
    opening = (36 - 2 * wall) * (16 - 2 * wall) * wall
    assert m.is_valid and m.volume_mm3 == pytest.approx(outside - inside - opening, rel=1e-6)
    assert _bbox(doc) == pytest.approx((0, 0, 0, 40, 20, 10), abs=1e-4)
    again = PartDocument.load_json(doc.save_json(tmp_path / "r.cadproj.json"))
    assert again.rebuild().metrics.volume_mm3 == pytest.approx(m.volume_mm3)


def test_shell_with_rounds_at_the_top_edges_only_and_a_side_open_too():
    """The top runs smoothly into its rounds; the open side meets the top in those rounds as well."""
    doc = _rounded_plate("TOP_EDGES", 1.5)
    s = _shelled(doc, 1.5, z=10.0)
    assert s.update().ok, s.last_preview.message
    solid = doc.last_build.metrics.volume_mm3
    # inside a sharp box 37 x 17 x 7; the flat top is 37 x 17 as well, the opening 1.5 mm smaller all round
    assert s.last_preview.build.metrics.volume_mm3 == pytest.approx(solid - 37 * 17 * 7 - 34 * 14 * 1.5, rel=1e-6)
    s.click_face(face_at(s.pick_shape(), x=0.0))
    assert s.update().ok, s.last_preview.message
    assert s.last_preview.build.metrics.is_valid


def test_shell_two_open_faces_that_share_a_sharp_edge_leave_no_bar_there():
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN

    from cad_core.modeling.features import EdgeSelector, FilletFeature

    doc = plate(holes=())
    front_top = edge_at(doc.last_build.shape, 20, 0, 10)
    doc.add_feature(
        FilletFeature("fil_1", "Fillet 1", Length.from_mm(2.0), EdgeSelector.EXPLICIT, edge_indices=[front_top])
    )
    assert doc.rebuild().success
    s = _shelled(doc, 1.5, z=10.0, x=0.0)  # the top runs into the round and meets the side in a sharp edge
    assert s.update().ok, s.last_preview.message
    solid = BRepClass3d_SolidClassifier(s.last_preview.shape)

    def filled(x: float, y: float, z: float) -> bool:
        solid.Perform(gp_Pnt(x, y, z), 1e-6)
        return solid.State() == TopAbs_IN

    assert not filled(0.3, 10, 9.7) and not filled(20, 10, 9.7) and not filled(0.3, 10, 5)
    assert filled(39, 10, 9) and filled(20, 19.5, 9) and filled(20, 10, 1) and filled(0.3, 0.5, 5)


def test_shell_the_sample_bracket():
    from cad_core.sample_parts import create_mounting_bracket_document

    doc = create_mounting_bracket_document()
    doc.rebuild()
    s = _shelled(doc, 2.0, z=0.0)
    assert s.update().ok, s.last_preview.message
    m = s.last_preview.build.metrics
    assert m.is_valid and m.volume_mm3 < 0.6 * doc.last_build.metrics.volume_mm3


def test_an_unchanged_shell_is_not_worked_out_again(monkeypatch):
    from cad_core.modeling import shell_ops
    from cad_core.tessellation import tessellate_shape

    calls = []
    real = shell_ops._try_shell
    monkeypatch.setattr(shell_ops, "_remembered", type(shell_ops._remembered)())
    monkeypatch.setattr(shell_ops, "_try_shell", lambda *a: calls.append(1) or real(*a))
    doc = _rounded_plate("ALL_EDGES", 2.0)
    s = _shelled(doc, 1.0, z=10.0)
    s.update()
    s.commit(doc)
    first = doc.rebuild()
    volume, box = first.metrics.volume_mm3, _bbox(doc)
    tessellate_shape(first.shape)  # shown in the window
    doc.add_feature(MeasureFeature("mea_1", "Measure 1"))
    assert len(calls) == 1 and doc.rebuild().metrics.volume_mm3 == volume and _bbox(doc) == box and len(calls) == 1
    doc.get_feature("she_1").thickness = Length.from_mm(1.5)
    assert doc.rebuild().metrics.volume_mm3 != pytest.approx(volume) and len(calls) == 2
    doc.get_feature("she_1").thickness = Length.from_mm(1.0)
    doc.get_feature("ext_1").distance = Length.from_mm(12.0)  # another body
    assert doc.rebuild().metrics.volume_mm3 != pytest.approx(volume) and len(calls) == 3


def test_shell_says_what_to_do_when_it_cannot():
    doc = _rounded_plate("ALL_EDGES", 2.0)
    s = _shelled(doc, 12.0, z=10.0)
    assert not s.update().ok and "leave no room inside. Type a thinner wall." in s.last_preview.message
    s = _shelled(doc, 3.0, y=0.0)  # there is room inside, but none for an opening in the 6 mm high flat side
    assert not s.update().ok
    message = s.last_preview.message
    assert "Could not hollow the part with 3 mm walls. First try a slightly thinner or thicker wall." in message
    assert 'delete "Fillet 1" in Feature History, add the Shell, then add it again' in message
    assert s.last_preview.build.metrics.volume_mm3 == pytest.approx(doc.last_build.metrics.volume_mm3)


def test_shell_follows_its_open_face_and_reports_a_lost_one(tmp_path):
    doc = plate()
    fid, _ = _shelled(doc, 1.5, z=10.0).commit(doc)
    doc.rebuild()
    doc.get_feature("ext_1").distance = Length.from_mm(25.0)
    doc.get_feature("sk_2").plane = SketchPlane.XY(25.0)
    m = doc.rebuild().metrics
    assert doc.last_build.success and m.volume_mm3 == pytest.approx(
        (800 - 2 * math.pi * 4) * 25 - (37 * 17 - 2 * math.pi * 3.5**2) * 23.5
    )
    again = PartDocument.load_json(doc.save_json(tmp_path / "s.cadproj.json"))
    assert again.to_dict() == doc.to_dict() and again.rebuild().metrics.volume_mm3 == pytest.approx(m.volume_mm3)
    s = ToolSession(doc, "shell", feature_id=fid)
    s.click_face(round_face_at(s.pick_shape(), 10, 10))
    s.click_face(face_at(s.pick_shape(), z=25.0))  # a second click closes the top again
    assert s.pick_labels() == ["Cylinder face, R 2 mm"]


def test_a_sketch_on_a_shelled_part_can_still_find_its_face():
    doc = plate(holes=())
    _shelled(doc, 2.0, z=10.0).commit(doc)
    build = doc.rebuild()
    ref = build.face_ref(face_at(build.shape, x=40.0))
    assert ref is not None and ref.feature_id == "ext_1"


# -- Offset Plane ------------------------------------------------------------------------------------------------------


def _plane(doc: PartDocument, offset: float, base=None, face=None) -> str:
    s = ToolSession(doc, "plane")
    s.set_fields(offset=offset)
    if base is not None:
        s.set_fields(base=next(ref for name, ref in s.plane_choices() if name == base))
    if face is not None:
        s.click_face(face)
    assert s.update().ok, s.last_preview.message
    fid, _ = s.commit(doc)
    doc.rebuild()
    return fid


def _circle_on(doc: PartDocument, plane_id: str, fid: str, r: float = 3.0) -> SketchFeature:
    sk = Sketch(id=fid, name=fid)
    sk.add_circle(sk.add_point(10.0, 10.0), r)
    plane = doc.last_build.tool_planes[plane_id]
    return doc.add_feature(SketchFeature(fid, fid, plane, sk, face_ref=FaceRef(plane_id, "plane", plane)))


def test_offset_plane_without_a_body_and_on_another_plane():
    doc = PartDocument()
    a = _plane(doc, 12.0)
    b = _plane(doc, -5.0, base="Plane 1")
    planes = doc.last_build.tool_planes
    build = doc.last_build
    assert build.shape is None and all(st.success and not st.warning for st in build.feature_statuses)
    assert planes[a].origin_mm == (0, 0, 12) and planes[a].normal == (0, 0, 1) and planes[a].name == "Plane 1"
    assert planes[b].origin_mm == (0, 0, 7)
    doc.get_feature(a).offset = Length.from_mm(20.0)
    assert doc.rebuild().tool_planes[b].origin_mm == (0, 0, 15)  # it goes along


def test_offset_plane_follows_its_face_and_carries_the_sketch_and_the_solid_on_it():
    doc = plate(holes=())
    top = _plane(doc, 5.0, face=face_at(doc.last_build.shape, z=10))
    _circle_on(doc, top, "sk_top")
    doc.add_feature(ExtrudeFeature("ext_2", "Extrude 2", "sk_top", Length.from_mm(4.0), operation=OperationType.ADD))
    assert doc.rebuild().success and _bbox(doc)[5] == pytest.approx(19.0, abs=1e-6)
    doc.get_feature("ext_1").distance = Length.from_mm(30.0)
    doc.rebuild()
    assert doc.last_build.tool_planes[top].origin_mm[2] == pytest.approx(35.0) and _bbox(doc)[5] == pytest.approx(39.0, abs=1e-6)
    doc.get_feature(top).offset = Length.from_mm(-2.0)  # into the part: joined with it
    doc.rebuild()
    assert doc.get_feature("sk_top").plane.origin_mm[2] == pytest.approx(28.0)
    assert _bbox(doc)[5] == pytest.approx(32.0, abs=1e-6)


def test_deleting_an_offset_plane_keeps_the_sketch_where_it_was():
    doc = plate(holes=())
    fid = _plane(doc, 25.0)
    _circle_on(doc, fid, "sk_top")
    doc.rebuild()
    doc.remove_feature(fid)
    assert doc.rebuild().success and doc.get_feature("sk_top").plane.origin_mm[2] == pytest.approx(25.0)
    assert "was deleted" in status(doc, "sk_top").warning


def test_mirror_about_an_offset_plane_follows_it():
    doc = plate(holes=((10.0, 10.0),))
    mid = _plane(doc, 20.0, base="YZ plane")
    s = ToolSession(doc, "mirror", source_ids=["hole_1"])
    s.set_fields(plane=next(ref for name, ref in s.plane_choices() if name == "Plane 1"))
    fid, _ = s.commit(doc)
    doc.rebuild()
    assert _round_faces(doc) == {(10.0, 10.0), (30.0, 10.0)}
    doc.get_feature(mid).offset = Length.from_mm(15.0)
    doc.rebuild()
    assert _round_faces(doc) == {(10.0, 10.0), (20.0, 10.0)}
    s = ToolSession(doc, "mirror", feature_id=fid)  # listed once, although the plane has moved since it was chosen
    assert [name for name, _ in s.plane_choices()] == ["XY plane", "XZ plane", "YZ plane", "Plane 1"] and not s.dirty


def test_a_face_in_an_offset_plane_is_not_taken_for_the_plane():
    doc = plate(holes=())
    _plane(doc, 10.0)  # exactly in the top face
    build = doc.last_build
    assert build.face_ref(face_at(build.shape, z=10)).feature_id == "ext_1"


def test_a_cut_from_an_offset_plane_starts_in_the_normal_direction():
    """On a face a new cut goes into the body (Reverse); an offset plane may lie on any side of it."""
    from cad_core.modeling.feature_edit import SolidFeatureSession

    doc = plate(holes=())
    fid = _plane(doc, -5.0)
    _circle_on(doc, fid, "sk_low")
    doc.rebuild()
    s = SolidFeatureSession(doc, "extrude", sketch_id="sk_low")
    s.set_fields(operation="cut")
    assert s.feature.direction.value == "normal"
    hole = SolidFeatureSession(doc, "hole", sketch_id="sk_low")
    assert hole.feature.direction.value == "normal"  # towards the body


def test_offset_plane_survives_save_and_reload(tmp_path):
    doc = plate(holes=())
    fid = _plane(doc, 5.4321, face=face_at(doc.last_build.shape, x=40))
    _circle_on(doc, fid, "sk_side")
    doc.rebuild()
    again = PartDocument.load_json(doc.save_json(tmp_path / "p.cadproj.json"))
    assert again.to_dict() == doc.to_dict() and again.rebuild().tool_planes == doc.last_build.tool_planes

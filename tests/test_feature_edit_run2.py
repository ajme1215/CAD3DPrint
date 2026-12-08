"""GUI-free tests of the Phase 3B run 2 feature sessions: Hole / Fillet / Chamfer (cad_core/modeling/feature_edit.py)."""

import math

import numpy as np
import pytest
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GeomAbs import GeomAbs_Line

from cad_core import Length, PartDocument, Sketch, SketchFeature, SketchPlane
from cad_core.modeling.edge_refs import face_edge_indices
from cad_core.modeling.feature_edit import (
    MSG_PICK_EDGES,
    MSG_PICK_HOLE_FACE,
    MSG_PLACE_HOLES,
    PreviewResult,
    SolidFeatureSession,
    kind_of,
    next_feature_id,
)
from cad_core.modeling.features import (
    ChamferFeature,
    EdgeSelector,
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    FilletFeature,
    HoleFeature,
    HoleType,
    OperationType,
)
from cad_core.modeling.hole_standards import hole_preset
from cad_core.modeling.operations import get_indexed_edges, get_indexed_faces
from cad_core.units import Unit

TOP = SketchPlane(origin_mm=(0.0, 0.0, 10.0), normal=(0.0, 0.0, 1.0), x_dir=(1.0, 0.0, 0.0), name="Top")
PLATE_MM3 = 40.0 * 20.0 * 10.0


# ----------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------


def _plate(extrude_mm: float = 10.0) -> PartDocument:
    """A 40 x 20 plate, ``extrude_mm`` thick, on the XY plane (sk_1 / ext_1), rebuilt."""
    doc = PartDocument(name="T")
    sk = Sketch(id="sk_1", name="Sketch 1")
    sk.add_rectangle(0.0, 0.0, 40.0, 20.0)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("ext_1", "Extrude 1", "sk_1", Length.from_mm(extrude_mm)))
    doc.rebuild()
    return doc


def _with_hole_sketch(doc: PartDocument, sid: str = "sk_2") -> PartDocument:
    """Adds a datum sketch on the plate's top plane with two circles (hole centres (10, 10) and (30, 10))."""
    sk = Sketch(id=sid, name="Holes")
    sk.add_circle(sk.add_point(10.0, 10.0), 1.5)
    sk.add_circle(sk.add_point(30.0, 10.0), 1.5)
    doc.add_feature(SketchFeature(sid, "Holes", TOP, sk))
    doc.rebuild()
    return doc


def _volume(res: PreviewResult) -> float:
    assert res.build is not None and res.build.metrics is not None
    return res.build.metrics.volume_mm3


def _doc_volume(doc: PartDocument) -> float:
    build = doc.rebuild()
    assert build.metrics is not None
    return build.metrics.volume_mm3


def _line_edge(shape, a, b, tol: float = 1e-6) -> int:
    """Index of the straight edge of ``shape`` from ``a`` to ``b`` (either way)."""
    want = {tuple(np.round(a, 6)), tuple(np.round(b, 6))}
    for i, e in enumerate(get_indexed_edges(shape)):
        ad = BRepAdaptor_Curve(e)
        if ad.GetType() != GeomAbs_Line:
            continue
        p0, p1 = ad.Value(ad.FirstParameter()), ad.Value(ad.LastParameter())
        got = {tuple(np.round((p.X(), p.Y(), p.Z()), 6)) for p in (p0, p1)}
        if got == want:
            return i
    raise AssertionError(f"no edge {a} -> {b}")


def _planar_face(shape, normal, height: float) -> int:
    """Index of the planar face of ``shape`` with outward-ish ``normal`` (either sign) at ``height`` along it."""
    n = np.asarray(normal, dtype=float)
    for i in range(len(get_indexed_faces(shape))):
        try:
            plane = SketchPlane.from_shape_face(shape, i)
        except ValueError:
            continue
        if abs(abs(float(np.dot(plane.normal, n))) - 1.0) < 1e-9 and abs(float(np.dot(plane.origin_mm, n)) - height) < 1e-6:
            return i
    raise AssertionError(f"no planar face with normal {normal} at {height}")


def _top_edge_front(shape) -> int:
    return _line_edge(shape, (0, 0, 10), (40, 0, 10))


def _hole_volume(d: float, depth: float, n: int = 2) -> float:
    return n * math.pi * (0.5 * d) ** 2 * depth


# ----------------------------------------------------------------------------------------------------------------
# Naming / kinds
# ----------------------------------------------------------------------------------------------------------------


def test_ids_kinds_and_preview_operation():
    doc = _with_hole_sketch(_plate())
    assert next_feature_id(doc, "hole") == ("hole_1", "Hole 1")
    assert next_feature_id(doc, "fillet") == ("fil_1", "Fillet 1")
    assert next_feature_id(doc, "chamfer") == ("cha_1", "Chamfer 1")
    assert kind_of(doc.get_feature("ext_1")) == "extrude" and kind_of(doc.get_feature("sk_1")) is None
    hole = SolidFeatureSession(doc, "hole", sketch_id="sk_2")
    fil = SolidFeatureSession(doc, "fillet")
    cha = SolidFeatureSession(doc, "chamfer")
    assert (hole.preview_operation, fil.preview_operation, cha.preview_operation) == ("cut", "modify", "modify")
    assert kind_of(hole.feature) == "hole" and kind_of(fil.feature) == "fillet" and kind_of(cha.feature) == "chamfer"
    assert fil.sketch_id is None and hole.sketch_id == "sk_2"
    assert fil.feature.body_name == "Main" and hole.feature.body_name == "Main"


# ----------------------------------------------------------------------------------------------------------------
# Hole on a sketch: new, edit, cancel
# ----------------------------------------------------------------------------------------------------------------


def test_new_hole_on_a_sketch_previews_commits_edits_and_cancels():
    doc = _with_hole_sketch(_plate())
    before = doc.to_dict()
    s = SolidFeatureSession(doc, "hole", sketch_id="sk_2")
    f = s.feature
    p = hole_preset("M3", "normal")
    assert isinstance(f, HoleFeature) and s.is_new and s.dirty and not s.click_placement
    assert (f.id, f.name, f.sketch_id, f.hole_type) == ("hole_1", "Hole 1", "sk_2", HoleType.SIMPLE)
    assert f.diameter.mm == pytest.approx(p.diameter_mm)
    assert f.direction == ExtrudeDirection.REVERSE  # the body is below the top plane
    assert s.preset_state() == ("M3", "normal")
    assert s.hole_count() == 2
    assert s.hole_centers_world() == [pytest.approx((10.0, 10.0, 10.0)), pytest.approx((30.0, 10.0, 10.0))]

    res = s.update(depth=6.0)
    assert res.ok and res.message == ""
    assert _volume(res) == pytest.approx(PLATE_MM3 - _hole_volume(p.diameter_mm, 6.0), rel=1e-6)
    assert doc.to_dict() == before  # previews never touch the document

    assert s.commit(doc) == ("hole_1", "Add Hole 1")
    assert [x.id for x in doc.features] == ["sk_1", "ext_1", "sk_2", "hole_1"]
    assert _doc_volume(doc) == pytest.approx(PLATE_MM3 - _hole_volume(p.diameter_mm, 6.0), rel=1e-6)

    # edit: unchanged -> not dirty; a change replaces the feature in place
    e = SolidFeatureSession(doc, "hole", feature_id="hole_1")
    assert not e.is_new and not e.dirty and e.hole_count() == 2
    assert e.update().ok and not e.dirty
    res = e.update(diameter=4.0)
    assert res.ok and e.dirty
    assert _volume(res) == pytest.approx(PLATE_MM3 - _hole_volume(4.0, 6.0), rel=1e-6)
    assert e.commit(doc) == ("hole_1", "Edit Hole 1")
    assert [x.id for x in doc.features] == ["sk_1", "ext_1", "sk_2", "hole_1"]
    assert doc.get_feature("hole_1").diameter.mm == pytest.approx(4.0)

    # cancel: nothing changes
    doc.rebuild()
    snap = doc.to_dict()
    c = SolidFeatureSession(doc, "hole", feature_id="hole_1")
    c.update(diameter=5.0, extent="through_all", hole_type="counterbore")
    c.cancel()
    assert doc.to_dict() == snap


# ----------------------------------------------------------------------------------------------------------------
# Hole presets and type changes
# ----------------------------------------------------------------------------------------------------------------


def test_hole_presets_and_type_changes():
    doc = _with_hole_sketch(_plate())
    s = SolidFeatureSession(doc, "hole", sketch_id="sk_2")
    s.update(depth=6.0)
    simple_vol = _volume(s.last_preview)
    p = hole_preset("M3", "normal")
    f = s.feature

    res = s.update(hole_type="counterbore")
    assert f.hole_type == HoleType.COUNTERBORE
    assert f.cbore_diameter.mm == pytest.approx(p.cbore_diameter_mm) and f.cbore_depth.mm == pytest.approx(p.cbore_depth_mm)
    assert f.csk_diameter is None
    assert s.preset_state() == ("M3", "normal")
    assert res.ok and _volume(res) <= simple_vol + 1e-6

    s.update(hole_type="countersink")
    assert f.cbore_diameter is None and f.cbore_depth is None
    assert f.csk_diameter.mm == pytest.approx(p.csk_diameter_mm) and f.csk_angle.degrees == pytest.approx(p.csk_angle_deg)
    assert s.preset_state() == ("M3", "normal")
    assert s.update().ok

    s.update(hole_type="simple")
    assert (f.cbore_diameter, f.cbore_depth, f.csk_diameter) == (None, None, None)

    # a changed dimension is "Custom"; without a preset a type change uses 2 x diameter / 0.5 x depth
    s.update(diameter=5.0)
    assert s.preset_state() is None
    s.update(standard="custom", size="", fit="")
    s.update(hole_type="counterbore")
    assert f.cbore_diameter.mm == pytest.approx(10.0) and f.cbore_depth.mm == pytest.approx(3.0)
    assert s.update().ok
    s.update(hole_type="countersink")
    assert f.csk_diameter.mm == pytest.approx(10.0) and f.csk_angle.degrees == pytest.approx(90.0)
    assert s.update().ok

    # a preset whose counterbore does not fit the custom diameter falls back to the defaults
    s.update(hole_type="simple", standard="iso_metric", size="M3", fit="normal", diameter=7.0)
    s.update(hole_type="counterbore")
    assert f.cbore_diameter.mm > f.diameter.mm and f.cbore_depth.mm < f.depth.mm
    assert s.update().ok

    # presets: fill the dimensions for the current type
    s.apply_preset("M3", "close")
    assert f.diameter.mm == pytest.approx(hole_preset("M3", "close").diameter_mm)
    assert f.cbore_diameter.mm == pytest.approx(hole_preset("M3", "close").cbore_diameter_mm)
    assert s.preset_state() == ("M3", "close")
    s.apply_preset("M3", "tap")
    assert s.preset_state() == ("M3", "tap") and f.cbore_diameter.mm > f.diameter.mm
    assert s.update().ok

    # same-call values: a new value typed with the type change is kept, a stale (unchanged) one is filled over
    s.update(hole_type="countersink", csk_diameter=8.5)
    assert f.csk_diameter.mm == pytest.approx(8.5)
    s.update(hole_type="counterbore", cbore_diameter=None, cbore_depth=None, csk_diameter=8.5)
    assert f.cbore_diameter is not None and f.cbore_depth is not None and f.csk_diameter is None

    with pytest.raises(TypeError):
        SolidFeatureSession(doc, "fillet").apply_preset("M3", "close")


def test_edited_hole_type_change_and_back_is_not_a_change():
    doc = _with_hole_sketch(_plate())
    s = SolidFeatureSession(doc, "hole", sketch_id="sk_2")
    s.update(depth=6.0, hole_type="counterbore")
    s.update(cbore_diameter=7.25)  # the user's own counterbore
    s.commit(doc)
    doc.rebuild()
    before = doc.to_dict()
    e = SolidFeatureSession(doc, "hole", feature_id="hole_1")
    e.update(hole_type="simple")
    assert e.dirty and e.feature.cbore_diameter is None
    e.update(hole_type="counterbore")
    assert e.feature.cbore_diameter.mm == pytest.approx(7.25)
    assert not e.dirty
    e.commit(doc)
    assert doc.to_dict() == before


# ----------------------------------------------------------------------------------------------------------------
# Hole placed by clicking on a face
# ----------------------------------------------------------------------------------------------------------------


def test_click_placement_two_holes_follow_the_face():
    doc = _plate()
    s = SolidFeatureSession(doc, "hole")
    assert s.click_placement and s.sketch_id is None and s.hole_count() == 0
    res = s.update()
    assert not res.ok and res.message == MSG_PICK_HOLE_FACE and res.shape is not None
    shape = s.pick_build().shape
    top = _planar_face(shape, (0, 0, 1), 10.0)
    pl = s.set_placement_face(top)
    assert pl.face_ref.is_linked and (pl.face_ref.feature_id, pl.face_ref.role) == ("ext_1", "end_cap")
    assert pl.face_ref.fallback_plane == pl.plane
    assert s.sketch_id == pl.sketch_id == "sk_2"
    assert s.placement_label() == "Extrude 1 end cap (linked)"
    res = s.update()
    assert not res.ok and res.message == MSG_PLACE_HOLES

    assert s.add_center_world((10.0, 10.0, 10.0)) == 0
    u, v = pl.plane.to_local(np.array([30.0, 10.0, 10.0]))
    assert s.add_center_uv(u, v) == 1
    assert s.hole_count() == 2
    assert s.hole_centers_world()[1] == pytest.approx((30.0, 10.0, 10.0))
    d = s.feature.diameter.mm
    res = s.update(extent="through_all")
    assert res.ok, res.message
    assert _volume(res) == pytest.approx(PLATE_MM3 - _hole_volume(d, 10.0), rel=1e-6)
    sk_preview = s.placement_sketch()
    assert sk_preview is not None and s.sketch_feature().id == "sk_2"

    assert s.commit(doc) == ("hole_1", "Add Hole 1")
    assert [x.id for x in doc.features] == ["sk_1", "ext_1", "sk_2", "hole_1"]
    sk = doc.get_feature("sk_2")
    assert isinstance(sk, SketchFeature) and sk.name == "Hole 1 positions"
    assert sk.face_ref is not None and sk.face_ref.is_linked and sk.face_ref.feature_id == "ext_1"
    circles = [e for e in sk.sketch.entities.values() if hasattr(e, "radius")]
    assert len(circles) == 2 and all(c.construction and c.radius == pytest.approx(0.5 * d) for c in circles)
    assert doc.get_feature("hole_1").sketch_id == "sk_2"
    assert _doc_volume(doc) == pytest.approx(PLATE_MM3 - _hole_volume(d, 10.0), rel=1e-6)

    # the plate gets thicker: the position sketch follows its face, the holes still go all the way through
    doc.get_feature("ext_1").distance = Length.from_mm(15.0)
    build = doc.rebuild()
    assert build.success
    assert doc.get_feature("sk_2").plane.origin_mm[2] == pytest.approx(15.0)
    assert build.metrics.volume_mm3 == pytest.approx(40 * 20 * 15 - _hole_volume(d, 15.0), rel=1e-6)


def test_click_placement_starts_over_on_another_face_and_a_sketch_hole_can_switch():
    doc = _with_hole_sketch(_plate())
    s = SolidFeatureSession(doc, "hole", sketch_id="sk_2")
    assert s.hole_count() == 2 and not s.click_placement
    shape = s.pick_build().shape
    top = _planar_face(shape, (0, 0, 1), 10.0)
    bottom = _planar_face(shape, (0, 0, 1), 0.0)
    pl = s.set_placement_face(top)
    assert s.click_placement and pl.sketch_id == "sk_3" and s.sketch_id == "sk_3"  # sk_2 is taken
    s.add_center_world((5.0, 5.0, 10.0))
    s.add_center_world((15.0, 5.0, 10.0))
    s.remove_center(0)
    assert s.centers_uv() == [pytest.approx(tuple(pl.plane.to_local(np.array([15.0, 5.0, 10.0]))))]
    s.set_placement_face(bottom)
    assert s.centers_uv() == [] and s.hole_count() == 0
    s.add_center_world((20.0, 10.0, 0.0))
    res = s.update(depth=4.0)
    assert res.ok, res.message
    assert _volume(res) == pytest.approx(PLATE_MM3 - _hole_volume(s.feature.diameter.mm, 4.0, 1), rel=1e-6)
    with pytest.raises(IndexError):
        s.set_placement_face(999)
    with pytest.raises(TypeError):
        SolidFeatureSession(doc, "fillet").set_placement_face(top)


def test_position_sketch_name_does_not_collide():
    doc = _plate()
    sk = Sketch(id="sk_9", name="Hole 1 positions")
    doc.add_feature(SketchFeature("sk_9", "Hole 1 positions", TOP, sk))
    doc.rebuild()
    s = SolidFeatureSession(doc, "hole")
    s.set_placement_face(_planar_face(s.pick_build().shape, (0, 0, 1), 10.0))
    s.add_center_world((10.0, 10.0, 10.0))
    assert s.update().ok
    s.commit(doc)
    names = [f.name for f in doc.features]
    assert len(set(names)) == len(names) and "Hole 1 positions (2)" in names
    assert len({f.id for f in doc.features}) == len(doc.features)


# ----------------------------------------------------------------------------------------------------------------
# Fillet / chamfer on picked edges
# ----------------------------------------------------------------------------------------------------------------


def test_new_fillet_edge_toggle_face_add_remove_clear():
    doc = _plate()
    s = SolidFeatureSession(doc, "fillet")
    assert s.pick_build() is doc.last_build  # the document's build is current: reused
    shape = s.pick_build().shape
    res = s.update()
    assert not res.ok and res.message == MSG_PICK_EDGES["fillet"] and res.shape is not None
    e = _top_edge_front(shape)
    assert s.toggle_edge(e) is True
    assert s.picked_edge_indices() == [e] and s.edge_count() == 1 and len(s.edge_labels()) == 1
    res = s.update(radius=2.0)
    assert res.ok, res.message
    assert _volume(res) == pytest.approx(PLATE_MM3 - (4.0 - math.pi) * 40.0, rel=1e-5)
    assert s.toggle_edge(e) is False and s.picked_edge_indices() == []

    top = _planar_face(shape, (0, 0, 1), 10.0)
    face_edges = face_edge_indices(shape, top)
    assert s.add_face_edges(top) == 4 and sorted(s.picked_edge_indices()) == sorted(face_edges)
    assert s.add_face_edges(top) == -4 and s.picked_edge_indices() == []  # a second click on the face: toggle
    s.toggle_edge(e)
    assert s.add_face_edges(top) == 3 and len(s.feature.edge_refs) == 4  # only the missing ones are added
    first = s.picked_edge_indices()[0]
    s.remove_edge(0)
    assert first not in s.picked_edge_indices() and s.edge_count() == 3
    with pytest.raises(IndexError):
        s.remove_edge(7)
    s.clear_edges()
    assert s.picked_edge_indices() == [] and s.edge_labels() == []
    assert s.update().message == MSG_PICK_EDGES["fillet"]
    with pytest.raises(IndexError):
        s.toggle_edge(999)

    s.toggle_edge(e)
    assert s.update().ok
    assert s.commit(doc) == ("fil_1", "Add Fillet 1")
    f = doc.features[-1]
    assert isinstance(f, FilletFeature) and f.edge_selector == EdgeSelector.PICKED and len(f.edge_refs) == 1
    assert _doc_volume(doc) == pytest.approx(PLATE_MM3 - (4.0 - math.pi) * 40.0, rel=1e-5)


def test_new_chamfer_starts_with_an_edge_and_pick_model_is_rebuilt_when_stale():
    doc = _plate()
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", TOP, Sketch(id="sk_2", name="Sketch 2")))
    # last_build is stale (sk_2 is not in it): the pick model is rebuilt
    s0 = SolidFeatureSession(doc, "chamfer")
    assert s0.pick_build() is not doc.last_build
    e = _top_edge_front(s0.pick_build().shape)
    s = SolidFeatureSession(doc, "chamfer", edge_index=e)
    assert s.picked_edge_indices() == [e]
    res = s.update(distance=1.0)
    assert res.ok, res.message
    assert _volume(res) == pytest.approx(PLATE_MM3 - 0.5 * 40.0, rel=1e-6)
    assert s.commit(doc) == ("cha_1", "Add Chamfer 1")
    assert isinstance(doc.features[-1], ChamferFeature) and doc.features[-1].edge_selector == EdgeSelector.PICKED
    assert SolidFeatureSession(doc, "chamfer").update().message == MSG_PICK_EDGES["chamfer"]


def _plate_fillet_boss() -> tuple[PartDocument, int]:
    """Plate, a fillet on its top front edge (picked), then a boss added on top: (doc, edge index on the plate)."""
    doc = _plate()
    s = SolidFeatureSession(doc, "fillet")
    e = _top_edge_front(s.pick_build().shape)
    s.toggle_edge(e)
    s.update(radius=2.0)
    s.commit(doc)
    boss = Sketch(id="sk_2", name="Boss")
    boss.add_rectangle(15.0, 5.0, 10.0, 10.0)
    doc.add_feature(SketchFeature("sk_2", "Boss", TOP, boss))
    doc.add_feature(ExtrudeFeature("ext_2", "Extrude 2", "sk_2", Length.from_mm(5.0)))
    assert doc.rebuild().success
    return doc, e


def test_editing_a_fillet_in_the_middle_picks_on_the_features_before_it():
    doc, e = _plate_fillet_boss()
    full = _doc_volume(doc)
    assert full == pytest.approx(PLATE_MM3 - (4.0 - math.pi) * 40.0 + 500.0, rel=1e-5)
    s = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    pick = s.pick_build()
    assert pick is not doc.last_build and pick.metrics.volume_mm3 == pytest.approx(PLATE_MM3, rel=1e-9)
    assert len(get_indexed_edges(pick.shape)) == 12  # the plain plate: no boss, no fillet
    assert s.picked_edge_indices() == [e] and not s.dirty
    res = s.update()
    assert res.ok and _volume(res) == pytest.approx(full, rel=1e-9) and not s.dirty
    # another edge picked and unpicked again: back to the stored feature
    e2 = _line_edge(pick.shape, (0, 20, 10), (40, 20, 10))
    s.toggle_edge(e2)
    assert s.dirty and sorted(s.picked_edge_indices()) == sorted([e, e2])
    res = s.update()
    assert res.ok and _volume(res) == pytest.approx(full - (4.0 - math.pi) * 40.0, rel=1e-5)
    s.toggle_edge(e2)
    assert not s.dirty
    s.toggle_edge(e)  # unpick, then pick the same edge again (a new reference): still the stored feature
    s.toggle_edge(e)
    assert not s.dirty
    before = doc.to_dict()
    s.commit(doc)
    assert doc.to_dict() == before


def test_index_based_fillet_opened_unchanged_and_converted_only_on_an_edge_change():
    doc = _plate()
    shape = doc.last_build.shape
    i1 = _top_edge_front(shape)
    i2 = _line_edge(shape, (0, 20, 10), (40, 20, 10))
    i3 = _line_edge(shape, (0, 0, 10), (0, 20, 10))
    doc.add_feature(FilletFeature("fil_1", "Fillet 1", Length.from_mm(1.5), EdgeSelector.EXPLICIT, [i1, i2]))
    doc.rebuild()
    before = doc.to_dict()

    s = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    assert s.picked_edge_indices() == [i1, i2] and s.edge_count() == 2 and len(s.edge_labels()) == 2
    assert s.update().ok and not s.dirty
    s.commit(doc)
    assert doc.to_dict() == before

    s = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    assert s.toggle_edge(i3) is True
    f = s.feature
    assert f.edge_selector == EdgeSelector.PICKED and len(f.edge_refs) == 3 and f.edge_indices == []
    assert s.dirty and sorted(s.picked_edge_indices()) == sorted([i1, i2, i3])
    assert s.toggle_edge(i3) is False
    assert not s.dirty and f.edge_selector == EdgeSelector.EXPLICIT and f.edge_indices == [i1, i2]

    s.remove_edge(0)
    assert f.edge_selector == EdgeSelector.PICKED and s.picked_edge_indices() == [i2] and s.dirty
    res = s.update()
    assert res.ok
    s.commit(doc)
    assert doc.get_feature("fil_1").edge_selector == EdgeSelector.PICKED
    assert _doc_volume(doc) == pytest.approx(PLATE_MM3 - (1.5**2 - math.pi * 1.5**2 / 4.0) * 40.0, rel=1e-5)

    # a selector-based (top edges) chamfer shows the edges it works on
    doc2 = _plate()
    doc2.add_feature(ChamferFeature("cha_1", "Chamfer 1", Length.from_mm(1.0), EdgeSelector.TOP_EDGES))
    doc2.rebuild()
    c = SolidFeatureSession(doc2, "chamfer", feature_id="cha_1")
    top = _planar_face(c.pick_build().shape, (0, 0, 1), 10.0)
    assert sorted(c.picked_edge_indices()) == sorted(face_edge_indices(c.pick_build().shape, top))
    assert c.update().ok and not c.dirty


def _unchanged(doc: PartDocument, fid: str, kind: str, fields: dict) -> None:
    doc.rebuild()
    before = doc.to_dict()
    s = SolidFeatureSession(doc, kind, feature_id=fid)
    res = s.update(**fields)
    assert res.ok, res.message
    assert not s.dirty, fid
    s.commit(doc)
    assert doc.to_dict() == before, fid


def test_ok_without_a_change_in_inch_display_is_not_a_change():
    doc = _with_hole_sketch(_plate())
    s = SolidFeatureSession(doc, "hole", sketch_id="sk_2")
    s.update(depth=6.123456789, hole_type="countersink")
    s.commit(doc)
    doc.rebuild()
    s = SolidFeatureSession(doc, "fillet", edge_index=_top_edge_front(doc.last_build.shape))
    s.update(radius=1.2345678)
    s.commit(doc)
    doc.rebuild()
    s = SolidFeatureSession(doc, "chamfer", edge_index=_line_edge(doc.last_build.shape, (0, 20, 10), (40, 20, 10)))
    s.update(distance=0.987654321)
    s.commit(doc)
    doc.units.display_unit = Unit.INCH

    def via_inch(length: Length | None) -> float | None:
        return None if length is None else Length.from_inch(length.mm / 25.4).mm

    hole = doc.get_feature("hole_1")
    _unchanged(
        doc,
        "hole_1",
        "hole",
        {
            "diameter": via_inch(hole.diameter),
            "depth": via_inch(hole.depth),
            "csk_diameter": via_inch(hole.csk_diameter),
            "csk_angle": hole.csk_angle.degrees * (1.0 + 1e-13),
            "cbore_diameter": None,
            "hole_type": "countersink",
            "extent": "blind",
            "direction": "reverse",
        },
    )
    _unchanged(doc, "fil_1", "fillet", {"radius": via_inch(doc.get_feature("fil_1").radius)})
    _unchanged(doc, "cha_1", "chamfer", {"distance": via_inch(doc.get_feature("cha_1").distance)})
    # a real change is a change
    s = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    s.update(radius=1.2345678 + 1e-6)
    assert s.dirty


def test_cancel_of_fillet_and_chamfer_sessions_leaves_the_document_unchanged():
    doc, e = _plate_fillet_boss()
    before = doc.to_dict()
    s = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    s.clear_edges()
    s.update(radius=3.0)
    s.cancel()
    assert doc.to_dict() == before
    c = SolidFeatureSession(doc, "chamfer", edge_index=e)
    c.update(distance=0.5)
    c.cancel()
    assert doc.to_dict() == before
    with pytest.raises(RuntimeError):
        c.commit(doc)


# ----------------------------------------------------------------------------------------------------------------
# Downstream failures / warnings
# ----------------------------------------------------------------------------------------------------------------


def _pocket_doc(extra_edge: bool) -> PartDocument:
    """Plate with a 10 x 10 pocket 5 deep cut up from the bottom (ext_2), and a fillet on the pocket's inner
    (z = 5) edge, plus the plate's top front edge when ``extra_edge``."""
    doc = _plate()
    pocket = Sketch(id="sk_2", name="Pocket")
    pocket.add_rectangle(10.0, 5.0, 10.0, 10.0)
    doc.add_feature(SketchFeature("sk_2", "Pocket", SketchPlane.XY(), pocket))
    doc.add_feature(
        ExtrudeFeature("ext_2", "Extrude 2", "sk_2", Length.from_mm(5.0), operation=OperationType.CUT)
    )
    assert doc.rebuild().success
    s = SolidFeatureSession(doc, "fillet")
    shape = s.pick_build().shape
    s.toggle_edge(_line_edge(shape, (10, 5, 5), (20, 5, 5)))
    if extra_edge:
        s.toggle_edge(_top_edge_front(shape))
    res = s.update(radius=1.0)
    assert res.ok, res.message
    s.commit(doc)
    build = doc.rebuild()
    assert build.success and not any(st.warning for st in build.feature_statuses)
    return doc


def test_an_extrude_edit_that_removes_a_fillet_edge_is_reported_downstream():
    doc = _pocket_doc(extra_edge=False)
    s = SolidFeatureSession(doc, "extrude", feature_id="ext_2")
    res = s.update(extent="through_all")  # the pocket's floor (and the filleted edge) is gone
    assert res.ok
    assert len(res.downstream_failures) == 1 and res.downstream_failures[0].startswith("Fillet 1 fails after this change")
    assert "Fillet 1 fails" in res.message

    doc = _pocket_doc(extra_edge=True)
    s = SolidFeatureSession(doc, "extrude", feature_id="ext_2")
    res = s.update(extent="through_all")
    assert res.ok and res.downstream_failures == []
    assert len(res.downstream_warnings) == 1
    w = res.downstream_warnings[0]
    assert w.startswith("Fillet 1: ") and "1 of 2" in w
    assert res.warnings == res.downstream_warnings


def test_an_edited_fillet_lists_a_lost_edge_as_not_found():
    doc = _pocket_doc(extra_edge=True)
    ext = doc.get_feature("ext_2")
    ext.extent = ExtrudeExtent.THROUGH_ALL
    doc.rebuild()
    s = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    labels = s.edge_labels()
    assert len(labels) == 2 and sum(lab.endswith("(not found)") for lab in labels) == 1
    assert s.edge_count() == 1 and not s.dirty
    res = s.update()
    assert res.ok and "1 of 2" in res.warning
    s.remove_edge(next(i for i, lab in enumerate(labels) if lab.endswith("(not found)")))
    assert s.dirty and s.update().ok and s.update().warning == ""


# ----------------------------------------------------------------------------------------------------------------
# Fix round: several bodies, refused commits, duplicate centres, seam edges, a reference on several edges
# ----------------------------------------------------------------------------------------------------------------


def _plate_and_second_body() -> PartDocument:
    """The plate (body "Main"), then a separate block as a new body "Body 2" (the active body afterwards)."""
    doc = _plate()
    sk = Sketch(id="sk_2", name="Block")
    sk.add_rectangle(100.0, 0.0, 10.0, 10.0)
    doc.add_feature(SketchFeature("sk_2", "Block", SketchPlane.XY(), sk))
    doc.add_feature(
        ExtrudeFeature(
            "ext_2", "Extrude 2", "sk_2", Length.from_mm(5.0), operation=OperationType.NEW_BODY, body_name="Body 2"
        )
    )
    return doc


@pytest.mark.parametrize("picked", [False, True])
def test_edited_fillet_on_a_body_that_is_not_the_active_one_picks_on_its_body(picked):
    plate_shape = _plate().last_build.shape
    i1 = _top_edge_front(plate_shape)
    i2 = _line_edge(plate_shape, (0, 20, 10), (40, 20, 10))
    doc = _plate_and_second_body()
    if picked:
        from cad_core.modeling.edge_refs import edge_ref_from_pick

        plate = _plate().last_build
        ref = edge_ref_from_pick(plate.shape, i1, plate.face_refs)
        fil = FilletFeature("fil_1", "Fillet 1", Length.from_mm(1.0), EdgeSelector.PICKED, edge_refs=[ref])
    else:
        fil = FilletFeature("fil_1", "Fillet 1", Length.from_mm(1.0), EdgeSelector.EXPLICIT, [i1])
    doc.add_feature(fil)
    build = doc.rebuild()
    assert build.success and not any(st.warning for st in build.feature_statuses)
    before = doc.to_dict()

    s = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    assert not s.pick_build().shape.IsSame(s.pick_build().bodies["Main"])  # the active body is Body 2 ...
    assert s.pick_shape().IsSame(s.pick_build().bodies["Main"])  # ... the fillet's own body is the plate
    assert len(get_indexed_edges(s.pick_shape())) == 12
    assert s.picked_edge_indices() == [i1] and s.edge_count() == 1
    assert not any(lab.endswith("(not found)") for lab in s.edge_labels())
    res = s.update()
    assert res.ok, res.message
    assert not s.dirty
    s.commit(doc)
    assert doc.to_dict() == before

    s = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    assert s.toggle_edge(i2) is True and sorted(s.picked_edge_indices()) == sorted([i1, i2])
    res = s.update()
    assert res.ok, res.message
    rounded = (1.0 - math.pi / 4.0) * 40.0
    assert res.build.bodies["Main"] is not None
    from cad_core.modeling.operations import analyze_shape

    assert analyze_shape(res.build.bodies["Main"]).volume_mm3 == pytest.approx(PLATE_MM3 - 2 * rounded, rel=1e-5)


def test_commit_refuses_missing_input_and_the_session_stays_open():
    doc = _plate()
    before = doc.to_dict()
    s = SolidFeatureSession(doc, "hole")
    with pytest.raises(ValueError, match=MSG_PICK_HOLE_FACE):
        s.commit(doc)
    s.set_placement_face(_planar_face(s.pick_build().shape, (0, 0, 1), 10.0))
    with pytest.raises(ValueError, match=MSG_PLACE_HOLES):
        s.commit(doc)
    assert doc.to_dict() == before and not s.closed
    s.add_center_world((10.0, 10.0, 10.0))
    assert s.commit(doc)[0] == "hole_1"

    doc = _plate()
    before = doc.to_dict()
    f = SolidFeatureSession(doc, "fillet")
    with pytest.raises(ValueError, match="Pick the edges to round"):
        f.commit(doc)
    assert doc.to_dict() == before
    f.toggle_edge(_top_edge_front(f.pick_shape()))
    f.commit(doc)
    e = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    e.clear_edges()
    with pytest.raises(ValueError, match="Pick the edges to round"):
        e.commit(doc)


def test_a_second_click_on_a_placed_centre_is_the_same_hole():
    doc = _plate()
    s = SolidFeatureSession(doc, "hole")
    s.set_placement_face(_planar_face(s.pick_build().shape, (0, 0, 1), 10.0))
    assert s.add_center_world((10.0, 10.0, 10.0)) == 0
    assert s.add_center_world((30.0, 10.0, 10.0)) == 1
    assert s.add_center_world((10.0, 10.0, 10.0)) == 0
    assert s.hole_count() == 2 and len(s.centers_uv()) == 2


def test_seam_edges_are_never_picked():
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder

    doc = _plate()
    h = SolidFeatureSession(doc, "hole")
    h.set_placement_face(_planar_face(h.pick_build().shape, (0, 0, 1), 10.0))
    h.add_center_world((20.0, 10.0, 10.0))
    h.update(extent="through_all", diameter=6.0)
    h.commit(doc)
    doc.rebuild()

    s = SolidFeatureSession(doc, "fillet")
    shape = s.pick_shape()
    usable = s.pickable_edge_indices()
    seams = [i for i in range(len(get_indexed_edges(shape))) if i not in usable]
    assert seams  # the hole's cylinder has a seam edge
    assert s.toggle_edge(seams[0]) is False
    assert s.feature.edge_refs == [] and s.picked_edge_indices() == []
    cyl = next(i for i, f in enumerate(get_indexed_faces(shape)) if BRepAdaptor_Surface(f).GetType() == GeomAbs_Cylinder)
    assert s.add_face_edges(cyl) == 2  # the two circles, not the seam
    assert not set(s.picked_edge_indices()) & set(seams)
    with pytest.raises(IndexError):
        s.toggle_edge(len(get_indexed_edges(shape)))


def test_edge_list_stays_consistent_when_an_edge_is_split_before_the_fillet():
    """The front edge is cut in two by a slot added before the fillet. With the full resolver its reference names
    both pieces; with a position-only resolver it is not found. Either way the list, the highlight and OK without a
    change stay consistent."""
    doc = _plate()
    s = SolidFeatureSession(doc, "fillet")
    shape = s.pick_shape()
    e_back = _line_edge(shape, (0, 20, 10), (40, 20, 10))
    s.toggle_edge(_top_edge_front(shape))
    s.toggle_edge(e_back)
    s.update(radius=1.0)
    s.commit(doc)
    slot = Sketch(id="sk_s", name="Slot")
    slot.add_rectangle(15.0, -5.0, 10.0, 10.0)
    doc.features.insert(2, SketchFeature("sk_s", "Slot", SketchPlane.XY(), slot))
    doc.features.insert(
        3,
        ExtrudeFeature(
            "ext_s", "Slot cut", "sk_s", Length.from_mm(5.0), operation=OperationType.CUT,
            extent=ExtrudeExtent.THROUGH_ALL,
        ),
    )
    doc.rebuild()
    before = doc.to_dict()

    e = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    labels = e.edge_labels()
    picked = e.picked_edge_indices()
    shape = e.pick_shape()
    back = _line_edge(shape, (0, 20, 10), (40, 20, 10))
    assert len(labels) == 2 and back in picked
    assert len(picked) in (1, 3)  # front reference not found / found as its two pieces
    assert labels[0].endswith("(not found)") == (len(picked) == 1)
    assert e.edge_count() == len(picked) and not e.dirty
    e.commit(doc)
    assert doc.to_dict() == before

    e = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    e.remove_edge(0)  # the front reference: every piece of it goes
    assert e.picked_edge_indices() == [back] and e.dirty


def test_an_older_fillet_on_a_seam_opens_and_a_new_one_ignores_a_seam_start_edge():
    doc = _plate()
    h = SolidFeatureSession(doc, "hole")
    h.set_placement_face(_planar_face(h.pick_build().shape, (0, 0, 1), 10.0))
    h.add_center_world((20.0, 10.0, 10.0))
    h.update(extent="through_all", diameter=6.0)
    h.commit(doc)
    doc.rebuild()
    probe = SolidFeatureSession(doc, "fillet")
    shape = probe.pick_shape()
    usable = probe.pickable_edge_indices()
    seam = next(i for i in range(len(get_indexed_edges(shape))) if i not in usable)
    real = _top_edge_front(shape)
    other = _line_edge(shape, (0, 20, 10), (40, 20, 10))

    # a new fillet started on a seam: an empty list, no exception
    s = SolidFeatureSession(doc, "fillet", edge_index=seam)
    assert s.feature.edge_refs == [] and s.picked_edge_indices() == []
    assert s.update().message == MSG_PICK_EDGES["fillet"]

    # an older index-based fillet that names the seam too (the pre-run-2 Inspector accepted any edge)
    doc.add_feature(FilletFeature("fillet_edge_1", "Fillet Edge #1", Length.from_mm(0.5), EdgeSelector.EXPLICIT, [real, seam]))
    assert doc.rebuild().success
    before = doc.to_dict()
    e = SolidFeatureSession(doc, "fillet", feature_id="fillet_edge_1")
    assert e.picked_edge_indices() == [real] and len(e.edge_labels()) == 1
    assert e.update().ok and not e.dirty
    assert e.toggle_edge(seam) is False and not e.dirty
    assert e.toggle_edge(other) is True and e.dirty
    assert e.toggle_edge(other) is False and not e.dirty  # back to the stored fields, seam index included
    assert e.feature.edge_indices == [real, seam] and e.feature.edge_selector == EdgeSelector.EXPLICIT
    e.commit(doc)
    assert doc.to_dict() == before

    # an older fillet on the seam only still builds: OK is not blocked
    doc.features[-1].edge_indices = [seam]
    if doc.rebuild().success:
        o = SolidFeatureSession(doc, "fillet", feature_id="fillet_edge_1")
        assert o.missing_input() == "" and o.edge_labels() == []

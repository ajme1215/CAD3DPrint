"""GUI-free tests of the Phase 3B solid feature editing session (cad_core/modeling/feature_edit.py)."""

import math

import numpy as np
import pytest

from cad_core import Length, PartDocument, Sketch, SketchFeature, SketchPlane
from cad_core.modeling.feature_edit import (
    AxisChoice,
    PreviewResult,
    SolidFeatureSession,
    arrow_hit,
    arrow_tip_offset,
    axis_choice_of,
    axis_choices,
    best_axis_choice,
    describe_face_ref,
    distance_from_drag,
    drag_distance,
    next_feature_id,
    sketch_profile_anchor,
)
from cad_core.modeling.features import (
    EdgeSelector,
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    FilletFeature,
    OperationType,
    RevolveFeature,
)
from cad_core.modeling.references import FaceRef
from cad_core.sketch.picking import CameraState, world_to_display


def _rect_doc(w: float = 40.0, h: float = 20.0, *, extrude_mm: float | None = None, plane=None) -> PartDocument:
    doc = PartDocument(name="T")
    sk = Sketch(id="sk_1", name="Sketch 1")
    sk.add_rectangle(0.0, 0.0, w, h)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", plane or SketchPlane.XY(), sk))
    if extrude_mm is not None:
        doc.add_feature(ExtrudeFeature("ext_1", "Extrude 1", "sk_1", Length.from_mm(extrude_mm)))
    doc.rebuild()
    return doc


def _volume(res: PreviewResult) -> float:
    assert res.build is not None and res.build.metrics is not None
    return res.build.metrics.volume_mm3


def test_new_extrude_session_previews_on_a_copy_and_commits_one_feature():
    doc = _rect_doc()
    before = doc.to_dict()
    s = SolidFeatureSession(doc, "extrude", sketch_id="sk_1")
    f = s.feature
    assert isinstance(f, ExtrudeFeature) and s.is_new and s.dirty
    assert (f.id, f.name, f.sketch_id) == ("ext_1", "Extrude 1", "sk_1")
    assert f.extent == ExtrudeExtent.BLIND and f.distance.mm == pytest.approx(10.0)
    assert f.direction == ExtrudeDirection.NORMAL and f.operation == OperationType.ADD

    res = s.update()
    assert res.ok and res.message == "" and res.shape is not None
    assert _volume(res) == pytest.approx(40 * 20 * 10, rel=1e-6)
    res = s.update(distance=25.0)
    assert res.ok and _volume(res) == pytest.approx(40 * 20 * 25, rel=1e-6)
    assert s.feature.distance.mm == pytest.approx(25.0)
    assert doc.to_dict() == before  # previews never touch the document

    fid, label = s.commit(doc)
    assert (fid, label) == ("ext_1", "Add Extrude 1")
    assert len(doc.features) == 2 and isinstance(doc.features[-1], ExtrudeFeature)
    assert doc.features[-1].distance.mm == pytest.approx(25.0)
    assert doc.rebuild().metrics.volume_mm3 == pytest.approx(20000.0, rel=1e-6)
    with pytest.raises(RuntimeError):
        s.commit(doc)


def test_cancel_leaves_the_document_unchanged():
    doc = _rect_doc(extrude_mm=10.0)
    before = doc.to_dict()
    s = SolidFeatureSession(doc, "extrude", feature_id="ext_1")
    assert not s.dirty
    s.update(distance=33.0, operation="cut", direction="symmetric")
    assert s.dirty
    s.cancel()
    assert doc.to_dict() == before


def test_edit_session_replaces_in_place_and_downstream_rebuilds():
    doc = _rect_doc(extrude_mm=10.0)
    sk2 = Sketch(id="sk_2", name="Sketch 2")
    sk2.add_rectangle(5.0, 5.0, 10.0, 10.0)
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(), sk2))
    doc.add_feature(ExtrudeFeature("ext_2", "Extrude 2", "sk_2", Length.from_mm(4.0), OperationType.CUT))
    doc.rebuild()
    assert doc.last_build.metrics.volume_mm3 == pytest.approx(8000 - 400, rel=1e-6)

    s = SolidFeatureSession(doc, "extrude", feature_id="ext_1")
    assert not s.is_new and s.index == 1
    res = s.update(distance=20.0)
    assert res.ok and not res.downstream_failures
    assert _volume(res) == pytest.approx(16000 - 400, rel=1e-6)  # the downstream cut is still there
    fid, label = s.commit(doc)
    assert (fid, label) == ("ext_1", "Edit Extrude 1")
    assert [f.id for f in doc.features] == ["sk_1", "ext_1", "sk_2", "ext_2"]
    assert doc.get_feature("ext_1").distance.mm == pytest.approx(20.0)


def test_downstream_failure_is_reported():
    doc = _rect_doc(extrude_mm=10.0)
    doc.add_feature(FilletFeature("fil_1", "Fillet 1", Length.from_mm(4.0), EdgeSelector.ALL_EDGES))
    assert all(st.success for st in doc.rebuild().feature_statuses)
    s = SolidFeatureSession(doc, "extrude", feature_id="ext_1")
    res = s.update(distance=3.0)  # a 3 mm plate cannot take R4 fillets on every edge
    assert res.ok  # the extrude itself builds
    assert len(res.downstream_failures) == 1
    assert res.downstream_failures[0].startswith("Fillet 1 fails after this change:")
    assert "Fillet 1 fails after this change" in res.message
    assert not s.update(distance=10.0).downstream_failures


def test_revolve_around_the_sketch_y_axis_matches_pappus():
    doc = PartDocument(name="R")
    sk = Sketch(id="sk_1", name="Sketch 1")
    sk.add_rectangle(10.0, 0.0, 10.0, 30.0)  # x 10..20, y 0..30, area 300, centroid radius 15
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.XZ(), sk))
    doc.rebuild()
    s = SolidFeatureSession(doc, "revolve", sketch_id="sk_1")
    f = s.feature
    assert isinstance(f, RevolveFeature) and (f.id, f.name) == ("rev_1", "Revolve 1")
    assert f.angle.degrees == pytest.approx(360.0)
    choices = s.axis_choices()
    y_axis = next(c for c in choices if c.label == "Sketch Y axis")
    # the best axis is the sketch Y axis (the X axis touches the profile edge; no construction line)
    assert f.axis_ref is None and f.axis_dir_2d == (0.0, 1.0)
    res = s.update(axis=y_axis)
    assert res.ok
    assert _volume(res) == pytest.approx(2 * math.pi * 15.0 * 300.0, rel=1e-4)
    res = s.update(angle=90.0)
    assert res.ok and _volume(res) == pytest.approx(0.25 * 2 * math.pi * 15.0 * 300.0, rel=1e-4)
    # a sketch line as the axis sets axis_ref and the 2D axis (the left edge x = 10: inner radius 0, outer 10)
    left = next(c for c in choices if c.axis_ref is not None and abs(c.origin_2d[0] - 10.0) < 1e-9 and abs(c.dir_2d[1]) > 0.99)
    s.update(axis=left, angle=360.0)
    assert s.feature.axis_ref == left.axis_ref
    assert s.feature.axis_origin_2d == left.origin_2d and s.feature.axis_dir_2d == left.dir_2d
    assert axis_choice_of(s.feature, choices) == choices.index(left)
    assert axis_choice_of(RevolveFeature("r", "r", "sk_1", (0.0, 5.0), (0.0, 1.0)), choices) == choices.index(y_axis)
    # the reversed Y axis turns a partial revolve the other way: only matched on request
    reversed_y = RevolveFeature("r", "r", "sk_1", (0.0, 5.0), (0.0, -1.0))
    assert axis_choice_of(reversed_y, choices) == -1
    assert axis_choice_of(reversed_y, choices, allow_reversed=True) == choices.index(y_axis)


def test_axis_choices_order_and_best_axis():
    sk = Sketch(id="sk_1", name="S")
    sk.add_rectangle(10.0, 0.0, 10.0, 30.0)
    a = sk.add_point(0.0, -5.0)
    b = sk.add_point(0.0, 40.0)
    axis = sk.add_line(a, b, construction=True)
    feat = SketchFeature("sk_1", "S", SketchPlane.XY(), sk)
    choices = axis_choices(feat)
    labels = [c.label for c in choices]
    assert labels[:2] == ["Sketch X axis", "Sketch Y axis"]
    assert labels[2].endswith("(construction)") and choices[2].axis_ref == axis.id
    assert len(choices) == 2 + 5 and all(not lbl.endswith("(construction)") for lbl in labels[3:])
    assert all(lbl.startswith("Line") for lbl in labels[2:])
    assert choices[2].dir_2d == pytest.approx((0.0, 1.0))
    assert best_axis_choice(feat) == choices[2]
    # a profile crossing every candidate except the sketch X axis -> the X axis
    sk2 = Sketch(id="sk_2", name="S2")
    sk2.add_rectangle(-10.0, 5.0, 20.0, 10.0)
    best = best_axis_choice(SketchFeature("sk_2", "S2", SketchPlane.XY(), sk2))
    assert best.label == "Sketch X axis"
    assert isinstance(best, AxisChoice)


def test_drag_distance_parallel_and_perspective():
    anchor = (20.0, 10.0, 0.0)
    axis = (0.0, 0.0, 1.0)
    for parallel in (True, False):
        cam = CameraState(
            position=(200.0, -150.0, 120.0),
            focal_point=(20.0, 10.0, 5.0),
            view_up=(0.0, 0.0, 1.0),
            width_px=800,
            height_px=600,
            parallel=parallel,
            parallel_scale=60.0,
            view_angle_deg=30.0,
        )
        for t in (0.0, 7.5, 25.0, -12.0):
            px = world_to_display(cam, (anchor[0], anchor[1], anchor[2] + t))
            assert drag_distance(cam, anchor, axis, px) == pytest.approx(t, abs=1e-6)
        # the axis direction's length does not matter
        px = world_to_display(cam, (20.0, 10.0, 15.0))
        assert drag_distance(cam, anchor, (0.0, 0.0, 5.0), px) == pytest.approx(15.0, abs=1e-6)
    # an axis along the view ray has no depth information
    top = CameraState((0.0, 0.0, 100.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 400, 400)
    with pytest.raises(ValueError):
        drag_distance(top, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (200.0, 200.0))


def test_arrow_hit_and_drag_mapping():
    cam = CameraState((0.0, -100.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 400, 400, parallel=True, parallel_scale=50.0)
    p0 = world_to_display(cam, (0.0, 0.0, 0.0))
    p1 = world_to_display(cam, (0.0, 0.0, 20.0))
    mid = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
    assert arrow_hit(cam, (0, 0, 0), (0, 0, 20), mid)
    assert arrow_hit(cam, (0, 0, 0), (0, 0, 20), (mid[0] + 8, mid[1]), tol_px=10)
    assert not arrow_hit(cam, (0, 0, 0), (0, 0, 20), (mid[0] + 30, mid[1]), tol_px=10)
    assert not arrow_hit(cam, (0, 0, 0), (0, 0, 20), (p1[0], p1[1] + 40), tol_px=10)

    assert arrow_tip_offset(ExtrudeDirection.NORMAL, 10.0) == 10.0
    assert arrow_tip_offset(ExtrudeDirection.REVERSE, 10.0) == -10.0
    assert arrow_tip_offset(ExtrudeDirection.SYMMETRIC, 10.0) == 5.0
    assert distance_from_drag(ExtrudeDirection.NORMAL, 12.0) == (ExtrudeDirection.NORMAL, 12.0)
    assert distance_from_drag(ExtrudeDirection.NORMAL, -4.0) == (ExtrudeDirection.REVERSE, 4.0)
    assert distance_from_drag(ExtrudeDirection.REVERSE, 3.0) == (ExtrudeDirection.NORMAL, 3.0)
    assert distance_from_drag(ExtrudeDirection.SYMMETRIC, -6.0) == (ExtrudeDirection.SYMMETRIC, 12.0)
    assert distance_from_drag(ExtrudeDirection.NORMAL, 0.0)[1] > 0.0


def test_sketch_profile_anchor_is_the_profile_centroid_on_its_plane():
    doc = _rect_doc(plane=SketchPlane.XY(5.0))
    anchor, normal = sketch_profile_anchor(doc, "sk_1")
    assert np.allclose(anchor, (20.0, 10.0, 5.0)) and np.allclose(normal, (0.0, 0.0, 1.0))
    # a hole off-centre moves the centroid away from the hole
    sk = doc.get_feature("sk_1").sketch
    c = sk.add_point(30.0, 10.0)
    sk.add_circle(c, 4.0)
    anchor2, _ = sketch_profile_anchor(doc, "sk_1")
    assert anchor2[0] < 20.0 and anchor2[2] == pytest.approx(5.0)
    with pytest.raises(KeyError):
        sketch_profile_anchor(doc, "nope")


def test_new_mode_fields_are_set_and_a_failing_preview_reports_instead_of_raising():
    doc = _rect_doc(extrude_mm=10.0)
    sk2 = Sketch(id="sk_2", name="Sketch 2")
    sk2.add_rectangle(5.0, 5.0, 10.0, 10.0)
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(10.0), sk2))
    doc.rebuild()
    s = SolidFeatureSession(doc, "extrude", sketch_id="sk_2")
    assert s.feature.id == "ext_2"
    res = s.update(extent="through_all", operation="cut", direction="reverse")
    f = s.feature
    assert f.extent == ExtrudeExtent.THROUGH_ALL and f.operation == OperationType.CUT
    assert f.direction == ExtrudeDirection.REVERSE
    assert isinstance(res, PreviewResult) and (res.ok or res.message)

    target = FaceRef.fixed(SketchPlane.XY(4.0))
    res = s.update(extent="up_to_face", up_to_face=target, draft=3.0)
    assert f.extent == ExtrudeExtent.UP_TO_FACE and f.up_to_face == target and f.draft.degrees == pytest.approx(3.0)
    assert res.ok or res.message
    res = s.update(draft=0.0, extent="blind", distance=4.0)
    assert res.ok and _volume(res) == pytest.approx(8000 - 400, rel=1e-6)

    # revolve: reverse / symmetric direction is stored; a failing build is a message
    r = SolidFeatureSession(doc, "revolve", sketch_id="sk_2")
    assert r.feature.id == "rev_1"
    res = r.update(direction="symmetric", angle=120.0)
    assert r.feature.direction == ExtrudeDirection.SYMMETRIC and r.feature.angle.degrees == pytest.approx(120.0)
    assert res.ok or res.message
    # new body: its own body name
    s.update(operation="new_body")
    assert s.feature.operation == OperationType.NEW_BODY and s.feature.body_name not in ("", "Main")
    s.update(operation="add")
    assert s.feature.body_name == "Main"
    # a cut through the whole plate along the same profile: reported, never raised
    whole = SolidFeatureSession(doc, "extrude", sketch_id="sk_1")
    res = whole.update(operation="cut", distance=50.0)
    assert isinstance(res, PreviewResult) and (res.ok or res.message)
    with pytest.raises(AttributeError):
        s.update(bogus=1)
    with pytest.raises(TypeError):
        r.update(extent="blind")


def test_ids_skip_taken_names_and_face_ref_labels():
    doc = _rect_doc(extrude_mm=10.0)
    assert next_feature_id(doc, "extrude") == ("ext_2", "Extrude 2")
    assert next_feature_id(doc, "revolve") == ("rev_1", "Revolve 1")
    doc.add_feature(ExtrudeFeature("ext_2", "Extrude 7", "sk_1", Length.from_mm(1.0)))
    assert next_feature_id(doc, "extrude") == ("ext_3", "Extrude 3")
    assert describe_face_ref(doc, None) == ""
    assert describe_face_ref(doc, FaceRef.fixed(SketchPlane.XY())) == "fixed plane (not linked)"
    assert describe_face_ref(doc, FaceRef("ext_1", "end_cap", SketchPlane.XY(10.0))) == "Extrude 1 end cap (linked)"
    assert describe_face_ref(doc, FaceRef("gone", "start_cap", SketchPlane.XY())) == "gone (missing) start cap (linked)"
    with pytest.raises(KeyError):
        SolidFeatureSession(doc, "revolve", feature_id="ext_1")
    with pytest.raises(KeyError):
        SolidFeatureSession(doc, "extrude", sketch_id="ext_1")
    with pytest.raises(ValueError):
        SolidFeatureSession(doc, "loft", sketch_id="sk_1")


# ---------------------------------------------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------------------------------------------


def test_downstream_features_with_a_new_warning_are_reported(monkeypatch):
    from types import SimpleNamespace

    doc = _rect_doc(extrude_mm=10.0)
    sk2 = Sketch(id="sk_2", name="Sketch 2")
    sk2.add_rectangle(5.0, 5.0, 10.0, 10.0)
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(10.0), sk2))
    doc.rebuild()
    s = SolidFeatureSession(doc, "extrude", feature_id="ext_1")
    assert not s.update(distance=12.0).downstream_warnings

    real = PartDocument.rebuild

    def with_warning(self):
        build = real(self)
        build.feature_statuses = [
            SimpleNamespace(**{**{k: getattr(st, k) for k in ("feature_id", "success", "skipped", "message", "elapsed_ms")},
                               "warning": "Not following its face: Extrude 1 no longer has that face"})
            if st.feature_id == "sk_2" else st
            for st in build.feature_statuses
        ]
        return build

    monkeypatch.setattr(PartDocument, "rebuild", with_warning)
    res = s.update(distance=14.0)
    assert res.ok and res.warning == ""
    assert res.downstream_warnings == ["Sketch 2: Not following its face: Extrude 1 no longer has that face"]
    assert res.warnings == res.downstream_warnings


def test_extrude_direction_rules_and_through_all_new_body():
    doc = _rect_doc(extrude_mm=10.0)
    sk2 = Sketch(id="sk_2", name="Sketch 2")
    sk2.add_rectangle(5.0, 5.0, 10.0, 10.0)
    top = SketchPlane.XY(10.0)
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", top, sk2, face_ref=FaceRef.fixed(top)))
    doc.rebuild()
    # a cut from a face sketch goes into the body (Reverse) until the user picks a side
    s = SolidFeatureSession(doc, "extrude", sketch_id="sk_2")
    assert s.feature.direction == ExtrudeDirection.NORMAL
    s.update(operation="cut", direction="normal")  # (the panel re-sends the shown, unchanged direction)
    assert s.feature.direction == ExtrudeDirection.REVERSE and not s.direction_chosen
    res = s.update(operation="cut", direction="reverse", extent="blind", distance=4.0)
    assert res.ok and _volume(res) == pytest.approx(8000 - 400, rel=1e-6)
    s.update(operation="add", direction="reverse")
    assert s.feature.direction == ExtrudeDirection.NORMAL  # back to the default side
    s.update(direction="symmetric")
    s.update(operation="cut", direction="symmetric")
    assert s.direction_chosen and s.feature.direction == ExtrudeDirection.SYMMETRIC  # the user's choice stays
    # Up to Face never goes both ways
    s.update(extent="up_to_face", direction="symmetric")
    assert s.feature.direction == ExtrudeDirection.NORMAL
    # datum sketches keep Normal for a cut
    d = SolidFeatureSession(doc, "extrude", sketch_id="sk_1")
    d.update(operation="cut")
    assert d.feature.direction == ExtrudeDirection.NORMAL
    # Through All + New body is refused with a clear message (before any rebuild)
    res = d.update(operation="new_body", extent="through_all")
    assert not res.ok and "Through All needs an existing body" in res.message


def test_suppressed_feature_previews_active_and_stays_suppressed():
    doc = _rect_doc(extrude_mm=10.0)
    doc.get_feature("ext_1").suppressed = True
    doc.rebuild()
    s = SolidFeatureSession(doc, "extrude", feature_id="ext_1")
    res = s.update(distance=20.0)
    assert res.ok and _volume(res) == pytest.approx(16000.0, rel=1e-6)
    s.commit(doc)
    f = doc.get_feature("ext_1")
    assert f.suppressed and f.distance.mm == pytest.approx(20.0)


def test_commit_drops_a_stale_up_to_face_and_operation_keeps_the_body():
    doc = _rect_doc(extrude_mm=10.0)
    s = SolidFeatureSession(doc, "extrude", feature_id="ext_1")
    s.update(extent="up_to_face", up_to_face=FaceRef.fixed(SketchPlane.XY(30.0)))
    s.update(extent="blind")
    assert s.feature.up_to_face is not None  # kept while the panel is open (switching back keeps the face)
    s.commit(doc)
    assert doc.get_feature("ext_1").up_to_face is None
    # re-sending the same operation does not touch the body name
    doc.get_feature("ext_1").body_name = "Plate"
    e = SolidFeatureSession(doc, "extrude", feature_id="ext_1")
    e.update(operation="add")
    assert e.feature.body_name == "Plate" and not e.dirty


def test_reversed_sketch_axis_is_not_the_same_axis():
    from cad_core.modeling.feature_edit import describe_axis

    sk = Sketch(id="sk_1", name="S")
    sk.add_rectangle(10.0, 0.0, 5.0, 10.0)
    choices = axis_choices(SketchFeature("sk_1", "S", SketchPlane.XZ(), sk))
    rev = RevolveFeature("r", "r", "sk_1", (0.0, 0.0), (0.0, -1.0))
    assert axis_choice_of(rev, choices) == -1
    assert axis_choice_of(rev, choices, allow_reversed=True) == 1
    assert describe_axis(rev, choices) == "Sketch Y axis (reversed)"
    assert describe_axis(RevolveFeature("r", "r", "sk_1", (0.0, 0.0), (0.0, 1.0)), choices) == "Sketch Y axis"
    assert describe_axis(RevolveFeature("r", "r", "sk_1", axis_ref="gone"), choices) == "gone (missing)"

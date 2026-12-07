"""Phase 3B rebuild: revolve axis from a sketch line, Up to Face resolution, clear errors, JSON compatibility."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import pytest

import cad_core.modeling.document as document_module
from cad_core.modeling import (
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    FaceRef,
    FeatureBuildStatus,
    FeatureError,
    OperationType,
    PartDocument,
    RevolveFeature,
    SketchFeature,
    SketchPlane,
    inspect_face,
)
from cad_core.modeling.operations import extrude_faces, get_indexed_faces
from cad_core.modeling.solid_ops import extrude_profile as real_extrude_profile
from cad_core.sketch.constraints import HorizontalDistanceConstraint, VerticalConstraint
from cad_core.sketch.solver import Sketch
from cad_core.units import Angle, Length

FIXTURES = Path(__file__).parent / "fixtures"


def status(result, feature_id: str):
    return next(s for s in result.feature_statuses if s.feature_id == feature_id)


def plate_doc(distance: float = 5.0) -> PartDocument:
    sk = Sketch(id="sk_plate", name="Plate Sketch")
    sk.add_rectangle(0.0, 0.0, 40.0, 30.0)
    doc = PartDocument(name="Plate")
    doc.add_feature(SketchFeature("sk_plate", "Plate Sketch", SketchPlane.XY(), sk))
    doc.add_feature(
        ExtrudeFeature("ex_plate", "Plate", "sk_plate", Length.from_mm(distance), operation=OperationType.NEW_BODY)
    )
    return doc


def top_face_ref(doc: PartDocument) -> FaceRef:
    res = doc.rebuild()
    for i in range(len(get_indexed_faces(res.shape))):
        info = inspect_face(res.shape, i)
        if info.normal is not None and info.surface_type == "Plane" and info.normal[2] > 0.999:
            ref = res.face_ref(i)
            assert ref is not None and ref.role == "end_cap"
            return ref
    raise AssertionError("no top face")


def add_post(doc: PartDocument, **extrude_kwargs) -> None:
    """A circle on XY at (20, 15), extruded with the given options (feature id ``ex_post``)."""
    sk = Sketch(id="sk_post", name="Post Sketch")
    c = sk.add_point(20.0, 15.0, fixed=True)
    sk.add_circle(c, 3.0)
    doc.add_feature(SketchFeature("sk_post", "Post Sketch", SketchPlane.XY(-20.0), sk))
    doc.add_feature(ExtrudeFeature("ex_post", "Post", "sk_post", Length.from_mm(1.0), **extrude_kwargs))


# ----------------------------------------------------------------------------------------------------------------------
# Revolve axis from a sketch line
# ----------------------------------------------------------------------------------------------------------------------


def revolve_doc(axis_ref: str | None = "axis") -> PartDocument:
    """10 x 10 square at x = 10..20 on XZ; a construction axis line placed by dimension "R" (axis x = 10 - R)."""
    sk = Sketch(id="sk_rev", name="Ring Section")
    pts, _ = sk.add_rectangle(10.0, 0.0, 10.0, 10.0)
    a = sk.add_point(0.0, 0.0)
    b = sk.add_point(0.0, 10.0)
    sk.add_line(a, b, construction=True, entity_id="axis")
    sk.add_constraint(VerticalConstraint("c_axis_v", "axis"))
    sk.add_constraint(HorizontalDistanceConstraint("c_axis_r", a.id, pts[0].id, Length.from_mm(10.0), name="R"))
    doc = PartDocument(name="Ring")
    doc.add_feature(SketchFeature("sk_rev", "Ring Section", SketchPlane.XZ(), sk))
    doc.add_feature(
        RevolveFeature(
            "rv",
            "Ring",
            "sk_rev",
            axis_origin_2d=(100.0, 0.0),  # ignored: axis_ref overrides it
            axis_dir_2d=(0.0, 1.0),
            operation=OperationType.NEW_BODY,
            axis_ref=axis_ref,
        )
    )
    return doc


def test_revolve_axis_follows_its_sketch_line():
    doc = revolve_doc()
    res = doc.rebuild()
    assert res.success, [s.message for s in res.feature_statuses]
    # Pappus: V = 2 pi * (centroid distance) * area; centroid at x = 15, axis at x = 0
    assert res.metrics.volume_mm3 == pytest.approx(2 * math.pi * 15.0 * 100.0, rel=1e-6)

    assert doc.update_sketch_dimension("sk_rev", "R", 15.0)  # axis moves to x = -5
    res = doc.rebuild()
    assert res.success
    assert res.metrics.volume_mm3 == pytest.approx(2 * math.pi * 20.0 * 100.0, rel=1e-6)
    assert res.metrics.bbox_min_mm[0] == pytest.approx(-30.0, abs=1e-3)  # outer radius 25 about the axis at x = -5


def test_revolve_missing_or_wrong_axis_line_is_a_clear_error():
    doc = revolve_doc(axis_ref="nope")
    st = status(doc.rebuild(), "rv")
    assert not st.success and "nope" in st.message and "Ring Section" in st.message

    doc = revolve_doc()
    sk = doc.get_feature("sk_rev").sketch
    c = sk.add_point(50.0, 50.0, fixed=True)
    sk.add_circle(c, 1.0, entity_id="circ", construction=True)
    doc.get_feature("rv").axis_ref = "circ"
    st = status(doc.rebuild(), "rv")
    assert not st.success and "is not a line" in st.message and "Ring Section" in st.message


# ----------------------------------------------------------------------------------------------------------------------
# Up to Face
# ----------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def captured_up_to(monkeypatch):
    """Capture Up-to-Face calls (slice S1 implements them); other extrudes go to the real function."""
    calls: list[dict] = []

    def fake(faces, plane, **kwargs):
        if kwargs.get("extent") == ExtrudeExtent.UP_TO_FACE:
            calls.append(kwargs)
            return extrude_faces(faces, plane, 1.0)
        return real_extrude_profile(faces, plane, **kwargs)

    monkeypatch.setattr(document_module, "extrude_profile", fake)
    return calls


def test_up_to_face_passes_the_current_plane(captured_up_to):
    doc = plate_doc()
    ref = top_face_ref(doc)
    add_post(doc, extent=ExtrudeExtent.UP_TO_FACE, up_to_face=ref)
    doc.get_feature("ex_plate").distance = Length.from_mm(8.0)
    res = doc.rebuild()
    assert status(res, "ex_post").success and status(res, "ex_post").warning == ""
    up_to = captured_up_to[-1]["up_to_plane"]
    assert up_to.origin_mm[2] == pytest.approx(8.0)
    assert up_to.normal == pytest.approx(ref.fallback_plane.normal)
    assert doc.get_feature("ex_post").up_to_face == ref  # the reference itself is not rewritten


def test_up_to_face_unresolvable_or_fixed_uses_the_fallback(captured_up_to):
    doc = plate_doc()
    ref = top_face_ref(doc)
    add_post(doc, extent=ExtrudeExtent.UP_TO_FACE, up_to_face=ref)
    doc.get_feature("ex_plate").distance = Length.from_mm(8.0)
    doc.set_suppressed("ex_plate", True)
    res = doc.rebuild()
    st = status(res, "ex_post")
    assert st.success and "Plate is suppressed" in st.warning and st.warning in st.message
    assert captured_up_to[-1]["up_to_plane"] == ref.fallback_plane

    doc.set_suppressed("ex_plate", False)
    doc.get_feature("ex_post").up_to_face = FaceRef.fixed(SketchPlane.XY(30.0))
    res = doc.rebuild()
    assert status(res, "ex_post").warning == ""
    assert captured_up_to[-1]["up_to_plane"] == SketchPlane.XY(30.0)


def test_up_to_face_without_a_face_is_a_clear_error():
    doc = plate_doc()
    add_post(doc, extent=ExtrudeExtent.UP_TO_FACE)
    st = status(doc.rebuild(), "ex_post")
    assert not st.success and st.message == "Up to Face: pick the face to extrude to"


# ----------------------------------------------------------------------------------------------------------------------
# Error messages
# ----------------------------------------------------------------------------------------------------------------------


def test_feature_error_message_passes_through(monkeypatch):
    def fail(*_args, **_kwargs):
        raise FeatureError("Through All needs an existing body to cut")

    doc = plate_doc()
    monkeypatch.setattr(document_module, "extrude_profile", fail)
    st = status(doc.rebuild(), "ex_plate")
    assert not st.success and st.message == "Through All needs an existing body to cut"


def test_unexpected_exception_gives_a_short_message_and_is_logged(monkeypatch, caplog):
    def boom(*_args, **_kwargs):
        raise RuntimeError("BRep_API: command not done")

    doc = plate_doc()
    monkeypatch.setattr(document_module, "extrude_profile", boom)
    with caplog.at_level(logging.WARNING, logger="cad_core.modeling.document"):
        st = status(doc.rebuild(), "ex_plate")
    assert not st.success
    assert st.message == "OpenCascade could not build this extrude (BRep_API: command not done)"
    assert any("Plate" in r.getMessage() and r.exc_info for r in caplog.records)


def test_missing_sketch_is_named():
    doc = plate_doc()
    doc.set_suppressed("sk_plate", True)
    res = doc.rebuild()
    assert status(res, "ex_plate").message == "Sketch 'Plate Sketch' is missing, suppressed or failed"
    doc.remove_feature("sk_plate")
    res = doc.rebuild()
    assert status(res, "ex_plate").message == "Sketch 'sk_plate' is missing, suppressed or failed"


def test_cut_without_a_body_is_a_feature_error():
    doc = plate_doc()
    doc.get_feature("ex_plate").operation = OperationType.CUT
    st = status(doc.rebuild(), "ex_plate")
    assert not st.success and st.message == "Cannot cut from non-existent body 'Main'"


# ----------------------------------------------------------------------------------------------------------------------
# JSON compatibility
# ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["pre3b_mounting_bracket", "pre3b_flanged_pulley"])
def test_pre3b_files_rebuild_to_the_same_shape(name):
    expected = json.loads((FIXTURES / "pre3b_expected.json").read_text(encoding="utf-8"))[name]
    doc = PartDocument.load_json(FIXTURES / f"{name}.cadproj.json")
    assert [f.to_dict()["type"] for f in doc.features] == expected["feature_types"]
    res = doc.rebuild()
    assert res.success, [s.message for s in res.feature_statuses]
    assert all(s.warning == "" for s in res.feature_statuses)
    m = res.metrics
    assert m.volume_mm3 == pytest.approx(expected["volume_mm3"], rel=1e-6)
    assert m.surface_area_mm2 == pytest.approx(expected["surface_area_mm2"], rel=1e-6)
    assert m.bbox_min_mm == pytest.approx(tuple(expected["bbox_min_mm"]), abs=1e-4)
    assert m.bbox_max_mm == pytest.approx(tuple(expected["bbox_max_mm"]), abs=1e-4)
    assert (m.face_count, m.edge_count) == (expected["face_count"], expected["edge_count"])

    # saving writes only new optional keys; the saved file loads and rebuilds the same
    again = PartDocument.from_dict(json.loads(json.dumps(doc.to_dict())))
    assert again.to_dict() == doc.to_dict()
    assert again.rebuild().metrics.volume_mm3 == pytest.approx(expected["volume_mm3"], rel=1e-6)


def test_new_fields_json_round_trip():
    plane = SketchPlane((0.0, 0.0, 5.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), "Face 1")
    ex = ExtrudeFeature(
        "ex",
        "Extrude",
        "sk",
        Length.from_mm(3.0),
        direction=ExtrudeDirection.SYMMETRIC,
        extent=ExtrudeExtent.UP_TO_FACE,
        up_to_face=FaceRef("ex_plate", "end_cap", plane),
        draft=Angle.from_degrees(2.5),
    )
    rv = RevolveFeature("rv", "Revolve", "sk", axis_ref="line_3", direction=ExtrudeDirection.REVERSE)
    sk = SketchFeature("sk", "Sketch", plane, Sketch(id="sk"), face_ref=FaceRef("ex_plate", "side", plane, "line_1"))
    doc = PartDocument(features=[sk, ex, rv])
    loaded = PartDocument.from_dict(json.loads(json.dumps(doc.to_dict())))
    lex, lrv, lsk = loaded.get_feature("ex"), loaded.get_feature("rv"), loaded.get_feature("sk")
    assert (lex.extent, lex.up_to_face, lex.direction) == (ex.extent, ex.up_to_face, ex.direction)
    assert lex.draft.degrees == pytest.approx(2.5)
    assert (lrv.axis_ref, lrv.direction) == ("line_3", ExtrudeDirection.REVERSE)
    assert lsk.face_ref == sk.face_ref


def test_feature_build_status_warning_defaults_to_empty():
    st = FeatureBuildStatus(feature_id="f", success=True, skipped=False, message="ok", elapsed_ms=0.0)
    assert st.warning == ""
    res = plate_doc().rebuild()
    assert all(s.warning == "" for s in res.feature_statuses)


# ----------------------------------------------------------------------------------------------------------------------
# Review fixes
# ----------------------------------------------------------------------------------------------------------------------


def test_cut_removing_the_whole_body_is_a_clear_failure():
    doc = plate_doc()
    sk = Sketch(id="sk_all", name="Everything")
    sk.add_rectangle(-5.0, -5.0, 50.0, 40.0)
    doc.add_feature(SketchFeature("sk_all", "Everything", SketchPlane.XY(-1.0), sk))
    doc.add_feature(ExtrudeFeature("cut_all", "Cut All", "sk_all", Length.from_mm(10.0), operation=OperationType.CUT))
    res = doc.rebuild()  # must not raise
    st = status(res, "cut_all")
    assert not st.success and "removes the whole body" in st.message
    # the cut failed, so the part is the plate as before it
    assert res.shape is not None and res.metrics.volume_mm3 == pytest.approx(40 * 30 * 5, rel=1e-6)


def test_empty_final_shape_gives_no_shape_and_no_metrics(monkeypatch):
    from OCP.TopoDS import TopoDS_Compound
    from OCP.BRep import BRep_Builder

    empty = TopoDS_Compound()
    BRep_Builder().MakeCompound(empty)
    monkeypatch.setattr(document_module, "extrude_profile", lambda *a, **k: empty)
    res = plate_doc().rebuild()  # must not raise ("Bnd_Box is void")
    assert res.shape is None and res.metrics is None and res.face_refs == {}
    assert not res.success


def test_parameter_value_error_passes_through_as_a_user_message(monkeypatch):
    # Merge note (lead): this test was written against the step-0 stub, where a negative distance reached the Phase 1
    # ``extrude_faces`` ValueError ("... must be positive ..."). The merged S1 ``extrude_profile`` checks the distance
    # itself and raises a FeatureError, so the plain-ValueError path is now driven explicitly with the same message.
    import cad_core.modeling.document as document_mod

    def _raise_value_error(*_args, **_kwargs):
        raise ValueError("Extrude distance must be positive, got -1.0")

    doc = plate_doc()
    monkeypatch.setattr(document_mod, "extrude_profile", _raise_value_error)
    st = status(doc.rebuild(), "ex_plate")
    assert not st.success and "must be positive" in st.message
    assert not st.message.startswith("OpenCascade")
    monkeypatch.undo()

    # the real path for the same input: S1's FeatureError, also shown as is
    doc.get_feature("ex_plate").distance = Length.from_mm(-1.0)
    st = status(doc.rebuild(), "ex_plate")
    assert not st.success and "greater than zero" in st.message
    assert not st.message.startswith("OpenCascade")


def test_unexpected_error_while_following_a_face_is_reported_plainly(monkeypatch):
    from cad_core.modeling import FaceMatcher

    doc = plate_doc()
    ref = top_face_ref(doc)
    sk = Sketch(id="sk_on_top", name="On Top")
    c = sk.add_point(20.0, 15.0, fixed=True)
    sk.add_circle(c, 3.0)
    doc.add_feature(SketchFeature("sk_on_top", "On Top", ref.fallback_plane, sk, face_ref=ref))

    def broken(self, fallback):
        raise RuntimeError("gp_Dir() - input vector has zero norm")

    monkeypatch.setattr(FaceMatcher, "resolve", broken)
    st = status(doc.rebuild(), "sk_on_top")
    assert not st.success
    assert st.message == "Could not follow its face (gp_Dir() - input vector has zero norm)"


def test_up_to_face_status_has_no_distance(captured_up_to):
    doc = plate_doc()
    ref = top_face_ref(doc)
    add_post(doc, extent=ExtrudeExtent.UP_TO_FACE, up_to_face=ref)
    st = status(doc.rebuild(), "ex_post")
    assert st.success and st.message == "Extruded up to face (add)"

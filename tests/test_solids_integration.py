"""Phase 3B integration tests (cross-slice): backward compatibility, export, and end-to-end solid features."""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path

import pytest

from cad_core import tessellate_shape
from cad_core.modeling.document import PartDocument
from cad_core.modeling.feature_edit import SolidFeatureSession
from cad_core.modeling.features import (
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    OperationType,
    SketchFeature,
)
from cad_core.modeling.operations import get_indexed_faces, inspect_face
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import FaceRef
from cad_core.sketch.solver import Sketch
from cad_core.units import Length
from print_export import export_stl, validate_mesh

FIXTURES = Path(__file__).parent / "fixtures"
PRE3B = ("pre3b_mounting_bracket", "pre3b_flanged_pulley")


def _expected() -> dict:
    return json.loads((FIXTURES / "pre3b_expected.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("stem", PRE3B)
def test_pre3b_project_loads_and_rebuilds_the_same_shape(stem):
    """A .cadproj.json saved before Phase 3B (commit 1883db6) loads and rebuilds to the same solid."""
    exp = _expected()[stem]
    doc = PartDocument.load_json(FIXTURES / f"{stem}.cadproj.json")
    assert [f.to_dict()["type"] for f in doc.features] == exp["feature_types"]
    result = doc.rebuild()
    assert result.success, [s.message for s in result.feature_statuses if not s.success]
    assert all(not getattr(s, "warning", "") for s in result.feature_statuses)
    m = result.metrics
    assert m is not None and m.is_valid
    assert m.volume_mm3 == pytest.approx(exp["volume_mm3"], rel=1e-9)
    assert m.surface_area_mm2 == pytest.approx(exp["surface_area_mm2"], rel=1e-9)
    assert m.bbox_min_mm == pytest.approx(tuple(exp["bbox_min_mm"]), abs=1e-6)
    assert m.bbox_max_mm == pytest.approx(tuple(exp["bbox_max_mm"]), abs=1e-6)
    assert (m.face_count, m.edge_count) == (exp["face_count"], exp["edge_count"])


@pytest.mark.parametrize("stem", PRE3B)
def test_pre3b_project_keeps_its_old_keys_on_resave(stem, tmp_path):
    """Re-saving an old file only adds the new optional 3B keys; every old key keeps its value."""
    raw = json.loads((FIXTURES / f"{stem}.cadproj.json").read_text(encoding="utf-8"))
    doc = PartDocument.from_dict(raw)
    doc.rebuild()
    saved = json.loads(doc.save_json(tmp_path / "resaved.cadproj.json").read_text(encoding="utf-8"))
    assert saved["schema"] == raw["schema"]
    for old, new in zip(raw["features"], saved["features"], strict=True):
        for key, value in old.items():
            assert new[key] == value, (old["id"], key)
    again = PartDocument.from_dict(saved).rebuild()
    assert again.metrics.volume_mm3 == pytest.approx(_expected()[stem]["volume_mm3"], rel=1e-9)


def _assert_valid_stl(shape, path: Path) -> None:
    res = export_stl(shape, path, binary=True, object_name="Part")
    assert res.validation is not None and res.validation.is_print_ready
    raw = path.read_bytes()
    (tri_count,) = struct.unpack("<I", raw[80:84])
    assert tri_count == res.validation.triangle_count > 0
    assert len(raw) == 84 + 50 * tri_count
    _, print_mesh = tessellate_shape(shape)
    assert validate_mesh(print_mesh).is_print_ready


def test_pre3b_extrude_revolve_part_exports_valid_stl(tmp_path):
    """The pre-3B flanged pulley (revolve + extrude + chamfer) still exports a watertight STL."""
    doc = PartDocument.load_json(FIXTURES / "pre3b_flanged_pulley.cadproj.json")
    result = doc.rebuild()
    assert result.success
    _assert_valid_stl(result.shape, tmp_path / "pulley.stl")


# ----------------------------------------------------------------------------------------------------------------------
# End to end across the three 3B slices: solid ops (S1) + face references / rebuild (S2) + feature sessions / UI (S3)
# ----------------------------------------------------------------------------------------------------------------------

R_POST = 3.0


def _plate_doc(distance: float = 5.0) -> PartDocument:
    """40 x 30 plate on XY extruded ``distance`` (feature ``ex_plate``, body "Main")."""
    sk = Sketch(id="sk_plate", name="Plate Sketch")
    sk.add_rectangle(0.0, 0.0, 40.0, 30.0)
    doc = PartDocument(name="Plate")
    doc.add_feature(SketchFeature("sk_plate", "Plate Sketch", SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("ex_plate", "Plate", "sk_plate", Length.from_mm(distance),
                                   operation=OperationType.NEW_BODY))
    return doc


def _top_face_ref(doc: PartDocument) -> FaceRef:
    """The linked reference of the plate's top face, as Sketch on Face / Pick Face get it from the build."""
    build = doc.rebuild()
    assert build.success
    shape = build.shape
    hits = [i for i in range(len(get_indexed_faces(shape)))
            if (info := inspect_face(shape, i)).surface_type == "Plane" and info.normal is not None
            and info.normal[2] > 0.999]
    assert len(hits) == 1
    ref = build.face_ref(hits[0])
    assert ref is not None and (ref.feature_id, ref.role) == ("ex_plate", "end_cap")
    return ref


def _add_circle_sketch(doc: PartDocument, sid: str, plane: SketchPlane, center_world, *, face_ref=None) -> None:
    u, v = plane.to_local([center_world])[0]
    sk = Sketch(id=sid, name=sid)
    c = sk.add_point(float(u), float(v), fixed=True)
    sk.add_circle(c, R_POST)
    doc.add_feature(SketchFeature(sid, sid, plane, sk, face_ref=face_ref))


def _commit(doc: PartDocument, session: SolidFeatureSession, **fields) -> str:
    res = session.update(**fields)
    assert res.ok, res.message
    assert not res.downstream_failures and not res.downstream_warnings, res.message
    fid, _label = session.commit(doc)
    return fid


def _volume(doc: PartDocument) -> float:
    build = doc.rebuild()
    assert build.success, [s.message for s in build.feature_statuses if not s.success]
    assert all(not s.warning for s in build.feature_statuses), [s.warning for s in build.feature_statuses]
    assert build.metrics.is_valid
    return build.metrics.volume_mm3


def _frustum(r1: float, r2: float, h: float) -> float:
    return math.pi * h / 3.0 * (r1 * r1 + r1 * r2 + r2 * r2)


def test_drafted_boss_on_a_linked_face_follows_the_plate_edited_through_a_session():
    doc = _plate_doc(5.0)
    ref = _top_face_ref(doc)
    _add_circle_sketch(doc, "sk_boss", ref.fallback_plane, (20.0, 15.0, 5.0), face_ref=ref)
    _commit(doc, SolidFeatureSession(doc, "extrude", sketch_id="sk_boss"), distance=4.0, draft=5.0)
    r2 = R_POST - 4.0 * math.tan(math.radians(5.0))
    assert _volume(doc) == pytest.approx(6000.0 + _frustum(R_POST, r2, 4.0), rel=1e-6)

    _commit(doc, SolidFeatureSession(doc, "extrude", feature_id="ex_plate"), distance=8.0)
    assert _volume(doc) == pytest.approx(9600.0 + _frustum(R_POST, r2, 4.0), rel=1e-6)
    assert doc.get_feature("sk_boss").plane.origin_mm[2] == pytest.approx(8.0)
    assert doc.last_build.metrics.bbox_max_mm[2] == pytest.approx(12.0, abs=1e-3)

    # flip the plate: its end cap now faces -Z at z=-8 and the boss hangs below, outside the plate
    _commit(doc, SolidFeatureSession(doc, "extrude", feature_id="ex_plate"), direction="reverse")
    assert _volume(doc) == pytest.approx(9600.0 + _frustum(R_POST, r2, 4.0), rel=1e-6)
    assert doc.last_build.metrics.bbox_min_mm[2] == pytest.approx(-12.0, abs=1e-3)


def test_through_all_cut_from_a_face_sketch_defaults_into_the_body_and_stays_through():
    doc = _plate_doc(5.0)
    ref = _top_face_ref(doc)
    _add_circle_sketch(doc, "sk_hole", ref.fallback_plane, (10.0, 10.0, 5.0), face_ref=ref)
    session = SolidFeatureSession(doc, "extrude", sketch_id="sk_hole")
    session.set_fields(operation="cut", extent="through_all")
    assert session.feature.direction == ExtrudeDirection.REVERSE  # a cut from a face goes into the body
    _commit(doc, session)
    assert _volume(doc) == pytest.approx(6000.0 - math.pi * R_POST**2 * 5.0, rel=1e-6)

    _commit(doc, SolidFeatureSession(doc, "extrude", feature_id="ex_plate"), distance=12.0)
    assert _volume(doc) == pytest.approx(14400.0 - math.pi * R_POST**2 * 12.0, rel=1e-6)


def test_up_to_face_post_follows_the_face_it_was_extruded_to():
    doc = _plate_doc(5.0)
    ref = _top_face_ref(doc)
    plane = SketchPlane.XY(20.0)
    _add_circle_sketch(doc, "sk_post", plane, (20.0, 15.0, 20.0))
    session = SolidFeatureSession(doc, "extrude", sketch_id="sk_post")
    _commit(doc, session, extent="up_to_face", up_to_face=ref)  # the side is automatic (down to the plate)
    post = doc.get_feature(session.feature_id)
    assert post.extent == ExtrudeExtent.UP_TO_FACE
    assert _volume(doc) == pytest.approx(6000.0 + math.pi * R_POST**2 * 15.0, rel=1e-6)

    doc.get_feature("ex_plate").distance = Length.from_mm(8.0)
    assert _volume(doc) == pytest.approx(9600.0 + math.pi * R_POST**2 * 12.0, rel=1e-6)
    assert doc.last_build.metrics.bbox_max_mm[2] == pytest.approx(20.0, abs=1e-3)


def test_partial_revolve_around_a_sketch_line_edited_through_a_session():
    """A 10 x 10 square on XZ, 10..20 mm from a fixed construction line on the sketch's Y axis."""
    sk = Sketch(id="sk_rev", name="Revolve Sketch")
    sk.add_rectangle(10.0, 0.0, 10.0, 10.0)
    a = sk.add_point(0.0, -5.0, fixed=True)
    b = sk.add_point(0.0, 25.0, fixed=True)
    sk.add_line(a, b, construction=True, entity_id="axis")
    doc = PartDocument(name="Ring")
    doc.add_feature(SketchFeature("sk_rev", "Revolve Sketch", SketchPlane.XZ(), sk))

    session = SolidFeatureSession(doc, "revolve", sketch_id="sk_rev")
    choice = next(c for c in session.axis_choices() if c.axis_ref == "axis")
    fid = _commit(doc, session, axis=choice, angle=90.0, direction="symmetric")
    rev = doc.get_feature(fid)
    assert rev.axis_ref == "axis" and rev.direction == ExtrudeDirection.SYMMETRIC
    # Pappus: area 100 at radius 15, a quarter turn; symmetric = 45 deg each side of the sketch plane (y = 0)
    assert _volume(doc) == pytest.approx(100.0 * 15.0 * math.pi / 2.0, rel=1e-6)
    bmin, bmax = doc.last_build.metrics.bbox_min_mm, doc.last_build.metrics.bbox_max_mm
    assert bmin[1] == pytest.approx(-bmax[1], abs=1e-3) and bmax[1] > 1.0

    _commit(doc, SolidFeatureSession(doc, "revolve", feature_id=fid), angle=180.0)
    assert _volume(doc) == pytest.approx(100.0 * 15.0 * math.pi, rel=1e-6)

    # the axis follows its line: move it 5 mm away from the square -> radius 20
    for pid in (a.id, b.id):
        doc.get_feature("sk_rev").sketch.points[pid].x = -5.0
    assert _volume(doc) == pytest.approx(100.0 * 20.0 * math.pi, rel=1e-6)


def test_extrude_revolve_part_built_with_3b_modes_exports_valid_stl(tmp_path):
    """A part using the new modes (symmetric partial revolve, drafted boss on a linked face, through-all cut)."""
    doc = _plate_doc(6.0)
    ref = _top_face_ref(doc)
    _add_circle_sketch(doc, "sk_boss", ref.fallback_plane, (30.0, 15.0, 6.0), face_ref=ref)
    _commit(doc, SolidFeatureSession(doc, "extrude", sketch_id="sk_boss"), distance=5.0, draft=3.0)
    _add_circle_sketch(doc, "sk_hole", ref.fallback_plane, (8.0, 8.0, 6.0), face_ref=ref)
    _commit(doc, SolidFeatureSession(doc, "extrude", sketch_id="sk_hole"), operation="cut", extent="through_all")
    sk = Sketch(id="sk_rev", name="Revolve Sketch")
    sk.add_rectangle(4.0, 0.0, 4.0, 10.0)
    doc.add_feature(SketchFeature("sk_rev", "Revolve Sketch", SketchPlane.XY(6.0), sk))
    session = SolidFeatureSession(doc, "revolve", sketch_id="sk_rev")
    y_axis = next(c for c in session.axis_choices() if c.axis_ref is None and c.dir_2d == (0.0, 1.0))
    _commit(doc, session, axis=y_axis, angle=120.0, direction="symmetric")
    result = doc.rebuild()
    assert result.success and result.metrics.is_valid
    _assert_valid_stl(result.shape, tmp_path / "part_3b.stl")


# ----------------------------------------------------------------------------------------------------------------------
# The same through the window (offscreen): panel -> OK -> one undo step; editing the plate keeps the cut through
# ----------------------------------------------------------------------------------------------------------------------


def test_window_cut_through_all_from_face_sketch_then_edit_plate_with_undo_redo():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from ui_desktop.app import create_application
    from ui_desktop.main_window import CadMainWindow

    doc = _plate_doc(5.0)
    ref = _top_face_ref(doc)
    _add_circle_sketch(doc, "sk_hole", ref.fallback_plane, (10.0, 10.0, 5.0), face_ref=ref)
    create_application([])
    win = CadMainWindow(init_vtk=False)
    try:
        win.load_document(doc)
        assert win.start_solid_feature("extrude", "sk_hole")
        p = win.feature_panel
        p.cmb_operation.setCurrentIndex(p.cmb_operation.findData("cut"))
        p.cmb_extent.setCurrentIndex(p.cmb_extent.findData("through_all"))
        fid = win.commit_solid_feature()
        assert fid is not None and win.sketch_state == "idle"
        vol_cut = 6000.0 - math.pi * R_POST**2 * 5.0
        assert win.document.last_build.metrics.volume_mm3 == pytest.approx(vol_cut, rel=1e-6)

        assert win.edit_solid_feature("ex_plate")
        win.feature_panel.spin_distance.setValue(9.0)
        assert win.commit_solid_feature() == "ex_plate"
        vol_thick = 10800.0 - math.pi * R_POST**2 * 9.0
        assert win.document.last_build.metrics.volume_mm3 == pytest.approx(vol_thick, rel=1e-6)
        assert win.document.get_feature("sk_hole").plane.origin_mm[2] == pytest.approx(9.0)

        assert win.undo()  # Edit Plate
        assert win.document.last_build.metrics.volume_mm3 == pytest.approx(vol_cut, rel=1e-6)
        assert win.undo()  # Add Extrude (the cut)
        assert win.document.get_feature(fid) is None
        assert win.document.last_build.metrics.volume_mm3 == pytest.approx(6000.0, rel=1e-6)
        assert win.redo() and win.redo()
        assert win.document.last_build.metrics.volume_mm3 == pytest.approx(vol_thick, rel=1e-6)
    finally:
        win.close()

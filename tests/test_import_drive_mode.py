"""Hand-test feedback item 12: "Dimensions drive geometry" import (IMG_5991 = tests/fixtures/sample_hand_sketch.jpg)."""

import dataclasses
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from cad_core import PartDocument
from cad_core import tessellate_shape
from print_export import validate_mesh
from cad_core.sketch.editor import SketchEditSession
from cad_core.sketch.entities import SketchCircle, SketchLine
from cad_core.units import Length
from sketch_ingest import SketchIngestPipeline, VectorizationConfig, ingest_to_part_document
from sketch_ingest.pipeline import SketchToCadBinder
from test_sketch_ingest import _bind_80x50_and_10mm_holes
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.sketch_import_dialog import SketchImportDialog

SAMPLE = Path(__file__).resolve().parent / "fixtures" / "sample_hand_sketch.jpg"  # IMG_5991


@pytest.fixture(scope="module")
def img_5991():
    res = SketchIngestPipeline().run(SAMPLE, config=VectorizationConfig(tesseract_cmd="__skip__"))
    assert len(res.lines) == 4 and len(res.circles) == 4
    return res


def _bound(res, width: float = 80.0, height: float = 50.0):
    res = dataclasses.replace(res)
    _bind_80x50_and_10mm_holes(res)
    res.callouts[0] = dataclasses.replace(res.callouts[0], value=width)
    res.callouts[1] = dataclasses.replace(res.callouts[1], value=height)
    return res


def _outline_box(sk):
    pts = [sk.points[p] for e in sk.entities.values() if isinstance(e, SketchLine) for p in (e.start_id, e.end_id)]
    return min(p.x for p in pts), min(p.y for p in pts), max(p.x for p in pts), max(p.y for p in pts)


def _check_plate(doc: PartDocument, width: float, height: float, *, at_origin: bool = True) -> None:
    build = doc.rebuild()
    assert build.success and build.shape is not None and build.metrics.is_valid
    bmin, bmax = build.metrics.bbox_min_mm, build.metrics.bbox_max_mm
    assert bmax[0] - bmin[0] == pytest.approx(width, abs=0.01)
    assert bmax[1] - bmin[1] == pytest.approx(height, abs=0.01)
    if at_origin:  # drive mode moves the solved sketch to (0, 0)
        assert bmin[0] == pytest.approx(0.0, abs=0.01) and bmin[1] == pytest.approx(0.0, abs=0.01)
    sk = doc.features[0].sketch
    x0, y0, x1, y1 = _outline_box(sk)
    holes = [e for e in sk.entities.values() if isinstance(e, SketchCircle)]
    assert len(holes) == 4
    for h in holes:
        c = sk.points[h.center_id]
        assert 2.0 * h.radius == pytest.approx(10.0, abs=0.01)
        assert x0 < c.x - h.radius and c.x + h.radius < x1, "hole crosses a side wall"
        assert y0 < c.y - h.radius and c.y + h.radius < y1, "hole crosses the top / bottom wall"
    _, pm = tessellate_shape(build.shape)
    assert validate_mesh(pm).is_print_ready


def test_img_5991_drive_mode_gives_an_exact_80x50_plate_with_four_10mm_holes(img_5991):
    doc = ingest_to_part_document(_bound(img_5991), extrude_depth=Length.from_mm(5.0), mode="drive")
    _check_plate(doc, 80.0, 50.0)
    sk = doc.features[0].sketch
    names = {c.name for c in sk.constraints if getattr(c, "name", None)}
    assert {"width", "height", "hole_1_dia", "hole_2_dia", "hole_3_dia", "hole_4_dia"} <= names
    kinds = {type(c).__name__ for c in sk.constraints}
    assert {"HorizontalConstraint", "VerticalConstraint"} <= kinds  # auto H / V on the edges


@pytest.mark.parametrize("width, height", [(50.0, 80.0), (200.0, 30.0), (30.0, 120.0)])
def test_drive_mode_ignores_the_drawing_proportions(img_5991, width, height):
    doc = ingest_to_part_document(_bound(img_5991, width, height), extrude_depth=Length.from_mm(5.0), mode="drive")
    _check_plate(doc, width, height)


def test_proportional_mode_is_kept(img_5991):
    doc = ingest_to_part_document(_bound(img_5991), extrude_depth=Length.from_mm(5.0), mode="proportional")
    _check_plate(doc, 80.0, 50.0, at_origin=False)
    with pytest.raises(ValueError):
        SketchToCadBinder().bind(_bound(img_5991), mode="stretch")


def test_drive_mode_sketch_stays_editable_in_the_sketcher(img_5991):
    doc = ingest_to_part_document(_bound(img_5991), extrude_depth=Length.from_mm(5.0), mode="drive")
    feat = doc.features[0]
    session = SketchEditSession(feat.plane, feat.sketch, feature_id=feat.id, name=feat.name)
    assert session.set_dimension_value("width", 100.0).ok
    x0, _, x1, _ = _outline_box(session.sketch)
    assert x1 - x0 == pytest.approx(100.0, abs=0.01)
    assert session.set_dimension_value("hole_1_dia", 8.0).ok


def test_dialog_defaults_to_drive_and_edit_in_sketch_mode_opens_the_sketcher(img_5991):
    create_application([])
    dlg = SketchImportDialog()
    assert dlg.radio_drive.isChecked() and dlg.import_mode == "drive"
    dlg.radio_proportional.setChecked(True)
    assert dlg.import_mode == "proportional"
    dlg.radio_drive.setChecked(True)
    dlg.ingest_result = _bound(img_5991)
    dlg._populate_dimension_table()
    dlg._redraw_preview()
    dlg._reset_history()
    dlg._set_generate_enabled(True)
    assert dlg._btn_edit_sketch.isEnabled()
    dlg._spin_depth.setValue(20.0)  # the thickness is typed, it no longer starts at 10 mm
    dlg._on_edit_in_sketch_mode()
    assert dlg.wait_for_idle(timeout_ms=20000)
    doc = dlg.generated_document
    assert doc is not None and dlg.open_in_sketch_mode
    _check_plate(doc, 80.0, 50.0)
    dlg.close()

    win = CadMainWindow(init_vtk=False)
    win.accept_imported_document(doc, edit_sketch=True)
    assert win.sketch_state == "editing"
    assert win.sketch_session.feature_id == "sk_imported"
    names = {c.name for c in win.sketch_session.dimensions()}
    assert {"width", "height"} <= names
    assert win.cancel_sketch(confirm=False)
    win.accept_imported_document(doc)  # plain Generate: no sketch mode
    assert win.sketch_state == "idle"
    win.close()

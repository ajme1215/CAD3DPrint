"""Offscreen Qt6 UI smoke tests and zero-AI dependency audit."""

import os
from importlib.metadata import distributions
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication

from cad_core import Length, Unit, create_mounting_bracket_document
from ui_desktop.app import create_application
from ui_desktop.feature_tree import FeatureTreeWidget
from ui_desktop.inspector import PropertyInspectorWidget
from ui_desktop.main_window import CadMainWindow
from ui_desktop.sketch_import_dialog import SketchImportDialog


def test_zero_ai_dependencies_installed():
    banned_substrings = (
        "torch",
        "tensorflow",
        "keras",
        "onnx",
        "openai",
        "anthropic",
        "transformers",
        "langchain",
        "llama",
        "scikit-learn",
        "sklearn",
        "xgboost",
        "lightgbm",
        "jax",
        "diffusers",
    )
    installed = {d.metadata["Name"].lower() for d in distributions() if d.metadata["Name"]}
    for pkg in installed:
        for banned in banned_substrings:
            assert banned not in pkg, f"Forbidden AI/ML package detected in environment: {pkg}"

    pyproject_text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8").lower()
    for banned in banned_substrings:
        assert banned not in pyproject_text, f"Forbidden AI/ML dependency in pyproject.toml: {banned}"


def test_ui_widgets_and_main_window_smoke():
    app = create_application([])
    assert isinstance(app, QApplication)

    doc = create_mounting_bracket_document()
    build = doc.rebuild()
    assert build.success

    tree = FeatureTreeWidget()
    tree.refresh(doc, build)
    assert tree.tree.topLevelItemCount() == 1

    inspector = PropertyInspectorWidget()
    inspector.set_feature(doc, doc.get_feature("sk_base"))
    inspector.set_document_units(doc.units)

    # Full MainWindow smoke test with init_vtk=False (no GL context required in headless CI)
    win = CadMainWindow(init_vtk=False)
    assert win.document.name == "Mounting Bracket"
    assert win._last_print_mesh is not None

    # Switch unit to inches via toolbar combo
    idx_in = win._cmb_units.findData(Unit.INCH.value)
    assert idx_in >= 0
    win._cmb_units.setCurrentIndex(idx_in)
    assert win.document.units.display_unit == Unit.INCH
    assert "in" in win._status_label.text()

    # Switch back to mm and verify parametric edit rebuild
    idx_mm = win._cmb_units.findData(Unit.MM.value)
    win._cmb_units.setCurrentIndex(idx_mm)
    win.document.update_sketch_dimension("sk_base", "base_width", Length.from_mm(88.0))
    win.rebuild_document()
    assert win._last_build is not None
    assert win._last_build.metrics.bbox_max_mm[0] == pytest.approx(88.0, abs=1e-2)

    win.close()


def test_sketch_import_dialog_smoke(tmp_path):
    app = create_application([])
    assert isinstance(app, QApplication)

    img = np.full((500, 650, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (150, 130), (470, 350), (20, 20, 20), 4)
    cv2.putText(img, "75 mm", (265, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
    p = tmp_path / "ui_sketch.png"
    cv2.imwrite(str(p), img)

    dlg = SketchImportDialog(initial_image_path=p)
    assert dlg.wait_for_idle(timeout_ms=10000)
    assert dlg.ingest_result is not None
    assert len(dlg.ingest_result.lines) == 4
    assert dlg._dim_table.rowCount() >= 1

    # Verify interactive canvas primitive selection and manual assignment
    first_lid = dlg.ingest_result.lines[0].id
    dlg.select_primitive(first_lid)
    assert dlg._selected_primitive_id == first_lid
    assert dlg._btn_assign_dim.isEnabled()

    last_lid = dlg.ingest_result.lines[-1].id
    dlg.select_primitive(last_lid)
    dlg._assign_dimension_to_selected()
    sel_row = dlg._dim_table.currentRow()
    assert sel_row >= 0
    assert dlg._dim_table.cellWidget(sel_row, 5).currentText() == last_lid

    # Edit first dimension value in the review table and generate 3D PartDocument off-thread
    dlg._dim_table.item(0, 2).setText("90.0")
    dlg._spin_depth.setValue(12.0)
    dlg._on_generate_3d()
    assert dlg.wait_for_idle(timeout_ms=10000)
    assert dlg.generated_document is not None

    win = CadMainWindow(init_vtk=False)
    win.load_document(dlg.generated_document)
    assert win._last_build is not None and win._last_build.success
    assert win._last_build.metrics.bbox_max_mm[2] == pytest.approx(12.0, abs=1e-2)
    win.close()


def test_sketch_import_dialog_forgiving_canvas_picking_and_assignment(tmp_path):
    app = create_application([])
    assert isinstance(app, QApplication)

    # Clean plate with 1 circular hole and NO text (0 pre-existing OCR rows)
    img = np.full((520, 680, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (120, 100), (560, 420), (15, 15, 15), 5)
    cv2.circle(img, (260, 260), 32, (15, 15, 15), 4)
    p = tmp_path / "no_text_plate.png"
    cv2.imwrite(str(p), img)

    dlg = SketchImportDialog(initial_image_path=p)
    assert dlg.wait_for_idle(timeout_ms=10000)
    assert dlg.ingest_result is not None
    assert len(dlg.ingest_result.circles) == 1
    assert dlg._dim_table.rowCount() == 0

    dlg.show()
    dlg.resize(1240, 780)
    QApplication.processEvents()
    dlg._fit_view()
    QApplication.processEvents()

    # Verify ~14 screen px forgiving hit-testing around the circle rim and line edge
    circ = dlg.ingest_result.circles[0]
    s = max(dlg.ingest_result.mm_per_px, 1e-6)
    cx_s = circ.center_mm[0] / s
    cy_s = dlg.ingest_result.image_height_px - (circ.center_mm[1] / s)
    r_s = circ.radius_mm / s
    vp_rim = dlg._view.mapFromScene(cx_s + r_s, cy_s)
    vp_near_circ = QPoint(vp_rim.x() + 10, vp_rim.y())
    assert dlg._view.pick_primitive_at_view_pos(vp_near_circ, tolerance_px=14.0) == circ.id

    ln = dlg.ingest_result.lines[0]
    lx0 = ln.start_mm[0] / s
    ly0 = dlg.ingest_result.image_height_px - (ln.start_mm[1] / s)
    lx1 = ln.end_mm[0] / s
    ly1 = dlg.ingest_result.image_height_px - (ln.end_mm[1] / s)
    vp_line_mid = dlg._view.mapFromScene(0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1))
    # Nudge perpendicular to edge by 8 screen px (inside 14 px tolerance)
    dx_l, dy_l = lx1 - lx0, ly1 - ly0
    nx, ny = (-8, 0) if abs(dy_l) > abs(dx_l) else (0, -8)
    assert dlg._view.pick_primitive_at_view_pos(QPoint(vp_line_mid.x() + nx, vp_line_mid.y() + ny), tolerance_px=14.0) == ln.id

    # Far outside any primitive returns None
    assert dlg._view.pick_primitive_at_view_pos(dlg._view.mapFromScene(-250.0, -250.0), tolerance_px=14.0) is None

    # Hover halo & selection halo rendering
    dlg._on_primitive_hovered(circ.id)
    assert len(dlg._hover_halo_items) > 0

    # Assign diameter directly to selected circle without pre-existing OCR row
    dlg.select_primitive(circ.id)
    assert len(dlg._selection_halo_items) > 0
    dlg._spin_sel_dim.setValue(12.5)
    dlg._assign_dimension_to_selected()
    assert dlg._dim_table.rowCount() == 1
    assert dlg._dim_table.item(0, 2).text() == "12.500"
    assert dlg._dim_table.cellWidget(0, 4).currentText() == "diameter"
    assert dlg._dim_table.cellWidget(0, 5).currentText() == circ.id

    # Assign length to a line and rebuild 3D solid
    dlg.select_primitive(ln.id)
    dlg._spin_sel_dim.setValue(85.0)
    dlg._assign_dimension_to_selected()
    assert dlg._dim_table.rowCount() == 2

    dlg._on_generate_3d()
    assert dlg.wait_for_idle(timeout_ms=10000)
    assert dlg.generated_document is not None
    assert dlg.generated_document.last_build is not None
    assert dlg.generated_document.last_build.success
    dlg.close()


def test_sketch_import_dialog_multiselect_holes_and_scaled_3d_build(tmp_path):
    app = create_application([])
    assert isinstance(app, QApplication)

    img = np.full((540, 760, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (120, 100), (640, 440), (15, 15, 15), 5)
    for cx, cy in [(200, 180), (560, 180), (200, 360), (560, 360)]:
        cv2.circle(img, (cx, cy), 22, (15, 15, 15), 4)
    p = tmp_path / "four_hole_plate.png"
    cv2.imwrite(str(p), img)

    dlg = SketchImportDialog(initial_image_path=p)
    assert dlg.wait_for_idle(timeout_ms=10000)
    assert dlg.ingest_result is not None
    assert len(dlg.ingest_result.lines) == 4
    assert len(dlg.ingest_result.circles) == 4
    assert dlg._btn_select_holes.isEnabled()

    # Batch-select all 4 holes via button and assign 10.0 mm diameter in one action
    dlg.select_all_holes()
    assert len(dlg._selected_primitive_ids) == 4
    dlg._spin_sel_dim.setValue(10.0)
    dlg._assign_dimension_to_selected()
    assert dlg._dim_table.rowCount() == 4

    # Assign 80 mm width, 50 mm height, and 20 mm depth, then rebuild scaled 3D solid
    horiz = max(dlg.ingest_result.lines, key=lambda l: abs(l.end_mm[0] - l.start_mm[0]))
    vert = max(dlg.ingest_result.lines, key=lambda l: abs(l.end_mm[1] - l.start_mm[1]))
    dlg.select_primitive(horiz.id)
    dlg._spin_sel_dim.setValue(80.0)
    dlg._assign_dimension_to_selected()
    dlg.select_primitive(vert.id)
    dlg._spin_sel_dim.setValue(50.0)
    dlg._assign_dimension_to_selected()
    dlg._spin_depth.setValue(20.0)

    dlg._on_generate_3d()
    assert dlg.wait_for_idle(timeout_ms=10000)
    assert dlg.generated_document is not None
    build = dlg.generated_document.last_build
    assert build is not None and build.success and build.metrics is not None
    assert build.metrics.is_valid
    bmin, bmax = build.metrics.bbox_min_mm, build.metrics.bbox_max_mm
    assert (bmax[0] - bmin[0]) == pytest.approx(80.0, abs=0.15)
    assert (bmax[1] - bmin[1]) == pytest.approx(50.0, abs=0.15)
    assert (bmax[2] - bmin[2]) == pytest.approx(20.0, abs=0.15)
    dlg.close()


def test_sketch_import_dialog_drag_box_select_and_shape_conversions(tmp_path):
    app = create_application([])
    assert isinstance(app, QApplication)

    # Outer plate + 2 inner cutouts: an oval/broken circle candidate & a slot-shaped box
    img = np.full((560, 820, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (90, 90), (730, 470), (15, 15, 15), 5)
    # Left cutout (drawn as slightly oval polygon / circle candidate)
    cv2.ellipse(img, (220, 280), (26, 20), 15, 0, 360, (15, 15, 15), 4)
    # Right cutout (horizontal rectangular slot candidate)
    cv2.rectangle(img, (430, 250), (630, 310), (15, 15, 15), 4)
    p = tmp_path / "drag_convert_plate.png"
    cv2.imwrite(str(p), img)

    dlg = SketchImportDialog(initial_image_path=p)
    assert dlg.wait_for_idle(timeout_ms=10000)
    assert dlg.ingest_result is not None
    assert len(dlg.ingest_result.lines) >= 8

    dlg.show()
    dlg.resize(1240, 780)
    QApplication.processEvents()
    dlg._fit_view()
    QApplication.processEvents()

    res = dlg.ingest_result
    s = max(res.mm_per_px, 1e-6)
    h_px = float(res.image_height_px)

    def _to_view(x_px: float, y_px: float) -> QPoint:
        return dlg._view.mapFromScene(x_px, y_px)

    # 1. Drag-box select over the right cutout lines (x=415..645, y=235..325 in image px)
    from PySide6.QtCore import QRect

    vr_slot = QRect(_to_view(415.0, 235.0), _to_view(645.0, 325.0))
    slot_hits = dlg._view.pick_primitives_in_view_rect(vr_slot)
    assert len(slot_hits) == 4
    dlg._on_box_selected(slot_hits, False)
    assert set(dlg._selected_primitive_ids) == set(slot_hits)
    assert dlg._btn_conv_slot.isEnabled()

    # Convert selected box lines -> clean obround Slot (2 lines + 2 arcs)
    new_slot_ids = dlg.convert_selection_to("slot")
    assert len(new_slot_ids) == 4
    assert len(res.arcs) == 2
    assert "Arcs: 2" in dlg._lbl_summary.text()

    # 2. Test Shift+Drag additive selection on circle + outer edge
    if res.circles:
        c0 = res.circles[0]
        cx_s = c0.center_mm[0] / s
        cy_s = h_px - (c0.center_mm[1] / s)
        r_s = c0.radius_mm / s
        vr_circ = QRect(_to_view(cx_s - r_s - 8, cy_s - r_s - 8), _to_view(cx_s + r_s + 8, cy_s + r_s + 8))
        c_hits = dlg._view.pick_primitives_in_view_rect(vr_circ)
        assert c0.id in c_hits
        dlg._on_box_selected(c_hits, False)
        dlg._on_box_selected([new_slot_ids[0]], True)
        assert c0.id in dlg._selected_primitive_ids and new_slot_ids[0] in dlg._selected_primitive_ids

        # Re-select left hole alone, convert to clean Circle, verify target combo + Select All Holes update
        dlg.select_primitives([c0.id])
        conv_c = dlg.convert_selection_to("circle", diameter_mm=12.0)
        assert len(conv_c) == 1 and res.circles[-1].radius_mm == pytest.approx(6.0, abs=1e-3)
        assert dlg._btn_select_holes.isEnabled()

    # Generate valid 3D model from the converted plate + slot + circle
    dlg._on_generate_3d()
    assert dlg.wait_for_idle(timeout_ms=10000)
    assert dlg.generated_document is not None
    build = dlg.generated_document.last_build
    assert build is not None and build.success and build.metrics is not None and build.metrics.is_valid
    dlg.close()

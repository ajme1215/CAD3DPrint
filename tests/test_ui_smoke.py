"""Offscreen Qt6 UI smoke tests and the no-cloud-AI audit."""

import ast
import dataclasses
import math
import os
from importlib.metadata import distributions
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cad_core import Length, Unit, create_mounting_bracket_document
from ui_desktop.app import create_application
from ui_desktop.feature_tree import FeatureTreeWidget
from ui_desktop.inspector import PropertyInspectorWidget
from ui_desktop.main_window import CadMainWindow
from ui_desktop.sketch_import_dialog import SketchImportDialog


# AI may run on the user's computer only: these packages exist to call a hosted AI service.
CLOUD_AI_PACKAGES = (
    "openai",
    "anthropic",
    "google-generativeai",
    "google-genai",
    "google-cloud-vision",
    "google-cloud-aiplatform",
    "azure-ai",
    "azure-cognitiveservices",
    "cohere",
    "mistralai",
    "groq",
    "replicate",
    "together",
    "litellm",
    "langchain",
    "boto3",
)


def test_no_cloud_ai_packages_or_imports():
    """Local AI is allowed program-wide; nothing may be able to send drawings or parts to a cloud AI."""
    root = Path(__file__).resolve().parent.parent
    installed = {d.metadata["Name"].lower().replace("_", "-") for d in distributions() if d.metadata["Name"]}
    for pkg in installed:
        for banned in CLOUD_AI_PACKAGES:
            assert not (pkg == banned or pkg.startswith(banned + "-")), f"Cloud AI package installed: {pkg}"

    pyproject_text = (root / "pyproject.toml").read_text(encoding="utf-8").lower()
    for banned in CLOUD_AI_PACKAGES:
        assert f'"{banned}' not in pyproject_text, f"Cloud AI dependency in pyproject.toml: {banned}"

    modules = tuple(name.replace("-", ".") for name in CLOUD_AI_PACKAGES) + ("google.generativeai", "google.genai")
    for folder in ("cad_core", "print_export", "sketch_ingest", "assistant", "ui_desktop", "scripts"):
        for py_file in (root / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(py_file.read_text(encoding="utf-8"))):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
                if isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    assert not any(name == m or name.startswith(m + ".") for m in modules), f"{py_file} imports {name}"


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
    assert win.document.features == [] and win._last_print_mesh is None  # the app starts with an empty part
    win.load_document(create_mounting_bracket_document())  # File > Load Sample: Mounting Bracket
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


def _give_size(dlg, axis: int, size_mm: float) -> None:
    """Assign a size to the longest line across (0) or down (1): nothing is built from sizes nobody gave."""
    line = max(dlg.ingest_result.lines, key=lambda ln: abs(ln.end_mm[axis] - ln.start_mm[axis]))
    dlg.select_primitive(line.id)
    dlg._spin_sel_dim.setValue(size_mm)
    dlg._assign_dimension_to_selected()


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
    _give_size(dlg, 0, 90.0)
    _give_size(dlg, 1, 60.0)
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

    _give_size(dlg, 0, 85.0)
    _give_size(dlg, 1, 60.0)
    dlg._spin_depth.setValue(10.0)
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
    _give_size(dlg, 0, 128.0)
    _give_size(dlg, 1, 76.0)
    dlg._spin_depth.setValue(10.0)
    dlg._on_generate_3d()
    assert dlg.wait_for_idle(timeout_ms=10000)
    assert dlg.generated_document is not None
    build = dlg.generated_document.last_build
    assert build is not None and build.success and build.metrics is not None and build.metrics.is_valid
    dlg.close()


def _skip_ocr(monkeypatch) -> None:
    """Run the review dialog's analysis without Tesseract (keeps these geometry/editing tests fast)."""
    real_config = SketchImportDialog.current_config
    monkeypatch.setattr(
        SketchImportDialog,
        "current_config",
        lambda self: dataclasses.replace(real_config(self), tesseract_cmd="__skip__"),
    )


def _shown_dialog(path) -> SketchImportDialog:
    dlg = SketchImportDialog(initial_image_path=path)
    assert dlg.wait_for_idle(timeout_ms=15000)
    assert dlg.ingest_result is not None
    dlg.show()
    dlg.resize(1240, 780)
    QApplication.processEvents()
    dlg._fit_view()
    QApplication.processEvents()
    return dlg


def test_sketch_import_dialog_img_5992_hole_conversion_keeps_border_and_builds_80x50(monkeypatch):
    app = create_application([])
    assert isinstance(app, QApplication)
    _skip_ocr(monkeypatch)
    fixture = Path(__file__).resolve().parent / "fixtures" / "IMG_5992.jpg"
    dlg = _shown_dialog(fixture)
    res = dlg.ingest_result
    assert len(res.lines) == 4 and len(res.circles) == 4
    border = list(res.lines)
    original_circles = list(res.circles)

    # 1. Shapes > Circle on each hole individually: unselected border lines are never touched
    for cid in [c.id for c in original_circles]:
        dlg.select_primitives([cid])
        assert len(dlg.convert_selection_to("circle", diameter_mm=10.0)) == 1
        assert res.lines == border
    assert len(res.circles) == 4

    # Each conversion is one undo step; undoing all four restores the detected holes exactly
    for _ in range(4):
        assert dlg.undo()
    assert res.circles == original_circles and res.lines == border
    assert not dlg._btn_undo.isEnabled() and dlg._btn_redo.isEnabled()
    for _ in range(4):
        assert dlg.redo()
    assert all(2.0 * c.radius_mm == pytest.approx(10.0, abs=1e-6) for c in res.circles)
    for _ in range(4):
        dlg.undo()

    # 2. Select All Holes -> Shapes > Circle keeps 4 separate holes (no merge into one circle) and the border
    dlg.select_all_holes()
    assert len(dlg._selected_primitive_ids) == 4
    new_ids = dlg.convert_selection_to("circle")
    assert len(new_ids) == 4 and len(res.circles) == 4
    assert res.lines == border
    for old, new in zip(original_circles, sorted(res.circles, key=lambda c: new_ids.index(c.id))):
        assert math.dist(old.center_mm, new.center_mm) < 0.5

    # 3. Dimension 80 x 50 + 4x 10 mm holes and generate the exact plate
    dlg.select_all_holes()
    dlg._spin_sel_dim.setValue(10.0)
    dlg._assign_dimension_to_selected()
    horiz = max(res.lines, key=lambda ln: abs(ln.end_mm[0] - ln.start_mm[0]))
    vert = max(res.lines, key=lambda ln: abs(ln.end_mm[1] - ln.start_mm[1]))
    dlg.select_primitive(horiz.id)
    dlg._spin_sel_dim.setValue(80.0)
    dlg._assign_dimension_to_selected()
    dlg.select_primitive(vert.id)
    dlg._spin_sel_dim.setValue(50.0)
    dlg._assign_dimension_to_selected()
    dlg._spin_depth.setValue(5.0)
    dlg._on_generate_3d()
    assert dlg.wait_for_idle(timeout_ms=15000)
    build = dlg.generated_document.last_build
    assert build is not None and build.success and build.metrics is not None and build.metrics.is_valid
    bmin, bmax = build.metrics.bbox_min_mm, build.metrics.bbox_max_mm
    assert (bmax[0] - bmin[0]) == pytest.approx(80.0, abs=0.15)
    assert (bmax[1] - bmin[1]) == pytest.approx(50.0, abs=0.15)
    sk = dlg.generated_document.features[0].sketch  # type: ignore[attr-defined]
    diameters = [2.0 * e.radius for e in sk.entities.values() if hasattr(e, "radius")]
    assert len(diameters) == 4 and all(d == pytest.approx(10.0, abs=0.05) for d in diameters)
    dlg.close()


def test_sketch_import_dialog_draw_tools_snapping_undo_redo_and_3d_build(tmp_path, monkeypatch):
    app = create_application([])
    assert isinstance(app, QApplication)
    _skip_ocr(monkeypatch)
    img = np.full((540, 760, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (120, 100), (640, 440), (15, 15, 15), 5)
    p = tmp_path / "plain_plate.png"
    cv2.imwrite(str(p), img)
    dlg = _shown_dialog(p)
    res = dlg.ingest_result
    view = dlg._view
    vp = view.viewport()
    assert len(res.lines) == 4 and not res.circles and not res.arcs
    s, h_px = res.mm_per_px, float(res.image_height_px)

    def to_px(pt_mm):
        return (pt_mm[0] / s, h_px - pt_mm[1] / s)

    def click(x_px, y_px, mods=Qt.KeyboardModifier.NoModifier):
        QTest.mouseClick(vp, Qt.MouseButton.LeftButton, mods, view.mapFromScene(x_px, y_px))
        QApplication.processEvents()

    # Initial state: draw tools enabled, nothing to undo yet, separate Draw toolbar from Shapes
    assert all(b.isEnabled() for b in dlg._draw_tool_buttons.values())
    assert set(dlg._draw_tool_buttons) == {"select", "line", "rectangle", "circle", "arc", "slot"}
    assert not dlg._btn_undo.isEnabled() and not dlg._btn_redo.isEnabled()
    assert dlg._sc_undo.key() == QKeySequence("Ctrl+Z")
    assert dlg._sc_redo.key() == QKeySequence("Ctrl+Y") and dlg._sc_redo_alt.key() == QKeySequence("Ctrl+Shift+Z")

    # 1. Line tool: rubber-band preview after the first click; Esc cancels it, a second Esc returns to Select
    dlg._draw_tool_buttons["line"].click()
    assert view.tool == "line" and dlg._draw_tool_buttons["line"].isChecked()
    click(300.0, 250.0)
    assert len(view.pending_draw_points) == 1
    QTest.mouseMove(vp, view.mapFromScene(420.0, 300.0))
    QApplication.processEvents()
    assert view._preview_item is not None and not view._preview_item.path().isEmpty()
    QTest.keyClick(vp, Qt.Key.Key_Escape)
    assert view.pending_draw_points == [] and view.tool == "line" and view._preview_item is None
    assert len(res.lines) == 4
    QTest.keyClick(vp, Qt.Key.Key_Escape)
    assert view.tool == "select" and dlg._draw_tool_buttons["select"].isChecked()
    assert dlg.isVisible()  # Esc in a draw tool never closes the dialog

    # 2. Endpoint snap (within the pick tolerance) + Shift = exact horizontal
    corner = min((to_px(ln.start_mm) for ln in res.lines), key=lambda q: q[0] + q[1])  # top-left corner (px)
    dlg.set_draw_tool("line")
    click(corner[0] + 4.0, corner[1] + 3.0)
    click(corner[0] + 210.0, corner[1] + 37.0, Qt.KeyboardModifier.ShiftModifier)
    assert len(res.lines) == 5 and view.tool == "line"  # tool stays active for the next shape
    drawn = res.lines[-1]
    assert to_px(drawn.start_mm) == pytest.approx(corner, abs=1e-6)
    assert drawn.end_mm[1] == pytest.approx(drawn.start_mm[1], abs=1e-9)
    assert dlg._selected_primitive_ids == [drawn.id]  # drawn shapes are immediately selected
    assert dlg._btn_undo.isEnabled()
    dlg._btn_undo.click()
    assert len(res.lines) == 4 and dlg._btn_redo.isEnabled()
    dlg._btn_redo.click()
    assert len(res.lines) == 5 and res.lines[-1] == drawn
    dlg.undo()

    # 3. Circle (center + rim): selectable on the canvas, dimensionable
    dlg.set_draw_tool("circle")
    click(380.0, 270.0)
    click(410.0, 270.0)
    assert len(res.circles) == 1
    hole = res.circles[0]
    assert hole.radius_mm == pytest.approx(30.0 * s, rel=0.02)
    assert view.pick_primitive_at_scene_pos(410.0, 270.0) == hole.id

    # 4. Slot (2 centers + width) and Rectangle (2 corners) cut outs
    dlg.set_draw_tool("slot")
    click(200.0, 380.0)
    click(300.0, 380.0)
    click(250.0, 395.0)
    assert len(res.arcs) == 2 and len(res.lines) == 6
    dlg.set_draw_tool("rectangle")
    click(480.0, 150.0)
    click(580.0, 220.0)
    assert len(res.lines) == 10

    # 5. Arc (3 points), then delete it; undo brings it back, undo again removes the draw
    dlg.set_draw_tool("arc")
    click(450.0, 330.0)
    click(550.0, 330.0)
    click(500.0, 300.0)
    assert len(res.arcs) == 3
    arc_id = res.arcs[-1].id
    QTest.keyClick(vp, Qt.Key.Key_Escape)
    assert view.tool == "select"
    dlg.select_primitives([arc_id])
    assert dlg._btn_delete_sel.isEnabled()
    QTest.keyClick(vp, Qt.Key.Key_Delete)
    assert arc_id not in [a.id for a in res.arcs] and len(res.arcs) == 2
    dlg.undo()
    assert arc_id in [a.id for a in res.arcs]
    dlg.undo()
    assert len(res.arcs) == 2 and arc_id not in [a.id for a in res.arcs]

    # 6. Dimension assignment and table edits are undoable
    dlg.select_primitives([hole.id])
    dlg._spin_sel_dim.setValue(8.0)
    dlg._assign_dimension_to_selected()
    assert dlg._dim_table.rowCount() == 1
    dlg._dim_table.item(0, 2).setText("12.000")
    dlg.undo()
    assert dlg._dim_table.item(0, 2).text() == "8.000"
    dlg.undo()
    assert dlg._dim_table.rowCount() == 0
    dlg.redo()
    dlg.redo()
    assert dlg._dim_table.rowCount() == 1 and dlg._dim_table.item(0, 2).text() == "12.000"
    assert dlg._dim_table.cellWidget(0, 5).currentText() == hole.id
    dlg._dim_table.cellWidget(0, 4).setCurrentText("radius")
    dlg.undo()
    assert dlg._dim_table.cellWidget(0, 4).currentText() == "diameter"
    dlg.redo()
    dlg.undo()

    # 7. Keyboard shortcuts drive the same history (Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z)
    dlg.activateWindow()
    QApplication.processEvents()
    depth = dlg._history.undo_depth
    QTest.keyClick(vp, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert dlg._history.undo_depth == depth - 1
    QTest.keyClick(vp, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    assert dlg._history.undo_depth == depth
    QTest.keyClick(vp, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClick(vp, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    assert dlg._history.undo_depth == depth

    # 8. Border 80 x 50 (hole row left at 12 mm): the drawn circle, slot and rectangle are cut in the 3D rebuild
    horiz = max(res.lines[:4], key=lambda ln: abs(ln.end_mm[0] - ln.start_mm[0]))
    vert = max(res.lines[:4], key=lambda ln: abs(ln.end_mm[1] - ln.start_mm[1]))
    dlg.select_primitive(horiz.id)
    dlg._spin_sel_dim.setValue(80.0)
    dlg._assign_dimension_to_selected()
    dlg.select_primitive(vert.id)
    dlg._spin_sel_dim.setValue(50.0)
    dlg._assign_dimension_to_selected()
    dlg._spin_depth.setValue(4.0)
    dlg._on_generate_3d()
    assert dlg.wait_for_idle(timeout_ms=15000)
    build = dlg.generated_document.last_build
    assert build is not None and build.success and build.metrics is not None and build.metrics.is_valid
    bmin, bmax = build.metrics.bbox_min_mm, build.metrics.bbox_max_mm
    assert (bmax[0] - bmin[0]) == pytest.approx(80.0, abs=0.15)
    assert (bmax[1] - bmin[1]) == pytest.approx(50.0, abs=0.15)
    # Every drawn cut-out is in the solid: removed area = 12 mm hole + rectangle + slot (per-axis scaled)
    kx = 80.0 / abs(horiz.end_mm[0] - horiz.start_mm[0])
    ky = 50.0 / abs(vert.end_mm[1] - vert.start_mm[1])
    hole_area = math.pi * 6.0**2
    rect_area = (100.0 * s * kx) * (70.0 * s * ky)
    slot_area = (100.0 * s * kx) * (30.0 * s * ky) + math.pi * (15.0 * s * ky) ** 2
    removed_area = (80.0 * 50.0 * 4.0 - build.metrics.volume_mm3) / 4.0
    assert removed_area == pytest.approx(hole_area + rect_area + slot_area, rel=0.03)
    sk = dlg.generated_document.features[0].sketch  # type: ignore[attr-defined]
    kinds = sorted(type(e).__name__ for e in sk.entities.values())
    assert kinds.count("SketchCircle") == 1 and kinds.count("SketchArc") == 2 and kinds.count("SketchLine") == 10
    dlg.close()

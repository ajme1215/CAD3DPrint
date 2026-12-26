"""Hand-test feedback on Phase 3A.5, group A (bugs 1-7): offscreen window tests + GUI-free HUD checks."""

import ast
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from cad_core import PartDocument, create_mounting_bracket_document
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.editor import ClickInfo, SketchEditSession
from cad_core.sketch.entities import SketchLine
from cad_core.sketch.tool_state import DrawAction, SketchToolState
from sketch_ingest import SketchIngestPipeline, VectorizationConfig
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.sketch_import_dialog import SketchImportDialog
from ui_desktop.sketch_mode import COLOR_PREVIEW

ROOT = Path(__file__).resolve().parents[1]


def _window(doc: PartDocument | None = None, *, show: bool = False) -> CadMainWindow:
    create_application([])
    win = CadMainWindow(init_vtk=False)
    win.resize(1400, 900)
    win.viewport.vtk_widget.resize(1000, 700)
    if show:
        win.show()
        QApplication.processEvents()
    win.load_document(doc or PartDocument(name="Fixes"))
    return win


def _xy(win, u, v):
    return win.display_point_for_uv(u, v)


def _click(win, u, v, **kw):
    x, y = _xy(win, u, v)
    win.sketch_click_display(x, y, kw.get("shift", False), kw.get("ctrl", False))


def _hover(win, u, v):
    x, y = _xy(win, u, v)
    win.sketch_hover_display(x, y, False, False)


def _visible_props(renderer) -> int:
    props = renderer.GetViewProps()
    props.InitTraversal()
    return sum(1 for _ in range(props.GetNumberOfItems()) if props.GetNextProp().GetVisibility())


# ---------------------------------------------------------------------------
# 1. New / Open / Load Sample fully replace the scene
# ---------------------------------------------------------------------------


def test_new_empty_part_clears_the_viewport_and_samples_repopulate_it():
    win = _window(create_mounting_bracket_document())
    assert win.viewport.has_model and win.viewport._face_poly.GetNumberOfPoints() > 0
    win._new_empty_document()
    assert win.document.features == []
    assert not win.viewport.has_model
    assert win.viewport._face_poly.GetNumberOfPoints() == 0 and win.viewport._edge_poly.GetNumberOfPoints() == 0
    assert win._last_print_mesh is None
    win.load_document(create_mounting_bracket_document())
    assert win.viewport.has_model
    win.load_document(PartDocument(name="Empty again"))
    assert not win.viewport.has_model
    win.close()


# ---------------------------------------------------------------------------
# 2. Leaving sketch mode removes every sketch overlay
# ---------------------------------------------------------------------------


def test_finish_and_cancel_clear_all_sketch_overlays():
    win = _window()
    base = _visible_props(win.viewport.overlay_renderer)
    for leave in ("cancel", "finish"):
        win._act_new_sketch["XY"].trigger()
        win.set_sketch_tool("rectangle")
        _click(win, 0.2, 0.1)
        _click(win, 40.0, 20.0)
        win.set_sketch_tool("line")
        _click(win, 20.2, 0.3)  # midpoint snap: preview + inference glyph in progress
        _hover(win, 30.0, 35.0)
        ov = win.sketch_overlay
        assert ov.preview.line_count > 0 and len(ov.glyphs) > 0
        assert _visible_props(win.viewport.overlay_renderer) > base
        if leave == "cancel":
            assert win.cancel_sketch(confirm=False)
        else:
            assert win.finish_sketch() is not None
        assert win.sketch_state == "idle"
        assert _visible_props(win.viewport.overlay_renderer) == base == 0
        for layer in (ov.grid, ov.construction, ov.free, ov.constrained, ov.hover, ov.selected, ov.preview,
                      ov.marker, ov.guides, ov.window, ov.conflict, ov.sel_points):
            assert not layer.actor.GetVisibility()
        assert ov.inference_text == "" and ov.glyphs == [] and ov.label_texts == []
        assert not win.sketch_hud.isVisibleTo(win)
    # the finished sketch stays as a reference wire, drawn in a muted colour (not the preview yellow)
    ref = win.viewport._ref_sketch_actor
    assert ref.GetVisibility() and win.viewport._ref_sketch_poly.GetNumberOfPoints() > 0
    assert tuple(round(c, 2) for c in ref.GetProperty().GetColor()) != tuple(round(c, 2) for c in COLOR_PREVIEW)
    win.close()


# ---------------------------------------------------------------------------
# 3. HUD: second fields (polygon N and the others)
# ---------------------------------------------------------------------------


def _ts(tool: str, first=(0.0, 0.0)) -> tuple[SketchEditSession, SketchToolState]:
    s = SketchEditSession(SketchPlane.XY())
    t = SketchToolState(grid_snap=False)
    t.set_tool(tool)
    t.click(s, first, tol_mm=0.5)
    return s, t


def test_polygon_side_count_typed_live_clamped_and_stepped():
    s, t = _ts("polygon")
    p = t.hover(s, (10.0, 3.0), tol_mm=0.5)
    assert p.hud.labels == ("D", "N") and p.hud.texts[1] == "6"
    assert len(p.polylines[0]) == 7  # closed hexagon preview
    assert t.hud_tab()
    assert t.hud.active == 1
    assert t.hud_type("8")
    p = t.hover(s, (10.0, 3.0), tol_mm=0.5)
    assert p.hud.texts == (p.hud.texts[0], "8") and p.hud.locked[1]
    assert len(p.polylines[0]) == 9  # octagon right away
    assert t.hud_type("0")  # 80 -> clamped to 64
    assert t.effective_sides() == 64
    assert t.hud_backspace() and t.effective_sides() == 8
    # N does not place the click: the cursor still decides the size (with snapping)
    p = t.hover(s, (10.0, 0.0), tol_mm=0.5)
    assert max(math.hypot(x, y) for x, y in p.polylines[0]) == pytest.approx(10.0)
    assert t.adjust_polygon_sides(+1) and t.effective_sides() == 9 and "sides" not in t.hud.texts
    for _ in range(80):
        t.adjust_polygon_sides(-1)
    assert t.effective_sides() == 3
    t.adjust_polygon_sides(+5)
    action = t.click(s, (10.0, 0.0), tol_mm=0.5)
    assert isinstance(action, DrawAction) and dict(action.typed)["sides"] == 8.0
    out = s.add_shape(action.kind, list(action.clicks), dict(action.typed))
    assert out.ok and sum(isinstance(e, SketchLine) and not e.construction for e in s.sketch.entities.values()) == 8


@pytest.mark.parametrize(
    "tool, second, value, check",
    [
        ("line", "A", "90", lambda pts: abs(pts[-1][0] - pts[0][0]) < 1e-9 and pts[-1][1] > 0),
        ("polyline", "A", "90", lambda pts: abs(pts[-1][0] - pts[0][0]) < 1e-9 and pts[-1][1] > 0),
        ("rectangle", "H", "7", lambda pts: max(y for _, y in pts) - min(y for _, y in pts) == pytest.approx(7.0)),
        ("center_rectangle", "H", "7", lambda pts: max(y for _, y in pts) - min(y for _, y in pts) == pytest.approx(7.0)),
    ],
)
def test_every_hud_second_field_takes_focus_and_drives_the_preview(tool, second, value, check):
    s, t = _ts(tool)
    p = t.hover(s, (12.0, 3.0), tol_mm=0.5)
    assert p.hud.labels[1] == second and p.hud.active == 0
    assert t.hud_tab() and t.hud.active == 1
    assert t.hud_type(value)
    p = t.hover(s, (12.0, 3.0), tol_mm=0.5)
    assert p.hud.active == 1 and p.hud.texts[1] == value and p.hud.locked[1]
    pts = [q for pl in p.polylines for q in pl]
    assert check(pts)


def test_polygon_keys_and_wheel_in_the_window():
    win = _window()
    win._act_new_sketch["XY"].trigger()
    win.set_sketch_tool("polygon")
    _click(win, 0.0, 0.0)
    _hover(win, 10.0, 3.0)
    assert win.sketch_hud.labels == ("D", "N") and win.sketch_hud.texts[1] == "6"
    assert win.handle_sketch_key(Qt.Key.Key_Tab)
    assert win.handle_sketch_key(Qt.Key.Key_7, "7")
    assert win.sketch_hud.texts[1] == "7"
    assert win.handle_sketch_key(Qt.Key.Key_Plus, "+") and win.sketch_hud.texts[1] == "8"
    assert win.handle_sketch_key(Qt.Key.Key_Minus, "-") and win.sketch_hud.texts[1] == "7"
    assert win.viewport.sketch_wheel_handler(1) and win.sketch_hud.texts[1] == "8"
    win.set_sketch_tool("line")
    assert not win.viewport.sketch_wheel_handler(1)  # elsewhere the wheel zooms
    win.close()


# ---------------------------------------------------------------------------
# 4. The sketch view stays normal to the plane; Look At
# ---------------------------------------------------------------------------


def test_sketch_view_is_normal_to_plane_and_look_at_restores_it():
    win = _window()
    for plane in ("XY", "XZ", "YZ"):
        win._act_new_sketch[plane].trigger()
        assert win.viewport.view_is_normal_to_sketch()
        cam = win.viewport.renderer.GetActiveCamera()
        scale = cam.GetParallelScale()
        cam.Azimuth(25.0)
        cam.Elevation(15.0)
        assert not win.viewport.view_is_normal_to_sketch()
        assert win.handle_sketch_key(Qt.Key.Key_N, "n")  # N = Look At
        assert win.viewport.view_is_normal_to_sketch()
        assert cam.GetParallelScale() == pytest.approx(scale)
        assert win.act_look_at.isEnabled()
        win.cancel_sketch(confirm=False)
    assert not win.act_look_at.isEnabled()
    win.close()


def test_right_drag_pans_and_right_click_asks_for_the_context_menu_in_sketch_mode():
    from vtkmodules.vtkRenderingUI import vtkGenericRenderWindowInteractor

    from ui_desktop.viewport import CadViewportWidget, _CadInteractorStyle

    create_application([])
    vp = CadViewportWidget(init_vtk=False)
    iren = vtkGenericRenderWindowInteractor()
    style = _CadInteractorStyle(vp)
    iren.SetInteractorStyle(style)
    calls: list[str] = []
    style.StartRotate = lambda: calls.append("rotate")  # type: ignore[method-assign]
    style.StartPan = lambda: calls.append("pan")  # type: ignore[method-assign]
    style.EndRotate = lambda: None  # type: ignore[method-assign]
    style.EndPan = lambda: None  # type: ignore[method-assign]
    menus: list[tuple[float, float]] = []
    vp.sketch_context_requested.connect(lambda x, y: menus.append((x, y)))

    def ev(kind: str, x: int, y: int) -> None:
        iren.SetEventInformation(x, y, 0, 0, chr(0), 0, None)
        iren.InvokeEvent(kind)

    ev("RightButtonPressEvent", 50, 50)
    ev("RightButtonReleaseEvent", 50, 50)
    assert calls == ["pan"] and menus == []  # outside sketch mode: what the mouse preset says, no sketch menu
    vp.sketch_input_enabled = True
    calls.clear()
    ev("RightButtonPressEvent", 50, 50)
    ev("RightButtonReleaseEvent", 51, 50)
    assert calls == ["pan"] and menus == [(51.0, 50.0)]
    calls.clear()
    ev("RightButtonPressEvent", 50, 50)
    ev("RightButtonReleaseEvent", 90, 70)  # a drag: pan only
    assert calls == ["pan"] and len(menus) == 1


# ---------------------------------------------------------------------------
# 5. Single-key shortcuts and HUD typing work wherever the focus is (except text fields)
# ---------------------------------------------------------------------------


def _send_key(widget, key, text="") -> bool:
    ev = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, text)
    QApplication.sendEvent(widget, ev)
    return ev.isAccepted()


def test_shortcuts_and_hud_keys_reach_the_sketch_from_any_focus_but_not_text_fields():
    win = _window(show=True)
    win.feature_tree.tree.setFocus()
    win._act_new_sketch["XY"].trigger()
    QApplication.processEvents()
    assert QApplication.focusWidget() is win.viewport.vtk_widget  # focused on entry
    table = win.sketch_panel.table
    table.setFocus()
    QApplication.processEvents()
    assert QApplication.focusWidget() is table
    _send_key(table, Qt.Key.Key_L, "l")
    assert win.sketch_tools.tool == "line"
    ov = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_R, Qt.KeyboardModifier.NoModifier, "r")
    QApplication.sendEvent(table, ov)
    assert ov.isAccepted()  # claimed: no QAction shortcut runs twice
    _send_key(table, Qt.Key.Key_R, "r")
    assert win.sketch_tools.tool == "rectangle"
    # HUD typing from the panel too
    _click(win, 0.0, 0.0)
    _hover(win, 30.0, 20.0)
    for ch, k in (("2", Qt.Key.Key_2), ("5", Qt.Key.Key_5)):
        _send_key(table, k, ch)
    _send_key(table, Qt.Key.Key_Tab)
    _send_key(table, Qt.Key.Key_9, "9")
    assert win.sketch_hud.texts == ("25", "9")
    _send_key(table, Qt.Key.Key_Return)
    sk = win.sketch_session.sketch
    xs = [p.x for p in sk.points.values()]
    ys = [p.y for p in sk.points.values()]
    assert max(xs) - min(xs) == pytest.approx(25.0) and max(ys) - min(ys) == pytest.approx(9.0)
    # a text field keeps its keys
    win.set_sketch_tool("select")
    from PySide6.QtWidgets import QLineEdit

    field = QLineEdit(win.sketch_panel)
    field.show()
    field.setFocus()
    QApplication.processEvents()
    _send_key(field, Qt.Key.Key_L, "l")
    assert win.sketch_tools.tool == "select" and field.text() == "l"
    win.close()


# ---------------------------------------------------------------------------
# 6. Import dialog: a typed Value cell is what Assign / Update and Generate use
# ---------------------------------------------------------------------------


def _rect_ingest(tmp_path):
    img = np.full((500, 650, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (150, 130), (470, 350), (20, 20, 20), 4)
    path = tmp_path / "rect.png"
    cv2.imwrite(str(path), img)
    res = SketchIngestPipeline().run(path, config=VectorizationConfig(tesseract_cmd="__skip__"))
    assert len(res.lines) == 4
    return res


def test_import_dialog_value_cell_drives_assign_and_stays_in_sync(tmp_path):
    create_application([])
    dlg = SketchImportDialog()
    dlg.show()
    dlg.ingest_result = _rect_ingest(tmp_path)
    dlg._populate_dimension_table()
    dlg._redraw_preview()
    dlg._reset_history()
    line = dlg.ingest_result.lines[0].id
    dlg.select_primitive(line)
    dlg._spin_sel_dim.setValue(10.0)
    dlg._assign_dimension_to_selected()
    row = dlg._dim_table.currentRow()
    assert row >= 0 and dlg._dim_table.item(row, 2).text() == "10.000"
    # typing 80 in the Value cell (Enter commits) updates the Assign box...
    dlg._dim_table.item(row, 2).setText("80")
    assert dlg._spin_sel_dim.value() == pytest.approx(80.0)
    # ...so Assign / Update keeps 80 instead of writing the old 10 back
    dlg._assign_dimension_to_selected()
    assert dlg.parse_value_text(dlg._dim_table.item(row, 2).text()) == pytest.approx(80.0)
    # a cell still being typed in is committed before Assign
    dlg._dim_table.setCurrentCell(row, 2)
    dlg._dim_table.editItem(dlg._dim_table.item(row, 2))
    QApplication.processEvents()
    editor = QApplication.focusWidget()
    assert editor is not None and dlg._dim_table.isAncestorOf(editor)
    editor.setText("65 mm")
    dlg._assign_dimension_to_selected()
    assert dlg.parse_value_text(dlg._dim_table.item(row, 2).text()) == pytest.approx(65.0)
    assert dlg._spin_sel_dim.value() == pytest.approx(65.0)
    # the spin box's Enter applies it to the selection
    dlg._spin_sel_dim.setValue(70.0)
    dlg._spin_sel_dim.lineEdit().returnPressed.emit()
    assert dlg.parse_value_text(dlg._dim_table.item(row, 2).text()) == pytest.approx(70.0)
    dlg._sync_table_into_result()
    assert any(c.value == pytest.approx(70.0) for c in dlg.ingest_result.callouts)
    dlg.close()


# ---------------------------------------------------------------------------
# 7. `python -m ui_desktop.app` runs the app without a runpy warning
# ---------------------------------------------------------------------------


def test_package_import_is_lazy_and_app_module_has_a_main_guard():
    code = "import sys, ui_desktop; assert 'ui_desktop.app' not in sys.modules; print(ui_desktop.__all__)"
    out = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    tree = ast.parse((ROOT / "ui_desktop" / "app.py").read_text(encoding="utf-8"))
    guards = [n for n in tree.body if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)]
    assert guards and "main()" in ast.unparse(guards[0])
    import ui_desktop

    assert ui_desktop.CadMainWindow is CadMainWindow and callable(ui_desktop.main)


# ---------------------------------------------------------------------------
# Group B: layout (8-10)
# ---------------------------------------------------------------------------


def test_app_starts_with_an_empty_part_and_samples_stay_in_the_file_menu():
    create_application([])
    win = CadMainWindow(init_vtk=False)
    assert win.document.features == [] and win.document.name == "New Part"
    assert not win.viewport.has_model
    file_menu = next(a.menu() for a in win.menuBar().actions() if a.text() == "&File")
    texts = [a.text() for a in file_menu.actions()]
    assert "Load Sample: Mounting Bracket" in texts and any(t.startswith("Load Sample: Flanged Pulley") for t in texts)
    win.close()


def test_view_menu_lists_every_panel_and_reset_layout_restores_them():
    win = _window(show=True)
    acts = win.panel_actions
    assert set(acts) == {"Feature History", "Inspector", "Sizes", "Printing", "Sketch"}
    view_menu = next(a.menu() for a in win.menuBar().actions() if a.text() == "&View")
    texts = [a.text() for a in view_menu.actions()]
    for t in ("Feature History", "Inspector", "Sizes", "Printing", "Sketch", "Reset Layout", "Show Bodies While Sketching"):
        assert t in texts
    # only the history is open until another panel is needed (the owner's layout B, 2026-12-24)
    assert acts["Feature History"].isChecked() and not any(acts[t].isChecked() for t in ("Inspector", "Sizes", "Printing", "Sketch"))
    acts["Inspector"].trigger()
    assert win.inspector_dock.isVisible()
    acts["Feature History"].trigger()
    acts["Inspector"].trigger()
    assert not win.history_dock.isVisible() and not win.inspector_dock.isVisible()
    win.act_reset_layout.trigger()
    QApplication.processEvents()
    assert win.history_dock.isVisible() and not win.inspector_dock.isVisible() and not win.sketch_dock.isVisible()
    # sketching shows the Sketch panel; it can be closed and brought back from View
    win._act_new_sketch["XY"].trigger()
    QApplication.processEvents()
    assert win.sketch_dock.isVisible() and acts["Sketch"].isChecked()
    acts["Sketch"].trigger()
    assert not win.sketch_dock.isVisible()
    win.act_reset_layout.trigger()
    QApplication.processEvents()
    assert win.sketch_dock.isVisible()
    win.cancel_sketch(confirm=False)
    assert not win.sketch_dock.isVisible() and win.history_dock.isVisible()
    win.close()


def test_bodies_while_sketching_toggle_and_tree_hide_show():
    win = _window(create_mounting_bracket_document())
    vp = win.viewport
    assert vp.model_drawn
    win._act_new_sketch["XY"].trigger()
    assert vp.model_drawn and vp._face_actor.GetProperty().GetOpacity() == pytest.approx(vp.sketch_body_opacity)
    assert vp.sketch_body_opacity < 0.5  # dimmer than before (0.35)
    win.act_show_bodies_sketching.setChecked(False)
    assert not vp.model_drawn
    win.act_show_bodies_sketching.setChecked(True)
    assert vp.model_drawn
    win.cancel_sketch(confirm=False)
    assert vp._face_actor.GetProperty().GetOpacity() == 1.0 and vp.model_drawn
    # Hide / Show from the tree (tick box and context menu)
    names = win.displayed_body_names()
    assert names
    item = win.feature_tree.body_item(names[0])
    assert item is not None and item.checkState(0) == Qt.CheckState.Checked
    item.setCheckState(0, Qt.CheckState.Unchecked)
    assert not vp.model_drawn and names[0] in win.hidden_bodies
    item = win.feature_tree.body_item(names[0])
    assert item.text(1) == "Hidden" and item.checkState(0) == Qt.CheckState.Unchecked
    menu = win.feature_tree.context_menu_for(item)
    assert [a.text() for a in menu.actions()] == ["Show Body"]
    menu.actions()[0].trigger()
    assert vp.model_drawn and not win.hidden_bodies
    # a hidden body is not picked
    win.set_body_visible(names[0], False)
    vp._handle_pick(10, 10)
    assert not vp._hl_face_actor.GetVisibility() and not vp._hl_edge_actor.GetVisibility()
    # display mode still applies after showing again
    win.set_body_visible(names[0], True)
    win._cmb_display.setCurrentIndex(win._cmb_display.findData("wireframe"))
    assert not vp._face_actor.GetVisibility() and vp._edge_actor.GetVisibility()
    win.close()


def test_finished_sketch_can_be_hidden_from_the_tree():
    win = _window()
    win._act_new_sketch["XY"].trigger()
    win.set_sketch_tool("circle")
    _click(win, 0.0, 0.0)
    _click(win, 5.0, 0.0)
    fid = win.finish_sketch()
    assert win.viewport._ref_sketch_poly.GetNumberOfPoints() > 0
    item = win.feature_tree.item_for_feature(fid)
    menu = win.feature_tree.context_menu_for(item)
    assert menu.actions()[0].text() == "Hide Sketch"
    menu.actions()[0].trigger()
    assert win.viewport._ref_sketch_poly.GetNumberOfPoints() == 0
    item = win.feature_tree.item_for_feature(fid)
    assert item.text(0).endswith("(hidden)")
    win.feature_tree.context_menu_for(item).actions()[0].trigger()  # Show Sketch
    assert win.viewport._ref_sketch_poly.GetNumberOfPoints() > 0
    win.close()

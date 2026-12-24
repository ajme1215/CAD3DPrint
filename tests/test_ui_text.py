"""Solid > Text... in the window (offscreen): click a face, type, OK, undo, save, edit again."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from cad_core import PartDocument
from tests.test_text_core import letters_area
from tests.test_tools_core import face_at, plate
from tests.test_tools_ui import check_undo_redo_reload, children, open_from_history, volume
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.viewport import SelectionInfo


@pytest.fixture
def win():
    create_application([])
    w = CadMainWindow(init_vtk=False)
    w.load_document(plate(holes=()))
    yield w
    w.close()


def click_face(win, point, **where) -> None:
    index = face_at(win.tool_session.pick_shape(), **where)
    win._on_entity_selected(SelectionInfo("face", index, (5.0, 5.0), point))


def test_raised_text_from_the_menu_then_cut(win, tmp_path):
    before = volume(win)
    win.tool_actions["text"].trigger()
    p = win.tool_panel
    assert win.sketch_state == "tool" and not p.btn_ok.isEnabled() and "Click the flat face" in p.hint_label.text()
    assert not p.spins["x"].isEnabled() and not p.row_visible("angle") and p.row_visible("turn")
    click_face(win, (3.0, 3.0, 10.0), z=10)
    assert "Type the text" in p.hint_label.text() and not p.btn_ok.isEnabled()
    assert (p.spins["x"].value(), p.spins["y"].value()) == (20.0, 10.0)
    p.edit_text.setText("M3")
    win.update_tool_preview()
    assert p.btn_ok.isEnabled() and win.viewport.preview_active and win.tool_guide_lines() == []
    click_face(win, (12.0, 8.0, 10.0), z=10)
    assert (p.spins["x"].value(), p.spins["y"].value()) == (12.0, 8.0)
    p.btn_center.click()
    assert (p.spins["x"].value(), p.spins["y"].value()) == (20.0, 10.0)
    p.btn_ok.click()
    area = letters_area("M3", 8.0)
    assert volume(win) - before == pytest.approx(0.8 * area, rel=2e-3)
    assert win.feature_tree.item_for_feature("txt_1").text(0) == "[Text] Text 1"
    assert children(win, "txt_1") == [('"M3"', "Raised")]
    check_undo_redo_reload(win, "txt_1", tmp_path)

    open_from_history(win, "txt_1")
    assert p.edit_text.text() == "M3" and p.form.labelForField(p.spins["depth"]).text() == "Stands out:"
    p.cmb_cut.setCurrentIndex(1)
    p.spin_turn.setValue(90.0)
    assert p.form.labelForField(p.spins["depth"]).text() == "Depth:"
    assert win.commit_tool() == "txt_1"
    assert volume(win) - before == pytest.approx(-0.8 * area, rel=2e-3)
    m = win._last_build.metrics
    assert (m.bbox_min_mm[2], m.bbox_max_mm[2]) == pytest.approx((0.0, 10.0), abs=1e-6)
    assert win.undo() and volume(win) - before == pytest.approx(0.8 * area, rel=2e-3)


def test_typing_continues_after_the_click_and_a_wrong_text_is_said(win):
    win.show()
    win.start_tool("text")
    win.viewport.setFocus()
    click_face(win, None, z=10)
    QApplication.processEvents()
    assert QApplication.focusWidget() is win.tool_panel.edit_text
    win.tool_panel.edit_text.setText("漢")
    assert win.commit_tool() is None and win.sketch_state == "tool"
    assert "cannot write" in win.tool_panel.error_label.text()
    data = win.document.to_dict()
    assert win.cancel_tool() and win.document.to_dict() == data and data["features"][-1]["type"] == "extrude"


def test_text_in_inches(win):
    win._cmb_units.setCurrentIndex(win._cmb_units.findData("in"))
    win.start_tool("text")
    click_face(win, None, z=10)
    p = win.tool_panel
    p.edit_text.setText("A")
    p.spins["height"].setValue(0.25)
    p.spins["x"].setValue(-0.5)
    fid = win.commit_tool()
    assert fid is None and "not on the face" in p.error_label.text()
    p.spins["x"].setValue(0.5)
    assert win.commit_tool() == "txt_1"
    f = win.document.get_feature("txt_1")
    assert (f.height.mm, f.x.mm, f.depth.mm) == pytest.approx((6.35, 12.7, 0.8))


def test_text_needs_a_body(win):
    win.load_document(PartDocument())
    assert not win.start_tool("text") and "no solid" in win._status_label.text()

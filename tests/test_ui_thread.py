"""Solid > Thread... in the window (offscreen): click a rod or hole, OK, undo, save, edit again."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from cad_core import PartDocument
from cad_core.modeling.thread_ops import thread_form, thread_volume
from tests.test_thread_core import bolt, nut, round_at
from tests.test_tools_core import face_at
from tests.test_tools_ui import check_undo_redo_reload, children, open_from_history, volume
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.viewport import SelectionInfo


@pytest.fixture
def win():
    create_application([])
    w = CadMainWindow(init_vtk=False)
    w.load_document(bolt(length=12.0))
    yield w
    w.close()


def click(win, index) -> None:
    win._on_entity_selected(SelectionInfo("face", index, (5.0, 5.0), None))


def test_a_thread_from_the_menu_and_edited(win, tmp_path):
    win.tool_actions["thread"].trigger()
    p = win.tool_panel
    assert win.sketch_state == "tool" and not p.btn_ok.isEnabled() and "side of a rod" in p.hint_label.text()
    assert [r for r in ("size", "gap", "metal", "whole", "length", "other_end", "text", "x") if p.row_visible(r)] == [
        "size", "gap", "metal", "whole", "length", "other_end"]
    click(win, face_at(win.tool_session.pick_shape(), z=0))
    assert "not round" in p.error_label.text() + win._status_label.text() and not p.btn_ok.isEnabled()
    click(win, round_at(win.tool_session.pick_shape(), 4.0))
    win.update_tool_preview()
    assert p.cmb_size.currentText() == "M8" and p.btn_ok.isEnabled() and not p.spins["length"].isEnabled()
    p.btn_ok.click()
    want = 16 * 16 * 6 + thread_volume(thread_form("M8", 0.2, False), 12.0, False)
    assert volume(win) == pytest.approx(want, rel=1e-4)
    assert win.feature_tree.item_for_feature("thr_1").text(0) == "[Thread] Thread 1"
    assert children(win, "thr_1") == [("M8", "On a rod")]
    check_undo_redo_reload(win, "thr_1", tmp_path)

    open_from_history(win, "thr_1")
    p.spins["gap"].setValue(0.3)
    p.chk_whole.setChecked(False)
    p.chk_metal.setChecked(True)
    assert p.spins["length"].isEnabled() and p.chk_other_end.isEnabled()
    p.spins["length"].setValue(8.0)
    assert win.commit_tool() == "thr_1"
    f = win.document.get_feature("thr_1")
    assert (f.gap.mm, f.length.mm, f.whole, f.size, f.metal) == (0.3, 8.0, False, "M8", True)
    assert win.undo() and volume(win) == pytest.approx(want, rel=1e-4)


def test_a_size_that_does_not_fit_is_said_and_another_face_chooses_anew(win):
    win.load_document(nut(6.8))
    win.start_tool("thread")
    p = win.tool_panel
    hole = round_at(win.tool_session.pick_shape(), 3.4)
    click(win, hole)
    assert p.cmb_size.currentText() == "M8"
    p.cmb_size.setCurrentText("M12")
    assert win.commit_tool() is None and "choose another size" in p.error_label.text()
    click(win, hole)
    assert p.cmb_size.currentText() == "M12"  # the same hole again: the choice stays
    p.cmb_size.setCurrentText("M8")
    assert win.commit_tool() == "thr_1" and children(win, "thr_1") == [("M8", "In a hole")]


def test_a_thread_needs_a_body_and_cancel_changes_nothing(win):
    data = win.document.to_dict()
    win.start_tool("thread")
    click(win, round_at(win.tool_session.pick_shape(), 4.0))
    assert win.cancel_tool() and win.document.to_dict() == data
    win.load_document(PartDocument())
    assert not win.start_tool("thread") and "no solid" in win._status_label.text()

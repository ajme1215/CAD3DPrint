"""Solid > Move / Rotate... in the window (offscreen): type, look, OK, undo, save, edit again."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from cad_core import PartDocument
from cad_core.modeling.sizes import list_sizes
from cad_core.units import Unit
from tests.test_move import _boss, _face
from tests.test_lay_flat import box_of
from tests.test_tools_core import face_at, plate
from tests.test_tools_ui import check_undo_redo_reload, open_from_history, volume
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.viewport import SelectionInfo

NUMBERS = ("dx", "dy", "dz", "rx", "ry", "rz")


@pytest.fixture
def win():
    create_application([])
    w = CadMainWindow(init_vtk=False)
    w.load_document(plate(holes=()))
    yield w
    w.close()


def low(win) -> list[float]:
    return box_of(win._last_build.shape)[0].round(5).tolist()


def test_move_from_the_menu_and_edited(win, tmp_path):
    win.tool_actions["move"].trigger()
    p = win.tool_panel
    assert win.sketch_state == "tool" and all(p.row_visible(r) for r in (*NUMBERS, "about"))
    assert not p.row_visible("turn") and not p.row_visible("picks")
    assert not p.btn_ok.isEnabled() and "distance or an angle" in p.hint_label.text()
    win._on_entity_selected(SelectionInfo("face", 0, (5.0, 5.0, 0.0), None))
    assert "nothing to pick" in win._status_label.text()
    p.spins["dx"].setValue(12.0)
    p._angles["rz"].setValue(90.0)
    assert p.preview_pending
    win.update_tool_preview()
    shown = win.last_tool_preview
    assert shown.ok and box_of(shown.shape)[0].tolist() == pytest.approx([22, -10, 0], abs=1e-6)
    assert low(win) == [0, 0, 0]  # nothing is changed before OK
    p.btn_ok.click()
    assert low(win) == [22, -10, 0] and volume(win) == pytest.approx(8000)
    assert win.feature_tree.item_for_feature("mv_1").text(0) == "[Move] Move 1"
    check_undo_redo_reload(win, "mv_1", tmp_path)

    open_from_history(win, "mv_1")
    assert p.spins["dx"].value() == 12.0 and p._angles["rz"].value() == 90.0 and p.cmb_about.currentData() == "middle"
    p._angles["rz"].setValue(0.0)
    p.spins["dz"].setValue(-4.0)
    assert win.commit_tool() == "mv_1" and low(win) == [12, 0, -4]
    assert win.undo() and low(win) == [22, -10, 0]
    assert win.redo() and low(win) == [12, 0, -4]
    open_from_history(win, "mv_1")
    p.spins["dz"].setValue(50.0)
    assert win.cancel_tool() and low(win) == [12, 0, -4]


def test_about_the_origin_and_in_inches(win):
    win.document.units.display_unit = Unit.INCH
    win.start_tool("move")
    p = win.tool_panel
    p.spins["dy"].setValue(-1.0)
    p._angles["rz"].setValue(-90.0)
    p.cmb_about.setCurrentIndex(p.cmb_about.findData("origin"))
    assert win.commit_tool() == "mv_1"
    f = win.document.get_feature("mv_1")
    assert (f.dy.mm, f.rz.degrees, f.about) == (-25.4, -90.0, "origin")
    assert low(win) == pytest.approx([0, -65.4, 0])


def test_a_sketch_on_the_moved_part_goes_along(win):
    """Drawn in the window on the moved top, with a boss on it; then the Move is changed."""
    win.start_tool("move")
    win.tool_panel._angles["rx"].setValue(90.0)
    win.tool_panel.spins["dx"].setValue(30.0)
    win.commit_tool()
    assert win.sketch_on_face_index(_face(win.document, 20, 10, 10))
    ref = win._sketch_face_ref
    assert ref.is_linked and ref.put is not None and ref.put.place == win._last_build.places["ext_1"]
    win.sketch_escape()
    while win.sketch_state != "idle":
        win.cancel_sketch()
    _boss(win.document)
    win.rebuild_document()
    size = np.subtract(*box_of(win._last_build.shape)[::-1])
    open_from_history(win, "mv_1")
    win.tool_panel._angles["rx"].setValue(0.0)
    win.commit_tool()
    assert np.subtract(*box_of(win._last_build.shape)[::-1])[[0, 2, 1]] == pytest.approx(size, abs=1e-5)
    assert face_at(win._last_build.shape, z=15) >= 0


def test_the_distances_are_in_the_sizes_list(win):
    win.start_tool("move")
    win.tool_panel.spins["dz"].setValue(3.0)
    win.commit_tool()
    assert [r.label for r in list_sizes(win.document) if r.ref.feature_id == "mv_1"] == ["Move X", "Move Y", "Move Z"]


def test_there_must_be_a_part(win):
    win.load_document(PartDocument())
    assert not win.start_tool("move") and "no solid yet" in win._status_label.text()


def test_no_tool_makes_the_window_taller(win):
    """The rows of all tools together were 1500 pixels high, and the window grew with them."""
    win.resize(1100, 700)
    win.show()
    for kind in win.tool_actions:
        assert win.start_tool(kind), kind
        QApplication.processEvents()
        assert win.minimumSizeHint().height() <= 700 and win.height() <= 700, kind
        assert win.cancel_tool()

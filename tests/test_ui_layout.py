"""The main window: tools with icon and name at the left (or on top), and only the panels open that are needed."""

import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cad_core.modeling.features import OperationType
from tests.test_tools_core import face_at, plate
from ui_desktop.app import create_application
from ui_desktop.commands import COMMANDS
from ui_desktop.main_window import CadMainWindow
from ui_desktop.viewport import SelectionInfo
from ui_desktop.window_layout import ON_TOP_KEY


def settle():
    for _ in range(5):
        QApplication.processEvents()


@pytest.fixture
def win():
    create_application([])
    w = CadMainWindow(init_vtk=False)
    w.load_document(plate())
    w.resize(1500, 900)
    w.show()
    settle()
    yield w
    w.close()
    QSettings().remove(ON_TOP_KEY)


def _place(widget, win):
    return widget.mapTo(win, QPoint(0, 0))


def _reachable(tools):
    out = set()
    for button in tools.all_buttons().values():
        assert button.text() and not button.icon().isNull()
        out |= {a.property("command") for a in (button.menu().actions() if button.menu() is not None else [button.defaultAction()])}
    return out


def test_every_tool_has_a_button_with_its_icon_and_name(win):
    assert list(win.part_tools.groups) == ["Sketch", "Create", "Modify", "Inspect", "Print"]
    tools = _reachable(win.part_tools)
    assert tools <= set(COMMANDS)
    elsewhere = {"new", "open", "save", "sample_bracket", "sample_pulley", "rebuild", "as_drawn"}  # the File and Model menus, the Printing panel
    assert {c.id for c in COMMANDS.values() if c.where == "part"} - tools == elsewhere
    assert "panel_sizes" in tools
    for button in win.part_tools.all_buttons().values():
        assert button.isVisible() and _place(button, win).x() + button.width() <= _place(win.viewport, win).x()


def test_sketch_tools_only_while_sketching(win):
    assert win.part_tools.isVisible() and not win.sketch_ribbon.isVisible()
    at, size = _place(win.viewport, win), win.viewport.size()
    win.start_sketch_on_plane("XY")
    settle()
    assert win.sketch_ribbon.isVisible() and not win.part_tools.isVisible() and win.sketch_dock.isVisible()
    assert (_place(win.viewport, win), win.viewport.size()) == (at, size)  # nothing jumps
    win.cancel_sketch(confirm=False)
    settle()
    assert win.part_tools.isVisible() and not win.sketch_dock.isVisible()


def test_the_inspector_is_open_while_something_is_chosen(win):
    size = win.viewport.size()
    assert win.history_dock.isVisible() and win.inspector_dock.isHidden()
    face = SelectionInfo("face", face_at(win._last_build.shape, z=10))
    win._on_entity_selected(face)
    settle()
    assert win.inspector_dock.isVisible() and win.viewport.size() == size
    assert _place(win.inspector_dock, win).y() > _place(win.history_dock, win).y() + 50  # below the history, which stays
    win.viewport.selection_cleared.emit()
    assert win.inspector_dock.isHidden()
    win._on_feature_selected("ext_1")
    assert win.inspector_dock.isVisible()
    win._on_feature_selected("")
    assert win.inspector_dock.isHidden()
    win.panel_actions["Inspector"].trigger()  # opened by hand: it stays
    win._on_entity_selected(face)
    win.viewport.selection_cleared.emit()
    assert win.inspector_dock.isVisible()


def test_sizes_and_printing_open_with_their_buttons(win):
    win.part_tools.all_buttons()["sizes"].click()
    settle()
    assert win.sizes_dock.isVisible()
    win.part_tools.all_buttons()["print_check"].click()
    settle()
    assert win.print_dock.isVisible() and not win.print_dock.visibleRegion().isEmpty()  # in front of the sizes
    win.part_tools.all_buttons()["sizes"].click()
    assert win.sizes_dock.isHidden()


def test_the_sizes_of_a_tool_lie_beside_the_tools(win):
    size = win.viewport.size()
    win.edit_solid_feature("hole_1")
    settle()
    panel = win.feature_dock
    assert panel.isVisible() and win.viewport.size() == size
    assert 0 <= panel.x() - _place(win.viewport, win).x() <= 20
    assert win.part_tools.all_buttons()["hole"].property("open") and not win.part_tools.all_buttons()["fillet"].property("open")
    assert not win.part_tools.all_buttons()["export"].isEnabled()
    # drag it by its upper edge: it goes there and never leaves the window
    was = panel.pos()
    QTest.mousePress(panel, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(100, 5))
    QTest.mouseMove(panel, QPoint(250, 65))
    assert panel.pos() == was + QPoint(150, 60)
    QTest.mouseMove(panel, QPoint(5000, 5000))
    assert win.rect().contains(panel.geometry())
    QTest.mouseRelease(panel, Qt.MouseButton.LeftButton)
    win.cancel_solid_feature()
    assert panel.isHidden() and not win.part_tools.all_buttons()["hole"].property("open")
    assert win.part_tools.all_buttons()["export"].isEnabled()
    win.start_tool("move")
    settle()
    assert win.tool_dock.pos() == was  # the next one starts at its place again
    win.cancel_tool()


def test_in_a_small_window_it_leaves_the_view_alone(win):
    win.resize(1000, 640)
    settle()
    win.edit_solid_feature("hole_1")
    settle()
    assert win.feature_dock.x() >= _place(win.viewport, win).x() + win.viewport.width() - 5
    assert win.rect().contains(win.feature_dock.geometry())
    win.cancel_solid_feature()


def test_cut_takes_a_sketch_away(win):
    before = win._last_build.shape
    assert before is not None
    win.start_sketch_on_plane("XY")
    win.sketch_session.sketch.add_circle(win.sketch_session.sketch.add_point(20, 10), 2.0)
    sketch = win.finish_sketch()
    assert sketch and win.command_actions["cut"].shortcut().toString() == "X"
    assert win.start_cut(sketch)
    assert win.feature_session.feature.operation == OperationType.CUT and win.part_tools.all_buttons()["cut"].property("open")
    win.cancel_solid_feature()
    win._new_empty_document()
    assert not win.start_cut() and "no solid" in win._status_label.text()


def test_the_other_layout_can_be_looked_at_and_put_back(win):
    win.act_tools_on_top.trigger()
    settle()
    assert _place(win.part_tools, win).y() + win.part_tools.height() <= _place(win.viewport, win).y()
    assert _place(win.history_dock, win).x() < _place(win.viewport, win).x()
    for button in win.part_tools.all_buttons().values():
        assert win.rect().contains(button.rect().translated(_place(button, win)))
    win.start_tool("move")
    settle()
    assert win.tool_dock.geometry().right() > win.width() - 20
    win.cancel_tool()
    other = CadMainWindow(init_vtk=False)  # the next start
    assert other.tools_on_top and other.act_tools_on_top.isChecked()
    other.close()
    win.reset_layout()
    assert win.tools_on_top
    win.act_tools_on_top.trigger()
    settle()
    assert _place(win.part_tools, win).x() + win.part_tools.width() <= _place(win.viewport, win).x() + 1
    assert _place(win.history_dock, win).x() > _place(win.viewport, win).x() and win.inspector_dock.isHidden()


def test_the_layout_comes_back_with_the_next_start(win):
    win._remembers = True
    win._save_layout()
    win._remembers = False
    other = CadMainWindow(init_vtk=False)
    other.remember_layout()
    other._remembers = False
    other.show()
    settle()
    assert other.part_tools.isVisible() and other.history_dock.isVisible() and other.inspector_dock.isHidden()
    other.close()
    for key in ("window/geometry", "window/state"):
        QSettings().remove(key)

"""The size box of the sketch tools (W / H, L / A, D, ...): always whole inside the drawing area, never on the point.

Mouse positions reach the window in the display pixels of the 3D view, Qt places widgets in its own, larger pixels when
the desktop is scaled (e.g. 1.45x). Every tool step that shows the box is taken from ``HUD_FIELDS``.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtWidgets import QApplication

from cad_core import PartDocument
from cad_core.sketch.editor import dimension_value
from cad_core.sketch.hud import HUD_FIELDS
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow

SCALES = (1.0, 1.45)
BIG, SMALL = (1400, 900), (300, 200)  # the small one ends up as small as the window can get
CLICKS = ((0.45, 0.45), (0.60, 0.45))  # the clicks before the hover, as shares of the view


@pytest.fixture(scope="module")
def window():
    """One window for the whole file: each new one restyles all windows that are still open, also those of other tests."""
    create_application([])
    win = CadMainWindow(init_vtk=False)
    win.show()
    yield win
    win.hide()
    win.deleteLater()


@pytest.fixture
def open_sketch(window, monkeypatch):
    """``open_sketch(scale, size)``: the window with an empty new sketch, on a desktop scaled by ``scale``."""

    def make(scale: float, size: tuple[int, int]) -> CadMainWindow:
        monkeypatch.setattr(window.viewport, "_pixel_ratio", lambda: scale)
        _resize(window, size)
        window.load_document(PartDocument(name="Size box"))
        window._act_new_sketch["XY"].trigger()
        _resize(window, size)
        assert window.sketch_state == "editing" and not window.sketch_session.sketch.entities
        return window

    yield make
    window.cancel_sketch(confirm=False)
    assert window.sketch_state != "editing"


def _resize(win: CadMainWindow, size: tuple[int, int]) -> None:
    win.resize(*size)
    for _ in range(3):
        QApplication.processEvents()


def _display(win: CadMainWindow, scale: float, x: float, y: float) -> tuple[float, float]:
    """The 3D view's pixel (from the bottom left) for a point of the widget (from the top left)."""
    return x * scale, (win.viewport.height() - 1 - y) * scale


def _start(win: CadMainWindow, scale: float, tool: str, step: int) -> None:
    win.set_sketch_tool(tool)
    w, h = win.viewport.width(), win.viewport.height()
    for fx, fy in CLICKS[:step]:
        win.sketch_click_display(*_display(win, scale, fx * w, fy * h))


def _border_points(win: CadMainWindow) -> list[tuple[int, int]]:
    """Corners, edges and a grid between them, in widget pixels."""
    w, h = win.viewport.width(), win.viewport.height()
    xs = [1, 12, w // 4, w // 2, 3 * w // 4, w - 13, w - 2]
    ys = [1, 12, h // 4, h // 2, 3 * h // 4, h - 13, h - 2]
    return [(x, y) for x in xs for y in ys]


@pytest.mark.parametrize("size", [BIG, SMALL], ids=["big", "small"])
@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize(("tool", "step"), sorted(HUD_FIELDS), ids=lambda v: str(v))
def test_the_box_is_whole_and_beside_the_point(open_sketch, monkeypatch, tool, step, scale, size):
    win = open_sketch(scale, size)
    _start(win, scale, tool, step)
    anchors = []
    show = win._show_hud
    monkeypatch.setattr(win, "_show_hud", lambda view: (anchors.append(view and view.anchor_uv), show(view)))
    view_area = win.viewport.rect()
    box = win.sketch_hud
    for x, y in _border_points(win):
        win.sketch_hover_display(*_display(win, scale, x, y))
        where = f"mouse at {(x, y)} in {view_area.size().toTuple()}: box {box.geometry().getRect()}"
        assert box.isVisible() and box.texts, where
        assert view_area.contains(box.geometry()), where
        assert not box.geometry().contains(QPoint(x, y)), where
        # the point can be off the mouse: snapped, or lined up with another one
        px, py = win.display_point_for_uv(*anchors[-1])
        placed = QPoint(round(px / scale), round(win.viewport.height() - 1 - py / scale))
        assert not box.geometry().contains(placed), f"{where}, point at {placed.toTuple()}"


@pytest.mark.parametrize("scale", SCALES)
def test_the_box_stays_near_the_mouse(open_sketch, scale):
    win = open_sketch(scale, BIG)
    _start(win, scale, "rectangle", 1)
    for x, y in _border_points(win):
        win.sketch_hover_display(*_display(win, scale, x, y))
        near = QRect(x - 40, y - 40, 80, 80)
        assert win.sketch_hud.geometry().intersects(near), (x, y, win.sketch_hud.geometry())


@pytest.mark.parametrize("scale", SCALES)
def test_the_box_stays_whole_when_typed_sizes_put_the_point_outside_the_view(open_sketch, scale):
    win = open_sketch(scale, BIG)
    _start(win, scale, "rectangle", 1)
    for x, y in _border_points(win):
        win.sketch_hover_display(*_display(win, scale, x, y))
        for ch in "9999":
            assert win.handle_sketch_key(getattr(Qt.Key, f"Key_{ch}"), ch)
        assert win.sketch_hud.texts[0] == "9999"
        assert win.viewport.rect().contains(win.sketch_hud.geometry()), (x, y, win.sketch_hud.geometry())
        for _ in "9999":
            win.handle_sketch_key(Qt.Key.Key_Backspace)


@pytest.mark.parametrize("scale", SCALES)
def test_the_box_stays_whole_when_the_window_gets_smaller(open_sketch, scale):
    win = open_sketch(scale, BIG)
    _start(win, scale, "rectangle", 1)
    win.sketch_hover_display(*_display(win, scale, win.viewport.width() - 200, win.viewport.height() - 100))
    _resize(win, SMALL)
    assert win.sketch_hud.isVisible()
    assert win.viewport.rect().contains(win.sketch_hud.geometry()), win.sketch_hud.geometry()


@pytest.mark.parametrize("scale", SCALES)
def test_the_name_tip_is_at_the_mouse(open_sketch, scale):
    """The tip that names the line under the mouse is placed with the same step from display to widget pixels."""
    win = open_sketch(scale, BIG)
    w, h = win.viewport.width(), win.viewport.height()
    _start(win, scale, "rectangle", 1)
    win.sketch_click_display(*_display(win, scale, 0.7 * w, 0.2 * h))
    win.set_sketch_tool("select")
    x, y = round(0.7 * w), round(0.32 * h)  # on the right side of the rectangle
    win.sketch_hover_display(*_display(win, scale, x, y))
    assert win.hover_tip.isVisible()
    assert win.hover_tip.geometry().intersects(QRect(x - 40, y - 40, 80, 80)), win.hover_tip.geometry()


@pytest.mark.parametrize("scale", SCALES)
def test_the_value_editor_is_on_its_dimension(open_sketch, scale):
    """Double-click on a dimension: the editor opens on the label."""
    win = open_sketch(scale, BIG)
    _start(win, scale, "rectangle", 1)
    win.sketch_hover_display(*_display(win, scale, 0.7 * win.viewport.width(), 0.2 * win.viewport.height()))
    assert win.handle_sketch_key(Qt.Key.Key_9, "9") and win.handle_sketch_key(Qt.Key.Key_Return)
    session = win.sketch_session
    width = next(c for c in session.sketch.constraints if dimension_value(c) is not None)
    assert win.edit_dimension_inline(width.id)
    px, py = win.display_point_for_uv(*session.dimension_anchor(width))
    label = QPoint(round(px / scale), round(win.viewport.height() - 1 - py / scale))
    assert (win.inline_editor.geometry().center() - label).manhattanLength() <= 4, (win.inline_editor.geometry(), label)

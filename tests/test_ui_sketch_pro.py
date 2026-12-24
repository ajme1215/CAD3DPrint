"""Phase 3A.5 step 4: pro sketching UX in CadMainWindow (offscreen Qt) + GUI-free annotation layout.

Mouse input goes through the window's real handlers in display pixels (``display_point_for_uv`` ->
``sketch_*_display``), keys through ``handle_sketch_key`` / the window's event filter.
"""

import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from cad_core import PartDocument
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.annotations import (
    constraint_glyphs,
    dimension_at,
    dimension_label,
    entities_in_polygon,
    glyph_at,
)
from cad_core.sketch.constraints import (
    DirectionAngleConstraint,
    EqualConstraint,
    LineLengthConstraint,
    ParallelConstraint,
    RadiusConstraint,
    SymmetricConstraint,
)
from cad_core.sketch.editor import ClickInfo, DimensionRequest, SketchEditSession
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchLine
from cad_core.units import DocumentUnits
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.commands import SHORTCUT_ROWS as SKETCH_SHORTCUTS
from ui_desktop.sketch_mode import COLOR_CONFLICT


def _window() -> CadMainWindow:
    create_application([])
    win = CadMainWindow(init_vtk=False)
    win.resize(1400, 900)
    win.viewport.vtk_widget.resize(1000, 700)
    win.load_document(PartDocument(name="Pro"))
    win._act_new_sketch["XY"].trigger()
    assert win.sketch_state == "editing"
    return win


def _xy(win: CadMainWindow, u: float, v: float) -> tuple[float, float]:
    return win.display_point_for_uv(u, v)


def _click(win: CadMainWindow, u: float, v: float, *, shift: bool = False, ctrl: bool = False) -> None:
    x, y = _xy(win, u, v)
    win.sketch_click_display(x, y, shift, ctrl)


def _hover(win: CadMainWindow, u: float, v: float, *, shift: bool = False, ctrl: bool = False) -> None:
    x, y = _xy(win, u, v)
    win.sketch_hover_display(x, y, shift, ctrl)


def _key(win: CadMainWindow, key, text: str = "", mods=Qt.KeyboardModifier.NoModifier) -> bool:
    return win.handle_sketch_key(key, text, mods)


def _type(win: CadMainWindow, text: str) -> None:
    for ch in text:
        assert _key(win, getattr(Qt.Key, f"Key_{ch}", Qt.Key.Key_Period), ch), ch


def _rect(win: CadMainWindow, a=(0.2, 0.1), b=(40.0, 20.0)) -> list[str]:
    """Draw a rectangle; returns its four new line ids."""
    before = set(win.sketch_session.sketch.entities)
    win.set_sketch_tool("rectangle")
    _click(win, *a)
    _click(win, *b)
    sk = win.sketch_session.sketch
    return [e for e, ent in sk.entities.items() if isinstance(ent, SketchLine) and e not in before]


def _drag(win: CadMainWindow, a: tuple[float, float], b: tuple[float, float], *, steps: int = 4, finish: bool = True) -> None:
    xa, ya = _xy(win, *a)
    xb, yb = _xy(win, *b)
    win.sketch_press_display(xa, ya, False, False)
    for i in range(1, steps + 1):
        win.sketch_drag_display(xa + (xb - xa) * i / steps, ya + (yb - ya) * i / steps, False, False)
    if finish:
        win.sketch_release_display(xb, yb, False, False)


# ---------------------------------------------------------------------------
# GUI-free annotation layout
# ---------------------------------------------------------------------------


def _session_rect() -> tuple[SketchEditSession, list[str]]:
    s = SketchEditSession(SketchPlane.XY())
    out = s.add_shape("rectangle", [ClickInfo((0.0, 0.0), snap_point_id="origin"), ClickInfo((40.0, 20.0))])
    return s, list(out.entity_ids)


def test_constraint_glyph_layout_and_hit_test():
    s, ids = _session_rect()
    glyphs = constraint_glyphs(s.sketch, 2.0)
    assert sorted(g.text for g in glyphs) == ["H", "H", "V", "V"]
    bottom = next(g for g in glyphs if g.text == "H" and g.pos[1] < 10)
    assert bottom.pos[0] == pytest.approx(20.0) and bottom.pos[1] == pytest.approx(2.4)  # beside the edge (its left)
    assert glyph_at(glyphs, (20.3, 2.2), 1.0) == bottom.constraint_id
    assert glyph_at(glyphs, (20.0, 10.0), 1.0) is None
    # two constraints on one line stack along it; two-entity constraints get a glyph on each entity
    assert not s.add_constraint("equal", [ids[0], ids[2]]).ok  # opposite sides are equal already: redundant
    assert s.add_constraint("equal", [ids[0], ids[1]]).ok
    glyphs = constraint_glyphs(s.sketch, 2.0)
    eq = [g for g in glyphs if g.text == "="]
    assert len(eq) == 2 and eq[0].constraint_id == eq[1].constraint_id
    h_bottom = next(g for g in glyphs if g.text == "H" and g.pos[1] < 10)
    eq_bottom = next(g for g in eq if g.pos[1] < 10)
    assert eq_bottom.pos[0] - h_bottom.pos[0] == pytest.approx(3.2)


def test_window_selection_inside_and_crossing():
    s, ids = _session_rect()
    circ = s.add_shape("circle", [ClickInfo((70.0, 10.0)), ClickInfo((75.0, 10.0))]).entity_ids[0]
    win_all = [(-5.0, -5.0), (45.0, -5.0), (45.0, 25.0), (-5.0, 25.0)]
    assert sorted(entities_in_polygon(s.sketch, win_all, crossing=False)) == sorted(ids)
    right_strip = [(35.0, -5.0), (45.0, -5.0), (45.0, 25.0), (35.0, 25.0)]
    assert entities_in_polygon(s.sketch, right_strip, crossing=False) == [ids[1]]  # only the right edge is inside
    crossing = sorted(entities_in_polygon(s.sketch, right_strip, crossing=True))
    assert crossing == sorted([ids[0], ids[1], ids[2]])
    # a window through the middle of the circle with no samples inside still crosses it
    thin = [(69.9, 0.0), (70.1, 0.0), (70.1, 20.0), (69.9, 20.0)]
    assert entities_in_polygon(s.sketch, thin, crossing=True) == [circ]


def test_dimension_labels_and_hit_test():
    s, ids = _session_rect()
    s.add_dimension(DimensionRequest("line_length", (ids[0],)), 40.0)
    units = DocumentUnits()
    d1 = s.all_dimensions()[0]
    assert dimension_label(d1, units) == "d1: 40.00 mm"
    assert dimension_at(s, (20.5, 0.4), 2.0) == d1.id
    assert dimension_at(s, (0.0, 10.0), 2.0) is None
    ln = s.add_shape("line", [ClickInfo((60.0, 0.0)), ClickInfo((80.0, 10.0))], {"angle": 30.0}).entity_ids[0]
    ang = next(c for c in s.sketch.constraints if isinstance(c, DirectionAngleConstraint))
    assert dimension_label(ang, units) == "d2: 30°"
    assert ln in s.sketch.entities


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------


def test_shortcuts_switch_tools_and_help_cheat_sheet():
    create_application([])
    idle = CadMainWindow(init_vtk=False)
    assert not idle.sketch_shortcut_actions["L"].isEnabled()  # only while sketching
    idle.close()
    win = _window()
    for key, tool in [("L", "line"), ("R", "rectangle"), ("C", "circle"), ("A", "arc"), ("P", "polyline"),
                      ("T", "trim"), ("O", "offset"), ("D", "dimension")]:
        assert win.sketch_shortcut_actions[key].isEnabled()
        assert win.sketch_shortcut_actions[key].shortcut().toString() == key
        win.sketch_shortcut_actions[key].trigger()
        assert win.sketch_tools.tool == tool and win.sketch_tool_actions[tool].isChecked()
    win.act_sketch_escape.trigger()
    assert win.sketch_tools.tool == "select"
    dlg = win.show_shortcuts()
    assert dlg.table.rowCount() == len(SKETCH_SHORTCUTS)
    keys = [dlg.table.item(r, 0).text() for r in range(dlg.table.rowCount())]
    for k in ("L", "R", "C", "A", "P", "T", "O", "D", "X", "Esc", "Delete"):
        assert k in keys
    assert win.constraint_toolbar.isVisibleTo(win)
    win.act_finish_sketch.trigger()
    assert not win.sketch_shortcut_actions["L"].isEnabled() and not win.constraint_toolbar.isVisibleTo(win)
    win.close()
    assert not dlg.isVisible()  # the cheat sheet closes with the window


def test_hud_typed_values_become_dimensions_through_keys():
    win = _window()
    win.set_sketch_tool("line")
    _click(win, 0.2, 0.1)  # origin
    _hover(win, 30.0, 12.0)
    assert win.sketch_hud.isVisibleTo(win) and win.sketch_hud.labels == ("L", "A")
    _type(win, "25")
    assert _key(win, Qt.Key.Key_Tab)
    _type(win, "30")
    assert win.sketch_hud.texts == ("25", "30")
    assert _key(win, Qt.Key.Key_Return)
    sk = win.sketch_session.sketch
    ln = next(e for e in sk.entities.values() if isinstance(e, SketchLine))
    end = sk.points[ln.end_id]
    assert (end.x, end.y) == pytest.approx((25 * math.cos(math.radians(30)), 12.5), abs=1e-6)
    assert any(isinstance(c, LineLengthConstraint) and c.length.mm == 25.0 for c in sk.constraints)
    assert any(isinstance(c, DirectionAngleConstraint) for c in sk.constraints)
    assert not win.sketch_hud.isVisibleTo(win)
    assert win.sketch_panel.table.rowCount() == 2 and win.sketch_panel.table.item(1, 1).text() == "Angle to X"
    # the real key path: a QKeyEvent on the viewport is routed by the window's event filter
    win.set_sketch_tool("circle")
    _click(win, 60.0, 0.0)
    _hover(win, 64.0, 0.0)
    for ch, k in (("1", Qt.Key.Key_1), ("2", Qt.Key.Key_2)):
        ev = QKeyEvent(QEvent.Type.KeyPress, k, Qt.KeyboardModifier.NoModifier, ch)
        QApplication.sendEvent(win.viewport.vtk_widget, ev)
    assert win.sketch_hud.texts == ("12",)
    QApplication.sendEvent(win.viewport.vtk_widget, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier))
    assert win.sketch_hud.texts == ("1",)
    _type(win, "6")
    _key(win, Qt.Key.Key_Enter)
    circ = next(e for e in win.sketch_session.sketch.entities.values() if isinstance(e, SketchCircle))
    assert circ.radius == pytest.approx(8.0)
    # keys are not swallowed when nothing is being drawn
    win.set_sketch_tool("select")
    assert not _key(win, Qt.Key.Key_5, "5") and not _key(win, Qt.Key.Key_Return)
    win.close()


def test_inference_glyph_and_guides_are_drawn():
    win = _window()
    _rect(win)
    win.set_sketch_tool("line")
    _hover(win, 20.2, 0.3)  # bottom midpoint
    assert win.sketch_overlay.inference_text == "mid"
    _hover(win, 40.3, 47.0)  # straight above the right side: vertical guide from (40, 20)
    assert win.sketch_overlay.guides.line_count > 0
    # Ctrl suppresses snapping and its glyph
    _hover(win, 20.2, 0.3, ctrl=True)
    assert win.sketch_overlay.inference_text == "" and win.sketch_overlay.guides.line_count == 0
    win.close()


def test_constraint_glyphs_select_and_delete():
    win = _window()
    ids = _rect(win)
    glyphs = win.sketch_overlay.glyphs
    assert sorted(g.text for g in glyphs) == ["H", "H", "V", "V"]
    dof = win.sketch_session.dof_analysis().dof
    target = glyphs[0]
    win.set_sketch_tool("select")
    _click(win, *target.pos)
    assert win.sketch_selection == {target.constraint_id}
    assert win.sketch_overlay.glyph_colors[target.constraint_id] != win.sketch_overlay.glyph_colors[glyphs[1].constraint_id]
    win.act_sketch_delete.trigger()
    assert target.constraint_id not in {c.id for c in win.sketch_session.sketch.constraints}
    assert win.sketch_session.dof_analysis().dof == dof + 1
    assert len(ids) == 4 and len(win.sketch_overlay.glyphs) == 3
    win.close()


def test_constraint_toolbar_uses_click_order_and_conflicts_turn_red():
    win = _window()
    win.set_sketch_tool("line")
    _click(win, 0.0, 30.0)
    _click(win, 30.0, 35.0)
    _click(win, 0.0, 50.0)
    _click(win, 25.0, 52.0)
    a, b = [e for e, ent in win.sketch_session.sketch.entities.items() if isinstance(ent, SketchLine)]
    win.set_sketch_tool("select")
    _click(win, 15.0, 32.5)
    _click(win, 12.5, 51.0, ctrl=True)
    assert win.ordered_sketch_selection() == [a, b]
    win.sketch_constraint_actions["parallel"].trigger()
    assert any(isinstance(c, ParallelConstraint) for c in win.sketch_session.sketch.constraints)
    # Symmetric: two points, then the axis line (click order matters)
    win.set_sketch_tool("line")
    _click(win, 100.0, -20.0)
    _click(win, 100.0, 20.0)  # vertical axis (automatic V)
    axis = [e for e in win.sketch_session.sketch.entities if e not in (a, b)][0]
    sk = win.sketch_session.sketch
    win.set_sketch_tool("select")
    ea, eb = sk.points[sk.entities[a].end_id], sk.points[sk.entities[b].end_id]  # (Parallel moved them a bit)
    _click(win, ea.x, ea.y)  # end point of a
    _click(win, eb.x, eb.y, ctrl=True)  # end point of b
    _click(win, 100.0, 5.0, ctrl=True)  # axis
    assert win.ordered_sketch_selection()[:2] == [sk.entities[a].end_id, sk.entities[b].end_id]
    out = win.apply_sketch_constraint("symmetric")
    assert out is not None and out.ok, out.message
    assert any(isinstance(c, SymmetricConstraint) for c in win.sketch_session.sketch.constraints)

    # Conflict: rectangle 40 x 20 with both sides dimensioned, then Equal -> rolled back, named, red
    ids = _rect(win, (200.2, 0.1), (240.0, 20.0))
    values = iter([40.0, 20.0])
    win.sketch_value_provider = lambda req, cur: next(values)
    win.set_sketch_tool("dimension")
    _click(win, 220.0, 0.0)
    _click(win, 240.0, 10.0)
    win.set_sketch_tool("select")
    _click(win, 220.0, 0.0)
    _click(win, 240.0, 10.0, ctrl=True)
    out = win.apply_sketch_constraint("equal")
    assert out is not None and not out.ok
    assert "Conflicting:" in out.message and "Length d" in out.message
    assert win.sketch_overlay.conflict.line_count > 0
    assert COLOR_CONFLICT in win.sketch_overlay.label_colors
    assert not any(isinstance(c, EqualConstraint) for c in win.sketch_session.sketch.constraints)
    # the red highlight goes away with the next successful edit
    win.set_sketch_tool("circle")
    _click(win, 300.0, 0.0)
    _click(win, 305.0, 0.0)
    assert win.sketch_overlay.conflict.line_count == 0 and COLOR_CONFLICT not in win.sketch_overlay.label_colors
    assert len(ids) == 4
    win.close()


def test_window_select_left_to_right_inside_right_to_left_crossing():
    win = _window()
    ids = _rect(win)
    win.set_sketch_tool("circle")
    _click(win, 70.0, 10.0)
    _click(win, 75.0, 10.0)
    win.set_sketch_tool("select")
    _drag(win, (-5.0, 25.0), (45.0, -5.0))  # left -> right: inside
    assert win.sketch_selection == set(ids)
    assert win.sketch_overlay.window_crossing is None  # rubber band removed on release
    _drag(win, (45.0, 25.0), (35.0, -5.0), finish=False)  # right -> left: crossing (drawn dashed)
    assert win.sketch_overlay.window_crossing is True
    x, y = _xy(win, 35.0, -5.0)
    win.sketch_release_display(x, y, False, False)
    sk = win.sketch_session.sketch
    right_side = {e for e in ids if {round(sk.points[p].x) for p in sk.entity_point_ids(e)} == {40}}
    assert len(win.sketch_selection) == 3 and right_side <= win.sketch_selection
    win.close()


def test_drag_solve_in_viewport_keeps_dimensions_and_is_one_undo_step():
    win = _window()
    ids = _rect(win)
    win.sketch_value_provider = lambda req, cur: 40.0
    win.set_sketch_tool("dimension")
    _click(win, 20.0, 0.0)
    win.set_sketch_tool("select")
    depth = win.sketch_session.history.undo_depth
    _drag(win, (40.0, 20.0), (55.0, 30.0), finish=False)
    win._flush_sketch_drag()  # the coalescing timer would do this on the next event-loop pass
    assert win.sketch_session.dragging
    x, y = _xy(win, 55.0, 30.0)
    win.sketch_release_display(x, y, False, False)
    sk = win.sketch_session.sketch
    corner = max(sk.points.values(), key=lambda p: p.x + p.y)
    assert (corner.x, corner.y) == pytest.approx((40.0, 30.0), abs=1e-6)  # width dimension held
    assert win.sketch_session.history.undo_depth == depth + 1 and win.sketch_session.history.undo_label == "Drag"
    win.undo()
    corner = max(win.sketch_session.sketch.points.values(), key=lambda p: p.x + p.y)
    assert (corner.x, corner.y) == pytest.approx((40.0, 20.0), abs=1e-6)
    # Esc during a drag puts the geometry back
    _drag(win, (40.0, 20.0), (60.0, 45.0), finish=False)
    win._flush_sketch_drag()
    win.sketch_escape()
    corner = max(win.sketch_session.sketch.points.values(), key=lambda p: p.x + p.y)
    assert (corner.x, corner.y) == pytest.approx((40.0, 20.0), abs=1e-6)
    assert not win.sketch_session.dragging and len(ids) == 4
    win.close()


def test_double_click_dimension_edits_inline_and_dimension_tool_uses_inline_editor():
    win = _window()
    ids = _rect(win)
    assert win.sketch_value_provider is None
    win.set_sketch_tool("dimension")
    _click(win, 20.0, 0.0)  # no provider: the inline editor opens with the current value
    ed = win.inline_editor
    assert ed.isVisibleTo(win) and ed.text() == "40"
    assert not _key(win, Qt.Key.Key_5, "5")  # keys go to the editor, not the HUD
    ed.setText("50")
    ed.returnPressed.emit()
    assert not ed.isVisibleTo(win)
    d1 = next(c for c in win.sketch_session.sketch.constraints if isinstance(c, LineLengthConstraint))
    assert d1.length.mm == pytest.approx(50.0)
    # double-click the label: edit in place
    x, y = _xy(win, *win.sketch_session.dimension_anchor(d1))
    win.sketch_double_click_display(x, y)
    assert ed.isVisibleTo(win) and ed.text() == "50"
    ed.setText("62.5")
    ed.returnPressed.emit()
    assert d1.length.mm == pytest.approx(62.5)
    # Esc cancels the editor (and nothing changes)
    win.edit_dimension_inline(d1.id)
    ed.setText("1")
    win.sketch_escape()
    assert not ed.isVisibleTo(win) and d1.length.mm == pytest.approx(62.5)
    # angle dimension: Shift+click a line, click a second one, type degrees
    win.set_sketch_tool("line")
    _click(win, 100.0, 0.0)
    _click(win, 120.0, 10.0)
    win.set_sketch_tool("dimension")
    _click(win, 31.0, 0.0, shift=True)  # bottom edge
    _click(win, 110.0, 5.0)
    assert ed.isVisibleTo(win) and ed.text().startswith("26.5")
    ed.setText("45")
    ed.returnPressed.emit()
    labels = win.sketch_overlay.label_texts
    assert any(t.endswith("45°") for t in labels)
    assert len(ids) == 4
    win.close()


def test_modify_tools_fillet_trim_and_offset_from_the_window():
    win = _window()
    ids = _rect(win)
    win.set_sketch_tool("fillet")
    _hover(win, 40.0, 20.0)
    assert win.sketch_hud.isVisibleTo(win) and win.sketch_hud.labels == ("R",)
    _type(win, "4")
    _click(win, 40.0, 20.0)
    arc = next(e for e in win.sketch_session.sketch.entities.values() if isinstance(e, SketchArc))
    rad = next(c for c in win.sketch_session.sketch.constraints if isinstance(c, RadiusConstraint))
    assert rad.radius.mm == 4.0 and arc.id == rad.entity_id
    # Offset: type the distance, click the chain on the outside
    win.sketch_shortcut_actions["O"].trigger()
    _type(win, "3")
    _key(win, Qt.Key.Key_Return)  # Enter keeps the typed value
    _click(win, 20.0, 0.0)
    n_lines = sum(isinstance(e, SketchLine) for e in win.sketch_session.sketch.entities.values())
    assert win.last_sketch_outcome.ok, win.last_sketch_outcome.message
    assert n_lines == 8
    # Trim: a line across the rectangle, then trim its outside piece
    win.set_sketch_tool("line")
    _click(win, 20.0, -20.0)
    _click(win, 20.0, 40.0)
    win.sketch_shortcut_actions["T"].trigger()
    _click(win, 20.0, 35.0)
    assert win.last_sketch_outcome.ok, win.last_sketch_outcome.message
    assert len(ids) == 4
    win.close()


def test_polyline_arc_toggle_construction_and_patterns():
    win = _window()
    win.sketch_shortcut_actions["P"].trigger()
    _click(win, 0.2, 0.1)
    _click(win, 30.0, 0.0)
    assert win.sketch_tools.pending  # the chain continues
    win.sketch_shortcut_actions["A"].trigger()  # in a polyline: tangent-arc mode, not the Arc tool
    assert win.sketch_tools.tool == "polyline" and win.sketch_tools.arc_mode
    _click(win, 30.0, 20.0)
    sk = win.sketch_session.sketch
    assert sum(isinstance(e, SketchArc) for e in sk.entities.values()) == 1
    assert _key(win, Qt.Key.Key_Return) and not win.sketch_tools.pending  # Enter ends the chain
    line_id = next(e for e, ent in sk.entities.items() if isinstance(ent, SketchLine))
    win.set_sketch_tool("select")
    _click(win, 15.0, 0.0)
    assert win.sketch_selection == {line_id}
    win.sketch_shortcut_actions["X"].trigger()
    assert win.sketch_session.sketch.entities[line_id].construction
    # linear pattern of a circle via the menu action
    win.set_sketch_tool("circle")
    _click(win, 0.0, 50.0)
    _click(win, 3.0, 50.0)
    circ = next(e for e, ent in win.sketch_session.sketch.entities.items() if isinstance(ent, SketchCircle))
    win.set_sketch_tool("select")
    _click(win, 3.0, 50.0)
    assert win.sketch_selection == {circ}
    win.sketch_pattern_provider = lambda kind: {"count": 3, "dx_mm": 10.0, "dy_mm": 0.0}
    win.act_linear_pattern.trigger()
    assert win.last_sketch_outcome.ok
    assert sum(isinstance(e, SketchCircle) for e in win.sketch_session.sketch.entities.values()) == 3
    win.close()


def test_viewport_style_routes_click_drag_double_click_and_swallows_vtk_keys():
    """The VTK interactor style, driven headless through a generic interactor."""
    from vtkmodules.vtkRenderingUI import vtkGenericRenderWindowInteractor

    from ui_desktop.viewport import CadViewportWidget, _CadInteractorStyle

    create_application([])
    vp = CadViewportWidget(init_vtk=False)
    vp.sketch_input_enabled = True
    iren = vtkGenericRenderWindowInteractor()
    style = _CadInteractorStyle(vp)
    iren.SetInteractorStyle(style)
    got: list[tuple[str, tuple]] = []
    for name in ("sketch_clicked", "sketch_pressed", "sketch_dragged", "sketch_released", "sketch_double_clicked"):
        getattr(vp, name).connect(lambda *a, n=name: got.append((n, a)))

    def ev(kind: str, x: int, y: int, repeat: int = 0, key: str = chr(0)) -> None:
        iren.SetEventInformation(x, y, 0, 0, key, repeat, None)
        iren.InvokeEvent(kind)

    # a small wobble is still a click
    ev("LeftButtonPressEvent", 10, 10)
    ev("MouseMoveEvent", 12, 11)
    ev("LeftButtonReleaseEvent", 12, 11)
    assert [n for n, _ in got] == ["sketch_pressed", "sketch_clicked"]
    got.clear()
    # past the threshold it is a drag: press, moves, release (no click)
    ev("LeftButtonPressEvent", 10, 10)
    ev("MouseMoveEvent", 30, 10)
    ev("MouseMoveEvent", 40, 12)
    ev("LeftButtonReleaseEvent", 40, 12)
    assert [n for n, _ in got] == ["sketch_pressed", "sketch_dragged", "sketch_dragged", "sketch_released"]
    assert got[-1][1][:2] == (40.0, 12.0)
    got.clear()
    # the second press of a double-click
    ev("LeftButtonPressEvent", 10, 10, repeat=1)
    ev("LeftButtonReleaseEvent", 10, 10)
    assert got == [("sketch_double_clicked", (10.0, 10.0))]
    # VTK's own key bindings ('3' = stereo, 'e' = exit, ...) are off while sketching, on otherwise
    calls: list[int] = []
    style.OnChar = lambda: calls.append(1)  # type: ignore[method-assign]
    ev("CharEvent", 10, 10, key="3")
    assert calls == []
    vp.sketch_input_enabled = False
    ev("CharEvent", 10, 10, key="3")
    assert calls == [1]

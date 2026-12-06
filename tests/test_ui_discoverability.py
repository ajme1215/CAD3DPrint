"""Hand-test feedback item 11 (discoverability): tool panel, command line, constraints both ways, right-click
menu, hover names, Quick tips. Offscreen window tests."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication, QToolButton

from cad_core import PartDocument
from cad_core.sketch.editor import CONSTRAINT_KINDS
from cad_core.sketch.entities import SketchLine
from cad_core.sketch.tool_state import SKETCH_TOOLS
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.sketch_mode import COLOR_HOVER


def _window(*, show: bool = False) -> CadMainWindow:
    create_application([])
    QSettings().remove("ui/quick_tips_dismissed")
    win = CadMainWindow(init_vtk=False)
    win.resize(1400, 900)
    win.viewport.vtk_widget.resize(1000, 700)
    if show:
        win.show()
        QApplication.processEvents()
    win.load_document(PartDocument(name="Discover"))
    return win


def _xy(win, u, v):
    return win.display_point_for_uv(u, v)


def _click(win, u, v, ctrl=False):
    x, y = _xy(win, u, v)
    win.sketch_click_display(x, y, False, ctrl)


def _two_free_lines(win) -> list[str]:
    win._act_new_sketch["XY"].trigger()
    win.set_sketch_tool("line")
    _click(win, 0.0, 0.0)
    _click(win, 30.0, 11.0)
    win.sketch_escape()
    win.set_sketch_tool("line")
    _click(win, 0.0, 40.0)
    _click(win, 13.0, 70.0)
    win.sketch_escape()
    win.set_sketch_tool("select")
    sk = win.sketch_session.sketch
    lines = [k for k, e in sk.entities.items() if isinstance(e, SketchLine)]
    assert len(lines) == 2
    return lines


def _count(win, cls_name: str) -> int:
    return sum(type(c).__name__ == cls_name for c in win.sketch_session.sketch.constraints)


def test_tool_panel_groups_icons_tooltips_and_nothing_hidden_when_narrow():
    win = _window(show=True)
    win._act_new_sketch["XY"].trigger()
    QApplication.processEvents()
    rb = win.sketch_ribbon
    assert rb.isVisibleTo(win) and win.sketch_toolbar is rb
    assert {"Draw", "Modify", "Constrain", "Dimension", "Sketch"} <= set(rb.groups)
    assert win.constraint_toolbar is rb.groups["Constrain"]
    # every tool and constraint is reachable: a button, or an entry in a group's dropdown
    reachable = set()
    for btn in rb.all_buttons().values():
        if btn.defaultAction() is not None:
            reachable.add(btn.defaultAction())
        if btn.menu() is not None:
            reachable.update(btn.menu().actions())
    for tool in SKETCH_TOOLS:
        assert win.sketch_tool_actions[tool] in reachable, tool
    for kind in CONSTRAINT_KINDS:
        assert win.sketch_constraint_actions[kind] in reachable, kind
    # icon + text, rich tooltip with name / shortcut / how-to
    line_btn = rb.groups["Draw"].buttons["line"]
    assert line_btn.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon
    assert not line_btn.icon().isNull() and line_btn.text() == "Line"
    tip = win.sketch_tool_actions["line"].toolTip()
    assert "<b>Line</b>" in tip and "(L)" in tip and "start point" in tip
    # the panel wraps onto more rows instead of hiding tools
    assert rb.flow.rows(700) > rb.flow.rows(4000) >= 1
    for width in (700, 1400):
        win.resize(width, 900)
        QApplication.processEvents()
        for title, group in rb.groups.items():
            geo = group.geometry()
            assert geo.right() <= rb.width() and geo.bottom() <= rb.height(), (width, title)
    win.close()


def test_command_line_follows_the_tool_and_f1_opens_the_shortcuts():
    win = _window()
    assert "Start a sketch" in win.command_line.text
    win._act_new_sketch["XY"].trigger()
    assert win.command_line.text.startswith("Select")
    win.set_sketch_tool("rectangle")
    assert "corner" in win.command_line.text.lower()
    assert win.act_shortcuts.shortcut().toString() == "F1"
    win.command_line.shortcuts_requested.emit()
    assert win.shortcuts_dialog is not None and win.shortcuts_dialog.isVisible()
    win.shortcuts_dialog.close()
    win.cancel_sketch()
    assert "Start a sketch" in win.command_line.text


def test_constraint_preselect_then_tool_applies_at_once():
    win = _window()
    lines = _two_free_lines(win)
    _click(win, 15.0, 5.5)
    _click(win, 6.5, 55.0, ctrl=True)
    assert set(win.ordered_sketch_selection()) == set(lines)
    out = win.apply_sketch_constraint("equal")
    assert out is not None and out.ok
    assert _count(win, "EqualConstraint") == 1 and win.constraint_pick is None


def test_constraint_tool_then_pick_guides_rejects_and_auto_applies():
    win = _window()
    _two_free_lines(win)
    win.sketch_constraint_actions["parallel"].trigger()
    assert win.constraint_pick is not None
    assert win.command_line.text.startswith("Parallel: select 2 lines (0/2 selected)")
    _click(win, 15.0, 5.5)
    assert "(1/2 selected)" in win.command_line.text
    _click(win, 200.0, 200.0)  # empty space: ignored, the prompt says so
    assert "Nothing there" in win.command_line.text and "(1/2 selected)" in win.command_line.text
    _click(win, 6.5, 55.0)  # the second line completes it: applied without Enter
    assert _count(win, "ParallelConstraint") == 1
    # the command stays active for the next pair; Esc ends it
    assert win.constraint_pick is not None and "(0/2 selected)" in win.command_line.text
    win.sketch_escape()
    assert win.constraint_pick is None and win.command_line.text.startswith("Select")
    assert win.sketch_state == "editing"


def test_constraint_pick_enter_applies_a_complete_set():
    from cad_core.sketch.commands import ConstraintPick

    win = _window()
    lines = _two_free_lines(win)
    sk = win.sketch_session.sketch
    win.sketch_constraint_actions["horizontal"].trigger()
    _click(win, 15.0, 5.5)  # one line is a complete Horizontal: applied at once
    assert _count(win, "HorizontalConstraint") == 1
    win.sketch_escape()
    # Enter with an incomplete set: consumed, nothing applied, the prompt is repeated
    win.sketch_constraint_actions["parallel"].trigger()
    _click(win, 6.5, 55.0)  # the second line (the first one turned horizontal)
    assert win.handle_sketch_key(Qt.Key.Key_Return, "\r")
    assert _count(win, "ParallelConstraint") == 0 and "(1/2 selected)" in win.command_line.text
    # Enter with a complete set applies it
    win.constraint_pick = ConstraintPick.start(sk, "parallel", lines)
    assert win.constraint_pick.complete
    assert win.handle_sketch_key(Qt.Key.Key_Enter, "\r")
    assert _count(win, "ParallelConstraint") == 1


def test_right_click_menu_lists_only_what_fits_the_selection():
    win = _window()
    lines = _two_free_lines(win)
    # right-click on an unselected line selects it first
    x, y = _xy(win, 15.0, 5.5)
    menu = win.build_sketch_context_menu(x, y)
    texts = [a.text() for a in menu.actions() if a.text()]
    assert win.ordered_sketch_selection() == [lines[0]]
    assert "Horizontal" in texts and "Length Dimension" in texts and "Parallel" not in texts
    # two lines: Parallel / Perpendicular / Equal / Angle, nothing for circles
    win.sketch_selection = set(lines)
    win._sketch_sel_order = list(lines)
    texts = [a.text() for a in win.build_sketch_context_menu().actions() if a.text()]
    for t in ("Parallel", "Perpendicular", "Equal", "Angle Dimension", "Delete", "Look At", "Finish Sketch"):
        assert t in texts, t
    for t in ("Tangent", "Concentric", "Midpoint", "Coincident"):
        assert t not in texts, t
    # choosing an entry applies it to the selection
    act = next(a for a in win.last_context_menu.actions() if a.text() == "Perpendicular")
    act.trigger()
    assert _count(win, "PerpendicularConstraint") == 1
    # outside sketch mode there is no sketch menu
    assert win.cancel_sketch(confirm=False)
    assert win.build_sketch_context_menu() is None


def test_hover_names_geometry_and_highlights_constraint_glyphs():
    win = _window()
    lines = _two_free_lines(win)
    x, y = _xy(win, 15.0, 5.5)
    win.sketch_hover_display(x, y, False, False)
    assert win.hover_tip_text.startswith("Line") and "free to move" in win.hover_tip_text
    win.sketch_selection = set(lines)
    win._sketch_sel_order = list(lines)
    assert win.apply_sketch_constraint("parallel").ok
    glyph = next(g for g in win.sketch_overlay.glyphs)
    gx, gy = _xy(win, *glyph.pos)
    win.sketch_hover_display(gx, gy, False, False)
    assert win.hover_tip_text.startswith("Parallel: ")
    assert win.sketch_overlay.hover_glyph_id == glyph.constraint_id
    assert win.sketch_overlay.drawn_glyph_color(glyph.constraint_id) == tuple(round(c, 3) for c in COLOR_HOVER)
    # moving away restores it and clears the tip
    ex, ey = _xy(win, 300.0, 300.0)
    win.sketch_hover_display(ex, ey, False, False)
    assert win.hover_tip_text == "" and win.sketch_overlay.hover_glyph_id is None
    assert win.sketch_overlay.drawn_glyph_color(glyph.constraint_id) != tuple(round(c, 3) for c in COLOR_HOVER)


def test_quick_tips_show_on_first_sketch_and_dont_show_again_persists():
    win = _window(show=True)
    win._act_new_sketch["XY"].trigger()
    assert win.quick_tips.isVisible()
    win.quick_tips.chk_dont_show.setChecked(True)
    win.quick_tips.btn_close.click()
    assert not win.quick_tips.isVisible()
    assert QSettings().value("ui/quick_tips_dismissed", False, type=bool)
    win.cancel_sketch()
    win.close()
    # a new window remembers it; Help > Quick Tips still opens them
    win2 = CadMainWindow(init_vtk=False)
    win2.show()
    win2._act_new_sketch["XY"].trigger()
    assert not win2.quick_tips.isVisible()
    win2.act_quick_tips.trigger()
    assert win2.quick_tips.isVisible()
    win2.close()
    QSettings().remove("ui/quick_tips_dismissed")


def test_tool_buttons_are_tool_buttons_with_icons_everywhere():
    win = _window()
    win._act_new_sketch["XY"].trigger()
    for key, btn in win.sketch_ribbon.all_buttons().items():
        assert isinstance(btn, QToolButton)
        assert not btn.icon().isNull(), key
        assert btn.toolTip(), key

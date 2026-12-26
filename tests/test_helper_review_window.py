"""What the review of 2026-12-25 found in the helper's window: typed sizes lost, answers at a bad moment, a window that stands still."""

from __future__ import annotations

import threading
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import assistant.engine as em
import ui_desktop.helper_mode as hm
from cad_core.modeling.features import ExtrudeFeature
from sketch_ingest.local_ai import QtSettingsAdapter
from tests.test_ui_helper import CORNERS, FORMS, click_face, face_at, form, pump, said, say, type_in, win  # noqa: F401
from ui_desktop.worker_utils import wait_for_detached_workers


def think(win, sentence):
    win.helper_engine.gate = threading.Event()
    assert win.ask_helper(sentence)


def answer(win):
    win.helper_engine.gate.set()
    pump(lambda: win._helper_worker is None)


@pytest.mark.parametrize("sentence", ["a hole in the middle", CORNERS])
def test_a_half_typed_size_is_not_taken(win, sentence):
    win._open_panel(win.sizes_dock)
    think(win, sentence)
    t = win.sizes_panel.table  # row 0: the 10 mm of the Extrude
    row = next(r for r in range(t.rowCount()) if t.item(r, 1).text() == "10 mm")
    t.setFocus()
    t.setCurrentCell(row, 1)
    t.editItem(t.item(row, 1))
    QTest.keyClicks(QApplication.focusWidget(), "1")  # on the way to 12
    answer(win)
    ext = next(f for f in win.document.features if isinstance(f, ExtrudeFeature))
    assert ext.distance.mm == 10


@pytest.mark.parametrize("at_once", [True, False])
@pytest.mark.parametrize("kind, field", [("countersunk", "csk_diameter"), ("counterbored", "cbore_diameter")])
def test_a_typed_head_size_stays(win, monkeypatch, kind, field, at_once):
    s = f"a {kind} hole in the middle"
    monkeypatch.setitem(FORMS, s, form(place="middle"))
    say(win, s)
    if "rim_depth" in win.helper_card.boxes:
        type_in(win, "rim_depth", "4", enter=False)
    type_in(win, "rim_width", "9 mm", enter=not at_once)
    type_in(win, "depth", "8", enter=False)
    type_in(win, "size", "M3")
    assert getattr(win.feature_session.feature, field).mm == 9


def test_no_holes_in_a_part_hidden_while_it_thinks(win):
    think(win, CORNERS)
    win.set_body_visible(win.displayed_body_names()[0], False)
    answer(win)
    assert win.sketch_state == "idle"


def test_cancel_does_not_hold_the_window(win, monkeypatch):
    """Asking Windows about the graphics card can take seconds and cannot be interrupted."""
    begun, go_on = threading.Event(), threading.Event()
    win.helper_engine = em.HelperEngine(QtSettingsAdapter(win.settings))
    monkeypatch.setattr(em, "detect_hardware_profile", lambda: (begun.set(), go_on.wait(20)))
    win.ask_helper(CORNERS)
    assert begun.wait(5)
    start = time.monotonic()
    win.cancel_helper()
    took = time.monotonic() - start
    go_on.set()
    assert wait_for_detached_workers() and took < 0.5


def test_the_card_follows_the_view(win):
    win.document.lay_flat = None
    win.start_lay_flat()
    click_face(win, x=0)
    win.viewport.clear_selection()
    say(win, "a hole in the middle")
    win.show_on_bed(False)
    top = face_at(win._last_build.shape, z=10)
    assert win._helper_order is None or win._helper_found.face == top


def test_a_choice_that_cannot_be_used_says_why(win, monkeypatch):
    s = "a hole 6 and 12"
    monkeypatch.setitem(FORMS, s, form())
    say(win, s)
    type_in(win, "size", "6", enter=False)
    next(b for b in win.helper_card.buttons["number"] if b.text() == "Width of the hole").click()
    assert "known" in said(win) + win._status_label.text()


def test_the_reason_is_in_the_log(win, tmp_path, monkeypatch):
    b = tmp_path / "bad"
    b.write_text("#!/bin/sh\necho missing library\nexit 127\n")
    b.chmod(0o755)
    (tmp_path / "m").write_bytes(b"x")
    monkeypatch.setattr(em, "get_installed_paths", lambda *a, **k: (b, tmp_path / "m", tmp_path / "m"))
    win.helper_engine = em.HelperEngine(QtSettingsAdapter(win.settings))
    logged = []
    monkeypatch.setattr(hm, "log_handled_exception", logged.append)
    say(win, CORNERS)
    assert "did not answer" in win._status_label.text() and logged


def test_the_line_does_not_keep_the_keys_of_a_tool(win):
    say(win, "a hole in the middle")
    win.start_tool("measure")
    assert QApplication.focusWidget() is not win.helper_line.edit


def test_the_answer_is_shown_when_the_typing_is_over(win):
    think(win, "a hole in the middle")
    win.tool_search.setFocus()
    QTest.keyClicks(win.tool_search, "shel")
    answer(win)
    assert win._helper_order is None and "finished what you are typing" in win._status_label.text()
    win.viewport.setFocus()
    pump(lambda: win._helper_order is not None)
    assert "How wide is the hole?" in said(win) and win.tool_search.text() == "shel"


@pytest.mark.parametrize("held", [False, True])
def test_escape_in_the_view_cancels_the_thinking(win, held):
    think(win, "a hole in the middle")
    if held:
        win.tool_search.setFocus()
        answer(win)
    win.sketch_escape()
    assert win._helper_worker is None and win._helper_held is None and "cancelled" in win._status_label.text() and not win.act_sketch_escape.isEnabled()
    win.helper_engine.gate.set()
    win.viewport.setFocus()
    QTest.qWait(300)
    assert win._helper_order is None

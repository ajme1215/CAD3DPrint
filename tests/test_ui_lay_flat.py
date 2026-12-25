"""Lay Flat in the window (offscreen): choose a face, see the part on the bed, check, better side, undo, save, export."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog, QMessageBox

from cad_core import PartDocument
from cad_core.units import Unit
from tests.test_print_checks import _box, _ledge
from tests.test_tools_core import edge_at, face_at, plate, round_face_at
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.viewport import SelectionInfo


@pytest.fixture
def win(tmp_path):
    create_application([])
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "settings"))
    QSettings().clear()
    w = CadMainWindow(init_vtk=False)
    w.load_document(plate())
    yield w
    w.close()


def click(win, face: int) -> None:
    win._on_entity_selected(SelectionInfo("face", face))


def shape(win):
    return win._last_build.shape


def shown_size(win) -> tuple[float, ...]:
    return tuple(np.ptp(win.viewport.display_mesh.vertices, axis=0))


def lay(win, **where) -> None:
    assert win.start_lay_flat()
    click(win, face_at(shape(win), **where))
    assert win.sketch_state == "idle"


def test_click_a_face_and_the_part_stands_on_it(win):
    features, steps = win.document.to_dict()["features"], win.doc_history.undo_depth
    win.act_lay_flat.trigger()
    assert win.sketch_state == "lay_flat" and "click the flat face" in win.command_line.text and not win.feature_tree.isEnabled()
    click(win, round_face_at(shape(win), 10, 10))
    assert win.sketch_state == "lay_flat" and "flat face" in win._status_label.text() and win.document.lay_flat is None
    click(win, face_at(shape(win), x=0))
    assert win.sketch_state == "idle" and shown_size(win) == pytest.approx((10, 20, 40)) and win.viewport.bed is not None
    assert win.viewport.display_mesh.vertices[:, 2].min() == pytest.approx(0) and win.act_on_bed.isChecked()
    assert win.document.to_dict()["features"] == features and win.doc_history.undo_depth == steps + 1
    assert "you chose" in win.print_panel.lbl_stands.text()


def test_escape_changes_nothing(win):
    data, steps = win.document.to_dict(), win.doc_history.undo_depth
    win.start_lay_flat()
    win.sketch_escape()
    assert win.sketch_state == "idle" and win.document.to_dict() == data and win.doc_history.undo_depth == steps


def test_undo_redo_and_stand_as_drawn(win):
    lay(win, x=0)
    assert win.undo() and win.document.lay_flat is None and shown_size(win) == pytest.approx((40, 20, 10))
    assert not win.print_panel.btn_as_drawn.isEnabled()
    assert win.redo() and win.document.lay_flat is not None and shown_size(win) == pytest.approx((10, 20, 40))
    win.print_panel.btn_as_drawn.click()
    assert win.document.lay_flat is None and shown_size(win) == pytest.approx((40, 20, 10))
    assert win.undo() and shown_size(win) == pytest.approx((10, 20, 40))


def test_it_is_saved_and_opened_again(win, tmp_path):
    lay(win, x=0)
    path = win.document.save_json(tmp_path / "part.cadproj.json")
    win.load_document(PartDocument.load_json(path))
    assert not win.on_bed and shown_size(win) == pytest.approx((40, 20, 10)) and "you chose" in win.print_panel.lbl_stands.text()
    win.print_panel.chk_on_bed.click()
    assert win.on_bed and win.act_on_bed.isChecked() and shown_size(win) == pytest.approx((10, 20, 40))


@pytest.mark.parametrize("start", [
    lambda w: w.start_tool("shell"), lambda w: w.start_solid_feature("fillet", edge_index=edge_at(shape(w), 20, 0, 10)),
    lambda w: w.start_sketch_on_plane("XY"), lambda w: w.start_sketch_on_face(), lambda w: w.edit_sketch("sk_1"),
    lambda w: w.sketch_on_face_index(face_at(shape(w), z=10)), lambda w: w.edit_solid_feature("ext_1"),
])
def test_the_model_is_worked_on_where_it_is_drawn(win, start):
    lay(win, x=0)
    assert start(win) is not False and win.sketch_state != "idle"
    assert not win.on_bed and win.viewport.bed is None and shown_size(win) == pytest.approx((40, 20, 10), abs=0.1)
    win.load_document(plate())
    assert win.sketch_state == "idle" and shown_size(win) == pytest.approx((40, 20, 10))


def test_the_sketches_of_the_design_are_not_drawn_beside_the_bed(win):
    win.document.features[-1].suppressed = True  # its sketch is free then
    win.document.remove_feature("hole_1")
    win.rebuild_document()
    assert win.viewport._ref_sketch_poly.GetNumberOfPoints() > 0
    lay(win, x=0)
    assert win.viewport._ref_sketch_poly.GetNumberOfPoints() == 0
    win.show_on_bed(False)
    assert win.viewport._ref_sketch_poly.GetNumberOfPoints() > 0


def test_a_lost_face_is_said_and_comes_back_with_undo(win):
    p = _box(40, 20, 10)
    top = p.block(10, 5, rects=[(0, 0, 20, 20)])
    win.load_document(p.doc)
    lay(win, z=15)
    win._on_feature_suppressed(top.id, True)
    assert "could not be found again" in win._status_label.text() and "could not be found again" in win.command_line.text
    assert "could not be found again" in win.print_panel.lbl_stands.text() and shown_size(win) == pytest.approx((40, 20, 10))
    win.check_for_printing()
    assert "could not be found again" in win.print_panel.lbl_result.text()
    assert win.undo() and "you chose" in win.print_panel.lbl_stands.text() and win._placement.turns


def test_the_check_is_of_the_part_as_it_stands(win):
    win.load_document(_ledge(8).doc)
    win.check_for_printing()
    assert len(win.print_panel.rows()) == 1
    marks = win.viewport._mark_area_poly
    lay(win, z=14)
    assert win.print_panel.rows() == [] and marks.GetNumberOfPoints() == 0  # the old result is gone
    win.check_for_printing()
    assert win.print_panel.rows() == [] and "Nothing found" in win.print_panel.lbl_result.text()


def test_marks_stay_on_the_part_in_both_views(win):
    win.load_document(_ledge(8).doc)
    lay(win, x=0)  # the short leg sticks out sideways now
    win.print_panel.printer.box_wall.setValue(4.5)  # the 4 mm arm is thin then: marks wherever it stands
    win.check_for_printing()
    assert win.on_bed and win._print_problems
    for on in (True, False):
        win.show_on_bed(on)
        x0, x1, y0, y1, z0, z1 = win.viewport._mark_area_poly.GetBounds() if win.viewport._mark_area_poly.GetNumberOfPoints() else win.viewport._mark_dot_poly.GetBounds()
        part = win.viewport.display_mesh.vertices
        assert (np.array([x0, y0, z0]) >= part.min(axis=0) - 1e-3).all() and (np.array([x1, y1, z1]) <= part.max(axis=0) + 1e-3).all()


def test_the_better_side_button_lays_it_there_and_checks_again(win):
    win.load_document(_ledge(8).doc)
    panel, steps = win.print_panel, win.doc_history.undo_depth
    win.check_for_printing()
    assert not panel.btn_better.isHidden() and "nothing hangs over (now 1 place)" in panel.lbl_better.text()
    panel.btn_better.click()
    assert win.document.lay_flat is not None and win.doc_history.undo_depth == steps + 1 and win.on_bed
    assert panel.rows() == [] and "Nothing found" in panel.lbl_result.text() and panel.btn_better.isHidden()
    assert win.undo() and win.document.lay_flat is None and panel.btn_better.isHidden()


def test_a_part_that_only_fits_lying_down(win):
    win.load_document(_box(20, 20, 100).doc)
    win.print_panel.printer.box_bed[2].setValue(50)
    win.check_for_printing()
    assert "fits the printer" in win.print_panel.lbl_better.text()
    win.print_panel.btn_better.click()
    assert win.print_panel.rows() == []


def test_exports_stand_and_step_does_not(win, tmp_path, monkeypatch):
    from ui_desktop import main_window

    written, said, answer = {}, [], [QMessageBox.StandardButton.Yes]
    for fmt in ("3mf", "stl", "step"):
        real = getattr(main_window, f"export_{fmt}")
        monkeypatch.setattr(main_window, f"export_{fmt}", lambda s, *a, _real=real, _fmt=fmt, **k: (written.__setitem__(_fmt, s), _real(s, *a, **k))[1])
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: said.append(a[2]))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: (said.append(a[2]), answer[0])[1])
    lay(win, x=0)

    def export(fmt, name):
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / f"{name}.{fmt}"), ""))
        win._export_dialog(fmt)
        return (tmp_path / f"{name}.{fmt}").exists()

    from tests.test_lay_flat import box_of

    for fmt, size in (("3mf", (10, 20, 40)), ("stl", (10, 20, 40)), ("step", (40, 20, 10))):
        assert export(fmt, "a")
        low, high = box_of(written[fmt])
        assert high - low == pytest.approx(size, abs=1e-5)
    assert "chosen with Lay Flat" in said[0] and "where it is drawn" in said[2]
    p = _box(40, 20, 10)
    top = p.block(10, 5, rects=[(0, 0, 20, 20)])
    win.load_document(p.doc)
    lay(win, z=15)
    win._on_feature_suppressed(top.id, True)
    answer[0] = QMessageBox.StandardButton.No
    assert not export("stl", "b") and "could not be found again" in said[-1]
    assert export("step", "b")  # nothing to ask there
    answer[0] = QMessageBox.StandardButton.Yes
    assert export("stl", "c")


def test_an_empty_part_and_other_units(win):
    lay(win, x=0)
    win._cmb_units.setCurrentIndex(win._cmb_units.findData(Unit.INCH.value))
    assert win.viewport.bed is not None
    win.print_panel.printer.box_bed[0].setValue(300)
    assert win.viewport.bed[1][0] == pytest.approx(300)
    win.load_document(PartDocument())
    assert not win.start_lay_flat() and win.viewport.bed is None
    win.show_on_bed(True)
    assert win.viewport.bed is None and not win.viewport.has_model


def test_a_changed_limit_does_not_change_the_view(win):
    win.load_document(_ledge(8).doc)
    assert win.lay_flat_on(face_at(win._last_build.shape, x=0))
    win.check_for_printing()
    win.show_on_bed(False)
    win.print_panel.printer.box_bed[2].setValue(180)
    assert not win.on_bed and win.print_panel.has_result
    win.check_for_printing()
    assert win.on_bed


def test_nothing_is_said_about_a_part_that_is_gone(win):
    assert win.lay_flat_on(face_at(win._last_build.shape, x=0)) and win.on_bed
    chosen = win.document.lay_flat
    for f in reversed([f.id for f in win.document.features]):
        win._on_feature_deleted(f)
    assert win.document.lay_flat is None and not win.on_bed and not win.act_on_bed.isChecked()
    assert "no part yet" in win.print_panel.lbl_stands.text() and "Start a sketch" in win.current_prompt()
    while win.document.lay_flat is None:
        assert win.undo()
    assert win.document.lay_flat == chosen and "face you chose" in win.print_panel.lbl_stands.text()

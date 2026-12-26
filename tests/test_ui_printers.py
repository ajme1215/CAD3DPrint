"""The list of printers in the Printing panel: choose by name, any size, own printers, kept on this computer."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox

from cad_core.units import Unit
from print_export.print_checks import Limits
from print_export.printers import CATALOG
from tests.test_print_check_panel import _open, window  # noqa: F401 (fixture)
from tests.test_print_checks import _box, _rib
from ui_desktop.main_window import CadMainWindow
from ui_desktop.printer_store import CUSTOM, PrinterStore


@pytest.fixture()
def box(window):  # noqa: F811
    return window.print_panel.printer


def pick(box, name: str) -> None:
    """As a click in the open list does."""
    i = next(i for i in range(box.cmb_printer.count()) if box.cmb_printer.itemText(i).removesuffix(" (default)") == name)
    box.cmb_printer.setCurrentIndex(i)
    box.cmb_printer.activated.emit(i)


def names(box) -> list[str]:
    return [box.cmb_printer.itemText(i) for i in range(box.cmb_printer.count())]


@pytest.fixture()
def say(monkeypatch):
    """What the user types when asked for a name, one after the other (``None``: Cancel), and what was asked."""
    answers, asked = [], []

    def get_text(_parent, _title, text, _mode, name):
        asked.append((text, name))
        answer = answers.pop(0)
        return (name, False) if answer is None else (answer, True)

    monkeypatch.setattr(QInputDialog, "getText", get_text)
    return answers, asked


def again() -> PrinterStore:
    """The next start of the program."""
    return PrinterStore(QSettings())


# ---- Choosing ------------------------------------------------------------------------------------------


def test_a_printer_is_chosen_by_name_and_its_size_is_filled_in(window, box):  # noqa: F811
    assert box.cmb_printer.currentText() == "Custom size" and window.print_panel.limits() == Limits()
    pick(box, "Prusa MK4S")
    assert [b.value() for b in box.box_bed] == [250, 210, 220] and "250 mm x 210 mm x 220 mm, nozzle 0.4 mm" in box.lbl_size.text()
    assert window.print_panel.limits() == Limits(250, 210, 220)
    assert "prusa3d.com" in box.lbl_source.text() and not box.box_bed[0].isEnabled() and not box.cmb_shape.isEnabled()
    assert box.box_nozzle.isEnabled() and box.cmb_printer.currentText() == "Prusa MK4S"
    assert again().chosen == "prusa_mk4s"


def test_every_printer_of_the_list_can_be_chosen(box):
    for p in CATALOG:
        pick(box, p.name)
        limits = box.store.setup().limits()
        assert (limits.bed_x_mm, limits.bed_y_mm, limits.bed_z_mm, limits.bed_round) == (p.x_mm, p.y_mm, p.z_mm, p.is_round)


def test_the_name_of_a_maker_cannot_be_chosen(box):
    pick(box, "Prusa XL / XL+")
    i = names(box).index("Creality")
    assert not box.cmb_printer.model().item(i).isEnabled()
    pick(box, "Creality")
    assert box.store.chosen == "prusa_xl" and box.cmb_printer.currentText() == "Prusa XL / XL+"


def test_another_printer_checks_the_part_again(window, box):  # noqa: F811
    _open(window, _box(240, 240, 10))
    before = window.document.to_dict()
    window.check_for_printing()
    assert "20 mm too wide" in window.print_panel.rows()[0]
    pick(box, "Bambu Lab A1")
    assert window.print_panel.rows() == [] and "Nothing found" in window.print_panel.lbl_result.text()
    pick(box, "Bambu Lab A1 mini")
    assert "60 mm too wide" in window.print_panel.rows()[0]
    assert window.document.to_dict() == before  # nothing of the printer goes into the project


def test_choosing_custom_opens_the_boxes(box):
    pick(box, "Bambu Lab A1")
    assert box.group.isHidden()
    pick(box, "Custom size")
    assert not box.group.isHidden() and box.box_bed[0].isEnabled() and box.store.setup().limits() == Limits()


def test_the_wheel_does_not_change_the_printer_on_the_way(window, box):  # noqa: F811
    window.show()
    window.print_dock.show()
    pick(box, "Custom size")
    QApplication.processEvents()
    for widget in (box.cmb_printer, box.cmb_shape, box.box_bed[0], box.box_nozzle):
        where = QPointF(widget.rect().center())
        QApplication.sendEvent(widget, QWheelEvent(
            where, QPointF(widget.mapToGlobal(where.toPoint())), QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
        ))
    assert box.store.chosen == CUSTOM and box.store.setup().limits() == Limits()


# ---- Any size ------------------------------------------------------------------------------------------


def test_a_size_and_a_round_bed_can_be_typed(window, box):  # noqa: F811
    box.box_bed[0].setValue(300)
    box.box_bed[1].setValue(150)
    box.cmb_shape.activated.emit(1)
    assert window.print_panel.limits() == Limits(300, 300, 250, bed_round=True)
    assert "Round bed 300 mm wide" in box.lbl_size.text() and box.box_bed[1].isHidden() and box._lbl_width.text() == "Width across:"
    assert again().setup().is_round
    box.cmb_shape.activated.emit(0)
    assert window.print_panel.limits() == Limits(300, 150, 250)  # the depth was not forgotten


def test_the_round_bed_is_drawn_around_the_part(window, box):  # noqa: F811
    _open(window, _box(40, 20, 10))
    pick(box, "Prusa Pro HT90")
    window.show_on_bed(True)
    vp = window.viewport
    assert vp.bed[1:] == ((300, 300), True)
    from vtkmodules.util.numpy_support import vtk_to_numpy

    for poly in (vp._bed_poly, vp._bed_line_poly):
        points = vtk_to_numpy(poly.GetPoints().GetData())
        far = np.linalg.norm(points[:, :2] - (20, 10), axis=1)
        assert far.max() == pytest.approx(150, abs=0.01) and np.ptp(points[:, 0]) == pytest.approx(300, abs=0.01)
    pick(box, "Bambu Lab A1")
    assert vp.bed[1:] == ((256, 256), False)


def test_custom_is_not_lost_when_a_printer_is_chosen(box):
    box.box_bed[0].setValue(333)
    pick(box, "Creality K1")
    box.box_nozzle.setValue(0.6)
    pick(box, "Custom size")
    assert box.store.setup().x_mm == 333 and box.store.setup().nozzle_mm == 0.4
    pick(box, "Creality K1")
    assert box.store.setup().nozzle_mm == 0.6 and again().setup("creality_k1").wall_mm == 1.2


# ---- Nozzle --------------------------------------------------------------------------------------------


def test_the_nozzle_suggests_limits_that_can_be_changed(window, box):  # noqa: F811
    _open(window, _rib(1.0))
    window.check_for_printing()
    assert window.print_panel.rows() == [] and not box.btn_suggested.isEnabled()
    box.box_nozzle.setValue(0.6)
    assert (box.box_wall.value(), box.box_hole.value()) == (1.2, 2.0) and "1 mm thick" in window.print_panel.rows()[0]
    assert "0.6 mm nozzle: walls from 1.2 mm, holes from 2 mm" in box.lbl_suggested.text()
    box.box_wall.setValue(0.9)
    assert window.print_panel.rows() == [] and box.box_hole.value() == 2.0 and box.btn_suggested.isEnabled()
    assert again().setup().wall_mm == 0.9
    box.box_nozzle.stepUp()  # a limit that was typed is not lost; the other one follows
    assert box.box_wall.value() == 0.9 and box.box_hole.value() == 2.5 and "walls from 1.6 mm" in box.lbl_suggested.text()
    box.box_nozzle.stepDown()
    assert box.box_wall.value() == 0.9 and box.box_hole.value() == 2.0
    box.btn_suggested.click()
    assert box.box_wall.value() == 1.2 and not box.btn_suggested.isEnabled() and box.box_nozzle.value() == 0.6


# ---- Own printers --------------------------------------------------------------------------------------


def test_add_rename_and_delete_an_own_printer(box, say, monkeypatch):
    answers, asked = say
    box.box_bed[0].setValue(310)
    answers.append("Workshop")
    box.btn_add.click()
    assert box.cmb_printer.currentText() == "Workshop" and "My printers" in names(box) and not box._mine.isHidden()
    box.box_bed[2].setValue(400)  # its size can be changed, and custom keeps its own
    assert again().setup().z_mm == 400 and again().setup(CUSTOM).z_mm == 250 and again().setup().x_mm == 310
    answers.append("Garage")
    box.btn_rename.click()
    assert asked[-1][1] == "Workshop" and again().setup().name == "Garage" and "Workshop" not in names(box)
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.No)
    box.btn_delete.click()
    assert "Garage" in names(box)
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.Yes)
    box.btn_delete.click()
    assert "Garage" not in names(box) and "My printers" not in names(box) and box.store.chosen == CUSTOM and again().mine() == []
    assert box._mine.isHidden()


def test_a_maker_s_printer_can_be_taken_as_a_start(box, say):
    answers, asked = say
    pick(box, "Prusa Pro HT90")
    box.box_nozzle.setValue(0.8)
    answers.append("Delta")
    box.btn_add.click()
    assert asked[0][1] == "My Prusa Pro HT90"
    setup = again().setup()
    assert (setup.name, setup.x_mm, setup.is_round, setup.nozzle_mm, setup.wall_mm) == ("Delta", 300, True, 0.8, 1.6) and box.box_bed[0].isEnabled()


def test_a_name_that_is_taken_or_empty_is_asked_for_again(box, say):
    answers, asked = say
    answers += ["  ", "bambu lab a1", "x" * 41, "Mine", "mine", None]
    box.btn_add.click()
    assert [text.splitlines()[0] for text, _ in asked] == [
        "Name of the printer:", "Type a name.", "There is a printer with that name already.", "The name is too long: 40 letters at most.",
    ]
    box.btn_add.click()
    assert len(box.store.mine()) == 1 and "already" in asked[-1][0]
    answers.append("MINE")  # the same printer, written another way
    box.btn_rename.click()
    assert box.store.setup().name == "MINE"


# ---- Default -------------------------------------------------------------------------------------------


def test_the_program_starts_with_the_default_printer(window, box):  # noqa: F811
    pick(box, "Elegoo Neptune 4")
    box.chk_default.click()
    pick(box, "Bambu Lab A1")
    assert not box.chk_default.isChecked() and "Elegoo Neptune 4 (default)" in names(box)
    next_time = CadMainWindow(init_vtk=False)
    assert next_time.print_panel.printer.cmb_printer.currentText() == "Elegoo Neptune 4 (default)" and next_time.print_panel.limits().bed_x_mm == 225
    next_time.print_panel.printer.chk_default.click()
    next_time.close()
    assert again().default == "" and again().chosen == "bambu_a1"  # without one: the printer used last


def test_a_deleted_default_is_no_default(box, say, monkeypatch):
    say[0].append("Mine")
    box.btn_add.click()
    box.chk_default.click()
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.Yes)
    box.btn_delete.click()
    assert again().default == "" and again().chosen == CUSTOM


# ---- What is saved -------------------------------------------------------------------------------------


def test_limits_saved_before_there_was_a_list_are_the_custom_size(window):  # noqa: F811
    for name, value in (("bed_x_mm", 256.0), ("wall_mm", 1.1), ("overhang_deg", 50.0)):
        QSettings().setValue("print_checks/" + name, value)
    assert again().setup().limits() == Limits(bed_x_mm=256, wall_mm=1.1, overhang_deg=50) and again().chosen == CUSTOM


def test_damaged_entries_do_no_harm(window):  # noqa: F811
    s = QSettings()
    for key, text in {
        "custom": "{no json", "my_1": "[]", "my_2": '{"name": "No size"}', "my_3": '{"name": "", "x_mm": 9, "y_mm": 9, "z_mm": 9}',
        "my_4": '{"name": "Good", "x_mm": 100, "y_mm": 110, "z_mm": 120, "wall_mm": "NaN", "nozzle_mm": 99, "is_round": "yes"}',
        "my_5": '{"name": "Huge", "x_mm": 1' + "0" * 400 + ', "y_mm": 1, "z_mm": 1}', "my_6": "[" * 100_000,
        "gone_model": '{"nozzle_mm": 0.6}', "prusa_mini": '{"x_mm": 999, "nozzle_mm": 0.25}', "chosen": "gone_model", "default": "my_2",
    }.items():
        s.setValue("printers/" + key, text)
    store = again()
    assert store.chosen == CUSTOM and store.default == "" and store.setup().limits() == Limits()
    assert [store.setup(k).name for k in store.mine()] == ["Good"] and store.setup("my_4").limits() == Limits(100, 110, 120)
    assert store.setup("prusa_mini").x_mm == 180 and store.setup("prusa_mini").nozzle_mm == 0.25


def test_two_open_windows_keep_each_other_s_printers(window):  # noqa: F811
    one, two = again(), again()
    one.add("One")
    two.add("Two")
    assert [again().setup(k).name for k in again().mine()] == ["One", "Two"]


def test_two_open_windows_change_the_same_printer(window):  # noqa: F811
    again().add("Shop")
    one, two = again(), again()
    one.change(x_mm=350.0)
    two.change(wall_mm=1.3)
    assert (again().setup().x_mm, again().setup().wall_mm) == (350, 1.3)
    one.choose("bambu_a1")
    one.set_default(True)
    two.delete()  # it was no default, and the default of the other window stays
    assert again().default == "bambu_a1" and again().mine() == []
    one.add("Same")
    with pytest.raises(ValueError, match="already"):
        two.add("Same")


def test_a_size_that_is_still_being_typed_counts(window, box):  # noqa: F811
    _open(window, _box(200, 200, 10))
    window.show()
    window.print_dock.show()
    pick(box, "Custom size")
    box.box_bed[0].lineEdit().setText("180")
    window.check_for_printing()
    assert window.print_panel.limits().bed_x_mm == 180 and "20 mm too wide" in window.print_panel.rows()[0]
    box.box_bed[0].lineEdit().setText("190")
    window._cmb_units.setCurrentIndex(window._cmb_units.findData(Unit.INCH.value))
    assert window.print_panel.limits().bed_x_mm == 190


def test_a_corner_the_slicer_keeps_free_is_said_at_once(box):
    pick(box, "Bambu Lab P1S")
    assert "18 x 28 mm" in box.lbl_size.text() and box.group.isHidden()


def test_nothing_is_looked_up_online(window, box, monkeypatch):  # noqa: F811
    import socket

    monkeypatch.setattr(socket, "socket", lambda *_a, **_k: pytest.fail("went online"))
    for p in CATALOG:
        box.choose(p.key)


def test_inches(window, box):  # noqa: F811
    window._cmb_units.setCurrentIndex(window._cmb_units.findData(Unit.INCH.value))
    pick(box, "Bambu Lab A1 mini")
    assert '7.087" x 7.087" x 7.087", nozzle 0.4 mm' in box.lbl_size.text() and "mm" in box.box_nozzle.text()
    assert window.print_panel.limits().bed_x_mm == 180
    _open(window, _box(200, 100, 10))
    window._cmb_units.setCurrentIndex(window._cmb_units.findData(Unit.INCH.value))
    window.check_for_printing()
    assert '"' in window.print_panel.rows()[0] and " mm" not in window.print_panel.rows()[0]

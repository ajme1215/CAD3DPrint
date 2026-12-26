"""Tools > Check for Printing: the panel, the marks on the part, and that nothing old is ever shown as true."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings

from cad_core.modeling.document import PartDocument
from cad_core.modeling.features import ExtrudeFeature, HoleFeature
from cad_core.modeling.tool_features import LinearPatternFeature
from cad_core.tessellation import PrintMesh
from cad_core.units import Length, Unit
from print_export.print_checks import Limits
from tests.test_export_review import _block
from tests.test_kernel_review import Part
from tests.test_print_checks import _box, _drilled, _ledge, _rib
from tests.test_tools_core import plate
from ui_desktop.app import create_application

mm = Length.from_mm


@pytest.fixture()
def window(tmp_path):
    create_application([])
    from ui_desktop.main_window import CadMainWindow

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    QSettings().clear()
    win = CadMainWindow(init_vtk=False)
    yield win
    win.cancel_tool()
    win.close()


def _open(window, part) -> None:
    window.load_document(part.doc if isinstance(part, Part) else part)


def _checked(window, part):
    _open(window, part)
    window.check_for_printing()
    return window.print_panel


def _marked(window) -> int:
    """How many triangles and dots are marked on the part right now."""
    vp = window.viewport
    return sum(
        poly.GetNumberOfPoints() if actor.GetVisibility() else 0
        for poly, actor in ((vp._mark_area_poly, vp._mark_area_actor), (vp._mark_dot_poly, vp._mark_dot_actor))
    )


def _lit(window) -> int:
    vp = window.viewport
    return sum(
        poly.GetNumberOfPoints() if actor.GetVisibility() else 0
        for poly, actor in ((vp._lit_area_poly, vp._lit_area_actor), (vp._lit_dot_poly, vp._lit_dot_actor), (vp._lit_line_poly, vp._lit_line_actor))
    )


# ---- What is shown -------------------------------------------------------------------------------------


def test_every_problem_is_a_row_and_is_marked(window):
    panel = _checked(window, _rib(0.6))
    (text,) = panel.rows()
    assert "0.6 mm thick" in text and "1 place" in panel.lbl_result.text() and _marked(window) > 100
    assert _lit(window) == 0
    panel.list.setCurrentRow(0)
    assert _lit(window) > 100
    panel.list.setCurrentRow(-1)
    assert _lit(window) == 0


def test_a_good_part_is_not_called_ready(window):
    panel = _checked(window, _box())
    assert panel.rows() == [] and "Nothing found by these 4 checks" in panel.lbl_result.text() and _marked(window) == 0
    assert "Z" in panel.lbl_about.text() and "Not checked" in panel.lbl_about.text()


def test_overhangs_and_small_holes_mark_their_faces(window):
    assert "3 mm" in _checked(window, _ledge(3)).rows()[0] and _marked(window) >= 6
    assert "1 mm" in _checked(window, _drilled(1)).rows()[0] and _marked(window) > 20


def test_too_big_shows_the_printer_beside_the_part(window):
    panel = _checked(window, _box(300, 250, 40))
    assert "does not fit" in panel.rows()[0]
    panel.list.setCurrentRow(0)
    assert _lit(window) > 8


def test_a_part_that_only_has_to_be_turned_has_no_problem(window):
    panel = _checked(window, _box(300, 10, 10))
    assert "Nothing found" in panel.lbl_result.text() and "turned about 45" in panel.rows()[0]


def test_the_menu_has_the_check_and_it_opens_the_panel(window):
    tools = next(a.menu() for a in window.menuBar().actions() if "Tools" in a.text())
    action = next(a for a in tools.actions() if "Check for Printing" in a.text())
    _open(window, _rib(0.6))
    window.print_dock.hide()
    action.trigger()
    assert not window.print_dock.isHidden() and len(window.print_panel.rows()) == 1


def test_every_row_can_be_read(window):
    """Every second row was white on white."""
    from PySide6.QtGui import QColor

    panel = _checked(window, _drilled(1, h=0.5))
    panel.resize(400, 700)
    assert len(panel.rows()) >= 2
    picture = panel.list.grab().toImage()
    for i in range(panel.list.count()):
        rect = panel.list.visualItemRect(panel.list.item(i))
        assert QColor(picture.pixel(rect.right() - 2, rect.center().y())).lightness() < 128


def test_the_panel_leaves_the_window_small_enough_for_a_laptop(window):
    assert window.minimumSizeHint().height() <= 700


# ---- What could not be checked -------------------------------------------------------------------------


def test_no_part_and_a_broken_mesh_are_never_fine(window, monkeypatch):
    window.load_document(PartDocument(name="Empty"))
    window.check_for_printing()
    assert "Nothing found" not in window.print_panel.lbl_result.text() and "no part" in window.print_panel.lbl_result.text()
    _open(window, _box())
    mesh = window._last_print_mesh
    window._last_print_mesh = PrintMesh(mesh.vertices, mesh.triangles[:-1])
    window.check_for_printing()
    assert "could not be checked" in window.print_panel.lbl_result.text() and window.print_panel.rows() == []


def test_a_check_that_breaks_says_so(window, monkeypatch):
    from ui_desktop import stand_mode as mod

    def broken(*_a, **_k):
        raise RuntimeError("no")

    monkeypatch.setattr(mod, "check_part", broken)
    panel = _checked(window, _box())
    assert "could not be checked" in panel.lbl_result.text() and "Nothing found" not in panel.lbl_result.text()


def test_failed_steps_and_other_bodies_are_named(window):
    doc = plate(holes=((10.0, 10.0),))
    hole = next(f for f in doc.features if isinstance(f, HoleFeature))
    doc.add_feature(LinearPatternFeature("lin_1", "Row of holes", mm(8), 3, sources=[hole.id]))
    doc.features.remove(hole)
    assert "Row of holes" in _checked(window, doc).lbl_result.text()
    two = _block(100, 0, 10, 10, 5, fid="e2", doc=_block(0, 0, 10, 10, 5), body="Lid")
    text = _checked(window, two).lbl_result.text()
    assert "Only Lid was checked" in text and "Main" in text


# ---- Nothing old ---------------------------------------------------------------------------------------


def _is_forgotten(window) -> bool:
    panel = window.print_panel
    return panel.rows() == [] and _marked(window) == 0 and _lit(window) == 0 and "Check" in panel.lbl_result.text()


def test_a_change_of_the_part_forgets_the_result(window):
    part = _rib(0.6)
    extrude = [f for f in part.doc.features if isinstance(f, ExtrudeFeature)][-1]
    changes = [
        lambda: window._on_feature_suppressed(extrude.id, True),
        window.undo,
        lambda: window.load_document(_box().doc),
        window._new_empty_document,
    ]
    _checked(window, part).list.setCurrentRow(0)
    for change in changes:
        window.print_panel.list.setCurrentRow(0)
        change()
        assert _is_forgotten(window)
        if window._last_build.shape is not None:
            window.check_for_printing()


def test_a_rebuild_that_breaks_halfway_leaves_no_marks(window, monkeypatch):
    _checked(window, _rib(0.6))
    monkeypatch.setattr(type(window.document), "rebuild", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("no")))
    with pytest.raises(RuntimeError):
        window.rebuild_document()
    monkeypatch.undo()
    assert _is_forgotten(window)


@pytest.mark.parametrize("start", [
    lambda w: w.start_sketch_on_plane("XY"),
    lambda w: w.start_solid_feature("hole"),
    lambda w: w.start_tool("shell"),
], ids=["sketch", "hole", "shell"])
def test_opening_a_sketch_or_a_tool_forgets_the_result(window, start):
    _checked(window, _rib(0.6))
    start(window)
    assert window.sketch_state != "idle" and _is_forgotten(window) and not window.print_panel.isEnabled()


def test_a_unit_switch_keeps_the_result_and_writes_it_anew(window):
    panel = _checked(window, _rib(0.6))
    marks = _marked(window)
    panel.list.setCurrentRow(0)
    window._cmb_units.setCurrentIndex(window._cmb_units.findData(Unit.INCH.value))
    (text,) = panel.rows()
    assert '0.024"' in text and "mm" not in text and _marked(window) == marks
    assert panel.limits() == Limits() and '"' in panel.printer.box_wall.text()


def test_a_hidden_body_hides_its_marks(window):
    _checked(window, _rib(0.6)).list.setCurrentRow(0)
    window.set_body_visible("Main", False)
    assert _marked(window) == 0 and _lit(window) == 0
    window.set_body_visible("Main", True)
    assert _marked(window) and _lit(window)


# ---- Limits --------------------------------------------------------------------------------------------


def test_a_changed_limit_checks_again_and_is_remembered(window):
    panel = _checked(window, _rib(0.6))
    panel.printer.box_wall.setValue(0.4)
    assert panel.rows() == [] and "Nothing found" in panel.lbl_result.text() and _marked(window) == 0
    panel.printer.box_bed[0].setValue(180.0)
    from ui_desktop.main_window import CadMainWindow

    again = CadMainWindow(init_vtk=False)
    assert again.print_panel.limits() == Limits(bed_x_mm=180.0, wall_mm=0.4)
    again.close()
    panel.printer.btn_suggested.click()  # the limits only: the size of the printer was typed by the user
    assert panel.limits() == Limits(bed_x_mm=180.0) and len(panel.rows()) == 1


def test_a_failure_is_forgotten_when_the_part_changes(window):
    window.load_document(PartDocument(name="Empty"))
    window.check_for_printing()
    assert "no part" in window.print_panel.lbl_result.text()
    _open(window, _box())
    assert _is_forgotten(window) and "no part" not in window.print_panel.lbl_result.text()


def test_a_size_typed_in_the_wrong_unit_gives_no_giant_wall_limit(window):
    """0.8 typed on a part in inches is 20 mm: the check of all points that near to each other took 5 GB."""
    window.settings.setValue("print_checks/wall_mm", 100.0)
    from ui_desktop.printer_store import PrinterStore

    assert PrinterStore(window.settings).setup().wall_mm == Limits().wall_mm
    _open(window, _rib(0.6))
    window._cmb_units.setCurrentIndex(window._cmb_units.findData(Unit.INCH.value))
    box = window.print_panel.printer.box_wall
    box.lineEdit().setText("0.8")
    box.interpretText()
    assert box.value() <= 5.0


def test_the_arrows_of_the_small_limits_take_small_steps(window):
    box = window.print_panel.printer.box_wall
    box.stepUp()
    assert box.value() == pytest.approx(0.9)
    window._cmb_units.setCurrentIndex(window._cmb_units.findData(Unit.INCH.value))
    box.stepUp()
    assert 0.9 < box.value() < 1.3


def test_a_limit_changed_before_a_check_does_not_start_one(window):
    _open(window, _rib(0.6))
    window.print_panel.printer.box_wall.setValue(0.9)
    assert _is_forgotten(window)


def test_damaged_settings_give_the_common_limits(window):
    window.settings.setValue("print_checks/wall_mm", "abc")
    window.settings.setValue("print_checks/bed_x_mm", "nan")
    window.settings.setValue("print_checks/hole_mm", -3)
    from ui_desktop.main_window import CadMainWindow

    again = CadMainWindow(init_vtk=False)
    assert again.print_panel.limits() == Limits()
    again.close()


def test_the_check_does_not_change_the_part(window):
    _open(window, _rib(0.6))
    before, undo = window.document.to_dict(), window.doc_history.can_undo
    volume = window._last_build.metrics.volume_mm3
    window.check_for_printing()
    assert window.document.to_dict() == before and window.doc_history.can_undo == undo
    assert np.isclose(window._last_build.metrics.volume_mm3, volume)

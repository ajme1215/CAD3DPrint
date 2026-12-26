"""What the window says is true and in plain words: sizes named by the way they run, nothing described that is not lit up."""

from __future__ import annotations

from types import SimpleNamespace

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.sizes import plain_dimension_name
from tests.test_tools_core import face_at, plate
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.viewport import SelectionInfo


@pytest.fixture
def win():
    create_application([])
    window = CadMainWindow(init_vtk=False)
    window.load_document(plate())
    yield window
    window.close()


@pytest.mark.parametrize(
    "plane, across, up",
    [(SketchPlane.XY(), "Width", "Depth"), (SketchPlane.XZ(), "Width", "Height"), (SketchPlane.YZ(), "Depth", "Height"), (None, "Width", "Height")],
)
def test_the_sides_of_a_rectangle_are_named_by_the_way_they_run(plane, across, up):
    assert plain_dimension_name(SimpleNamespace(id="c_w_1"), plane) == across
    assert plain_dimension_name(SimpleNamespace(id="c_ht_1"), plane) == up


def test_the_inspector_forgets_a_face_that_is_no_longer_lit_up(win):
    face = face_at(win._last_build.shape, z=10)
    win.viewport._highlight_face(face)
    win._on_entity_selected(SelectionInfo("face", face, (5.0, 5.0), (20.0, 10.0, 10.0)))
    assert "Flat face" in _words(win.inspector)
    win.viewport.clear_selection()
    assert "Flat face" not in _words(win.inspector)


def test_an_empty_sketch_is_not_called_finished(win):
    win.sketch_on_face_index(face_at(win._last_build.shape, z=10))
    assert win.sketch_panel.dof_label.text() == "Nothing drawn yet"
    assert "Fully set" not in win._status_label.text()
    assert "Face " not in win._status_label.text()  # "Face 4" is a number of the kernel
    win.cancel_sketch()


def _words(widget) -> str:
    from PySide6.QtWidgets import QLabel

    return " | ".join(label.text() for label in widget.findChildren(QLabel) if label.isVisibleTo(widget))

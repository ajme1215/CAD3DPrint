"""Found in the review of everything since ``main``: the window did not do what was clicked or typed, or kept quiet."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from cad_core.modeling.tool_features import LinearPatternFeature
from cad_core.sketch.model_picking import pick_edge
from cad_core.sketch.picking import CameraState, world_to_display
from cad_core.tessellation import tessellate_shape
from cad_core.units import Length, Unit
from tests.test_export_review import _block, window  # noqa: F401  (a fixture)
from tests.test_tools_core import plate
from ui_desktop.app import create_application


@pytest.mark.parametrize("target", [(50.0, 0.0, 20.0), (250.0, 0.0, 20.0), (499.0, 0.0, 20.0)])
@pytest.mark.parametrize("away", [800, 200, 60, 15])
def test_a_long_edge_can_be_clicked_from_close_by(target, away):
    """With one of its ends behind the eye, the edge was no longer found and Fillet took the whole face."""
    mesh = tessellate_shape(_block(0, 0, 500, 30, 20).last_build.shape)[0]
    d = np.array([1, -1, 1]) / 3**0.5
    camera = CameraState(tuple(np.array(target) + away * d), target, (0, 0, 1), 1000, 700, parallel=False, view_angle_deg=30.0)
    found = pick_edge(mesh, camera, *world_to_display(camera, target), 12.0)
    assert found is not None and found[1] == pytest.approx(target, abs=0.02 * away)


def test_an_edge_wholly_behind_the_eye_is_not_found():
    mesh = tessellate_shape(_block(0, 0, 500, 30, 20).last_build.shape)[0]
    camera = CameraState((-10.0, 15.0, 10.0), (-20.0, 15.0, 10.0), (0, 0, 1), 1000, 700, parallel=False, view_angle_deg=30.0)
    assert pick_edge(mesh, camera, 500, 350, 5000.0) is None


def test_a_thickness_typed_after_a_click_counts():
    app = create_application([])
    from ui_desktop.sketch_import_dialog import SketchImportDialog

    dialog = SketchImportDialog()
    dialog.show()
    app.processEvents()
    box = dialog._spin_depth
    assert "thickness" in box.text()
    for x in (15, 60, box.width() - 40):
        box.setValue(0.0)
        box.clearFocus()
        QTest.mouseClick(box.lineEdit(), Qt.MouseButton.LeftButton, pos=QPoint(x, box.lineEdit().height() // 2))
        box.setFocus()  # an offscreen window does not always get the focus by a click
        QTest.keyClicks(box.lineEdit(), "4")
        QTest.keyClick(box.lineEdit(), Qt.Key.Key_Tab)
        assert box.value() == 4.0
    dialog.close()


def test_a_step_that_failed_is_said_before_the_export(window, tmp_path):  # noqa: F811
    doc = plate(holes=((10.0, 10.0),))
    hole = doc.features[-1]
    doc.add_feature(LinearPatternFeature("lin_1", "Row of holes", Length.from_mm(8), 3, sources=[hole.id]))
    doc.features.remove(hole)
    window.load_document(doc)
    window.save_as(tmp_path / "a.stl")
    window._export_dialog("stl")
    assert "Row of holes" in window.said[-1] and not list(tmp_path.iterdir())  # answered No
    window.answer = type(window.answer).Yes
    window._export_dialog("stl")
    assert (tmp_path / "a.stl").exists()


def test_a_unit_switch_keeps_hidden_things_marked_as_hidden(window):  # noqa: F811
    window.load_document(plate())
    window.hidden_bodies = {"Main"}
    seen = []
    window.feature_tree.refresh = lambda *_a, **k: seen.append(k.get("hidden_bodies"))
    window._cmb_units.setCurrentIndex(window._cmb_units.findData(Unit.INCH.value))
    assert seen and all(hidden == {"Main"} for hidden in seen)

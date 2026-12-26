"""Changing solid parts after they were built: what a review of the solid parts work found (2026-12-23).

The parts come from the shape form (``build_solid_part``); every size is made up.
"""

from __future__ import annotations

import math
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from OCP.TopAbs import TopAbs_FORWARD
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox

from cad_core.modeling.document import PartDocument
from cad_core.modeling.edge_refs import EdgeRef
from cad_core.modeling.feature_edit import SolidFeatureSession
from cad_core.modeling.features import ExtrudeDirection, ExtrudeExtent, HoleFeature, SketchFeature
from cad_core.modeling.operations import get_indexed_edges, get_indexed_faces, inspect_edge, inspect_face
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.tool_edit import ToolSession
from cad_core.sketch.solver import Sketch
from cad_core.units import Length
from sketch_ingest.solid_builder import build_solid_part
from sketch_ingest.solid_parts import BOX, NO_HOLE, THROUGH, SolidPart
from test_solid_builder import _is_solid, box, bracket, cone, cylinder, pyramid
from ui_desktop import main_window as mw
from ui_desktop.app import create_application


@pytest.fixture(scope="module", autouse=True)
def _app():
    yield create_application([])


@pytest.fixture()
def window():
    open_: list[mw.CadMainWindow] = []

    def make(doc: PartDocument) -> mw.CadMainWindow:
        win = mw.CadMainWindow(init_vtk=False)
        open_.append(win)
        win.accept_imported_document(doc)
        return win

    yield make
    for win in open_:
        win.close()


def messages(doc: PartDocument) -> list[str]:
    return [s.warning or s.message for s in doc.last_build.feature_statuses if not s.success or s.warning]


def z_range(doc: PartDocument) -> tuple[float, float]:
    m = doc.last_build.metrics
    return m.bbox_min_mm[2], m.bbox_max_mm[2]


# ---- Pyramids ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("direction", [ExtrudeDirection.NORMAL, ExtrudeDirection.REVERSE])
def test_every_edge_of_a_pyramid_can_be_rounded_and_chamfered(direction):
    doc = build_solid_part(pyramid("height", 40.0, 60.0, 50.0))
    doc.get_feature("ext_base").direction = direction
    doc.rebuild()
    assert doc.last_build.shape.Orientation() == TopAbs_FORWARD
    for kind, size in (("fillet", "radius"), ("chamfer", "distance")):
        for edge in range(8):
            session = SolidFeatureSession(doc, kind)
            session.toggle_edge(edge)
            result = session.update(**{size: 1.0})
            assert result.ok, (kind, edge, result.message)


def _slanted(doc: PartDocument) -> int:
    """The front face of a pyramid: it looks toward -Y and up."""
    faces = range(len(get_indexed_faces(doc.last_build.shape)))
    return next(i for i in faces if inspect_face(doc.last_build.shape, i).normal[1] < -0.2)


def test_a_shell_and_a_rounded_edge_stay_on_a_slanted_face_when_the_height_changes():
    doc = build_solid_part(pyramid("height", 40.0, 60.0, 60.0))
    shell = ToolSession(doc, "shell")
    shell.click_face(_slanted(doc))
    assert shell.update(thickness=1.0).ok
    shell.commit(doc)
    for height in (41.0, 80.0, 12.0):
        doc.get_feature("ext_base").distance = Length.from_mm(height)
        assert doc.rebuild().success, messages(doc)

    doc = build_solid_part(pyramid("height", 40.0, 60.0, 60.0))
    shape = doc.last_build.shape
    slanted = next(i for i in range(8) if abs(inspect_edge(shape, i).start_mm[2] - inspect_edge(shape, i).end_mm[2]) > 1)
    fillet = SolidFeatureSession(doc, "fillet")
    fillet.toggle_edge(slanted)
    assert fillet.update(radius=1.0).ok
    fillet.commit(doc)
    doc.get_feature("ext_base").distance = Length.from_mm(55.0)
    doc.update_sketch_dimension("sk_base", "base_width", 70.0)
    assert doc.rebuild().success, messages(doc)


def test_a_hole_in_a_slanted_face_follows_the_slope(window):
    """The hole stays at right angles to the face, as far from the base edge along the slope as it was."""
    doc = build_solid_part(pyramid("height", 40.0, 60.0, 60.0))
    ref = doc.last_build.face_ref(_slanted(doc))
    assert ref is not None and ref.is_linked
    plane = SketchPlane((30.0, 7.5, 10.0), ref.fallback_plane.normal, (1.0, 0.0, 0.0), "Slope")
    sketch = Sketch(id="sk_slope", name="On the Slope")
    sketch.add_circle(sketch.add_point(0.0, 0.0), 3.0)
    doc.add_feature(SketchFeature(id="sk_slope", name="On the Slope", plane=plane, sketch=sketch, face_ref=type(ref)(ref.feature_id, ref.role, plane, ref.entity_id)))
    doc.add_feature(HoleFeature(id="h", name="Hole", sketch_id="sk_slope", diameter=Length.from_mm(6.0), depth=Length.from_mm(5.0), extent=ExtrudeExtent.BLIND))
    assert doc.rebuild().success, messages(doc)
    whole = 60 * 60 * 40 / 3
    assert whole - doc.last_build.metrics.volume_mm3 == pytest.approx(math.pi * 9 * 5, rel=1e-6)
    for height in (80.0, 45.0, 20.0):
        doc.get_feature("ext_base").distance = Length.from_mm(height)
        assert doc.rebuild().success and not messages(doc), messages(doc)
        assert 60 * 60 * height / 3 - doc.last_build.metrics.volume_mm3 == pytest.approx(math.pi * 9 * 5, rel=1e-6)
        at, up = doc.get_feature("sk_slope").plane.origin_mm, math.hypot(7.5, 10.0)
        slope = math.hypot(30.0, height)
        assert at == pytest.approx((30.0, up * 30.0 / slope, up * height / slope), abs=1e-6)


# ---- Rims ----------------------------------------------------------------------------------------------


def _rim(doc: PartDocument, radius: float, z: float) -> int:
    shape = doc.last_build.shape
    for i in range(20):
        info = inspect_edge(shape, i)
        if info.radius_mm is not None and abs(info.radius_mm - radius) < 1e-6 and abs(info.start_mm[2] - z) < 1e-6:
            return i
    raise AssertionError("no such rim")


@pytest.mark.parametrize("part, z, key", [
    (cylinder(), 20.0, "outer_diameter"),
    (cylinder(THROUGH, hole_diameter=12.0), 20.0, "outer_diameter"),
    (cylinder(THROUGH, hole_diameter=12.0), 0.0, "outer_diameter"),
    (cone("height", 60.0, across=28.0), 0.0, "base_diameter"),
])
def test_a_chamfer_on_the_outer_rim_follows_the_diameter(part, z, key, tmp_path):
    doc = build_solid_part(part)
    session = SolidFeatureSession(doc, "chamfer")
    session.toggle_edge(_rim(doc, 14.0, z))
    assert session.update(distance=1.0).ok
    session.commit(doc)
    doc.save_json(tmp_path / "p.cadproj.json")
    for doc in (doc, PartDocument.load_json(tmp_path / "p.cadproj.json")):
        for across in (30.0, 16.0):
            doc.update_sketch_dimension("sk_base", key, across)
            assert doc.rebuild().success and not messages(doc), messages(doc)
            radii = [inspect_edge(doc.last_build.shape, i).radius_mm for i in range(len(get_indexed_edges(doc.last_build.shape)))]
            assert any(r is not None and abs(r - (across / 2 - 1)) < 1e-6 for r in radii)


def test_an_edge_saved_before_outer_rims_were_known_still_loads():
    ref = EdgeRef((None, None), "circle", (1, 0, 0), (-1, 0, 0), (1, 0, 0), 1.0)
    old = {k: v for k, v in ref.to_dict().items() if k != "outer"}
    assert EdgeRef.from_dict(old) == ref


# ---- Bent brackets -------------------------------------------------------------------------------------


@pytest.mark.parametrize("key, mm", [("bend_radius", 15.0), ("thickness", 12.0)])
def test_a_hole_that_the_bend_grows_over_is_reported(key, mm):
    doc = build_solid_part(bracket(4.0, [(15.0, 15.0)]))
    assert not messages(doc)
    doc.update_sketch_dimension("sk_base", key, mm)
    doc.rebuild()
    assert _is_solid(doc, 12.0, 15.0, (3.0 if key == "bend_radius" else 12.0) + 0.5)
    assert any("covers" in m for m in messages(doc)), messages(doc)


@pytest.mark.parametrize("key, mm", [("lying_leg", 6.0), ("bend_radius", 45.0), ("bend_radius", 60.0), ("thickness", 42.0)])
def test_an_outline_that_cuts_itself_is_not_built(key, mm):
    doc = build_solid_part(bracket(4.0))
    doc.update_sketch_dimension("sk_base", key, mm)
    build = doc.rebuild()
    assert not build.success and any("cuts itself" in m for m in messages(doc)), messages(doc)


# ---- The Inspector and the panel -----------------------------------------------------------------------


def _set(win, feature_id: str, label: str, value: float) -> None:
    win._on_feature_selected(feature_id)
    form = win.inspector._form_layout
    for row in range(form.rowCount()):
        name, box_ = (form.itemAt(row, role) for role in (form.ItemRole.LabelRole, form.ItemRole.FieldRole))
        if name is not None and name.widget().text() == label:
            box_.widget().setValue(value)
            win.inspector._on_apply_clicked()
            return
    raise KeyError(label)


def test_apply_changes_only_the_size_that_was_changed(window):
    inch = SolidPart(BOX, {"width": 25.4 * 1.0625, "depth": 50.8, "height": 25.4}, {"hole": NO_HOLE}, unit="in")
    win = window(build_solid_part(inch))
    win._on_feature_selected("sk_base")
    win.inspector._on_apply_clicked()
    assert not win.doc_history.can_undo
    _set(win, "sk_base", "depth:", 3.0)
    sketch = win.document.get_feature("sk_base").sketch
    sizes = {d.name: sketch.get_dimension_value(d.id).mm for d in sketch.get_named_dimensions()}
    assert abs(sizes["width"] - 26.9875) < 1e-9 and sizes["depth"] == pytest.approx(76.2)


def _symmetric_box() -> PartDocument:
    doc = build_solid_part(box())
    doc.get_feature("ext_base").direction = ExtrudeDirection.SYMMETRIC
    return doc


def test_to_a_point_in_the_inspector_leaves_symmetric(window):
    win = window(_symmetric_box())
    win._on_feature_selected("ext_base")
    extent = next(c for c in win.inspector.findChildren(QComboBox) if c.findData("to_point") >= 0)
    extent.setCurrentIndex(extent.findData("to_point"))
    draft = next(s for s in win.inspector.findChildren(QDoubleSpinBox) if s.suffix() == " deg")
    assert not draft.isEnabled()
    win.inspector._on_apply_clicked()
    assert win.document.last_build.success, messages(win.document)
    assert win.document.get_feature("ext_base").direction == ExtrudeDirection.NORMAL


def test_a_look_at_to_a_point_in_the_panel_changes_nothing(window):
    win = window(_symmetric_box())
    before = z_range(win.document)
    win.edit_solid_feature("ext_base")
    panel = win.feature_panel
    for extent in ("to_point", "blind"):
        panel.cmb_extent.setCurrentIndex(panel.cmb_extent.findData(extent))
        panel.request_preview_now()
    win.commit_solid_feature()
    assert z_range(win.document) == before and not win.doc_history.can_undo


# ---- The next part -------------------------------------------------------------------------------------


def test_a_new_part_from_a_sketch_can_be_undone(window):
    win = window(build_solid_part(box()))
    assert not win.doc_history.can_undo  # nothing was there before the first part
    _set(win, "ext_base", "Distance:", 40.0)
    win.accept_imported_document(build_solid_part(cylinder()))
    assert z_range(win.document) == pytest.approx((0.0, 20.0), abs=1e-5)
    assert win.undo() and z_range(win.document) == pytest.approx((0.0, 40.0), abs=1e-5)
    assert win.document.get_feature("sk_base").name == "Base"
    assert win.redo() and z_range(win.document) == pytest.approx((0.0, 20.0), abs=1e-5)

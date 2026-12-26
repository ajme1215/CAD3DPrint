"""Extrude "To a Point": the pointed top of a pyramid or a cone, as an ordinary feature of the history."""

from __future__ import annotations

import math

import pytest

from cad_core.modeling.document import PartDocument
from cad_core.modeling.features import (
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    OperationType,
    SketchFeature,
)
from cad_core.modeling.operations import get_indexed_faces
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.solver import Sketch
from cad_core.units import Length


def _part(sketch: Sketch, height: float, direction=ExtrudeDirection.NORMAL, plane=None) -> PartDocument:
    doc = PartDocument(name="Point")
    doc.add_feature(SketchFeature(id="sk", name="Base", plane=plane or SketchPlane.XY(), sketch=sketch))
    doc.add_feature(
        ExtrudeFeature(
            id="ext", name="Point", sketch_id="sk", distance=Length.from_mm(height), direction=direction,
            operation=OperationType.NEW_BODY, extent=ExtrudeExtent.TO_POINT,
        )
    )
    doc.rebuild()
    return doc


def _polygon(*points) -> Sketch:
    sketch = Sketch(id="sk", name="Base")
    corners = [sketch.add_point(x, y, fixed=True) for x, y in points]
    for a, b in zip(corners, corners[1:] + corners[:1]):
        sketch.add_line(a, b)
    return sketch


def _circle(radius: float, x=0.0, y=0.0) -> Sketch:
    sketch = Sketch(id="sk", name="Base")
    sketch.add_circle(sketch.add_point(x, y, fixed=True), radius)
    return sketch


RECT = ((0, 0), (30, 0), (30, 20), (0, 20))
HEXAGON = tuple((10 * math.cos(math.radians(60 * i)), 10 * math.sin(math.radians(60 * i))) for i in range(6))
SHAPES = {
    "rectangle": (_polygon(*RECT), 600.0, 5),
    "rectangle drawn the other way round": (_polygon(*reversed(RECT)), 600.0, 5),
    "triangle": (_polygon((0, 0), (30, 0), (0, 40)), 600.0, 4),
    "hexagon": (_polygon(*HEXAGON), 150.0 * math.sqrt(3), 7),
    "circle": (_circle(10.0, 5.0, 5.0), math.pi * 100.0, 2),
}


@pytest.mark.parametrize("direction", [ExtrudeDirection.NORMAL, ExtrudeDirection.REVERSE])
@pytest.mark.parametrize("name", SHAPES)
def test_a_third_of_the_straight_part_with_flat_or_conical_sides(name, direction):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Plane

    sketch, area, faces = SHAPES[name]
    doc = _part(sketch, 24.0, direction)
    assert doc.last_build.success, [s.message for s in doc.last_build.feature_statuses]
    m = doc.last_build.metrics
    assert m.is_valid and m.volume_mm3 == pytest.approx(area * 24.0 / 3.0, rel=1e-6) and m.face_count == faces
    low, high = (0.0, 24.0) if direction == ExtrudeDirection.NORMAL else (-24.0, 0.0)
    assert (m.bbox_min_mm[2], m.bbox_max_mm[2]) == pytest.approx((low, high), abs=1e-3)
    kinds = [BRepAdaptor_Surface(f).GetType() for f in get_indexed_faces(doc.last_build.shape)]
    assert set(kinds) == ({GeomAbs_Plane, GeomAbs_Cone} if name == "circle" else {GeomAbs_Plane})


def test_the_tip_is_over_the_middle_of_the_base_on_any_plane():
    from cad_core.modeling.operations import get_indexed_edges, inspect_edge

    doc = _part(_polygon(*RECT), 24.0, plane=SketchPlane.YZ(5.0))
    tip = (29.0, 15.0, 10.0)
    ends = [
        p for i in range(len(get_indexed_edges(doc.last_build.shape)))
        for p in (inspect_edge(doc.last_build.shape, i).start_mm, inspect_edge(doc.last_build.shape, i).end_mm)
    ]
    assert sum(1 for p in ends if p == pytest.approx(tip, abs=1e-6)) == 4


def test_the_height_can_be_changed_and_the_part_is_saved(tmp_path):
    doc = _part(_polygon(*RECT), 24.0)
    doc.get_feature("ext").distance = Length.from_mm(12.0)
    doc.save_json(tmp_path / "p.cadproj.json")
    again = PartDocument.load_json(tmp_path / "p.cadproj.json")
    assert again.rebuild().metrics.volume_mm3 == pytest.approx(600.0 * 4.0, rel=1e-6)


def test_it_adds_and_cuts_like_any_extrude():
    doc = _part(_polygon(*RECT), 24.0)
    base = doc.get_feature("ext")
    base.extent = ExtrudeExtent.BLIND
    doc.add_feature(SketchFeature(id="sk2", name="Dent", plane=SketchPlane.XY(24.0), sketch=_circle(5.0, 15.0, 10.0)))
    doc.add_feature(
        ExtrudeFeature(
            id="cut", name="Dent", sketch_id="sk2", distance=Length.from_mm(6.0), direction=ExtrudeDirection.REVERSE,
            operation=OperationType.CUT, extent=ExtrudeExtent.TO_POINT,
        )
    )
    build = doc.rebuild()
    assert build.success and build.metrics.volume_mm3 == pytest.approx(600 * 24 - math.pi * 25 * 6 / 3, rel=1e-6)


@pytest.mark.parametrize(
    "sketch, height, direction, words",
    [
        (_polygon(*RECT), 0.0, ExtrudeDirection.NORMAL, "greater than zero"),
        (_polygon(*RECT), 10.0, ExtrudeDirection.SYMMETRIC, "one way"),
        (_polygon((0, 0), (40, 0), (40, 4), (4, 4), (4, 40), (0, 40)), 10.0, ExtrudeDirection.NORMAL, "middle"),
    ],
)
def test_what_cannot_be_drawn_to_a_point_says_why(sketch, height, direction, words):
    doc = _part(sketch, height, direction)
    assert not doc.last_build.success
    assert any(words in s.message for s in doc.last_build.feature_statuses), [s.message for s in doc.last_build.feature_statuses]


def test_an_outline_with_a_hole_or_a_curve_is_refused():
    holed = _polygon((0, 0), (30, 0), (30, 20), (0, 20))
    holed.add_circle(holed.add_point(15.0, 10.0, fixed=True), 3.0)
    assert "hole" in " ".join(s.message for s in _part(holed, 10.0).last_build.feature_statuses)
    curved = Sketch(id="sk", name="Base")
    c, a, b = curved.add_point(0, 0, fixed=True), curved.add_point(10, 0, fixed=True), curved.add_point(-10, 0, fixed=True)
    curved.add_arc(c, a, b, ccw=True)
    curved.add_line(b, a)
    assert "straight lines" in " ".join(s.message for s in _part(curved, 10.0).last_build.feature_statuses)


def test_the_feature_panel_offers_it_and_keeps_the_height_editable():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from cad_core.modeling.feature_edit import SolidFeatureSession
    from ui_desktop import main_window as mw
    from ui_desktop.app import create_application

    create_application([])
    win = mw.CadMainWindow(init_vtk=False)
    doc = _part(_polygon(*RECT), 24.0)
    win.load_document(doc)
    assert win.edit_solid_feature("ext")
    panel = win.feature_panel
    assert isinstance(win.feature_session, SolidFeatureSession)
    assert panel.cmb_extent.currentText() == "To a Point" and panel.spin_distance.isEnabled()
    panel.spin_distance.setValue(12.0)
    panel.request_preview_now()
    assert win.feature_session.feature.distance.mm == pytest.approx(12.0)
    win.close()

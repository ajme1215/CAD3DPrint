"""What the review of 2026-12-25 found in the view, in clicking, in the closed areas of a sketch, and in Extrude for shapes that touch."""

from __future__ import annotations

import math

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from cad_core import Length, PartDocument
from cad_core.modeling.features import ExtrudeFeature, OperationType, SketchFeature
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.areas import area_at, closed_areas
from cad_core.sketch.editor import ClickInfo
from cad_core.sketch.model_picking import pick_face
from cad_core.sketch.picking import world_to_display
from cad_core.sketch.solver import Sketch

NEW, ADD, CUT = OperationType.NEW_BODY, OperationType.ADD, OperationType.CUT


def part(*steps):
    doc = PartDocument("Review")
    for n, (z, box, height, op) in enumerate(steps):
        s = Sketch()
        s.add_rectangle(*box) if len(box) == 4 else s.add_circle(s.add_point(*box[:2]), box[2])
        doc.add_feature(SketchFeature(f"s{n}", f"S{n}", SketchPlane.XY(z), s))
        doc.add_feature(ExtrudeFeature(f"e{n}", f"E{n}", f"s{n}", Length.from_mm(height), operation=op))
    return doc


@pytest.fixture
def win(tmp_path):
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    from ui_desktop.app import create_application
    from ui_desktop.main_window import CadMainWindow

    create_application([])
    w = CadMainWindow(init_vtk=False)
    w.resize(1240, 860)
    w.show()
    QApplication.processEvents()
    yield w
    w.close()


def test_a_floor_seen_through_a_big_bore_is_the_floor(win):
    win.load_document(part((0, (0, 0, 100, 100), 5, NEW), (5, (0, 0, 5, 100), 45, ADD), (50, (0, 0, 100, 100), 5, ADD), (50, (50, 50, 30), 5, CUT)))
    vp = win.viewport
    vp.set_view_preset("top", glide=False)
    x, y = world_to_display(vp.camera_state(), (50, 50, 5))
    seen = pick_face(vp.display_mesh, vp.camera_state(), x, y)[0]
    sel = vp.pick_entity(x, y)
    assert (sel.kind, sel.entity_id) == ("face", seen), win.pick_words(sel.kind, sel.entity_id)


def test_an_edge_under_a_thin_plate_is_not_picked_through_it(win):
    win.load_document(part((0, (0, 0, 100, 80), 0.4, NEW), (-5, (40, 20, 20, 40), 5, ADD)))  # a rib under a 0.4 mm plate
    vp = win.viewport
    vp.set_view_preset("top", glide=False)
    x, y = world_to_display(vp.camera_state(), (40, 40, 0.4))
    sel = vp.pick_entity(x, y)
    assert sel.kind == "face", (win.pick_words(sel.kind, sel.entity_id), sel.world_mm)


def test_two_rectangles_side_by_side_are_two_areas():
    s = Sketch()
    s.add_rectangle(0, 0, 10, 10)
    s.add_rectangle(10, 0, 10, 10)
    areas = closed_areas(s)
    assert sorted(a.mm2 for a in areas) == pytest.approx([100, 100])
    assert area_at(areas, (5, 5)) is not area_at(areas, (15, 5))


def test_a_shape_drawn_twice_still_has_its_area():
    s = Sketch()
    s.add_rectangle(0, 0, 10, 10)
    s.add_rectangle(0, 0, 10, 10)
    assert area_at(closed_areas(s), (5, 5)) is not None


@pytest.mark.parametrize("how", ["fit", "wheel"])
def test_a_sketch_bigger_than_the_part_can_be_seen_whole(win, how):
    win.load_document(part((0, (0, 0, 5, 5), 5, NEW)))
    win.start_sketch_on_plane("XY")
    win.sketch_session.add_shape("rectangle", [ClickInfo((0.0, 0.0)), ClickInfo((200.0, 150.0))], {})
    win._refresh_sketch_view()
    vp = win.viewport
    w, h = vp.display_size()
    if how == "fit":
        vp.fit_all(glide=False)
    else:
        x, y = (round(c) for c in win.display_point_for_uv(0, 0))
        for _ in range(60):
            vp.wheel(x, y, -1)
    (x0, y0), (x1, y1) = win.display_point_for_uv(0, 0), win.display_point_for_uv(200, 150)
    win.cancel_sketch(confirm=False)
    assert x1 - x0 < w and y1 - y0 < h, f"the sketch is {x1 - x0:.0f} x {y1 - y0:.0f} pixels in a view of {w} x {h}"


def test_the_wheel_zooms_to_the_mouse_after_another_view_was_chosen(win):
    win.load_document(part((0, (0, 0, 60, 40), 6, NEW)))
    vp = win.viewport
    vp.set_view_preset("top", glide=False)
    x, y = (round(c) for c in world_to_display(vp.camera_state(), (55, 35, 6)))
    vp.wheel(x, y, 1)
    vp.set_view_preset("iso", glide=False)  # by its key: the mouse rests
    under = vp.point_under(x, y)
    vp.wheel(x, y, 3)
    assert math.dist(world_to_display(vp.camera_state(), under), (x, y)) < 1.0


def test_nothing_on_the_part_lights_up_while_the_mouse_is_on_the_cube(win):
    win.load_document(part((0, (0, 0, 60, 40), 6, NEW)))
    vp = win.viewport
    vp.set_view_preset("top", glide=False)
    w, h = vp.display_size()
    vp._before_drawing(None, "")
    left, bottom, side = vp.cube._box
    vp.queue_hover(w / 2, h / 2)
    assert vp.hover_cube(left + side / 2, bottom + side / 2)
    vp._flush_hover()  # the timer of the move before
    assert vp.hover_face is None


def test_two_rectangles_side_by_side_are_both_extruded():  # (also in print-tools)
    doc = PartDocument("Review")
    s = Sketch()
    s.add_rectangle(0, 0, 10, 10)
    s.add_rectangle(10, 0, 10, 10)
    doc.add_feature(SketchFeature("s", "S", SketchPlane.XY(), s))
    doc.add_feature(ExtrudeFeature("e", "E", "s", Length.from_mm(1), operation=NEW))
    assert doc.rebuild().metrics.volume_mm3 == pytest.approx(200)


def test_two_arcs_that_leave_a_corner_the_same_way():
    s = Sketch()
    o, t = s.add_point(0, 0), s.add_point(-10, 60)
    ends = []
    for r, deg in ((10, 20), (30, 120)):
        a = math.radians(deg)
        ends.append(s.add_point(r * math.sin(a), r - r * math.cos(a)))
        s.add_arc(s.add_point(0, r), o, ends[-1])
    for p in (*ends, o):
        s.add_line(p, t)
    assert sorted(a.mm2 for a in closed_areas(s)) == pytest.approx([106.0, 1451.2], rel=0.01)


def rect(x, y, w, h):
    return lambda s: s.add_rectangle(x, y, w, h)


def disc(x, y, r):
    return lambda s: s.add_circle(s.add_point(x, y), r)


def three(*points):
    def add(s):
        ids = [s.add_point(*p) for p in points]
        for a, b in zip(ids, ids[1:] + ids[:1]):
            s.add_line(a, b)
    return add


def drawn(*shapes) -> Sketch:
    s = Sketch()
    for shape in shapes:
        shape(s)
    return s


@pytest.mark.parametrize("shapes, area", [
    ((rect(0, 0, 10, 10), rect(-5, 0, 5, 10)), 150),
    ((rect(0, 0, 10, 10), rect(10, 2, 5, 5)), 125),
    ((rect(0, 0, 10, 10), rect(10, 10, 10, 10)), 200),  # only a corner
    ([rect(10 * i, 10 * j, 10, 10) for i in (0, 1) for j in (0, 1)], 400),
    ((disc(0, 0, 5), disc(10, 0, 5)), 50 * math.pi),
    ((rect(0, 0, 20, 20), disc(25, 10, 5)), 400 + 25 * math.pi),
    # holes that touch the rim
    ((rect(0, 0, 20, 20), disc(15, 10, 5)), 400 - 25 * math.pi), ((rect(0, 0, 20, 20), disc(10, 15, 5)), 400 - 25 * math.pi),
    ((disc(0, 0, 10), disc(5, 0, 5)), 75 * math.pi), ((rect(0, 0, 20, 20), rect(0, 5, 5, 5)), 375),
    ((rect(0, 0, 20, 20), three((0, 0), (10, 2), (2, 10))), 352),
    ((rect(0, 0, 40, 20), disc(10, 10, 5), disc(20, 10, 5)), 800 - 50 * math.pi),  # and each other
    ((rect(0, 0, 20, 20), rect(5, 5, 5, 5)), 375),
])  # fmt: skip
def test_extrude_makes_all_of_shapes_that_touch(shapes, area):
    doc = PartDocument("Review")
    doc.add_feature(SketchFeature("s", "S", SketchPlane.XY(), drawn(*shapes)))
    doc.add_feature(ExtrudeFeature("e", "E", "s", Length.from_mm(1), operation=NEW))
    assert doc.rebuild().metrics.volume_mm3 == pytest.approx(area, rel=1e-6)


def test_an_area_has_its_own_lines_on_a_shared_side():
    """Delete takes the lines of the area that was clicked, not one of the shape beside it."""
    s = drawn(rect(0, 0, 10, 10))
    first = set(s.entities)
    s.add_rectangle(10, 0, 10, 10)
    areas = closed_areas(s)
    assert set(area_at(areas, (5, 5)).ids) == first and set(area_at(areas, (15, 5)).ids) == set(s.entities) - first


def test_a_hole_drawn_twice_is_taken_off_once():
    areas = closed_areas(drawn(rect(0, 0, 20, 20), disc(10, 10, 5), disc(10, 10, 5)))
    assert area_at(areas, (1, 1)).mm2 == pytest.approx(400 - 25 * math.pi, rel=0.01)


def test_a_small_through_hole_over_a_floor_is_still_the_hole(win):
    win.load_document(part((0, (0, 0, 100, 100), 5, NEW), (5, (0, 0, 5, 100), 45, ADD), (50, (0, 0, 100, 100), 5, ADD), (50, (50, 50, 2), 5, CUT)))
    vp = win.viewport
    vp.set_view_preset("top", glide=False)
    x, y = world_to_display(vp.camera_state(), (50, 50, 5))
    assert "Hole" in win.pick_words(*(lambda sel: (sel.kind, sel.entity_id))(vp.pick_entity(x, y)))

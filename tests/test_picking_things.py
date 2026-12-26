"""What is meant by a click: faces, rims, closed areas, their names, what each tool can use, and stepping through what overlaps."""

from __future__ import annotations

import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from cad_core import Sketch
from cad_core.modeling.shape_facts import ShapeFacts
from cad_core.sample_parts import create_mounting_bracket_document
from cad_core.sketch.areas import area_at, closed_areas
from cad_core.sketch.editor import ClickInfo
from cad_core.sketch.picking import world_to_display
from tests.test_tools_core import edge_at, face_at, plate, rim_at, round_face_at


@pytest.fixture
def win(tmp_path):
    from ui_desktop.app import create_application
    from ui_desktop.main_window import CadMainWindow

    create_application([])
    w = CadMainWindow(init_vtk=False)
    w.resize(1240, 860)
    w.load_document(plate())
    w.show()
    QApplication.processEvents()
    view(w, "top")
    yield w
    w.close()


def view(w, preset: str) -> None:
    w.viewport.set_view_preset(preset, glide=False)
    w.viewport.fit_all(glide=False)


def spot(w, *point, miss=(0, 0)) -> tuple[float, float]:
    x, y = world_to_display(w.viewport.camera_state(), point)
    return x + miss[0], y + miss[1]


def hover(w, *point, miss=(0, 0)):
    x, y = spot(w, *point, miss=miss)
    w.viewport.queue_hover(x, y)
    w.viewport._flush_hover()
    return w.viewport


def test_the_label_goes_when_the_mouse_leaves_the_sketch(win):
    win.start_sketch_on_plane("XY")
    win.sketch_session.add_shape("circle", [ClickInfo((0.0, 0.0)), ClickInfo((10.0, 0.0))], {})
    win._refresh_sketch_view()
    win.sketch_hover_display(*win.display_point_for_uv(3.0, 3.0))
    assert win.hover_tip.isVisible() and "circle" in win.hover_tip.text().lower()
    win.viewport.stop_hover()  # e.g. onto the Quick Tips box
    assert not win.hover_tip.isVisible() and not win.next_key_wanted(None)
    win.cancel_sketch(confirm=False)


def press(w, key, text="", modifiers=Qt.KeyboardModifier.NoModifier) -> bool:
    return w.eventFilter(w.viewport, QKeyEvent(QEvent.Type.KeyPress, key, modifiers, text))


@pytest.mark.parametrize("scale", [1.0, 1.45])
@pytest.mark.parametrize("diameter", [2.0, 3.2, 6.5])
def test_every_pixel_on_the_rim_of_a_hole_away_from_the_middle_is_the_rim(diameter, scale):
    """With perspective one can be beside the near end of a hole and still inside its far end."""
    from cad_core.modeling.edge_refs import pickable_edge_indices
    from cad_core.sketch.model_picking import things_under
    from cad_core.sketch.picking import CameraState
    from cad_core.tessellation import tessellate_shape

    shape = plate(holes=((10.0, 10.0),), dia=diameter).rebuild().shape
    mesh, facts = tessellate_shape(shape)[0], ShapeFacts(shape)
    rims = [(r.edges, r.walls, r.inside) for r in facts.rims]
    real = pickable_edge_indices(shape)  # without the seam of the hole, as in the window
    top = max(v[2] for v in mesh.vertices.tolist())
    near_rim = next(e for r in facts.rims for e in r.edges if mesh.edge_points[mesh.edge_lines[mesh.edge_ids == e]].reshape(-1, 3)[:, 2].min() > top - 1e-6)
    for eye in ((30.0, 20.0), (-25.0, 60.0), (60.0, -60.0)):
        camera = CameraState((*eye, 150.0), (*eye, 0.0), (0.0, 1.0, 0.0), 914, 915, parallel=False, parallel_scale=38.0, view_angle_deg=30.0)
        for k in range(72):
            a = math.radians(5 * k)
            x, y = world_to_display(camera, (10 + diameter / 2 * math.cos(a), 10 + diameter / 2 * math.sin(a), top))
            under = things_under(mesh, camera, round(x), round(y), edge_px=8.0 * scale, scale=scale, rims=rims, usable=lambda kind, i: kind == "face" or i in real)
            assert (under.hits[0].kind, under.hits[0].index) == ("edge", near_rim), (eye, 5 * k)


# -- closed areas of a sketch ------------------------------------------------------------------------------------------


def test_closed_areas_with_holes_and_open_lines():
    sk = Sketch()
    sk.add_rectangle(0, 0, 40, 20)
    sk.add_circle(sk.add_point(10, 10), 4.0)
    sk.add_circle(sk.add_point(10, 10), 2.0)
    sk.add_line(sk.add_point(50, 0), sk.add_point(60, 0))  # goes nowhere
    help_circle = sk.add_circle(sk.add_point(30, 10), 5.0)
    help_circle.construction = True
    areas = closed_areas(sk)
    assert sorted(len(a.ids) for a in areas) == [1, 1, 4]
    outer = area_at(areas, (30, 10))
    assert len(outer.ids) == 4 and outer.mm2 == pytest.approx(800 - math.pi * 16, rel=2e-2)
    assert area_at(areas, (13, 10)).mm2 == pytest.approx(math.pi * 12, rel=2e-2)
    assert area_at(areas, (10, 10)).half_width_mm == pytest.approx(2.0, rel=2e-2)
    assert area_at(areas, (55, 0.1)) is None and area_at(areas, (45, 10)) is None


def test_a_line_that_goes_nowhere_does_not_open_an_area():
    sk = Sketch()
    a, b, c, d = (sk.add_point(*p) for p in ((0, 0), (10, 0), (5, 8), (-5, -5)))
    for p, q in ((a, b), (b, c), (c, a), (a, d)):
        sk.add_line(p, q)
    assert [(len(a.ids), a.mm2) for a in closed_areas(sk)] == [(3, pytest.approx(40.0))]


def test_areas_that_touch_or_share_a_line():
    touch = Sketch()
    touch.add_rectangle(0, 0, 10, 10)
    touch.add_rectangle(10, 10, 10, 10)
    assert sorted(a.mm2 for a in closed_areas(touch)) == [pytest.approx(100.0)] * 2
    split = Sketch()
    a, b, c, d, e, f = (split.add_point(*p) for p in ((0, 0), (10, 0), (30, 0), (30, 10), (10, 10), (0, 10)))
    for p, q in ((a, b), (b, c), (c, d), (d, e), (e, f), (f, a), (b, e)):
        split.add_line(p, q)
    split.add_circle(split.add_point(20, 5), 2.0)
    areas = closed_areas(split)
    assert sorted(round(x.mm2, 1) for x in areas) == [pytest.approx(math.pi * 4, abs=0.2), 100.0, pytest.approx(200 - math.pi * 4, abs=0.2)]
    assert area_at(areas, (5, 5)).mm2 == pytest.approx(100.0) and area_at(areas, (20, 5)).half_width_mm == pytest.approx(2.0, rel=2e-2)


def test_many_holes_do_not_make_picking_slow():
    """The rims are looked at all together: 400 holes may take a few ms, not half a second."""
    import time

    import numpy as np

    from cad_core.sketch.model_picking import things_under
    from cad_core.sketch.picking import CameraState
    from cad_core.tessellation import DisplayMesh

    n, m = 24, 400
    turn = np.linspace(0, 2 * np.pi, n, endpoint=False)
    points, lines, ids, rims = [], [], [], []
    for k in range(m):
        cx, cy = 10.0 * (k % 20), 10.0 * (k // 20)
        for z in (0.0, 5.0):
            first = len(points)
            points += [(cx + 3 * math.cos(t), cy + 3 * math.sin(t), z) for t in turn]
            lines += [(first + i, first + (i + 1) % n) for i in range(n)]
            ids += [2 * k + (z > 0)] * n
            rims.append(((2 * k + (z > 0),), (k,), True))
    mesh = DisplayMesh(
        vertices=np.zeros((0, 3)), triangles=np.zeros((0, 3), dtype=np.int64), normals=np.zeros((0, 3)), face_ids=np.zeros(0, dtype=np.int64),
        edge_points=np.array(points), edge_lines=np.array(lines), edge_ids=np.array(ids))
    camera = CameraState((95.0, 95.0, 500.0), (95.0, 95.0, 0.0), (0.0, 1.0, 0.0), 1000, 1000, parallel=False, parallel_scale=100.0, view_angle_deg=30.0)
    x, y = world_to_display(camera, (50.0, 50.0, 5.0))
    things_under(mesh, camera, x, y, edge_px=8.0, rims=rims)
    took = []
    for k in range(5):
        begun = time.perf_counter()
        under = things_under(mesh, camera, x + 0.1 * k, y, edge_px=8.0, rims=rims)
        took.append(time.perf_counter() - begun)
    assert {h.index for h in under.hits if h.kind == "edge"} >= {2 * 105, 2 * 105 + 1}
    assert min(took) < 0.05


# -- what faces and edges are ------------------------------------------------------------------------------------------


def test_facts_of_holes_and_rounded_edges():
    facts = ShapeFacts(create_mounting_bracket_document().rebuild().shape)
    kinds = [facts.face(i) for i in range(31)]
    assert sorted({2 * f.radius_mm for f in kinds if f.kind == "hole"}) == [6.5, 18.0, 26.0]
    assert {f.radius_mm for f in kinds if f.kind == "round"} == {2.5, 20.0}
    assert all(r.inside and len(r.edges) == 1 for r in facts.rims) and len(facts.rims) == 8


def test_names(win):
    shape = win._last_build.shape
    assert win.pick_words("face", round_face_at(shape, 10, 10)) == "Hole, 4 mm"
    assert win.pick_words("face", face_at(shape, z=10)) == "Flat face"
    assert win.pick_words("edge", edge_at(shape, 20, 0, 10)) == "Edge, 40 mm"
    assert win.pick_words("edge", rim_at(shape, 10, 10, 10)) == "Rim of the hole, 4 mm"


# -- pointing at the part ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["top", "iso"])
def test_inside_a_hole_and_at_its_rim(win, preset):
    view(win, preset)
    shape = win._last_build.shape
    assert win.viewport.pick_entity(*spot(win, 10, 10, 10)).entity_id == round_face_at(shape, 10, 10)
    for miss in ((0, 0), (5, 0)):
        hit = win.viewport.pick_entity(*spot(win, 12, 10, 10, miss=miss))
        assert (hit.kind, hit.entity_id) == ("edge", rim_at(shape, 10, 10, 10))


def test_what_is_under_the_mouse_is_lit_up_and_named(win):
    shape = win._last_build.shape
    vp = hover(win, 30, 10, 10)
    assert vp.hover_face == round_face_at(shape, 30, 10) and win.hover_tip.isVisible() and win.hover_tip.text() == "Hole, 4 mm"
    assert vp._hover_edge_actor.GetVisibility()  # its rims: from above nothing else of it is seen
    vp = hover(win, 20, 0, 10)
    assert (vp.hover_face, vp.hover_edge) == (None, edge_at(shape, 20, 0, 10)) and win.hover_tip.text() == "Edge, 40 mm"
    vp.stop_hover()
    assert (vp.hover_face, vp.hover_edge) == (None, None) and not win.hover_tip.isVisible()


def test_next_thing_and_the_click_that_takes_it(win):
    shape, got = win._last_build.shape, []
    win.viewport.entity_selected.connect(got.append)
    hover(win, 20, 10, 10)
    assert press(win, Qt.Key.Key_Space, " ") and win.viewport.hover_face == face_at(shape, z=0)
    assert win.hover_tip.text() == "Flat face   2 of 2, Space: next"
    hover(win, 20, 10, 10, miss=(3, 2))  # a hand shakes
    assert win.viewport.hover_face == face_at(shape, z=0)
    win.viewport._handle_pick(*map(round, spot(win, 20, 10, 10)))
    assert got[-1].entity_id == face_at(shape, z=0)
    assert win.viewport.overlay_renderer.HasViewProp(win.viewport._hl_face_actor)  # hidden, so drawn over the part
    hover(win, 20, 10, 10)
    assert press(win, Qt.Key.Key_Space, " ")
    hover(win, 20, 12, 10)  # somewhere else: from the start again
    assert win.viewport.hover_face == face_at(shape, z=10) and win.viewport.choice() is None


def test_space_in_a_number_box_is_a_space(win):
    hover(win, 20, 10, 10)
    assert win.start_tool("measure")
    hover(win, 20, 10, 10)
    assert press(win, Qt.Key.Key_5, "5") is False
    assert not win.next_key_wanted(None)  # a number was typed last
    hover(win, 21, 10, 10)
    assert win.next_key_wanted(None)
    win.cancel_tool()


def test_the_short_list(win):
    shape, got = win._last_build.shape, []
    win.viewport.entity_selected.connect(got.append)
    menu = win.build_pick_list(*spot(win, 10, 10, 10))
    words = [a.text() for a in menu.actions()]
    assert words[:2] == ["Pick", "Hole, 4 mm"] and "Rim of the hole, 4 mm" in words
    menu = win.build_pick_list(*spot(win, 20, 10, 10))
    menu.actions()[2].hover()
    assert win.viewport.hover_face == face_at(shape, z=0)
    menu.actions()[2].trigger()
    assert got[-1].entity_id == face_at(shape, z=0)


# -- what each tool can use --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tool, on_plate, in_hole, on_edge, on_rim", [
    ("thread", None, "face", None, "face"),
    ("plane", "face", None, "face", "face"),
    ("mirror", "face", None, "face", "face"),
    ("text", "face", None, "face", "face"),
    ("shell", "face", "face", "face", "face"),
    ("linear_pattern", None, None, "edge", None),
    ("circular_pattern", None, "edge", "edge", "edge"),
    ("measure", "face", "face", "edge", "edge"),
    ("move", None, None, None, None),
])
def test_each_tool_takes_only_what_it_can_use(win, tool, on_plate, in_hole, on_edge, on_rim):
    assert win.start_tool(tool)
    view(win, "top")
    for point, want in (((20, 10, 10), on_plate), ((10, 10, 10), in_hole), ((20, 0, 10), on_edge), ((12, 10, 10), on_rim)):
        vp = hover(win, *point)
        lit = "face" if vp.hover_face is not None else "edge" if vp.hover_edge is not None else None
        assert lit == want, point
        if want is None and tool != "move":
            assert win.hover_tip.text() == f"Click {win.pick_needs()}" or not win.hover_tip.isVisible()
    win.cancel_tool()


def test_a_click_on_the_wrong_thing_still_says_why(win):
    assert win.start_tool("thread")
    view(win, "top")
    win.viewport._handle_pick(*map(round, spot(win, 20, 10, 10)))
    assert win.tool_session.feature.face is None and "not round" in win._status_label.text()
    win.cancel_tool()


# -- sketches ----------------------------------------------------------------------------------------------------------


def draw_circle(win, x: float, y: float, r: float) -> None:
    win.sketch_session.add_shape("circle", [ClickInfo((x, y)), ClickInfo((x + r, y))], {})
    win._refresh_sketch_view()


def test_area_line_and_next_in_a_sketch(win):
    assert win.start_sketch_on_plane("XY")
    win.viewport.finish_glide()
    draw_circle(win, 0, 0, 20)
    circle = next(iter(win.sketch_session.sketch.entities))
    win.sketch_hover_display(*win.display_point_for_uv(9, 6))
    assert win.hover_tip_text == "Inside of the circle, 40 mm" and win.sketch_overlay.hover_area.actor.GetVisibility()
    win.sketch_click_display(*win.display_point_for_uv(9, 6))
    assert win.sketch_selection == {circle} and win.sketch_overlay.area.actor.GetVisibility()
    win.sketch_click_display(*win.display_point_for_uv(40, 40))
    assert win.sketch_selection == set() and not win.sketch_overlay.area.actor.GetVisibility()
    x, y = win.display_point_for_uv(20, 0)
    win.sketch_hover_display(x - 3, y)
    assert win.hover_tip_text.startswith("Circle") and not win.sketch_overlay.hover_area.actor.GetVisibility()
    assert press(win, Qt.Key.Key_Space, " ")
    assert win.hover_tip_text.startswith("Inside of the circle") and "2 of 2" in win.hover_tip_text
    win.sketch_click_display(x - 3, y)
    assert win.sketch_selection == {circle}


def test_a_finished_sketch_is_chosen_by_clicking_inside_it(win):
    assert win.start_sketch_on_plane("XY")
    win.viewport.finish_glide()
    draw_circle(win, 60, 10, 8)
    draw_circle(win, 20, 40, 5)
    win.finish_sketch()
    win.viewport.finish_glide()
    first = next(a.feature_id for a in win.viewport.flat_areas)
    view(win, "top")
    hover(win, 60, 10, 0)
    assert win.viewport.hover_area is not None and win.hover_tip.text().startswith("Sketch ")
    win.viewport._handle_pick(*map(round, spot(win, 60, 10, 0)))
    assert win.feature_tree.selected_feature_id() == first == win.target_sketch_id()
    win.viewport._handle_pick(*map(round, spot(win, 20, 10, 10)))
    assert win._last_build is not None and win.viewport.selected_face is not None

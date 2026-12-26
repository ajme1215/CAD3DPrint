"""The 3D view: orbit, zoom to the mouse, pan, fit, glide, the view cube, and how the window uses them."""

import math
import time
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from cad_core.sketch.picking import world_to_display
from cad_core.tessellation import tessellate_shape
from tests.test_tools_core import face_at, plate
from ui_desktop import mouse
from ui_desktop import viewport as viewport_module
from ui_desktop.app import create_application
from ui_desktop.camera import Pose, between, braked, eased, fit, is_upright, orbit, pan, upright, zoom
from ui_desktop.main_window import CadMainWindow
from ui_desktop.view_cube import NAMES, spot_at, spot_view
from ui_desktop.viewport import CadViewportWidget, smooth_normals

W, H = 800, 600


def pose(turn=-45.0, tip=31.0, **changes) -> Pose:
    back, up = upright(turn, tip)
    return Pose((3.0, 4.0, 5.0), back, up, 40.0, **changes)


def on_screen(p: Pose, point) -> np.ndarray:
    return np.array(world_to_display(p.state(W, H), point))


# -- the math ------------------------------------------------------------------------------------------------------


def test_orbiting_never_tilts_the_view_and_stops_at_the_poles():
    rng = np.random.default_rng(4)
    p = pose()
    for dx, dy in rng.uniform(-90, 90, (400, 2)):
        p = orbit(p, dx, dy, (10.0, -5.0, 2.0))
        assert is_upright(p) and p.right[2] == pytest.approx(0.0, abs=1e-9) and p.up[2] >= -1e-9
    assert p.half_mm == 40.0
    top = orbit(p, 0.0, -5000.0, (0.0, 0.0, 0.0))
    assert top.back == pytest.approx((0.0, 0.0, 1.0), abs=1e-9)
    assert orbit(top, 100.0, 0.0, (0.0, 0.0, 0.0)).back == pytest.approx((0.0, 0.0, 1.0), abs=1e-9)


@pytest.mark.parametrize("start", [pose(), pose(parallel=True), pose(10.0, 90.0), pose(200.0, -60.0)])
def test_the_point_an_orbit_turns_around_stays_where_it_is(start):
    pivot = (12.0, -3.0, 8.0)
    turned = orbit(start, 80.0, 30.0, pivot)
    assert on_screen(turned, pivot) == pytest.approx(on_screen(start, pivot), abs=1e-6)


def test_a_view_that_was_tilted_is_upright_after_the_first_move():
    tilted = Pose((0, 0, 0), (1.0, 0.0, 0.0), (0.0, 0.6, 0.8), 10.0)
    assert not is_upright(tilted) and is_upright(orbit(tilted, 1.0, 0.0, (0, 0, 0)))


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("factor", [1.18, 1 / 1.18, 5.0])
def test_zoom_keeps_the_point_under_the_mouse(parallel, factor):
    start, at = pose(parallel=parallel), (15.0, 2.0, -6.0)
    after = zoom(start, factor, at, least_mm=0.01, most_mm=1e5)
    assert after.half_mm == pytest.approx(40.0 / factor)
    assert on_screen(after, at) == pytest.approx(on_screen(start, at), abs=1e-6)


def test_zoom_stops_at_its_limits():
    assert zoom(pose(), 1e9, (0, 0, 0), least_mm=0.5, most_mm=100).half_mm == 0.5
    assert zoom(pose(), 1e-9, (0, 0, 0), least_mm=0.5, most_mm=100).half_mm == 100


@pytest.mark.parametrize("parallel", [False, True])
def test_the_point_that_was_grabbed_follows_the_mouse(parallel):
    start, at = pose(parallel=parallel), (15.0, 2.0, -6.0)
    after = pan(start, 37.0, -22.0, H, at)
    assert on_screen(after, at) - on_screen(start, at) == pytest.approx((37.0, -22.0), abs=1e-6)


@pytest.mark.parametrize("aspect", [0.4, 1.0, 2.5])
@pytest.mark.parametrize("size", [(80, 50, 50), (1, 1, 300), (200, 0.4, 3)])
def test_fit_shows_the_whole_part_and_fills_the_view(aspect, size):
    low, high = (-10.0, 5.0, 0.0), tuple(a + b for a, b in zip((-10.0, 5.0, 0.0), size))
    for turn, tip in ((-45, 31), (-90, 0), (-90, 90), (30, -50)):
        p = fit(*upright(turn, tip), low, high, aspect)
        w, h = round(H * aspect), H
        spots = np.array([world_to_display(p.state(w, h), (x, y, z)) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
        share = np.abs(spots / (w, h) - 0.5).max() * 2
        assert 0.8 < share < 1.0


def test_a_glide_starts_and_ends_exactly_and_stays_upright():
    a, b = pose(170.0, 10.0), Pose((9, 9, 9), *upright(-160.0, 80.0), 4.0)
    assert between(a, b, 0.0) is a and between(a, b, 1.0) is b
    turns = [math.degrees(math.atan2(between(a, b, t).back[1], between(a, b, t).back[0])) % 360 for t in np.linspace(0, 1, 9)]
    assert all(is_upright(between(a, b, t)) for t in np.linspace(0, 1, 21))
    assert 169 < min(turns) and max(turns) < 201, "the short way round"
    assert eased(0) == 0 and eased(1) == 1 and eased(0.5) == 0.5


def test_a_glide_into_a_sketch_has_no_jump():
    a, b = pose(), Pose((0, 0, 0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), 25.0, parallel=True)  # lies on its side: not upright
    steps = [between(a, b, t) for t in np.linspace(0, 1, 60)]
    spots = np.array([on_screen(p, (5.0, 5.0, 5.0)) for p in steps])
    assert np.abs(np.diff(spots, axis=0)).max() < 40


# -- the cube ------------------------------------------------------------------------------------------------------


def test_each_side_of_the_cube_shows_that_side_of_the_part():
    for spot in NAMES:
        back, up = spot_view(spot, pose())
        assert back == pytest.approx(spot, abs=1e-9)
        assert spot_at(back, up, 0.0, 0.0) == spot
    back, up = spot_view((1, -1, 1), pose())
    assert spot_at(back, up, 0.0, 0.0) == (1, -1, 1) and back[2] == pytest.approx(1 / math.sqrt(3))
    front, up = spot_view((0, -1, 0), pose())
    assert spot_at(front, up, 0.45, 0.0) == (1, -1, 0) and spot_at(front, up, 0.45, 0.45) == (1, -1, 1)
    assert spot_at(front, up, 0.9, 0.9) is None


def test_from_above_the_part_lies_square():
    for turn in (-100.0, -45.1, 0.0, 130.0):
        _back, up = spot_view((0, 0, 1), pose(turn))
        assert max(abs(v) for v in up) == pytest.approx(1.0)


# -- the view in the window ----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def view():
    app = create_application([])
    vp = CadViewportWidget(None, init_vtk=False)
    vp.resize(W, H)
    vp.show()
    QApplication.processEvents()
    vp.load_display_mesh(tessellate_shape(plate().rebuild().shape)[0], reset_camera=True)
    yield vp
    vp.close()
    app.setStyleSheet("")


def test_the_part_fills_the_view_and_the_grid_lies_under_it(view):
    view.set_view_preset("iso")
    spots = np.array([world_to_display(view.camera_state(), (x, y, z)) for x in (0, 40) for y in (0, 20) for z in (0, 10)])
    assert np.ptp(spots[:, 0]) > 0.6 * view.display_size()[0]
    x0, x1, y0, y1, z0, z1 = view._grid_poly.GetBounds()
    assert z0 == z1 and -0.2 < z0 < 0.0 and x0 < 0 and x1 > 40 and y0 < 0 and y1 > 20


def test_the_grid_follows_the_part_down(view):
    doc = plate()
    mesh = tessellate_shape(doc.rebuild().shape)[0]
    import dataclasses

    view.load_display_mesh(dataclasses.replace(mesh, vertices=mesh.vertices + (100.0, 0.0, -30.0)))
    x0, x1, *_y, z0, z1 = view._grid_poly.GetBounds()
    assert z1 < -30.0 and z0 > -30.3 and x0 < 100 and x1 > 140
    view.load_display_mesh(mesh)


def test_a_drag_orbits_and_the_wheel_zooms_to_the_mouse(view):
    view.set_view_preset("iso")
    inter, before = view._interactor, view.pose()

    def event(kind, x, y):
        inter.SetEventInformation(x, y, 0, 0, chr(0), 0, None)
        inter.InvokeEvent(kind)

    w, h = view.display_size()
    pivot, on_part = view.orbit_pivot(w // 2, h // 2)
    assert on_part
    event("LeftButtonPressEvent", w // 2, h // 2)
    for i in range(1, 12):
        event("MouseMoveEvent", w // 2 + 9 * i, h // 2 + 4 * i)
    event("LeftButtonReleaseEvent", w // 2 + 99, h // 2 + 44)
    turned = view.pose()
    assert is_upright(turned) and np.dot(turned.back, before.back) < 0.95 and view._style._nav is None
    assert np.array(world_to_display(view.camera_state(), pivot)) == pytest.approx((w // 2, h // 2), abs=0.01), "the spot under the mouse stays there"
    spot = world_to_display(view.camera_state(), (30.0, 15.0, 10.0))
    x, y = round(spot[0]), round(spot[1])
    at = view.point_under(x, y)
    for _ in range(5):
        event("MouseWheelForwardEvent", x, y)
    assert view.pose().half_mm < 0.5 * turned.half_mm
    assert np.array(world_to_display(view.camera_state(), at)) == pytest.approx((x, y), abs=0.5)


def _drag(view, button, shift, ctrl, start, by):
    """(turned, shifted, zoomed) by a drag."""
    inter, before = view._interactor, view.pose()
    for i, kind in enumerate([f"{button}ButtonPressEvent"] + 10 * ["MouseMoveEvent"] + [f"{button}ButtonReleaseEvent"]):
        share = min(i, 10) / 10
        inter.SetEventInformation(round(start[0] + share * by[0]), round(start[1] + share * by[1]), ctrl, shift, chr(0), 0, None)
        inter.InvokeEvent(kind)
    after = view.pose()
    turned = np.dot(before.back, after.back) < 1 - 1e-6
    zoomed = abs(after.half_mm / before.half_mm - 1) > 1e-6
    return turned, not turned and not zoomed and np.linalg.norm(np.subtract(before.focal, after.focal)) > 1e-3, zoomed


@pytest.mark.parametrize(
    "key, turns, shifts, zooms, nothing",
    [
        ("bambu", [("Left", 0, 0)], [("Middle", 0, 0), ("Right", 0, 0), ("Left", 1, 0)], [("Middle", 0, 1)], []),
        ("fusion", [("Middle", 1, 0)], [("Middle", 0, 0)], [("Middle", 1, 1)], [("Left", 0, 0), ("Right", 0, 0)]),
        ("blender", [("Middle", 0, 0)], [("Middle", 1, 0)], [("Middle", 0, 1)], [("Left", 0, 0), ("Right", 0, 0)]),
    ],
)
def test_every_mouse_preset_does_what_its_program_does(view, key, turns, shifts, zooms, nothing):
    picked = []
    view.entity_selected.connect(picked.append)
    view.mouse_preset = mouse.PRESETS[key]
    try:
        for drags, wanted in ((turns, (True, False, False)), (shifts, (False, True, False)), (zooms, (False, False, True)), (nothing, (False,) * 3)):
            for button, shift, ctrl in drags:
                view.set_view_preset("iso")
                w, h = view.display_size()
                assert _drag(view, button, shift, ctrl, (w // 2, h // 2), (60, 45)) == wanted, (button, shift, ctrl)
        assert picked == [], "a drag is no click"
    finally:
        view.mouse_preset = mouse.preset(None)


def _part_in_view(view, spare=20.0):
    state = view.camera_state()
    points = np.array([world_to_display(state, p) for p in view.display_mesh.vertices])
    w, h = view.display_size()
    return bool(((points[:, 0] > spare) & (points[:, 0] < w - spare) & (points[:, 1] > spare) & (points[:, 1] < h - spare)).any())


@pytest.mark.parametrize("by", [(4000, 0), (-4000, 0), (0, 3000), (0, -3000), (2500, 2500)])
def test_the_part_is_never_lost(view, by):
    view.set_view_preset("iso")
    w, h = view.display_size()
    _drag(view, "Right", 0, 0, (w // 2, h // 2), by)
    assert _part_in_view(view)
    for x, y in ((5, 5), (w - 5, h - 5)):  # zoom at an empty corner of the view, then far away
        view.set_view_preset("iso")
        for _ in range(6):
            view.wheel(x, y, 1.0)
        low, high = view._part_box()
        assert np.allclose(view._kept(view.pose()).focal, view.pose().focal, atol=0.05)
        for _ in range(100):
            view.wheel(x, y, -1.0)
        assert _part_in_view(view, 0.0) and view.pose().half_mm < 6 * np.linalg.norm(high - low)


def test_beside_the_part_the_view_turns_around_the_part(view):
    view.set_view_preset("iso")
    pivot, on_part = view.orbit_pivot(3, 3)
    assert not on_part and pivot == pytest.approx((20.0, 10.0, 5.0), abs=1e-6)
    view._apply(replace(view.pose(), focal=(70.0, 40.0, 5.0)))  # its middle is out of the view, a corner is not
    w, h = view.display_size()
    pivot, on_part = view.orbit_pivot(w - 3, 3)
    u, v = world_to_display(view.camera_state(), pivot)
    if _part_in_view(view, 0.0):
        assert on_part and 0 <= u <= w and 0 <= v <= h
    view.set_view_preset("iso")


def test_a_touch_pad_zooms_in_small_steps_and_the_wheel_can_be_turned_around(view):
    view.set_view_preset("iso")
    w, h = view.display_size()
    start = view.pose().half_mm
    for _ in range(8):
        view.wheel(w // 2, h // 2, 0.125)
    assert view.pose().half_mm == pytest.approx(start / 1.18, rel=1e-6)
    view.wheel_reversed = True
    view.wheel(w // 2, h // 2, 1.0)
    view.wheel_reversed = False
    assert view.pose().half_mm == pytest.approx(start, rel=1e-6)


def test_a_zoom_glide_keeps_the_point_under_the_mouse_all_the_way():
    start, at = pose(), (15.0, 2.0, -6.0)
    end = zoom(start, 1.6, at, least_mm=0.01, most_mm=1e5)
    for t in np.linspace(0, 1, 9):
        assert on_screen(between(start, end, t), at) == pytest.approx(on_screen(start, at), abs=1e-6)
    assert braked(0) == 0 and braked(1) == 1 and braked(0.2) > 0.4


def test_the_settings_window_changes_the_mouse_at_once_and_keeps_it():
    create_application([])
    win = CadMainWindow(init_vtk=False)
    assert win.viewport.mouse_preset.key == "bambu"
    dialog = win.show_settings()
    win.load_document(plate())
    dialog.buttons["blender"].setChecked(True)
    dialog.chk_reversed.setChecked(True)
    assert win.viewport.mouse_preset.key == "blender" and win.viewport.wheel_reversed and ("Middle-drag", "turn") in win.command_line.keys
    win.close()
    again = CadMainWindow(init_vtk=False)
    try:
        assert again.viewport.mouse_preset.key == "blender" and again.viewport.wheel_reversed
    finally:
        for key in (mouse.PRESET_KEY, mouse.REVERSE_KEY):
            again.settings.remove(key)
        again.close()


def test_a_click_on_the_cube_turns_the_view_and_selects_nothing(view):
    view.set_view_preset("iso")
    picked = []
    view.entity_selected.connect(picked.append)
    view._before_drawing(None, "")
    w, h = view.display_size()
    ratio = view._pixel_ratio()
    from ui_desktop.view_cube import CUBE_GAP_PX, CUBE_PX

    x, y = round(w - ratio * (CUBE_GAP_PX + CUBE_PX / 2)), round(h - ratio * (CUBE_GAP_PX + CUBE_PX / 2)) + 12
    spot = view.cube_spot(x, y)
    assert spot is not None
    inter = view._interactor
    inter.SetEventInformation(x, y, 0, 0, chr(0), 0, None)
    inter.InvokeEvent("LeftButtonPressEvent")
    inter.InvokeEvent("LeftButtonReleaseEvent")
    assert view.pose().back == pytest.approx(spot_view(spot, view.pose())[0], abs=1e-6) and picked == []


def test_hover_lights_up_what_a_click_takes(view):
    view.set_view_preset("top")
    w, h = view.display_size()
    x, y = world_to_display(view.camera_state(), (20.0, 4.0, 10.0))
    view._hover_pos = (x, y)
    view._flush_hover()
    assert view.hover_face is not None and view._hover_face_actor.GetVisibility()
    view._handle_pick(round(x), round(y))
    assert view.selected_face is not None and view.hover_face is None
    view._hover_pos = (x, y)
    view._flush_hover()
    assert not view._hover_face_actor.GetVisibility(), "the selected face stays in the color of the selection"
    view.stop_hover()
    view.clear_selection()


def test_round_faces_are_shaded_round_and_edges_stay_sharp():
    mesh = tessellate_shape(plate().rebuild().shape)[0]
    normals = smooth_normals(mesh)
    assert np.linalg.norm(normals, axis=1) == pytest.approx(1.0)
    for face in np.unique(mesh.face_ids):
        at = np.unique(mesh.triangles[mesh.face_ids == face])
        points, n = mesh.vertices[at], normals[at]
        if np.ptp(n, axis=0).max() < 1e-9:
            continue  # flat
        middle = points[:, :2].mean(axis=0)
        inward = (middle - points[:, :2]) / np.linalg.norm(middle - points[:, :2], axis=1)[:, None]
        assert np.einsum("ij,ij->i", inward, n[:, :2]).min() > 0.95, "a hole: its wall looks to the middle"


def test_the_view_glides_and_is_there_at_once_for_everyone_who_asks(monkeypatch):
    create_application([])
    vp = CadViewportWidget(None, init_vtk=False)
    vp.resize(W, H)
    vp.load_display_mesh(tessellate_shape(plate().rebuild().shape)[0], reset_camera=True)
    vp.show()
    monkeypatch.setattr(vp, "_render", lambda: None)
    vp._initialized = True
    try:
        start = tuple(vp.renderer.GetActiveCamera().GetPosition())
        vp.set_view_preset("top")
        assert vp.gliding and vp.pose().back == pytest.approx((0, 0, 1), abs=1e-9)
        assert tuple(vp.renderer.GetActiveCamera().GetPosition()) == start
        monkeypatch.setattr(viewport_module, "GLIDE_MS", 30)
        end = time.monotonic() + 5
        while vp.gliding and time.monotonic() < end:
            QApplication.processEvents()
        assert not vp.gliding
        assert vp.renderer.GetActiveCamera().GetDirectionOfProjection() == pytest.approx((0, 0, -1), abs=1e-6)
    finally:
        vp._initialized = False
        vp.close()


def test_a_sketch_looks_straight_at_its_face_and_the_view_comes_back():
    create_application([])
    win = CadMainWindow(init_vtk=False)
    win.load_document(plate())
    win.viewport.set_view_preset("iso")
    before = win.viewport.pose()
    win.sketch_on_face_index(face_at(win._last_build.shape, z=10))
    assert win.viewport.pose().parallel and win.viewport.pose().back == pytest.approx((0, 0, 1), abs=1e-6)
    assert not win.viewport.cube.renderer.GetDraw()
    win.viewport.fit_all()
    assert win.viewport.pose().parallel and win.viewport.view_is_normal_to_sketch()
    win.cancel_sketch(confirm=False)
    assert win.viewport.pose().back == pytest.approx(before.back) and win.viewport.pose().half_mm == pytest.approx(before.half_mm)
    win.close()

"""Picking on the displayed model without a 3D window: what a click at a pixel means."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from cad_core.sketch.model_picking import pick_edge, pick_face
from cad_core.sketch.picking import CameraState, world_to_display
from cad_core.tessellation import tessellate_shape
from tests.test_tools_core import edge_at, face_at, plate, rim_at, round_face_at


def camera(*way, parallel: bool, up=(0.0, 0.0, 1.0)) -> CameraState:
    """Looks at the middle of the plate from ``way``; the plate is about 500 pixels wide."""
    middle = np.array([20.0, 10.0, 5.0])
    pos = middle + 150.0 * np.asarray(way, dtype=float) / np.linalg.norm(way)
    return CameraState(tuple(pos), tuple(middle), up, 800, 600, parallel=parallel, parallel_scale=25.0, view_angle_deg=19.0)


@pytest.fixture(scope="module")
def model():
    shape = plate().last_build.shape
    return shape, tessellate_shape(shape)[0]


@pytest.mark.parametrize("parallel", [False, True])
def test_a_click_on_a_face_is_not_taken_by_an_edge(model, parallel):
    shape, mesh = model
    cam = camera(1, -1, 0.85, parallel=parallel)
    top, front = face_at(shape, z=10), face_at(shape, y=0)
    for point, face in (((20, 10, 10), top), ((20, 0, 5), front), ((3, 3, 10), top)):
        xy = world_to_display(cam, point)
        assert pick_edge(mesh, cam, *xy, 6.0) is None
        index, where = pick_face(mesh, cam, *xy)
        assert index == face and where == pytest.approx(point, abs=1e-6)


@pytest.mark.parametrize("parallel", [False, True])
def test_the_nearest_edge_on_the_screen_is_picked_with_its_place(model, parallel):
    shape, mesh = model
    cam = camera(1, -1, 0.85, parallel=parallel)
    x, y = world_to_display(cam, (33, 0, 10))
    index, where = pick_edge(mesh, cam, x, y + 3.0, 6.0)
    assert index == edge_at(shape, 20, 0, 10) and where == pytest.approx((33, 0, 10), abs=0.6)
    index, where = pick_edge(mesh, cam, x, y, 6.0)
    assert where == pytest.approx((33, 0, 10), abs=1e-6)
    assert pick_edge(mesh, cam, x, y + 9.0, 6.0) is None and pick_edge(mesh, cam, x, y + 9.0, 12.0) is not None
    assert pick_edge(mesh, cam, *world_to_display(cam, (12, 10, 10)), 6.0)[0] == rim_at(shape, 10, 10, 10)


@pytest.mark.parametrize("parallel", [False, True])
def test_an_edge_behind_the_model_is_not_picked(model, parallel):
    shape, mesh = model
    cam = camera(1, -1, 0.85, parallel=parallel)
    hidden = {edge_at(shape, 20, 20, 0): (20, 20, 0), edge_at(shape, 0, 10, 0): (0, 10, 0)}
    for edge, point in hidden.items():
        xy = world_to_display(cam, point)
        assert (pick_edge(mesh, cam, *xy, 3.0) or (None,))[0] != edge
        assert pick_edge(mesh, cam, *xy, 3.0, see_through=True)[0] == edge
    # the outline of the model itself is seen: its far top edge and its lower front edge
    for edge, point in ((edge_at(shape, 20, 20, 10), (20, 20, 10)), (edge_at(shape, 20, 0, 0), (20, 0, 0))):
        assert pick_edge(mesh, cam, *world_to_display(cam, point), 3.0)[0] == edge


@pytest.mark.parametrize("parallel", [False, True])
def test_of_two_edges_on_top_of_each_other_the_upper_one_is_picked(model, parallel):
    shape, mesh = model
    cam = camera(0, 0, 1, parallel=parallel, up=(0.0, 1.0, 0.0))
    for x, y in ((20, 0), (20, 20), (0, 10), (40, 10)):
        assert pick_edge(mesh, cam, *world_to_display(cam, (x, y, 10)), 6.0)[0] == edge_at(shape, x, y, 10)


def test_every_edge_in_front_can_be_picked_from_every_side(model):
    """Each straight edge of the plate is seen from the corner view on its own side."""
    shape, mesh = model
    for x in (0, 40):
        for y in (0, 20):
            for z in (0, 10):
                cam = camera(1 if x else -1, 1 if y else -1, 0.8 if z else -0.8, parallel=False)
                for point in ((20, y, z), (x, 10, z), (x, y, 5)):
                    hit = pick_edge(mesh, cam, *world_to_display(cam, point), 6.0)
                    assert hit is not None and hit[0] == edge_at(shape, *point)


def test_beside_the_model_and_inside_a_hole(model):
    shape, mesh = model
    cam = camera(0, 0, 1, parallel=False, up=(0.0, 1.0, 0.0))
    x, y = world_to_display(cam, (40, 10, 10))
    assert pick_face(mesh, cam, x + 2, y) is None and pick_face(mesh, cam, x - 2, y)[0] == face_at(shape, z=10)
    x, y = world_to_display(cam, (10, 10, 10))
    assert pick_face(mesh, cam, x, y) is None  # through the hole
    cam = camera(1, -1, 2.5, parallel=True)
    assert pick_face(mesh, cam, *world_to_display(cam, (8.6, 11.4, 9.0)))[0] == round_face_at(shape, 10, 10)


def test_the_view_uses_it(model):
    """The window's own pick: an edge or the face under the pointer, only edges, only faces, see-through in wireframe."""
    from ui_desktop.app import create_application
    from ui_desktop.main_window import CadMainWindow

    create_application([])
    w = CadMainWindow(init_vtk=False)
    try:
        w.resize(1200, 800)
        w.load_document(plate())
        w.show()
        QApplication.processEvents()
        vp, shape = w.viewport, w._last_build.shape
        cam = vp.renderer.GetActiveCamera()
        cam.SetFocalPoint(20, 10, 5)
        cam.SetPosition(100, -70, 73)
        cam.SetViewUp(0, 0, 1)
        state = vp.camera_state()

        def pick(point, mode):
            vp.set_selection_mode(mode)
            hit = vp.pick_entity(*world_to_display(state, point))
            return hit.kind, hit.entity_id

        top, edge = ("face", face_at(shape, z=10)), ("edge", edge_at(shape, 20, 0, 10))
        assert pick((20, 10, 10), "auto") == top and pick((20, 0, 10), "auto") == edge
        assert pick((20, 0.2, 10), "face") == top and pick((20, 10, 10), "edge")[0] == "none"
        behind = ("edge", edge_at(shape, 20, 20, 0))
        assert pick((20, 20, 0), "auto") != behind
        vp.set_display_mode("wireframe")
        assert pick((20, 20, 0), "auto") == behind
    finally:
        w.close()

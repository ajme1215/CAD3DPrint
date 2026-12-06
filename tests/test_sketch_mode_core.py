"""GUI-free Phase 3A sketch-mode tests: plane <-> world transforms, ray-plane picking, constraint generation,
solver rollback, DOF analysis, the tool state machine, and the shared draw-tool / undo modules."""

import json
import math

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_IN, TopAbs_OUT
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from cad_core.modeling.operations import get_indexed_faces
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch import draw_tools
from cad_core.sketch.constraints import (
    CoincidentConstraint,
    HorizontalConstraint,
    PerpendicularConstraint,
    PointOnLineConstraint,
    VerticalConstraint,
)
from cad_core.sketch.editor import (
    ORIGIN_POINT_ID,
    ClickInfo,
    DimensionRequest,
    SketchEditSession,
    build_shape,
    constraint_references,
)
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchLine
from cad_core.sketch.picking import CameraState, mm_per_pixel_on_plane, pick_on_plane, pixel_ray, world_to_display
from cad_core.sketch.solver import Sketch, SolveStatus
from cad_core.sketch.tool_state import DimensionAction, DrawAction, SelectAction, SketchToolState
from cad_core.sketch.wire_builder import sketch_to_faces
from cad_core.undo import UndoHistory
from sketch_ingest import editing


def _session(**kw) -> SketchEditSession:
    return SketchEditSession(SketchPlane.XY(), **kw)


def _counts(sketch: Sketch) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in sketch.constraints:
        k = c.to_dict()["type"]
        out[k] = out.get(k, 0) + 1
    return out


# ---------------------------------------------------------------------------
# Plane <-> world transforms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "plane, uv, world",
    [
        (SketchPlane.XY(), (3.0, 4.0), (3.0, 4.0, 0.0)),
        (SketchPlane.XZ(), (3.0, 4.0), (3.0, 0.0, 4.0)),
        (SketchPlane.YZ(), (3.0, 4.0), (0.0, 3.0, 4.0)),
        (SketchPlane.XY(offset_z=7.5), (-2.0, 1.0), (-2.0, 1.0, 7.5)),
        (SketchPlane.XZ(offset_y=50.0), (10.0, 20.0), (10.0, 50.0, 20.0)),
    ],
)
def test_datum_plane_world_round_trip(plane, uv, world):
    assert np.allclose(plane.to_world(uv), world)
    assert np.allclose(plane.to_3d_tuple(*uv), world)  # batched and scalar paths agree
    assert np.allclose(plane.to_local(world), uv)
    # Right-handed frame: X x Y = N
    assert np.allclose(np.cross(plane.x_dir, plane.y_dir), plane.normal)
    # Batched (N, 2) <-> (N, 3)
    pts = np.array([[0.0, 0.0], [1.5, -2.0], [100.0, 0.25]])
    assert np.allclose(plane.to_local(plane.to_world(pts)), pts)
    assert plane.signed_distance(plane.to_world(pts[1])) == pytest.approx(0.0, abs=1e-12)


def _face_center(face) -> np.ndarray:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    c = props.CentreOfMass()
    return np.array([c.X(), c.Y(), c.Z()])


def _classify(solid, p: np.ndarray):
    clf = BRepClass3d_SolidClassifier(solid, gp_Pnt(*map(float, p)), 1e-6)
    return clf.State()


def test_face_plane_normals_point_outward_and_frames_match_datums():
    box = BRepPrimAPI_MakeBox(gp_Pnt(-10, -20, 0), 40.0, 30.0, 5.0).Shape()
    faces = get_indexed_faces(box)
    assert len(faces) == 6
    seen_normals = set()
    for f in faces:
        plane = SketchPlane.from_planar_face(f)
        n = np.asarray(plane.normal)
        ctr = _face_center(f)
        assert _classify(box, ctr + 0.5 * n) == TopAbs_OUT
        assert _classify(box, ctr - 0.5 * n) == TopAbs_IN
        assert plane.signed_distance(ctr) == pytest.approx(0.0, abs=1e-9)
        assert np.allclose(np.cross(plane.x_dir, plane.y_dir), plane.normal)
        seen_normals.add(tuple(np.round(n).astype(int)))
        # Origin is the world origin projected onto the plane
        assert np.allclose(plane.to_local((0.0, 0.0, 0.0)), (0.0, 0.0), atol=1e-9)
    assert len(seen_normals) == 6

    top = next(SketchPlane.from_planar_face(f) for f in faces if SketchPlane.from_planar_face(f).normal[2] > 0.5)
    # Top face at Z=5: same in-plane coordinates as the XY datum plane
    assert np.allclose(top.origin_mm, (0, 0, 5)) and np.allclose(top.x_dir, (1, 0, 0)) and np.allclose(top.y_dir, (0, 1, 0))
    assert np.allclose(top.to_world((12.0, -3.0)), (12.0, -3.0, 5.0))
    front = next(SketchPlane.from_planar_face(f) for f in faces if SketchPlane.from_planar_face(f).normal[1] < -0.5)
    xz = SketchPlane.XZ(offset_y=-20.0)
    assert np.allclose(front.normal, xz.normal) and np.allclose(front.x_dir, xz.x_dir) and np.allclose(front.origin_mm, xz.origin_mm)


def test_arbitrary_oblique_face_round_trip_and_nonplanar_rejection():
    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 30.0, 20.0, 10.0).Shape()
    trsf = gp_Trsf()
    trsf.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1.0, 2.0, 0.5)), math.radians(37.0))
    rot = gp_Trsf()
    rot.SetTranslation(gp_Vec(5.0, -7.0, 3.0))
    moved = BRepBuilderAPI_Transform(box, rot.Multiplied(trsf), True).Shape()
    for idx, face in enumerate(get_indexed_faces(moved)):
        plane = SketchPlane.from_shape_face(moved, idx)
        assert plane.name == f"Face {idx}"
        n = np.asarray(plane.normal)
        assert np.linalg.norm(n) == pytest.approx(1.0)
        ctr = _face_center(face)
        assert _classify(moved, ctr + 0.5 * n) == TopAbs_OUT
        # world -> local -> world is exact for points on the face
        uv = plane.to_local(ctr)
        assert np.allclose(plane.to_world(uv), ctr, atol=1e-9)
        # an off-plane point projects along the normal
        off = ctr + 3.0 * n
        assert plane.signed_distance(off) == pytest.approx(3.0)
        assert np.allclose(plane.to_local(off), uv)

    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5.0, 10.0).Shape()
    kinds = []
    for idx in range(len(get_indexed_faces(cyl))):
        try:
            SketchPlane.from_shape_face(cyl, idx)
            kinds.append("planar")
        except ValueError as exc:
            assert "not planar" in str(exc)
            kinds.append("curved")
    assert kinds.count("curved") == 1 and kinds.count("planar") == 2
    with pytest.raises(IndexError):
        SketchPlane.from_shape_face(cyl, 99)


def test_face_plane_of_hole_floor_is_outward_for_reversed_faces():
    # Bottom of a blind pocket: its outward normal (out of the material) points +Z, into the pocket
    block = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 40.0, 40.0, 20.0).Shape()
    pocket = BRepPrimAPI_MakeBox(gp_Pnt(10, 10, 8), 20.0, 20.0, 20.0).Shape()
    solid = BRepAlgoAPI_Cut(block, pocket).Shape()
    floors = []
    for face in get_indexed_faces(solid):
        plane = SketchPlane.from_planar_face(face)
        ctr = _face_center(face)
        assert _classify(solid, ctr + 0.5 * np.asarray(plane.normal)) == TopAbs_OUT
        if abs(ctr[2] - 8.0) < 1e-6:
            floors.append(plane)
    assert len(floors) == 1 and np.allclose(floors[0].normal, (0, 0, 1))


# ---------------------------------------------------------------------------
# Ray-plane picking
# ---------------------------------------------------------------------------


def _cam(parallel: bool, **kw) -> CameraState:
    base = dict(position=(0.0, 0.0, 500.0), focal_point=(0.0, 0.0, 0.0), view_up=(0.0, 1.0, 0.0), width_px=800, height_px=600)
    base.update(kw)
    return CameraState(parallel=parallel, parallel_scale=60.0, view_angle_deg=30.0, **base)


def test_ray_plane_intersection_basics():
    plane = SketchPlane.XY()
    assert plane.intersect_ray((1.0, 2.0, 10.0), (0.0, 0.0, -1.0)) == pytest.approx((1.0, 2.0))
    # Parallel ray misses; a hit behind the origin is rejected unless allowed
    assert plane.intersect_ray((0.0, 0.0, 10.0), (1.0, 0.0, 0.0)) is None
    assert plane.intersect_ray((0.0, 0.0, 10.0), (0.0, 0.0, 1.0)) is None
    assert plane.intersect_ray((0.0, 0.0, 10.0), (0.0, 0.0, 1.0), allow_behind=True) == pytest.approx((0.0, 0.0))
    # Oblique ray onto an offset XZ plane: the hit lies on the plane at the analytic point
    xz = SketchPlane.XZ(offset_y=50.0)
    hit = xz.intersect_ray((10.0, 0.0, 5.0), (1.0, 2.0, 0.5))
    assert hit == pytest.approx((35.0, 17.5))
    assert xz.signed_distance(xz.to_world(hit)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("parallel", [True, False])
def test_pixel_ray_center_hits_focal_point_and_inverts_projection(parallel):
    cam = _cam(parallel, focal_point=(5.0, -3.0, 0.0), position=(5.0, -3.0, 400.0))
    plane = SketchPlane.XY()
    assert pick_on_plane(cam, plane, 400.0, 300.0) == pytest.approx((5.0, -3.0))
    for uv in [(0.0, 0.0), (20.0, 10.0), (-31.5, 44.0)]:
        x, y = world_to_display(cam, plane.to_world(uv))
        assert pick_on_plane(cam, plane, x, y) == pytest.approx(uv, abs=1e-9)
    # Display +X is plane +X, display +Y (VTK, origin bottom-left) is plane +Y
    a = pick_on_plane(cam, plane, 400.0, 300.0)
    b = pick_on_plane(cam, plane, 500.0, 400.0)
    assert b[0] > a[0] and b[1] > a[1]


def test_picking_on_oblique_plane_and_tolerance_scale():
    plane = SketchPlane.from_dict(
        {"origin_mm": [10.0, 20.0, 30.0], "normal": [1.0, 1.0, 1.0], "x_dir": [1.0, -1.0, 0.0], "name": "Oblique"}
    )
    pos, focal, up = plane.camera_pose((4.0, -6.0), distance=300.0)
    cam = CameraState(position=pos, focal_point=focal, view_up=up, width_px=1000, height_px=700, parallel=True, parallel_scale=50.0)
    assert pick_on_plane(cam, plane, 500.0, 350.0) == pytest.approx((4.0, -6.0), abs=1e-9)
    assert mm_per_pixel_on_plane(cam, plane) == pytest.approx(2.0 * 50.0 / 700.0, rel=1e-9)
    # Camera aligned normal to the plane: display axes are the plane's axes
    p0 = pick_on_plane(cam, plane, 500.0, 350.0)
    px = pick_on_plane(cam, plane, 600.0, 350.0)
    assert px[1] == pytest.approx(p0[1]) and px[0] > p0[0]
    # Perspective camera off-axis still lands on the plane
    cam_p = CameraState(position=(200.0, -150.0, 400.0), focal_point=plane.origin_mm, view_up=(0, 0, 1), width_px=640, height_px=480, parallel=False)
    origin, direction = pixel_ray(cam_p, 100.0, 380.0)
    uv = pick_on_plane(cam_p, plane, 100.0, 380.0)
    world = plane.to_world(uv)
    assert plane.signed_distance(world) == pytest.approx(0.0, abs=1e-9)
    assert np.linalg.norm(np.cross(world - origin, direction)) == pytest.approx(0.0, abs=1e-6)
    # Edge-on view (ray parallel to the plane) does not pick
    edge = CameraState(position=(0.0, -500.0, 0.0), focal_point=(0.0, 0.0, 0.0), view_up=(0, 0, 1), width_px=100, height_px=100)
    assert pick_on_plane(edge, SketchPlane.XY(), 50.0, 50.0) is None


# ---------------------------------------------------------------------------
# Constraint generation
# ---------------------------------------------------------------------------


def test_line_constraint_generation_from_snaps_and_shift():
    s = _session()
    ok = s.add_shape("line", [ClickInfo((0.0, 0.0), snap_point_id=ORIGIN_POINT_ID), ClickInfo((30.0, 0.0), hv="h")])
    assert ok.ok and _counts(s.sketch) == {"coincident": 1, "horizontal": 1}
    coin = next(c for c in s.sketch.constraints if isinstance(c, CoincidentConstraint))
    assert ORIGIN_POINT_ID in (coin.point_a_id, coin.point_b_id)
    # Exactly axis-aligned without Shift (e.g. grid snapped) -> vertical; snapping onto the first line's end
    line1 = next(iter(s.sketch.entities.values()))
    end_id = line1.end_id
    out = s.add_shape("line", [ClickInfo((30.0, 0.0), snap_point_id=end_id), ClickInfo((30.0, 12.0))])
    assert out.ok and _counts(s.sketch) == {"coincident": 2, "horizontal": 1, "vertical": 1}
    # A free diagonal line gets nothing
    out = s.add_shape("line", [ClickInfo((50.0, 50.0)), ClickInfo((61.0, 57.0))])
    assert out.ok and out.constraint_ids == ()
    assert s.dof_analysis().dof == 2 + 4  # chain: both lengths (start fixed by the origin); diagonal: 4


def test_rectangle_circle_arc_slot_generation_and_dof():
    sk = Sketch()
    built = build_shape(sk, "rectangle", [ClickInfo((0.0, 0.0)), ClickInfo((80.0, 50.0))])
    assert len(built.entity_ids) == 4 and len(built.point_ids) == 4
    assert sorted(type(c).__name__ for c in built.constraints) == ["HorizontalConstraint"] * 2 + ["VerticalConstraint"] * 2
    lines = [sk.entities[e] for e in built.entity_ids]
    # Corners are shared: the rectangle is closed by construction
    for a, b in zip(lines, lines[1:] + lines[:1]):
        assert a.end_id == b.start_id

    s = _session()
    assert s.add_shape("rectangle", [ClickInfo((0.0, 0.0)), ClickInfo((80.0, 50.0))]).ok
    assert s.dof_analysis().dof == 4
    assert s.add_shape("circle", [ClickInfo((20.0, 25.0)), ClickInfo((25.0, 25.0))]).ok
    assert s.dof_analysis().dof == 7
    assert s.add_shape("arc", [ClickInfo((100.0, 0.0)), ClickInfo((120.0, 0.0)), ClickInfo((110.0, 6.0))]).ok
    assert s.dof_analysis().dof == 12
    arc = next(e for e in s.sketch.entities.values() if isinstance(e, SketchArc))
    assert arc.ccw is False  # start (100,0) -> through (110,6) -> end (120,0) runs clockwise

    s = _session()
    out = s.add_shape("slot", [ClickInfo((0.0, 0.0)), ClickInfo((30.0, 10.0)), ClickInfo((5.0, -6.0))])
    assert out.ok and s.dof_analysis().dof == 5  # two centers + radius
    kinds = _counts(s.sketch)
    assert kinds == {"point_on_line": 2, "perpendicular": 3}
    ents = s.sketch.entities
    assert sum(1 for e in ents.values() if isinstance(e, SketchLine) and e.construction) == 2
    # Side lines are tangent to the caps at their shared endpoints (radius perpendicular to the side)
    for ln in (e for e in ents.values() if isinstance(e, SketchLine) and not e.construction):
        a, b = s.sketch.points[ln.start_id], s.sketch.points[ln.end_id]
        for arc in (e for e in ents.values() if isinstance(e, SketchArc)):
            c = s.sketch.points[arc.center_id]
            for p in (a, b):
                if p.id in (arc.start_id, arc.end_id):
                    assert (p.x - c.x) * (b.x - a.x) + (p.y - c.y) * (b.y - a.y) == pytest.approx(0.0, abs=1e-6)
    f = s.build_feature("sk_slot")
    faces = sketch_to_faces(f.sketch, f.plane)
    assert len(faces) == 1

    # Shift on the slot axis -> horizontal side line; snapping its first center to the origin
    s = _session()
    out = s.add_shape("slot", [ClickInfo((0.0, 0.0), ORIGIN_POINT_ID), ClickInfo((30.0, 0.0), hv="h"), ClickInfo((10.0, 4.0))])
    assert out.ok and _counts(s.sketch)["horizontal"] == 1 and s.dof_analysis().dof == 2


def test_degenerate_shapes_are_rejected_without_side_effects():
    s = _session()
    before = s.snapshot()
    out = s.add_shape("rectangle", [ClickInfo((5.0, 5.0)), ClickInfo((5.0, 20.0))])
    assert not out.ok and "non-zero" in out.message
    out = s.add_shape("arc", [ClickInfo((0.0, 0.0)), ClickInfo((10.0, 0.0)), ClickInfo((5.0, 0.0))])
    assert not out.ok and "collinear" in out.message
    assert s.snapshot() == before and not s.history.can_undo


# ---------------------------------------------------------------------------
# Solve-on-edit, rollback and DOF analysis
# ---------------------------------------------------------------------------


def _dimensioned_plate() -> tuple[SketchEditSession, list[str], str]:
    s = _session()
    assert s.add_shape("rectangle", [ClickInfo((0.0, 0.0), ORIGIN_POINT_ID), ClickInfo((80.0, 50.0))]).ok
    assert s.add_shape("circle", [ClickInfo((20.0, 25.0)), ClickInfo((25.0, 25.0))]).ok
    lines = [e for e, ent in s.sketch.entities.items() if isinstance(ent, SketchLine)]
    circle = next(e for e, ent in s.sketch.entities.items() if isinstance(ent, SketchCircle))
    return s, lines, circle


def test_dimensions_drive_geometry_and_dof_reaches_zero():
    s, lines, circle = _dimensioned_plate()
    assert s.dof_analysis().dof == 2 + 3
    assert s.add_dimension(DimensionRequest("line_length", (lines[0],)), 90.0).ok
    assert s.add_dimension(DimensionRequest("line_length", (lines[3],)), 40.0).ok
    assert s.add_dimension(DimensionRequest("diameter", (circle,)), 10.0).ok
    ctr = s.sketch.entities[circle].center_id
    assert s.add_dimension(DimensionRequest("distance", (ORIGIN_POINT_ID, ctr)), 25.0).ok
    assert s.dof_analysis().dof == 1  # the circle center can still swing around the origin
    assert [getattr(c, "name", None) for c in s.dimensions()] == ["d1", "d2", "d3", "d4"]
    corner = s.sketch.points[s.sketch.entities[lines[1]].end_id]
    assert (corner.x, corner.y) == pytest.approx((90.0, 40.0), abs=1e-6)
    assert s.sketch.entities[circle].radius == pytest.approx(5.0, abs=1e-6)
    # Constrained-vs-free status per entity: the rectangle is fully defined, the circle is not
    assert s.constrained_entity_ids() == set(lines)
    # analyze_dof agrees with the solver's DOF
    assert s.sketch.solve().dof == s.dof_analysis().dof


def test_solver_rollback_on_conflicting_and_redundant_dimensions():
    s, lines, circle = _dimensioned_plate()
    assert s.add_dimension(DimensionRequest("line_length", (lines[0],)), 80.0).ok
    depth = s.history.undo_depth
    before = s.snapshot()

    # Top edge = 60 contradicts bottom = 80 on a rectangle: solver diverges -> rolled back exactly
    out = s.add_dimension(DimensionRequest("line_length", (lines[2],)), 60.0)
    assert not out.ok and "rolled back" in out.message and "could not satisfy" in out.message
    assert out.solve is not None and out.solve.status == SolveStatus.CONFLICTING
    assert s.snapshot() == before and json.loads(s.snapshot().data) == json.loads(before.data)
    assert s.history.undo_depth == depth

    # Top edge = 80 is consistent but redundant -> rejected, sketch unchanged
    out = s.add_dimension(DimensionRequest("line_length", (lines[2],)), 80.0)
    assert not out.ok and "over-constrain" in out.message
    assert s.snapshot() == before

    # Editing a dimension to an impossible value is rolled back too
    assert s.add_dimension(DimensionRequest("distance", (s.sketch.entities[lines[0]].start_id, s.sketch.entities[lines[0]].end_id)), 80.0).ok is False
    before = s.snapshot()
    out = s.set_dimension_value("d1", -5.0)
    assert not out.ok and s.snapshot() == before
    out = s.set_dimension_value("d1", 120.0)
    assert out.ok
    corner = s.sketch.points[s.sketch.entities[lines[0]].end_id]
    assert corner.x == pytest.approx(120.0, abs=1e-6)


def test_redundant_auto_hv_is_dropped_but_shape_kept():
    s, lines, _ = _dimensioned_plate()
    top = s.sketch.entities[lines[2]]
    out = s.add_shape(
        "line", [ClickInfo((80.0, 50.0), snap_point_id=top.start_id), ClickInfo((0.0, 50.0), snap_point_id=top.end_id, hv="h")]
    )
    assert out.ok and len(out.dropped_constraint_ids) == 1
    assert out.dropped_constraint_ids[0] not in {c.id for c in s.sketch.constraints}
    assert s.dof_analysis().redundant_equations == 0


def test_session_undo_redo_delete_and_finish():
    s = _session()
    assert not s.dirty
    s.add_shape("rectangle", [ClickInfo((0.0, 0.0)), ClickInfo((10.0, 10.0))])
    s.add_shape("circle", [ClickInfo((5.0, 5.0)), ClickInfo((7.0, 5.0))])
    assert len(s.sketch.entities) == 5 and s.dirty
    assert s.history.undo_label == "Draw Circle"
    assert s.undo() and len(s.sketch.entities) == 4
    assert s.redo() and len(s.sketch.entities) == 5
    assert s.undo() and s.undo() and len(s.sketch.entities) == 0 and not s.dirty
    assert not s.undo()
    assert s.redo() and s.redo() and not s.redo()

    # Delete one rectangle side: its H/V constraint goes, shared corners stay (other sides use them)
    first = next(e for e, ent in s.sketch.entities.items() if isinstance(ent, SketchLine))
    n_pts = len(s.sketch.points)
    out = s.delete(entity_ids=[first])
    assert out.ok and first not in s.sketch.entities and len(s.sketch.points) == n_pts
    for c in s.sketch.constraints:
        assert first not in constraint_references(c)[1]
    # Deleting the circle removes its now-unused center point
    circle = next(e for e, ent in s.sketch.entities.items() if isinstance(ent, SketchCircle))
    assert s.delete(entity_ids=[circle]).ok and len(s.sketch.points) == n_pts - 1

    feat = s.build_feature("sk_9", "Sketch 9")
    assert feat.id == "sk_9" and feat.sketch.id == "sk_9" and feat.name == "Sketch 9"
    assert ORIGIN_POINT_ID not in feat.sketch.points  # unreferenced helper origin is dropped
    assert ORIGIN_POINT_ID in s.sketch.points  # ...but the session keeps it

    s2 = _session()
    s2.add_shape("line", [ClickInfo((0.0, 0.0), ORIGIN_POINT_ID), ClickInfo((5.0, 5.0))])
    assert ORIGIN_POINT_ID in s2.build_feature("sk").sketch.points  # referenced -> kept (and fixed)


def test_editing_existing_sketch_works_on_a_copy():
    sk = Sketch(id="sk_a", name="A")
    sk.add_rectangle(0.0, 0.0, 30.0, 20.0, width_name="w", height_name="h")
    original = json.dumps(sk.to_dict(), sort_keys=True)
    s = SketchEditSession(SketchPlane.XY(), sk, feature_id="sk_a", name="A")
    assert not s.dirty
    assert s.set_dimension_value("w", 45.0).ok
    assert json.dumps(sk.to_dict(), sort_keys=True) == original  # the document's sketch is untouched
    assert s.build_feature("sk_a").sketch.get_dimension_value("w").mm == pytest.approx(45.0)


# ---------------------------------------------------------------------------
# Tool state machine
# ---------------------------------------------------------------------------


def test_tool_state_snapping_priority_and_actions():
    s, lines, circle = _dimensioned_plate()
    t = SketchToolState(grid_step_mm=1.0)
    t.set_tool("line")
    # Near an existing corner -> point snap (beats grid)
    c, kind = t.resolve(s, (79.6, 50.3), tol_mm=1.0)
    assert kind == "point" and c.snap_point_id is not None and c.pos == pytest.approx((80.0, 50.0))
    # Away from points -> grid
    c, kind = t.resolve(s, (40.4, 70.6), tol_mm=1.0)
    assert kind == "grid" and c.pos == (40.0, 71.0)
    assert t.click(s, (40.4, 70.6), tol_mm=1.0) is None and t.busy
    # Shift on the second point -> H/V; only the free coordinate is grid snapped
    c, kind = t.resolve(s, (60.7, 73.2), tol_mm=1.0, shift=True)
    assert kind == "hv" and c.hv == "h" and c.pos == (61.0, 71.0)
    # Point snap still wins over Shift
    c, kind = t.resolve(s, (80.2, 50.1), tol_mm=1.0, shift=True)
    assert kind == "point" and c.hv is None
    action = t.click(s, (60.7, 73.2), tol_mm=1.0, shift=True)
    assert isinstance(action, DrawAction) and action.kind == "line" and not t.busy
    assert action.clicks[1].hv == "h"

    # Circle radius snaps to whole grid steps
    t.set_tool("circle")
    t.click(s, (100.0, 100.0), tol_mm=1.0)
    c, _ = t.resolve(s, (103.3, 104.1), tol_mm=1.0)
    assert math.hypot(c.pos[0] - 100.0, c.pos[1] - 100.0) == pytest.approx(5.0)
    preview = t.hover(s, (103.3, 104.1), tol_mm=1.0)
    assert len(preview.polylines) == 1 and len(preview.polylines[0]) > 10

    # Esc: first clears the shape in progress, then returns to Select, then does nothing
    assert t.escape() == "cleared" and t.tool == "circle"
    assert t.escape() == "select" and t.tool == "select"
    assert t.escape() == ""

    # Select picks the nearest entity
    sel = t.click(s, (40.0, 0.3), tol_mm=1.0, ctrl=True)
    assert isinstance(sel, SelectAction) and sel.entity_id == lines[0] and sel.additive

    # Dimension: line -> length, circle -> diameter, point + point -> distance
    t.set_tool("dimension")
    act = t.click(s, (40.0, 0.2), tol_mm=1.0)
    assert isinstance(act, DimensionAction) and act.request == DimensionRequest("line_length", (lines[0],))
    t.end_dimension_pick()  # the window committed the length (else a circle next = center-to-line distance)
    act = t.click(s, (25.0, 25.3), tol_mm=1.0)
    assert act.request == DimensionRequest("diameter", (circle,))
    t.end_dimension_pick()
    assert t.click(s, (0.2, 0.1), tol_mm=1.0) is None and t.busy
    ctr = s.sketch.entities[circle].center_id
    act = t.click(s, (20.1, 25.0), tol_mm=1.0)
    assert act.request.kind == "distance" and act.request.refs[1] == ctr
    assert "Dimension" in t.prompt()

    # "spline" was the unknown-tool example until Phase 3A.5 made it a real tool
    with pytest.raises(ValueError):
        t.set_tool("bezier_lasso")


def test_grid_snap_toggle_and_disabled_grid():
    s = _session()
    t = SketchToolState(grid_step_mm=5.0, grid_snap=False)
    t.set_tool("rectangle")
    c, kind = t.resolve(s, (12.3, 7.7), tol_mm=0.5)
    assert c.pos == (12.3, 7.7) and kind == ""
    t.grid_snap = True
    c, kind = t.resolve(s, (12.3, 7.7), tol_mm=0.5)
    assert c.pos == (10.0, 10.0) and kind == "grid"
    assert draw_tools.snap_to_grid(-0.2, 1.0) == 0.0 and math.copysign(1.0, draw_tools.snap_to_grid(-0.2, 1.0)) == 1.0


# ---------------------------------------------------------------------------
# Shared modules moved out of sketch_ingest.editing
# ---------------------------------------------------------------------------


def test_editing_reexports_shared_draw_tools_and_history():
    assert editing.snap_draw_point is draw_tools.snap_draw_point
    assert editing.constrain_hv is draw_tools.constrain_hv
    assert editing.DRAW_TOOL_STEPS is draw_tools.DRAW_TOOL_STEPS
    assert editing.step_allows_hv is draw_tools.step_allows_hv
    assert issubclass(editing.EditHistory, UndoHistory)
    assert editing.preview_polylines_px("rectangle", [(0, 0), (2, 3)]) == draw_tools.preview_polylines("rectangle", [(0, 0), (2, 3)])


def test_generic_undo_history_labels_and_limit():
    from dataclasses import dataclass, field

    @dataclass(frozen=True)
    class St:
        v: int
        label: str = field(default="", compare=False)

    h: UndoHistory[St] = UndoHistory(St(0), limit=3)
    assert not h.commit(St(0, "same"))
    for i in range(1, 6):
        assert h.commit(St(i, f"e{i}"))
    assert h.undo_depth == 3 and h.undo_label == "e5"
    assert h.undo().v == 4 and h.redo_label == "e5"
    h.commit(St(9, "x"))
    assert not h.can_redo
    with pytest.raises(ValueError):
        UndoHistory(limit=0)

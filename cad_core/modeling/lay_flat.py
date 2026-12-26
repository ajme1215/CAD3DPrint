"""Lay Flat: the side a part stands on when it is printed.

It is a choice saved with the part (``PartDocument.lay_flat``), not a step of its history: the design stays where it is drawn, and
only the print checks and the files for the printer use the part as it stands. The face is found again after every change: what
counts is its plane and the way it looks, not which steps it is made of. When there is none, or something reaches lower than it, that
is said; a face in another plane is never taken instead.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from OCP.TopoDS import TopoDS_Shape

from cad_core.modeling import moved_parts
from cad_core.modeling.document import BuildResult
from cad_core.modeling.edge_refs import same_face
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.face_picks import FACE_POINT_TOL_MM, FacePick, face_pick
from cad_core.modeling.operations import get_indexed_faces, inspect_face
from cad_core.modeling.placement import Placement, Put, body_key, carry
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import FaceRef, _face_sample_points, find_matcher
from cad_core.tessellation import PrintMesh, tessellate_shape

#: What reaches less than this below the face is pressed flat by the first layer
STICKS_OUT_MM = 0.01
_SAME_WAY = 1.0 - 1e-6

NOT_FLAT = "The part can only stand on a flat face"
REACHES_LOWER = "The part cannot stand on that face: another place of it reaches lower"
GONE = "The face the part stood on is gone, or could not be found again"


def _turn_down(normal: np.ndarray) -> np.ndarray:
    """The shortest turn that makes ``normal`` look straight down."""
    n = normal / np.linalg.norm(normal)
    v = np.cross(n, (0.0, 0.0, -1.0))
    if n[2] > 0 and np.linalg.norm(v) < 1e-7:
        return np.diag([1.0, -1.0, -1.0])  # upside down: every way round is as short, so about X
    # the shortest turn from a to b: I + [v] + [v]^2 / (1 + a.b), v = a x b; 1 + a.b = v.v / (1 - a.b) is exact also near upside down
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    share = 1.0 / (1.0 - n[2]) if n[2] < 0 else (1.0 + n[2]) / float(v @ v)
    return np.eye(3) + k + k @ k * share


def stand_on(shape: TopoDS_Shape, face_index: int, mesh: PrintMesh | None = None) -> Placement:
    """Where ``shape`` goes to stand with that face on the plate (Z = 0), over the same place as before. A ``FeatureError`` says
    why it cannot stand there. ``mesh``: of the shape, when it is there already; what the printer gets is made from it."""
    info = inspect_face(shape, face_index)
    if info.surface_type != "Plane" or info.normal is None:
        raise FeatureError(NOT_FLAT)
    points = np.asarray((mesh if mesh is not None else tessellate_shape(shape)[1]).vertices, dtype=float)
    turn = _turn_down(np.array(info.normal))
    after = points @ turn.T
    plate = float(turn[2] @ np.array(info.centroid_mm))
    if after[:, 2].min() < plate - STICKS_OUT_MM:
        raise FeatureError(REACHES_LOWER)
    middle = 0.5 * (points.min(axis=0) + points.max(axis=0) - after.min(axis=0) - after.max(axis=0))
    return Placement.of(turn, np.array([middle[0], middle[1], -plate]))


def choose(build: BuildResult, face_index: int) -> FacePick:
    """What to remember of a face to stand on. A face that several steps share names one of them, so it can move with that step."""
    assert build.shape is not None
    pick = face_pick(build.shape, face_index, build.face_refs, build.put_at(face_index))
    if pick.ref is not None or pick.normal is None:
        return pick
    face = get_indexed_faces(build.shape)[face_index]
    points = _face_sample_points(face)
    for m in reversed([m for matchers in build.face_matchers.values() for m in matchers]):
        if any(m.matches(pick.normal, point[None, :]) for point in points):
            d = m.descriptor
            put = Put(d.feature_id, m.place) if m.place is not None else None
            return replace(pick, ref=FaceRef(d.feature_id, d.role, SketchPlane.from_planar_face(face), d.entity_id, put), put=put)
    return pick


def _plane_now(build: BuildResult, pick: FacePick) -> tuple[np.ndarray, np.ndarray]:
    """(a point, the way it looks) of the plane of ``pick``: where the step that made it has it now, else where it was."""
    if pick.ref is not None:
        m = find_matcher(build.face_matchers.get(pick.ref.feature_id, []), pick.ref.role, pick.ref.entity_id)
        if m is not None:
            plane = m.follow(pick.ref)
            return np.array(plane.origin_mm), np.array(plane.normal)
    if pick.put is None:  # there was no Move when it was chosen
        of = pick.ref.feature_id if pick.ref is not None else body_key(build.body_name)
        pick = replace(pick, put=Put(of, Placement()))
    pick = carry(pick, build.places)
    return np.array(pick.point_mm), np.array(pick.normal)


def _find(build: BuildResult, pick: FacePick) -> int | None:
    """A face in the plane that was chosen and looking the same way. Which piece of it does not matter: the part stands the same."""
    assert build.shape is not None
    if pick.ref is not None:
        for i, ref in build.face_refs.items():
            if same_face(ref, pick.ref):
                return i
    if pick.normal is None:
        return None
    point, normal = _plane_now(build, pick)
    for i in range(len(get_indexed_faces(build.shape))):
        info = inspect_face(build.shape, i)
        if info.surface_type != "Plane" or info.normal is None or np.dot(info.normal, normal) < _SAME_WAY:
            continue
        if abs(np.dot(np.subtract(info.centroid_mm, point), normal)) <= FACE_POINT_TOL_MM:
            return i
    return None


def without_step(build: BuildResult | None, pick: FacePick, feature_id: str) -> FacePick:
    """``pick`` when that step is deleted. A new step may get its id, so the pick only keeps its plane as it is now."""
    if pick.ref is None or pick.ref.feature_id != feature_id:
        if build is None or not build.along:
            return pick
        return moved_parts.without_step(pick, feature_id, build.places, moved_parts.beside(feature_id, build.along, build.body_name))
    if build is None or build.shape is None or pick.normal is None:
        return replace(pick, ref=None, put=None)
    point, normal = _plane_now(build, pick)
    beside = moved_parts.beside(feature_id, build.along, build.body_name)
    put = Put(beside, build.places.get(beside, Placement())) if build.along else None
    return replace(pick, point_mm=tuple(point.tolist()), normal=tuple(normal.tolist()), ref=None, put=put)


def standing(build: BuildResult, pick: FacePick | None, mesh: PrintMesh | None = None) -> Placement:
    """How the part of ``build`` stands for printing; without a chosen face as it is drawn. A ``FeatureError`` when the face cannot
    be used any more. ``mesh``: see ``stand_on``."""
    if pick is None or build.shape is None:
        return Placement()
    face = _find(build, pick)
    if face is None:
        raise FeatureError(GONE)
    return stand_on(build.shape, face, mesh)

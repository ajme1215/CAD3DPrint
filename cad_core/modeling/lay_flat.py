"""Lay Flat: the side a part stands on when it is printed.

It is a choice saved with the part (``PartDocument.lay_flat``), not a step of its history: the design stays where it is drawn, and
only the print checks and the files for the printer use the part as it stands. The face is found again after every change. When it
is gone, or something reaches lower than it, that is said; another face is never taken instead.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from OCP.TopoDS import TopoDS_Shape

from cad_core.modeling.document import BuildResult
from cad_core.modeling.edge_refs import same_face
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.face_picks import FACE_POINT_TOL_MM, FacePick
from cad_core.modeling.operations import exact_box, get_indexed_faces, inspect_face
from cad_core.modeling.placement import Placement, Put, body_key, carry

#: What reaches less than this below the face is pressed flat by the first layer
STICKS_OUT_MM = 0.01
_SAME_WAY = 1.0 - 1e-6

NOT_FLAT = "The part can only stand on a flat face"
REACHES_LOWER = "The part cannot stand on that face: another place of it reaches lower"
GONE = "The face the part stood on is not there any more"


def _turn_down(normal: np.ndarray) -> np.ndarray:
    """The shortest turn that makes ``normal`` look straight down."""
    n = normal / np.linalg.norm(normal)
    if n[2] > _SAME_WAY:
        return np.diag([1.0, -1.0, -1.0])  # upside down: every way round is as short, so about X
    # the shortest turn from a to b: I + [v] + [v]^2 / (1 + a.b), v = a x b
    v = np.cross(n, (0.0, 0.0, -1.0))
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + k + k @ k / (1.0 - n[2])


def stand_on(shape: TopoDS_Shape, face_index: int) -> Placement:
    """Where ``shape`` goes to stand with that face on the plate (Z = 0), over the same place as before. A ``FeatureError`` says
    why it cannot stand there."""
    info = inspect_face(shape, face_index)
    if info.surface_type != "Plane" or info.normal is None:
        raise FeatureError(NOT_FLAT)
    turn = _turn_down(np.array(info.normal))
    before = exact_box(shape)
    after = exact_box(Placement.of(turn, np.zeros(3)).shape(shape))
    plate = float(turn[2] @ np.array(info.centroid_mm))
    if after[0, 2] < plate - STICKS_OUT_MM:
        raise FeatureError(REACHES_LOWER)
    middle = 0.5 * (before.sum(axis=0) - after.sum(axis=0))
    return Placement.of(turn, np.array([middle[0], middle[1], -plate]))


def _find(build: BuildResult, pick: FacePick) -> int | None:
    """A face in the plane that was chosen and looking the same way. Which piece of it does not matter: the part stands the same."""
    assert build.shape is not None
    refs = build.face_refs
    if pick.ref is not None:
        for i, ref in refs.items():
            if same_face(ref, pick.ref):
                return i
    if pick.normal is None:
        return None
    for i in range(len(get_indexed_faces(build.shape))):
        if i in refs:
            continue  # known to be another face
        info = inspect_face(build.shape, i)
        if info.surface_type != "Plane" or info.normal is None or np.dot(info.normal, pick.normal) < _SAME_WAY:
            continue
        if abs(np.dot(np.subtract(info.centroid_mm, pick.point_mm), pick.normal)) <= FACE_POINT_TOL_MM:
            return i
    return None


def standing(build: BuildResult, pick: FacePick | None) -> Placement:
    """How the part of ``build`` stands for printing; without a chosen face as it is drawn. A ``FeatureError`` when the face cannot
    be used any more."""
    if pick is None or build.shape is None:
        return Placement()
    if pick.put is None:  # there was no Move when it was chosen
        of = pick.ref.feature_id if pick.ref is not None else body_key(build.body_name)
        pick = replace(pick, put=Put(of, Placement()))
    face = _find(build, carry(pick, build.places))
    if face is None:
        raise FeatureError(GONE)
    return stand_on(build.shape, face)

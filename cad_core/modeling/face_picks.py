"""A face picked on the model, found again after every rebuild (stage 2 tools: Measure and Shell).

Flat faces made by an extrude / revolve are found by the feature that made them (``FaceRef``, the same link a sketch on
a face uses), so they follow the model. Every other face (a hole's wall, a fillet, a copy made by a pattern) is found by
its place: the same kind of surface, the same radius, and the picked point still on it. A face that is not found is
reported as missing; another face is never taken instead.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.TopoDS import TopoDS_Face, TopoDS_Shape
from OCP.gp import gp_Pnt

from cad_core.modeling.edge_refs import same_face
from cad_core.modeling.placement import Placement, Places, Put, carry
from cad_core.modeling.references import FaceRef, _face_sample_points

Vec3 = tuple[float, float, float]

#: The picked point must be this close (mm) to a face for the face to be the picked one
FACE_POINT_TOL_MM = 1e-3
#: Radii are the same within this distance (mm)
FACE_RADIUS_TOL_MM = 1e-3


@dataclass(frozen=True, slots=True)
class FacePick:
    """``surface``: "Plane", "Cylinder", ... (``operations.inspect_face``); ``point_mm``: a point inside the face when
    it was picked; ``ref``: the link to the feature that made it, when known."""

    surface: str
    point_mm: Vec3
    normal: Vec3 | None = None
    radius_mm: float | None = None
    ref: FaceRef | None = None
    #: Where it had been moved to when it was picked (None: it was not)
    put: Put | None = None

    def moved(self, move: Placement) -> FacePick:
        return replace(self, point_mm=move.point(self.point_mm), normal=None if self.normal is None else move.direction(self.normal))

    def to_dict(self) -> dict[str, Any]:
        data = {
            "surface": self.surface,
            "point_mm": list(self.point_mm),
            "normal": list(self.normal) if self.normal is not None else None,
            "radius_mm": self.radius_mm,
            "ref": self.ref.to_dict() if self.ref is not None else None,
        }
        return data if self.put is None else {**data, "put": self.put.to_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FacePick:
        normal, radius, ref = data.get("normal"), data.get("radius_mm"), data.get("ref")
        return cls(
            surface=str(data["surface"]),
            point_mm=tuple(float(v) for v in data["point_mm"]),  # type: ignore[arg-type]
            normal=tuple(float(v) for v in normal) if normal is not None else None,  # type: ignore[arg-type]
            radius_mm=float(radius) if radius is not None else None,
            ref=FaceRef.from_dict(ref) if ref is not None else None,
            put=Put.from_dict(data.get("put")),
        )


def face_pick(shape: TopoDS_Shape, face_index: int, face_refs: Mapping[int, FaceRef], put: Put | None = None) -> FacePick:
    """The pick of face ``face_index`` (``get_indexed_faces`` order, as the viewport picks it). ``IndexError`` for a
    bad index. ``put``: of the body, for a face without a link."""
    from cad_core.modeling.operations import get_indexed_faces, inspect_face  # local: operations imports features

    info = inspect_face(shape, face_index)
    points = _face_sample_points(get_indexed_faces(shape)[face_index])
    point = np.asarray(info.centroid_mm)
    if len(points):  # a centroid may lie off the face (a ring, a curved face)
        point = points[int(np.argmin(np.linalg.norm(points - point[None, :], axis=1)))]
    ref = face_refs.get(face_index)
    linked = ref is not None and ref.is_linked
    return FacePick(
        surface=info.surface_type,
        point_mm=(float(point[0]), float(point[1]), float(point[2])),
        normal=info.normal,
        radius_mm=info.radius_mm,
        ref=ref if linked else None,
        put=ref.put if linked else put,
    )


def _distance(face: TopoDS_Face, point: Vec3) -> float:
    dist = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*point)).Vertex(), face)
    return float(dist.Value()) if dist.IsDone() else float("inf")


def _nearest(faces: list[TopoDS_Face], candidates: list[int], point: Vec3, limit: float) -> int | None:
    """The one candidate nearest to ``point`` (within ``limit``); None when there is none or two are equally near."""
    ranked = sorted((_distance(faces[i], point), i) for i in candidates)
    if not ranked or ranked[0][0] > limit:
        return None
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] <= FACE_POINT_TOL_MM:
        return None
    return ranked[0][1]


def find_face(
    shape: TopoDS_Shape, pick: FacePick, face_refs: Mapping[int, FaceRef], places: Places | None = None,
) -> int | None:
    """Index of the picked face on ``shape``, or None when it is not there any more (or not clear which one it is). ``places``: what
    was moved. A face that did not go along with the body is one of something added after the Move."""
    here = carry(pick, places or {})
    found = _find_face(shape, here, face_refs)
    return _find_face(shape, pick, face_refs) if found is None and here is not pick else found


def _find_face(shape: TopoDS_Shape, pick: FacePick, face_refs: Mapping[int, FaceRef]) -> int | None:
    from cad_core.modeling.operations import get_indexed_faces, inspect_face  # local: operations imports features

    faces = get_indexed_faces(shape)
    if pick.ref is not None:
        linked = [i for i, ref in face_refs.items() if same_face(ref, pick.ref)]
        if len(linked) == 1:
            return linked[0]
        if linked:  # the face is in pieces now: the piece nearest to where it was clicked
            return _nearest(faces, linked, pick.point_mm, float("inf"))
    candidates: list[int] = []
    for i in range(len(faces)):
        if pick.ref is not None and i in face_refs:
            continue  # a face known to be another one
        info = inspect_face(shape, i)
        if info.surface_type != pick.surface:
            continue
        if pick.radius_mm is not None and (
            info.radius_mm is None or abs(info.radius_mm - pick.radius_mm) > FACE_RADIUS_TOL_MM
        ):
            continue
        if pick.normal is not None and info.normal is not None:
            if abs(float(np.dot(pick.normal, info.normal))) < 1.0 - 1e-6:
                continue
        candidates.append(i)
    return _nearest(faces, candidates, pick.point_mm, FACE_POINT_TOL_MM)

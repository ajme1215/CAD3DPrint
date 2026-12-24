"""Another flat side to stand the part on, on which fewer places need supports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from OCP.TopoDS import TopoDS_Shape
from scipy.spatial import ConvexHull, QhullError

from cad_core.modeling.errors import FeatureError
from cad_core.modeling.lay_flat import STICKS_OUT_MM, stand_on
from cad_core.modeling.operations import get_indexed_faces, inspect_face
from cad_core.tessellation import DisplayMesh, PrintMesh
from print_export.print_checks import Limits, Problem, steep_overhangs, too_big

#: Only the largest sides are tried: each one is a whole check of the overhangs
_SIDES = 12
#: The middle of the part must be this far inside what stands on the plate, or it may tip over
_STEADY_MM = 0.5


@dataclass(frozen=True, slots=True)
class BetterSide:
    """``face``: a face of the shape (``get_indexed_faces`` order); ``places``: how many places need supports then."""

    face: int
    places: int


def support_places(problems: Sequence[Problem]) -> int:
    return sum(p.count for p in problems if p.kind in ("ledge", "ceiling", "air"))


def _too_big(problems: Sequence[Problem]) -> bool:
    return any(p.kind in ("lay_down", "too_big") for p in problems)


def _middle(mesh: PrintMesh) -> np.ndarray:
    """The centre of mass."""
    a, b, c = (np.asarray(mesh.vertices)[mesh.triangles[:, i]] for i in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c))
    return (volume[:, None] * (a + b + c)).sum(axis=0) / (4.0 * volume.sum())


def _is_steady(contact: np.ndarray, middle: np.ndarray) -> bool:
    """``contact``: the points on the plate, ``middle``: the centre of mass, both seen from above."""
    try:
        hull = ConvexHull(contact)
    except QhullError:
        return False
    return bool((hull.equations[:, :2] @ middle + hull.equations[:, 2] < -_STEADY_MM).all())


def _sides(shape: TopoDS_Shape, display: DisplayMesh, mesh: PrintMesh) -> list[int]:
    """One face for every flat side the part can stand on without falling over, the largest first."""
    points, middle = np.asarray(mesh.vertices, dtype=float), _middle(mesh)
    sides: dict[tuple[float, ...], tuple[list[int], float, np.ndarray]] = {}
    for i in range(len(get_indexed_faces(shape))):
        info = inspect_face(shape, i)
        if info.surface_type != "Plane" or info.normal is None or info.normal[2] < -1.0 + 1e-9:
            continue  # it stands that way already
        normal = np.array(info.normal)
        level = float(normal @ info.centroid_mm)
        if (points @ normal).max() > level + STICKS_OUT_MM:
            continue
        key = tuple(np.round(normal, 6) + 0.0)
        faces, area, _ = sides.get(key, ([], 0.0, normal))
        sides[key] = ([*faces, i], area + info.area_mm2, normal)
    steady = []
    for faces, area, normal in sides.values():
        contact = display.vertices[display.triangles[np.isin(display.face_ids, faces)]].reshape(-1, 3)
        x = np.cross(normal, np.eye(3)[int(np.argmin(np.abs(normal)))])
        flat = np.stack([x / np.linalg.norm(x), np.cross(normal, x / np.linalg.norm(x))], axis=1)
        if len(contact) and _is_steady(contact @ flat, middle @ flat):
            steady.append((-area, faces[0]))
    return [face for _area, face in sorted(steady)[:_SIDES]]


def better_side(shape: TopoDS_Shape, display: DisplayMesh, mesh: PrintMesh, limits: Limits, now: Sequence[Problem]) -> BetterSide | None:
    """The side with the fewest places that need supports, the largest one of several. ``shape``, its meshes and what the check found
    (``now``) are of the part as it stands. ``None`` when no side is better than that, or nothing is wrong with it."""
    best_rank = (_too_big(now), support_places(now))
    if best_rank == (False, 0):
        return None
    best = None
    for face in _sides(shape, display, mesh):
        try:
            put = stand_on(shape, face).meshes(display, mesh)[1]
        except FeatureError:  # the exact shape reaches a little lower than its mesh
            continue
        rank = (_too_big(too_big(put, limits)), support_places(steep_overhangs(put, limits)))
        if rank < best_rank:
            best, best_rank = BetterSide(face, rank[1]), rank
            if rank == (False, 0):
                break
    return best

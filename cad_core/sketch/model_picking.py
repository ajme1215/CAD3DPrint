"""GUI-free picking on the displayed model: the edge near the pointer that can be seen, the face under it.

Works on a ``DisplayMesh`` and a ``CameraState`` (see ``picking.py``; display pixels, origin bottom-left), so it is
tested without an OpenGL context.
"""

from __future__ import annotations

import math

import numpy as np

from cad_core.sketch.picking import CameraState, pixel_ray, world_to_display
from cad_core.tessellation import DisplayMesh

Vec3 = tuple[float, float, float]

#: An edge counts as seen when one of these places (pixels) next to it is not covered by a face in front of it
_LOOK_AROUND_PX = ((0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5))
#: Edges this close together on the screen (pixels) lie on top of each other: the one nearer to the viewer counts
_SAME_PLACE_PX = 1.0
#: The mesh of a round face may lie this much (mm) in front of its exact edge
_MESH_SLACK_MM = 0.1
_NEAR_MM = 0.01


def _first_hit(mesh: DisplayMesh, camera: CameraState, x: float, y: float) -> tuple[int, float, np.ndarray] | None:
    """(triangle, distance along the ray, point) of the face nearest to the viewer at pixel (x, y)."""
    if len(mesh.triangles) == 0:
        return None
    origin, way = pixel_ray(camera, x, y)
    a, b, c = (mesh.vertices[mesh.triangles[:, i]] for i in range(3))
    e1, e2 = b - a, c - a
    p = np.cross(way, e2)
    det = np.einsum("ij,ij->i", e1, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = origin - a
        u = np.einsum("ij,ij->i", s, p) / det
        q = np.cross(s, e1)
        v = q @ way / det
        t = np.einsum("ij,ij->i", e2, q) / det
        tol = 1e-9
        hit = (np.abs(det) > 1e-14) & (u >= -tol) & (v >= -tol) & (u + v <= 1.0 + tol)
        if not camera.parallel:  # a parallel camera may stand inside the model
            hit &= t > 0.0
    if not hit.any():
        return None
    i = int(np.argmin(np.where(hit, t, np.inf)))
    return i, float(t[i]), origin + float(t[i]) * way


def pick_face(mesh: DisplayMesh, camera: CameraState, x: float, y: float) -> tuple[int, Vec3] | None:
    """(B-Rep face index, point) of the face seen at display pixel (x, y)."""
    hit = _first_hit(mesh, camera, x, y)
    if hit is None:
        return None
    return int(mesh.face_ids[hit[0]]), tuple(float(v) for v in hit[2])  # type: ignore[return-value]


def _is_seen(mesh: DisplayMesh, camera: CameraState, point: np.ndarray) -> bool:
    x, y = world_to_display(camera, point)
    for dx, dy in _LOOK_AROUND_PX:
        origin, way = pixel_ray(camera, x + dx, y + dy)
        depth = float((point - origin) @ way)
        if camera.parallel:
            px_mm = 2.0 * camera.parallel_scale / max(camera.height_px, 1)
        else:
            px_mm = 2.0 * depth * math.tan(math.radians(camera.view_angle_deg) / 2.0) / max(camera.height_px, 1)
        hit = _first_hit(mesh, camera, x + dx, y + dy)
        if hit is None or hit[1] >= depth - 2.0 * px_mm - _MESH_SLACK_MM:
            return True
    return False


def pick_edge(
    mesh: DisplayMesh, camera: CameraState, x: float, y: float, tol_px: float, *, see_through: bool = False
) -> tuple[int, Vec3] | None:
    """(B-Rep edge index, point) of the edge nearest to display pixel (x, y), at most ``tol_px`` away. An edge behind
    the model does not count, unless ``see_through`` (wireframe)."""
    if len(mesh.edge_lines) == 0:
        return None
    fwd, right, up = camera.basis()
    rel = np.asarray(mesh.edge_points, dtype=np.float64) - np.asarray(camera.position, dtype=np.float64)
    depth = rel @ fwd
    a, b = rel[mesh.edge_lines[:, 0]], rel[mesh.edge_lines[:, 1]]
    da, db = depth[mesh.edge_lines[:, 0]], depth[mesh.edge_lines[:, 1]]
    if not camera.parallel:  # a line that runs past the eye is cut off just in front of it
        ahead = np.maximum(da, db) > _NEAR_MM
        t = np.where(ahead, (_NEAR_MM - da) / np.where(da == db, 1.0, db - da), 0.0)[:, None]
        at_near = a + t * (b - a)
        a, b = np.where((ahead & (da < _NEAR_MM))[:, None], at_near, a), np.where((ahead & (db < _NEAR_MM))[:, None], at_near, b)
        da, db = a @ fwd, b @ fwd

    def on_screen(points: np.ndarray, away: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if camera.parallel:
            px_per_mm = np.full(len(points), camera.height_px / (2.0 * camera.parallel_scale))
        else:
            half = math.tan(math.radians(camera.view_angle_deg) / 2.0)
            px_per_mm = camera.height_px / (2.0 * half * np.maximum(away, 1e-9))
        screen = np.stack([points @ right, points @ up], axis=1) * px_per_mm[:, None]
        return screen + np.array([camera.width_px / 2.0 - float(x), camera.height_px / 2.0 - float(y)]), px_per_mm

    (p, scale_a), (q, scale_b) = on_screen(a, da), on_screen(b, db)
    d = q - p
    size = np.einsum("ij,ij->i", d, d)
    f = np.clip(-np.einsum("ij,ij->i", p, d) / np.where(size > 0.0, size, 1.0), 0.0, 1.0)
    gap = np.linalg.norm(p + f[:, None] * d, axis=1)
    if not camera.parallel:
        gap = np.where(ahead, gap, np.inf)
    tried: set[int] = set()
    best: tuple[int, Vec3] | None = None
    best_depth, reach = math.inf, float(tol_px)
    for i in np.argsort(gap):
        if gap[i] > reach:
            break
        edge = int(mesh.edge_ids[i])
        if edge in tried:
            continue
        tried.add(edge)
        # the place on the screen back to the place on the edge (perspective)
        wa, wb = scale_a[i], scale_b[i]
        k = f[i] * wb / (f[i] * wb + (1.0 - f[i]) * wa)
        point = np.asarray(camera.position, dtype=np.float64) + (1.0 - k) * a[i] + k * b[i]
        away = (1.0 - k) * da[i] + k * db[i]
        if away < best_depth - _MESH_SLACK_MM and (see_through or _is_seen(mesh, camera, point)):
            if best is None:
                reach = min(reach, float(gap[i]) + _SAME_PLACE_PX)
            best, best_depth = (edge, tuple(float(v) for v in point)), away  # type: ignore[assignment]
    return best

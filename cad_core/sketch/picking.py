"""GUI-free camera ray math for picking on sketch planes.

The 3D viewport (VTK) only reports the cursor's display position; everything else is plain math here so it
is unit tested without an OpenGL context:

* ``CameraState`` mirrors the VTK camera parameters (position, focal point, view-up, view angle or
  parallel scale) plus the viewport size in pixels.
* ``pixel_ray`` turns a display position (VTK convention: origin bottom-left, +Y up) into a world ray,
  the same ray VTK's ``DisplayToWorld`` at the near/far planes produces.
* ``pick_on_plane`` intersects that ray with a ``SketchPlane`` -> local (u, v) mm.
* ``mm_per_pixel_on_plane`` converts a screen-pixel pick tolerance into sketch millimeters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from cad_core.modeling.planes import SketchPlane

Vec3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class CameraState:
    """Snapshot of a viewport camera. ``view_angle_deg`` is the full vertical field of view (perspective);
    ``parallel_scale`` is half the viewport height in world units (parallel projection)."""

    position: Vec3
    focal_point: Vec3
    view_up: Vec3
    width_px: int
    height_px: int
    parallel: bool = True
    parallel_scale: float = 100.0
    view_angle_deg: float = 30.0

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Orthonormal (forward, right, up) camera axes; ``up`` is ``view_up`` made perpendicular to forward."""
        fwd = np.asarray(self.focal_point, dtype=np.float64) - np.asarray(self.position, dtype=np.float64)
        f_len = float(np.linalg.norm(fwd))
        if f_len <= 1e-12:
            raise ValueError("Camera position and focal point coincide")
        fwd /= f_len
        up = np.asarray(self.view_up, dtype=np.float64)
        up = up - float(np.dot(up, fwd)) * fwd
        u_len = float(np.linalg.norm(up))
        if u_len <= 1e-12:
            raise ValueError("Camera view-up is parallel to the view direction")
        up /= u_len
        right = np.cross(fwd, up)
        return fwd, right, up


def pixel_ray(camera: CameraState, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    """World ray (origin, unit direction) through display pixel (x, y), VTK convention (origin bottom-left).

    Parallel projection: rays share the view direction and start on the camera plane, offset by the
    pixel's position in the view. Perspective: rays start at the camera position and fan out over the
    vertical view angle.
    """
    w = max(int(camera.width_px), 1)
    h = max(int(camera.height_px), 1)
    ndc_x = 2.0 * float(x) / w - 1.0
    ndc_y = 2.0 * float(y) / h - 1.0
    aspect = w / h
    fwd, right, up = camera.basis()
    pos = np.asarray(camera.position, dtype=np.float64)
    if camera.parallel:
        half_h = float(camera.parallel_scale)
        origin = pos + right * (ndc_x * half_h * aspect) + up * (ndc_y * half_h)
        return origin, fwd.copy()
    tan_half = math.tan(math.radians(float(camera.view_angle_deg)) / 2.0)
    d = fwd + right * (ndc_x * tan_half * aspect) + up * (ndc_y * tan_half)
    return pos.copy(), d / float(np.linalg.norm(d))


def qt_to_display(x: float, y: float, height_px: int) -> tuple[float, float]:
    """Qt widget coordinates (origin top-left, +Y down) -> VTK display coordinates (origin bottom-left)."""
    return float(x), float(height_px) - float(y)


def pick_on_plane(camera: CameraState, plane: SketchPlane, x: float, y: float) -> tuple[float, float] | None:
    """Local (u, v) mm where the ray through display pixel (x, y) hits ``plane``, or None if it misses.

    For a parallel camera the plane may lie behind the camera plane (VTK clips by range, not by sign), so
    hits behind the ray origin are accepted there.
    """
    origin, direction = pixel_ray(camera, x, y)
    return plane.intersect_ray(origin, direction, allow_behind=camera.parallel)


def mm_per_pixel_on_plane(camera: CameraState, plane: SketchPlane, x: float | None = None, y: float | None = None) -> float:
    """Sketch millimeters spanned by one screen pixel on ``plane`` near display pixel (x, y).

    Defaults to the viewport center. Falls back to the parallel scale (or 1.0) if the plane is edge-on.
    """
    cx = camera.width_px / 2.0 if x is None else float(x)
    cy = camera.height_px / 2.0 if y is None else float(y)
    a = pick_on_plane(camera, plane, cx, cy)
    b = pick_on_plane(camera, plane, cx + 1.0, cy)
    c = pick_on_plane(camera, plane, cx, cy + 1.0)
    if a is None or b is None or c is None:
        return 2.0 * float(camera.parallel_scale) / max(camera.height_px, 1) if camera.parallel else 1.0
    return max(math.hypot(b[0] - a[0], b[1] - a[1]), math.hypot(c[0] - a[0], c[1] - a[1]), 1e-9)


def world_to_display(camera: CameraState, world: Sequence[float]) -> tuple[float, float]:
    """Project a world point to display pixels (VTK convention); inverse of ``pixel_ray`` for testing/overlays."""
    fwd, right, up = camera.basis()
    pos = np.asarray(camera.position, dtype=np.float64)
    rel = np.asarray(world, dtype=np.float64) - pos
    w = max(int(camera.width_px), 1)
    h = max(int(camera.height_px), 1)
    aspect = w / h
    if camera.parallel:
        half_h = float(camera.parallel_scale)
        ndc_x = float(np.dot(rel, right)) / (half_h * aspect)
        ndc_y = float(np.dot(rel, up)) / half_h
    else:
        depth = float(np.dot(rel, fwd))
        if depth <= 1e-12:
            raise ValueError("Point is behind the camera")
        tan_half = math.tan(math.radians(float(camera.view_angle_deg)) / 2.0)
        ndc_x = float(np.dot(rel, right)) / (depth * tan_half * aspect)
        ndc_y = float(np.dot(rel, up)) / (depth * tan_half)
    return ((ndc_x + 1.0) * w / 2.0, (ndc_y + 1.0) * h / 2.0)

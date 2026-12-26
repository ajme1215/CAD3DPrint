"""3D reference sketch planes and coordinate transforms."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Plane
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopoDS import TopoDS_Face, TopoDS_Shape
from OCP.gp import gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt, gp_Vec

from cad_core.units import Length


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    mag = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if mag < 1e-12:
        raise ValueError(f"Zero-length vector cannot be normalized: {v!r}")
    return (v[0] / mag, v[1] / mag, v[2] / mag)


def _reject(v: tuple[float, float, float], n: tuple[float, float, float]) -> tuple[float, float, float]:
    """Component of v perpendicular to the unit vector n."""
    d = v[0] * n[0] + v[1] * n[1] + v[2] * n[2]
    return (v[0] - d * n[0], v[1] - d * n[1], v[2] - d * n[2])


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def outward_normal(face: TopoDS_Face) -> tuple[float, float, float]:
    """The unit normal of a flat face, away from the material. The kernel also makes planes whose axes are left-handed (a
    chamfer, the bottom of a turned part, a mirrored copy): there the plane's own direction points the other way."""
    pos = BRepAdaptor_Surface(face, True).Plane().Position()
    d = pos.Direction()
    sign = 1.0 if pos.Direct() != (face.Orientation() == TopAbs_REVERSED) else -1.0
    return _normalize((sign * d.X(), sign * d.Y(), sign * d.Z()))


@dataclass(frozen=True, slots=True)
class SketchPlane:
    """Right-handed 3D plane defined by origin (mm), unit normal, and unit X-axis."""

    origin_mm: tuple[float, float, float]
    normal: tuple[float, float, float]
    x_dir: tuple[float, float, float]
    name: str = "Plane"

    def __post_init__(self) -> None:
        n = _normalize(self.normal)
        # Orthonormalize x_dir against normal
        dot = self.x_dir[0] * n[0] + self.x_dir[1] * n[1] + self.x_dir[2] * n[2]
        x_orth = (
            self.x_dir[0] - dot * n[0],
            self.x_dir[1] - dot * n[1],
            self.x_dir[2] - dot * n[2],
        )
        x = _normalize(x_orth)
        orig = (float(self.origin_mm[0]), float(self.origin_mm[1]), float(self.origin_mm[2]))
        object.__setattr__(self, "origin_mm", orig)
        object.__setattr__(self, "normal", n)
        object.__setattr__(self, "x_dir", x)

    @property
    def y_dir(self) -> tuple[float, float, float]:
        return _cross(self.normal, self.x_dir)

    @classmethod
    def XY(cls, offset_z: Length | float = 0.0) -> SketchPlane:
        z_mm = offset_z.mm if isinstance(offset_z, Length) else float(offset_z)
        return cls(origin_mm=(0.0, 0.0, z_mm), normal=(0.0, 0.0, 1.0), x_dir=(1.0, 0.0, 0.0), name="XY")

    @classmethod
    def XZ(cls, offset_y: Length | float = 0.0) -> SketchPlane:
        y_mm = offset_y.mm if isinstance(offset_y, Length) else float(offset_y)
        # X_local = +X_world, Y_local = +Z_world, Normal = -Y_world (right-handed: X cross Y = (1,0,0)x(0,0,1)=(0,-1,0))
        return cls(origin_mm=(0.0, y_mm, 0.0), normal=(0.0, -1.0, 0.0), x_dir=(1.0, 0.0, 0.0), name="XZ")

    @classmethod
    def YZ(cls, offset_x: Length | float = 0.0) -> SketchPlane:
        x_mm = offset_x.mm if isinstance(offset_x, Length) else float(offset_x)
        # X_local = +Y_world, Y_local = +Z_world, Normal = +X_world
        return cls(origin_mm=(x_mm, 0.0, 0.0), normal=(1.0, 0.0, 0.0), x_dir=(0.0, 1.0, 0.0), name="YZ")

    def offset(self, distance: Length | float, name: str | None = None) -> SketchPlane:
        d = distance.mm if isinstance(distance, Length) else float(distance)
        new_orig = (
            self.origin_mm[0] + d * self.normal[0],
            self.origin_mm[1] + d * self.normal[1],
            self.origin_mm[2] + d * self.normal[2],
        )
        return SketchPlane(
            origin_mm=new_orig,
            normal=self.normal,
            x_dir=self.x_dir,
            name=name or f"{self.name}_offset",
        )

    @classmethod
    def from_planar_face(cls, face: TopoDS_Face, name: str = "FacePlane") -> SketchPlane:
        """Sketch plane on a planar B-Rep face, with a deterministic, readable local frame.

        * Normal: the face's outward normal (``outward_normal``), so an
          Extrude in the NORMAL direction grows away from the solid.
        * Origin: the world origin projected onto the plane, so a sketch on a top face at Z=h uses the
          same X/Y coordinates as the XY datum plane.
        * Axes: for faces closer to horizontal (|n.z| > cos 45 deg), local X is world +X projected
          onto the plane; otherwise local Y is world +Z projected (sketch "up" is world up) and
          X = Y x N. This reproduces the XY / XZ / YZ datum frames for faces parallel to them.

        Raises ValueError for non-planar faces.
        """
        adaptor = BRepAdaptor_Surface(face, True)
        if adaptor.GetType() != GeomAbs_Plane:
            raise ValueError("Selected face is not planar")
        pln = adaptor.Plane()
        loc = pln.Location()
        n = outward_normal(face)
        d = loc.X() * n[0] + loc.Y() * n[1] + loc.Z() * n[2]
        origin = (d * n[0], d * n[1], d * n[2])
        if abs(n[2]) > math.sqrt(0.5):
            x_dir = _reject((1.0, 0.0, 0.0), n)
        else:
            y_dir = _normalize(_reject((0.0, 0.0, 1.0), n))
            x_dir = _cross(y_dir, n)
        return cls(origin_mm=origin, normal=n, x_dir=x_dir, name=name)

    @classmethod
    def from_shape_face(cls, shape: TopoDS_Shape, face_index: int, name: str | None = None) -> SketchPlane:
        """Plane of the ``face_index``-th face (``get_indexed_faces`` order, as the viewport picks it)."""
        from cad_core.modeling.operations import get_indexed_faces

        faces = get_indexed_faces(shape)
        if not 0 <= face_index < len(faces):
            raise IndexError(f"Face index {face_index} out of range (shape has {len(faces)} faces)")
        return cls.from_planar_face(faces[face_index], name=name or f"Face {face_index}")

    # ------------------------------------------------------------------
    # Plane <-> world transforms (numpy, batched) and ray picking
    # ------------------------------------------------------------------

    def to_world(self, uv: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Map local (u, v) points, shape (N, 2) or (2,), to world XYZ (N, 3) or (3,)."""
        arr = np.asarray(uv, dtype=np.float64)
        single = arr.ndim == 1
        arr = np.atleast_2d(arr)
        out = (
            np.asarray(self.origin_mm)[None, :]
            + arr[:, 0:1] * np.asarray(self.x_dir)[None, :]
            + arr[:, 1:2] * np.asarray(self.y_dir)[None, :]
        )
        return out[0] if single else out

    def to_local(self, xyz: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Project world points, shape (N, 3) or (3,), onto the plane: local (u, v) (N, 2) or (2,)."""
        arr = np.asarray(xyz, dtype=np.float64)
        single = arr.ndim == 1
        rel = np.atleast_2d(arr) - np.asarray(self.origin_mm)[None, :]
        out = np.stack([rel @ np.asarray(self.x_dir), rel @ np.asarray(self.y_dir)], axis=1)
        return out[0] if single else out

    def signed_distance(self, xyz: Sequence[float]) -> float:
        """Signed distance (mm) of a world point from the plane, positive on the normal side."""
        return float(np.dot(np.asarray(xyz, dtype=np.float64) - np.asarray(self.origin_mm), np.asarray(self.normal)))

    def intersect_ray(
        self, origin: Sequence[float], direction: Sequence[float], *, allow_behind: bool = False
    ) -> tuple[float, float] | None:
        """Intersect a world ray with the plane; return the hit in local (u, v) mm, or None.

        None when the ray is parallel to the plane (|n.d| < 1e-9 * |d|) or, unless ``allow_behind``,
        when the hit lies behind the ray origin (t < 0).
        """
        o = np.asarray(origin, dtype=np.float64)
        d = np.asarray(direction, dtype=np.float64)
        n = np.asarray(self.normal)
        denom = float(np.dot(n, d))
        d_len = float(np.linalg.norm(d))
        if d_len <= 1e-15 or abs(denom) < 1e-9 * d_len:
            return None
        t = float(np.dot(n, np.asarray(self.origin_mm) - o)) / denom
        if t < 0.0 and not allow_behind:
            return None
        u, v = self.to_local(o + t * d)
        return (float(u), float(v))

    def camera_pose(
        self, center_uv: Sequence[float] = (0.0, 0.0), distance: float = 500.0
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        """(position, focal_point, view_up) looking straight down -normal at ``center_uv``, local +Y up."""
        focal = self.to_3d_tuple(float(center_uv[0]), float(center_uv[1]))
        n = self.normal
        pos = (focal[0] + distance * n[0], focal[1] + distance * n[1], focal[2] + distance * n[2])
        return pos, focal, self.y_dir

    def to_3d_tuple(self, x: float, y: float, z_local: float = 0.0) -> tuple[float, float, float]:
        yd = self.y_dir
        return (
            self.origin_mm[0] + x * self.x_dir[0] + y * yd[0] + z_local * self.normal[0],
            self.origin_mm[1] + x * self.x_dir[1] + y * yd[1] + z_local * self.normal[1],
            self.origin_mm[2] + x * self.x_dir[2] + y * yd[2] + z_local * self.normal[2],
        )

    def to_3d(self, x: float, y: float, z_local: float = 0.0) -> gp_Pnt:
        px, py, pz = self.to_3d_tuple(x, y, z_local)
        return gp_Pnt(px, py, pz)

    def project_3d(self, p: gp_Pnt) -> tuple[float, float]:
        dx = p.X() - self.origin_mm[0]
        dy = p.Y() - self.origin_mm[1]
        dz = p.Z() - self.origin_mm[2]
        yd = self.y_dir
        return (
            dx * self.x_dir[0] + dy * self.x_dir[1] + dz * self.x_dir[2],
            dx * yd[0] + dy * yd[1] + dz * yd[2],
        )

    def to_gp_ax2(self) -> gp_Ax2:
        return gp_Ax2(
            gp_Pnt(*self.origin_mm),
            gp_Dir(*self.normal),
            gp_Dir(*self.x_dir),
        )

    def to_gp_ax2_at(self, x: float, y: float) -> gp_Ax2:
        return gp_Ax2(
            self.to_3d(x, y),
            gp_Dir(*self.normal),
            gp_Dir(*self.x_dir),
        )

    def to_gp_ax3(self) -> gp_Ax3:
        return gp_Ax3(
            gp_Pnt(*self.origin_mm),
            gp_Dir(*self.normal),
            gp_Dir(*self.x_dir),
        )

    def normal_vec(self) -> gp_Vec:
        return gp_Vec(*self.normal)

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin_mm": list(self.origin_mm),
            "normal": list(self.normal),
            "x_dir": list(self.x_dir),
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SketchPlane:
        return cls(
            origin_mm=tuple(float(v) for v in data["origin_mm"]),  # type: ignore[arg-type]
            normal=tuple(float(v) for v in data["normal"]),  # type: ignore[arg-type]
            x_dir=tuple(float(v) for v in data["x_dir"]),  # type: ignore[arg-type]
            name=str(data.get("name", "Plane")),
        )

"""3D reference sketch planes and coordinate transforms."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Plane
from OCP.TopoDS import TopoDS_Face
from OCP.gp import gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt, gp_Vec

from cad_core.units import Length


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    mag = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if mag < 1e-12:
        raise ValueError(f"Zero-length vector cannot be normalized: {v!r}")
    return (v[0] / mag, v[1] / mag, v[2] / mag)


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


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
        adaptor = BRepAdaptor_Surface(face, True)
        if adaptor.GetType() != GeomAbs_Plane:
            raise ValueError("Selected face is not planar")
        pln = adaptor.Plane()
        ax3 = pln.Position()
        loc = ax3.Location()
        n = ax3.Direction()
        x = ax3.XDirection()
        return cls(
            origin_mm=(loc.X(), loc.Y(), loc.Z()),
            normal=(n.X(), n.Y(), n.Z()),
            x_dir=(x.X(), x.Y(), x.Z()),
            name=name,
        )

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

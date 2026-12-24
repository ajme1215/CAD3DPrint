"""Where a body was put: turned, then shifted. Never stretched or mirrored."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Shape
from OCP.gp import gp_Trsf

from cad_core.tessellation import DisplayMesh, PrintMesh

Vec3 = tuple[float, float, float]
_NO_TURN: tuple[Vec3, Vec3, Vec3] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
#: Rounding errors of a turn: closer than this to 0 or 1 is 0 or 1
_WHOLE = 1e-12


def _tidy(value: float) -> float:
    near = round(value)
    return float(near) + 0.0 if abs(value - near) < _WHOLE else float(value)  # + 0.0: no "-0.0"


@dataclass(frozen=True, slots=True)
class Placement:
    """A point ``p`` goes to ``turn @ p + shift`` (mm)."""

    turn: tuple[Vec3, Vec3, Vec3] = _NO_TURN
    shift: Vec3 = (0.0, 0.0, 0.0)

    @classmethod
    def of(cls, turn: np.ndarray, shift: np.ndarray) -> Placement:
        return cls(
            tuple(tuple(_tidy(v) for v in row) for row in np.asarray(turn).tolist()),  # type: ignore[arg-type]
            tuple(_tidy(v) for v in np.asarray(shift).tolist()),  # type: ignore[arg-type]
        )

    @property
    def stays(self) -> bool:
        """Nothing moves."""
        return self == Placement()

    @property
    def turns(self) -> bool:
        return self.turn != _NO_TURN

    def directions(self, vectors: np.ndarray) -> np.ndarray:
        return np.asarray(vectors, dtype=np.float64) @ np.array(self.turn).T

    def points(self, points: np.ndarray) -> np.ndarray:
        """``points``: (..., 3) mm."""
        return self.directions(points) + np.array(self.shift)

    def inverse(self) -> Placement:
        back = np.array(self.turn).T
        return Placement.of(back, -back @ np.array(self.shift))

    def trsf(self) -> gp_Trsf:
        out = gp_Trsf()
        out.SetValues(*(v for row, d in zip(self.turn, self.shift) for v in (*row, d)))
        out.SetScaleFactor(1.0)  # not 1.0000000000000002, which a location refuses
        return out

    def shape(self, shape: TopoDS_Shape) -> TopoDS_Shape:
        """The same shape at its new place: faces and edges keep their order, and its mesh is used again."""
        return shape if self.stays else shape.Moved(TopLoc_Location(self.trsf()))

    def meshes(self, display: DisplayMesh, mesh: PrintMesh) -> tuple[DisplayMesh, PrintMesh]:
        """The meshes of a shape as those of ``self.shape`` of it."""
        if self.stays:
            return display, mesh
        return (
            DisplayMesh(
                self.points(display.vertices), display.triangles, self.directions(display.normals), display.face_ids,
                self.points(display.edge_points), display.edge_lines, display.edge_ids,
            ),
            PrintMesh(self.points(mesh.vertices), mesh.triangles),
        )

"""Where a body was put: turned, then shifted. Never stretched or mirrored.

What is picked on a body that has been moved (a face for a sketch, an edge for a fillet) keeps a ``Put``: where it had been moved to
by then. When the moves change later, ``carry`` takes the pick along, so it stays on the same place of the part.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, TypeVar

import numpy as np
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Shape
from OCP.gp import gp_Trsf

from cad_core.modeling.planes import SketchPlane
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

    def point(self, point: Vec3) -> Vec3:
        return tuple(self.points(np.array(point)).tolist())  # type: ignore[return-value]

    def direction(self, vector: Vec3) -> Vec3:
        return tuple(self.directions(np.array(vector)).tolist())  # type: ignore[return-value]

    def plane(self, plane: SketchPlane) -> SketchPlane:
        if self.stays:
            return plane
        return SketchPlane(self.point(plane.origin_mm), self.direction(plane.normal), self.direction(plane.x_dir), plane.name)

    def then(self, after: Placement) -> Placement:
        """This move, and ``after`` that one."""
        turn = np.array(after.turn)
        return Placement.of(turn @ np.array(self.turn), turn @ np.array(self.shift) + np.array(after.shift))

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

    def to_dict(self) -> dict[str, Any]:
        return {"turn": [list(row) for row in self.turn], "shift": list(self.shift)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Placement:
        turn, shift = (np.array(data[key], dtype=np.float64) for key in ("turn", "shift"))
        if turn.shape != (3, 3) or shift.shape != (3,) or np.abs(turn @ turn.T - np.eye(3)).max() > 1e-6 or np.linalg.det(turn) < 0:
            raise ValueError("The file is damaged: a place on a moved part is not a turn and a shift")
        return cls.of(turn, shift)


@dataclass(frozen=True, slots=True)
class Put:
    """Where something had been moved to when it was picked. ``of``: the feature that made it, whose moves it goes along with, or,
    when that is not known, its body (``body_key``)."""

    of: str
    place: Placement

    def to_dict(self) -> dict[str, Any]:
        return {"of": self.of, **self.place.to_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Put | None:
        return cls(str(data["of"]), Placement.from_dict(data)) if data else None


#: What was moved so far, and where to: feature ids and ``body_key`` s. It has everything a Move step came after, also one that is
#: switched off; what is not in it was made after the last Move
Places = Mapping[str, Placement]


def body_key(body_name: str) -> str:
    return f"body:{body_name}"


P = TypeVar("P")


def moved_since(pick: Any, places: Places) -> Placement:
    """How the thing ``pick`` (anything with a ``put``) is on was moved since it was picked."""
    put = getattr(pick, "put", None)
    now = places.get(put.of, Placement()) if put is not None else None
    return Placement() if now is None or now == put.place else put.place.inverse().then(now)


def carry(pick: P, places: Places) -> P:
    """``pick`` (anything with a ``put`` and a ``moved``) on the same place of the part now."""
    move = moved_since(pick, places)
    if move.stays:
        return pick
    of = pick.put.of  # type: ignore[attr-defined]
    return replace(pick.moved(move), put=Put(of, places.get(of, Placement())))  # type: ignore[attr-defined,type-var]

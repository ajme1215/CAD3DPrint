"""What the faces and edges of a part are, for picking: "Hole, 6.5 mm", which tool can use them, which rims belong to a round wall.

Read from the exact shape when it is first asked for, and remembered. Nothing here changes the part.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape

from cad_core.modeling.operations import EdgeInfo, get_indexed_faces, inspect_edge

FLAT, HOLE, ROD, ROUND, CONE, BALL, RING, OTHER = "flat", "hole", "rod", "round", "cone", "ball", "ring", "other"
#: Faces that go this far round (degrees) are a whole hole or rod
_WHOLE_DEG = 350.0


@dataclass(frozen=True, slots=True)
class FaceFacts:
    """``kind``: "flat", "hole" / "rod" (a whole round wall), "round" (a piece of one, such as a rounded edge) ..."""

    kind: str
    radius_mm: float | None = None
    inside: bool = False  # the material is around it, as in a hole


@dataclass(frozen=True, slots=True)
class Rim:
    """One end of a hole or a rod: the edges around it and the faces of the round wall."""

    edges: tuple[int, ...]
    walls: tuple[int, ...]
    inside: bool


@dataclass(frozen=True, slots=True)
class _Round:
    inside: bool
    radius: float
    axis: tuple[float, ...]  # the same numbers for every face around the same axis
    turn_deg: float


class ShapeFacts:
    def __init__(self, shape: TopoDS_Shape) -> None:
        self._shape = shape
        self._edges: dict[int, EdgeInfo] = {}

    @cached_property
    def _surfaces(self) -> list[tuple[str, float | None, _Round | None]]:
        words = {GeomAbs_Plane: FLAT, GeomAbs_Cylinder: ROUND, GeomAbs_Cone: CONE, GeomAbs_Sphere: BALL, GeomAbs_Torus: RING}
        out: list[tuple[str, float | None, _Round | None]] = []
        for face in get_indexed_faces(self._shape):
            surface = BRepAdaptor_Surface(face, True)
            kind = words.get(surface.GetType(), OTHER)
            if kind == BALL:
                out.append((kind, float(surface.Sphere().Radius()), None))
            elif kind == RING:
                out.append((kind, float(surface.Torus().MinorRadius()), None))
            elif kind == ROUND:
                cylinder = surface.Cylinder()
                pos = cylinder.Position()
                way = np.array([pos.Direction().X(), pos.Direction().Y(), pos.Direction().Z()])
                way *= math.copysign(1.0, way[int(np.argmax(np.abs(way) > 1e-6))])
                at = np.array([pos.Location().X(), pos.Location().Y(), pos.Location().Z()])
                at = at - (at @ way) * way
                axis = tuple((np.concatenate([way, at]).round(3) + 0.0).tolist())
                inside = pos.Direct() == (face.Orientation() == TopAbs_REVERSED)
                turn = math.degrees(surface.LastUParameter() - surface.FirstUParameter())
                out.append((kind, float(cylinder.Radius()), _Round(inside, round(cylinder.Radius(), 4), axis, turn)))
            else:
                out.append((kind, None, None))
        return out

    @cached_property
    def _walls(self) -> dict[tuple[bool, float, tuple[float, ...]], list[int]]:
        """The faces of every whole hole and rod."""
        groups: dict[tuple[bool, float, tuple[float, ...]], list[int]] = defaultdict(list)
        turn: dict[tuple[bool, float, tuple[float, ...]], float] = defaultdict(float)
        for i, (_kind, _radius, one) in enumerate(self._surfaces):
            if one is not None:
                key = (one.inside, one.radius, one.axis)
                groups[key].append(i)
                turn[key] += one.turn_deg
        return {key: faces for key, faces in groups.items() if turn[key] >= _WHOLE_DEG}

    def face(self, index: int) -> FaceFacts:
        if not 0 <= index < len(self._surfaces):
            return FaceFacts(OTHER)
        kind, radius, one = self._surfaces[index]
        if one is not None and (one.inside, one.radius, one.axis) in self._walls:
            kind = HOLE if one.inside else ROD
        return FaceFacts(kind, radius, one is not None and one.inside)

    def edge(self, index: int) -> EdgeInfo | None:
        if index not in self._edges:
            try:
                self._edges[index] = inspect_edge(self._shape, index)
            except (IndexError, RuntimeError):
                return None
        return self._edges[index]

    @cached_property
    def faces_of_edge(self) -> list[tuple[int, ...]]:
        edges, faces = TopTools_IndexedMapOfShape(), TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(self._shape, TopAbs_EDGE, edges)
        TopExp.MapShapes_s(self._shape, TopAbs_FACE, faces)
        owners = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(self._shape, TopAbs_EDGE, TopAbs_FACE, owners)
        out = []
        for i in range(1, edges.Extent() + 1):
            at = owners.FindIndex(edges.FindKey(i))
            out.append(tuple(sorted({faces.FindIndex(f) - 1 for f in owners.FindFromIndex(at)})) if at else ())
        return out

    @cached_property
    def rims(self) -> list[Rim]:
        """The ends of the whole holes and rods."""
        group_of = {f: g for g, faces in enumerate(self._walls.values()) for f in faces}
        edges = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(self._shape, TopAbs_EDGE, edges)
        of_group: dict[int, list[int]] = defaultdict(list)
        for e, faces in enumerate(self.faces_of_edge):
            walls = [group_of[f] for f in faces if f in group_of]
            if len(faces) == 2 and len(walls) == 2 and walls[0] == walls[1]:
                continue  # between two halves of the same wall
            edge = TopoDS.Edge_s(edges.FindKey(e + 1))
            if BRep_Tool.Degenerated_s(edge) or (len(faces) == 1 and BRep_Tool.IsClosed_s(edge, self._face(faces[0]))):
                continue  # the seam of one
            for g in set(walls):
                of_group[g].append(e)
        out = []
        for g, (key, walls_of) in enumerate(self._walls.items()):
            left = {e: self._ends(edges.FindKey(e + 1)) for e in of_group[g]}
            while left:  # edges that meet are one rim
                e, ends = left.popitem()
                ring, ends = [e], set(ends)
                while more := [k for k, v in left.items() if ends & v]:
                    for k in more:
                        ends |= left.pop(k)
                        ring.append(k)
                out.append(Rim(tuple(sorted(ring)), tuple(walls_of), key[0]))
        return out

    def _face(self, index: int):
        return self._all_faces[index]

    @cached_property
    def _all_faces(self):
        return get_indexed_faces(self._shape)

    @staticmethod
    def _ends(edge: TopoDS_Shape) -> set[tuple[float, ...]]:
        e = TopoDS.Edge_s(edge)
        return {
            (round(p.X(), 4), round(p.Y(), 4), round(p.Z(), 4))
            for p in (BRep_Tool.Pnt_s(v) for v in (TopExp.FirstVertex_s(e), TopExp.LastVertex_s(e)) if not v.IsNull())
        }

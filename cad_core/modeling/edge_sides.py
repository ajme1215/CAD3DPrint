"""Which edges of a body are sharp, and which of those stick out: the ones that "round all edges" means. Read-only."""

from __future__ import annotations

import math
from dataclasses import dataclass

from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_Line
from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.gp import gp_Pnt, gp_Vec

from cad_core.modeling.operations import get_indexed_faces

Vec3 = tuple[float, float, float]
#: Faces that meet flatter than this run smoothly into each other: there is no edge to round
_SMOOTH = math.sin(math.radians(1.0))


@dataclass(frozen=True, slots=True)
class SharpEdge:
    """``outer``: it sticks out, and it is no rim of a hole or a pocket. ``way``: the direction of a straight edge. ``faces``: the two beside it."""

    outer: bool
    way: Vec3 | None
    middle: Vec3
    faces: tuple[int, int]


def sharp_edges(shape: TopoDS_Shape) -> dict[int, SharpEdge]:
    """By their place in ``get_indexed_edges``. Seams and edges that belong to one face only are left out."""
    edges = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, edges)
    faces = get_indexed_faces(shape)
    beside: dict[int, list[tuple[int, TopoDS_Edge]]] = {}  # with the edge as it runs around that face
    inner: set[int] = set()
    for f, face in enumerate(faces):
        rim = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(BRepTools.OuterWire_s(face), TopAbs_EDGE, rim)
        explorer = TopExp_Explorer(face, TopAbs_EDGE)
        while explorer.More():
            edge = TopoDS.Edge_s(explorer.Current())
            i = edges.FindIndex(edge) - 1
            beside.setdefault(i, []).append((f, edge))
            if not rim.Contains(edge):
                inner.add(i)
            explorer.Next()
    out: dict[int, SharpEdge] = {}
    for i, both in beside.items():
        if len(both) != 2 or both[0][0] == both[1][0] or BRep_Tool.Degenerated_s(both[0][1]):
            continue
        (f, edge), (g, other) = both
        curve = BRepAdaptor_Curve(edge)
        t = (curve.FirstParameter() + curve.LastParameter()) / 2.0
        at, along = gp_Pnt(), gp_Vec()
        curve.D1(t, at, along)
        n, m = _normal(faces[f], edge, t), _normal(faces[g], other, t)
        if n is None or m is None or along.Magnitude() < 1e-12:
            continue
        if n.Crossed(m).Magnitude() < _SMOOTH and n.Dot(m) > 0.0:
            continue
        along.Normalize()
        if edge.Orientation() == TopAbs_REVERSED:
            along.Reverse()
        into = n.Crossed(along)  # from the edge into the first face
        straight = (along.X(), along.Y(), along.Z()) if curve.GetType() == GeomAbs_Line else None
        out[i] = SharpEdge(m.Dot(into) < 0.0 and i not in inner, straight, (at.X(), at.Y(), at.Z()), (f, g))
    return dict(sorted(out.items()))


def _normal(face: TopoDS_Face, edge: TopoDS_Edge, t: float) -> gp_Vec | None:
    """Out of the material, at the place ``t`` of the edge."""
    first, last = BRep_Tool.Range_s(edge)
    line = BRep_Tool.CurveOnSurface_s(edge, face, first, last)
    if line is None:
        return None
    uv = line.Value(t)
    at, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    BRepAdaptor_Surface(face, False).D1(uv.X(), uv.Y(), at, du, dv)
    normal = du.Crossed(dv)
    if normal.Magnitude() < 1e-12:
        return None
    normal.Normalize()
    return normal.Reversed() if face.Orientation() == TopAbs_REVERSED else normal

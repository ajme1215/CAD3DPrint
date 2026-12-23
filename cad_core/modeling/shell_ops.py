"""Hollow a body (stage 2: Shell): even walls to the inside, open at the chosen faces."""

from __future__ import annotations

import math
from typing import Sequence

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepOffset import BRepOffset_Mode
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid
from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_Intersection
from OCP.TopAbs import TopAbs_IN, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS_Compound, TopoDS_Face, TopoDS_Shape
from OCP.gp import gp_Pnt

from cad_core.modeling.copy_ops import _shape_list, _volume
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.operations import get_indexed_faces

#: The walls may be this much (mm) thinner than asked for before the result is refused
WALL_TOL_MM = 1e-3
#: Second try: walls this much (mm) thicker
NUDGE_MM = 2e-3
#: Points per direction in the check for material left inside
CHECK_GRID = 8


def _compound(shapes: Sequence[TopoDS_Shape]) -> TopoDS_Shape:
    comp, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(comp)
    for s in shapes:
        builder.Add(comp, s)
    return comp


def _solids(shape: TopoDS_Shape) -> list[TopoDS_Shape]:
    out, exp = [], TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        out.append(exp.Current())
        exp.Next()
    return out


def _left_solid(solid: TopoDS_Shape, result: TopoDS_Shape, kept: TopoDS_Shape, thickness_mm: float) -> bool:
    """Is there material in ``result`` far deeper than a wall? (The kernel sometimes leaves out part of the hollow.)
    Looked up on a grid of points; a sharp inner corner may be up to 1.5 walls away from the outside."""
    box = Bnd_Box()
    BRepBndLib.Add_s(solid, box)
    lo, hi = box.CornerMin(), box.CornerMax()
    inside = BRepClass3d_SolidClassifier(result)
    n = CHECK_GRID
    for i in range(n):
        for j in range(n):
            for k in range(n):
                f = [(c + 0.5) / n for c in (i, j, k)]
                p = gp_Pnt(
                    lo.X() + f[0] * (hi.X() - lo.X()), lo.Y() + f[1] * (hi.Y() - lo.Y()), lo.Z() + f[2] * (hi.Z() - lo.Z())
                )
                inside.Perform(p, 1e-6)
                if inside.State() != TopAbs_IN:
                    continue
                dist = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(p).Vertex(), kept)
                if dist.IsDone() and dist.Value() > 1.5 * thickness_mm:
                    return True
    return False


def _try_shell(solid: TopoDS_Shape, open_faces: Sequence[TopoDS_Face], thickness_mm: float) -> TopoDS_Shape | None:
    """The hollowed solid, or None when the kernel cannot do it or what it gives is not a real shell.

    The kernel sometimes returns a wrong solid without an error, so every result is checked: a valid solid inside the
    original one, whose hollow keeps the wall thickness to every closed face and leaves no thick lump behind."""
    faces = [f for f in get_indexed_faces(solid) if not any(f.IsSame(o) for o in open_faces)]
    if not faces:
        return None
    kept = _compound(faces)
    # its ways to join the inner walls, the usual one first; the last one is for a wall exactly as thick as a rounded
    # corner, where the inner radius would be zero
    ways = [(t, join, meet) for t in (thickness_mm, thickness_mm + NUDGE_MM)
            for join in (GeomAbs_Arc, GeomAbs_Intersection) for meet in (False, True)]
    for t, join, meet in ways:
        try:
            maker = BRepOffsetAPI_MakeThickSolid()
            maker.MakeThickSolidByJoin(
                solid, _shape_list(open_faces), -t, 1e-4, BRepOffset_Mode.BRepOffset_Skin, meet, False, join
            )
            maker.Build()
            if not maker.IsDone():
                continue
            result = maker.Shape()
            if result.IsNull() or len(_solids(result)) != 1 or not BRepCheck_Analyzer(result).IsValid():
                continue
            hollow = BRepAlgoAPI_Cut(solid, result).Shape()
            outside = BRepAlgoAPI_Cut(result, solid).Shape()
            if _volume(hollow) <= 1e-6 or _volume(outside) > 1e-6 * _volume(solid) or not _solids(hollow):
                continue
            wall = BRepExtrema_DistShapeShape(hollow, kept)
            if not wall.IsDone() or wall.Value() < thickness_mm - WALL_TOL_MM:
                continue
            if not _left_solid(solid, result, kept, thickness_mm):
                return result
        except Exception:  # a kernel failure: the next way, else the caller's message
            continue
    return None


def apply_shell(shape: TopoDS_Shape, open_faces: Sequence[TopoDS_Face], thickness_mm: float) -> TopoDS_Shape:
    """Hollow the solid(s) of ``shape`` the ``open_faces`` belong to, with walls ``thickness_mm`` thick measured to
    the inside; the open faces are taken away. ``FeatureError`` (plain words) when that cannot be done."""
    if not math.isfinite(thickness_mm) or thickness_mm <= 0.0:
        raise FeatureError("The wall thickness must be greater than zero")
    if not open_faces:
        raise FeatureError("Click the face(s) to leave open")
    out: list[TopoDS_Shape] = []
    for solid in _solids(shape):
        faces = [f for f in get_indexed_faces(solid) if any(f.IsSame(o) for o in open_faces)]
        if not faces:
            out.append(solid)  # a separate piece without an open face stays full
            continue
        result = _try_shell(solid, faces, thickness_mm)
        if result is None:
            raise FeatureError(
                f"Could not hollow the part with {thickness_mm:g} mm walls: try another thickness, or shell the part "
                "before adding fillets and small details"
            )
        out.append(result)
    return out[0] if len(out) == 1 else _compound(out)

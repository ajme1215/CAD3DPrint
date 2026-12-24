"""Hollow a body (stage 2: Shell): even walls to the inside, open at the chosen faces.

Two ways, the kernel's own first (``_kernel_shell``). It cannot end a wall at an open face that runs smoothly into a
rounded edge, so the second way (``_shell_by_parts``) makes the hollow as a solid of its own - the body made smaller by
the wall - and cuts openings that keep a full wall around them. Every result is checked (``_is_shell``).
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections import OrderedDict
from typing import Iterator, Sequence

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Defeaturing
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_MakeVertex
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepOffset import BRepOffset_Mode
from OCP.BRepLib import BRepLib
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape, BRepOffsetAPI_MakeThickSolid
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GeomAbs import (
    GeomAbs_Arc,
    GeomAbs_C0,
    GeomAbs_Cylinder,
    GeomAbs_Intersection,
    GeomAbs_Line,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN, TopAbs_REVERSED, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape
from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec

from cad_core.modeling import kernel_helper
from cad_core.modeling.copy_ops import _combine, _shape_list, moved
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.operations import _compound, _parts, _volume, get_indexed_faces
from cad_core.tessellation import _signed_volume, tessellate_shape

_log = logging.getLogger("cad3dprint.shell")

#: The walls may be this much (mm) thinner than asked for before the result is refused
WALL_TOL_MM = 1e-3
#: Points per direction in the check for material left inside
CHECK_GRID = 8
#: Shells remembered: every change of the part rebuilds all features, and a shell can take seconds
REMEMBER = 16


def _solids(shape: TopoDS_Shape) -> list[TopoDS_Shape]:
    return _parts(shape, TopAbs_SOLID)


def _distance(a: TopoDS_Shape, b: TopoDS_Shape) -> float | None:
    """The shortest distance, or None when the kernel cannot tell."""
    try:
        dist = BRepExtrema_DistShapeShape(a, b)
        return float(dist.Value()) if dist.IsDone() else None
    except Exception:
        return None


def _deep_points(solid: TopoDS_Shape, kept: TopoDS_Shape, depth_mm: float) -> list[gp_Pnt]:
    """The points of a grid through ``solid`` that lie inside it, more than ``depth_mm`` away from the faces ``kept``."""
    box = _box(solid)
    lo, hi = box.CornerMin(), box.CornerMax()
    inside = BRepClass3d_SolidClassifier(solid)
    near = _points_on(kept)
    out = []
    steps = (np.arange(CHECK_GRID) + 0.5) / CHECK_GRID
    for x in lo.X() + steps * (hi.X() - lo.X()):
        for y in lo.Y() + steps * (hi.Y() - lo.Y()):
            for z in lo.Z() + steps * (hi.Z() - lo.Z()):
                # the exact distance is slow on free-form faces: most points are near one of the known ones
                if float(np.min(np.linalg.norm(near - (x, y, z), axis=1))) <= depth_mm:
                    continue
                p = gp_Pnt(float(x), float(y), float(z))
                if _state(inside, p) != TopAbs_IN:
                    continue
                far = _distance(BRepBuilderAPI_MakeVertex(p).Vertex(), kept)
                if far is not None and far > depth_mm:
                    out.append(p)
    return out


def _state(inside: BRepClass3d_SolidClassifier, point: gp_Pnt):
    inside.Perform(point, 1e-6)
    return inside.State()


def _wall(inside: TopoDS_Shape, outside: TopoDS_Shape) -> float:
    """The shortest distance between two shapes; 0 when it cannot be told."""
    whole = _distance(inside, outside)
    if whole is not None:
        return whole
    # the kernel gives up on round corners with the same centre (every point is a closest one): face by face then,
    # such a pair at the points of the display mesh
    best = math.inf
    others = [(f, _box(f)) for f in get_indexed_faces(outside)]
    for f in get_indexed_faces(inside):
        box = _box(f)
        for o, o_box in others:
            if box.Distance(o_box) >= best:
                continue
            pair = _distance(f, o)
            if pair is not None:
                best = min(best, pair)
                continue
            for p in _points_on(f):
                one = _distance(BRepBuilderAPI_MakeVertex(gp_Pnt(*(float(c) for c in p))).Vertex(), o)
                if one is None:
                    return 0.0
                best = min(best, one)
    return best


def _points_on(shape: TopoDS_Shape) -> np.ndarray:
    """Points spread over the faces of ``shape`` (its display mesh), (N, 3) mm. Made on a copy: a mesh left on the
    part would change its measured size a little."""
    return tessellate_shape(BRepBuilderAPI_Copy(shape, True, False).Shape())[0].vertices


def _box(shape: TopoDS_Shape) -> Bnd_Box:
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    return box


def _is_shell(
    solid: TopoDS_Shape, result: TopoDS_Shape, kept: TopoDS_Shape, thickness_mm: float, deep: Sequence[gp_Pnt]
) -> bool:
    """The kernel sometimes returns a wrong solid without an error, so every result is checked: a valid solid inside
    the original one, whose hollow keeps the wall thickness to every closed face (``kept``) and leaves no thick lump
    behind: the points ``deep`` inside the body are all hollow."""
    if result.IsNull() or len(_solids(result)) != 1 or not BRepCheck_Analyzer(result).IsValid():
        return False
    hollow = BRepAlgoAPI_Cut(solid, result).Shape()
    outside = BRepAlgoAPI_Cut(result, solid).Shape()
    if _volume(hollow) <= 1e-6 or _volume(outside) > 1e-6 * _volume(solid) or not _solids(hollow):
        return False
    if _wall(hollow, kept) < thickness_mm - WALL_TOL_MM:
        return False
    # In a wrong one the faces do not end where the solid says: its mesh, which is what gets printed, is another body.
    # Good ones differ by less than 0.04 %, wrong ones by more than 1 %.
    mesh = tessellate_shape(BRepBuilderAPI_Copy(result, True, False).Shape(), angular_deflection_deg=6.0)[1]
    if abs(_signed_volume(mesh.vertices, mesh.triangles) - _volume(result)) > 0.004 * _volume(result):
        return False
    inside = BRepClass3d_SolidClassifier(result)
    return all(_state(inside, p) != TopAbs_IN for p in deep)


def _kernel_shell(
    solid: TopoDS_Shape, open_faces: Sequence[TopoDS_Face], thickness_mm: float, meet: bool, joins: Sequence
) -> Iterator[TopoDS_Shape]:
    """The kernel's own shells, not checked. ``meet``: look for walls that meet far away, which can take seconds."""
    for join in joins:
        try:
            maker = BRepOffsetAPI_MakeThickSolid()
            maker.MakeThickSolidByJoin(
                solid, _shape_list(open_faces), -thickness_mm, 1e-4, BRepOffset_Mode.BRepOffset_Skin, meet, False, join
            )
            maker.Build()
            if maker.IsDone():
                yield maker.Shape()
        except Exception:  # a kernel failure: the next way
            continue


# -- the hollow as a solid of its own ----------------------------------------------------------------------------------


def _is_small_round(face: TopoDS_Face, radius_mm: float) -> bool:
    """A rounded outer edge or corner with at most this radius: the inside of a thicker wall is sharp there."""
    surf = BRepAdaptor_Surface(face, True)
    kind = surf.GetType()
    if kind == GeomAbs_Cylinder:
        if surf.LastUParameter() - surf.FirstUParameter() > math.pi + 1e-6:
            return False  # a pin
        shape, radius = surf.Cylinder(), surf.Cylinder().Radius()
    elif kind == GeomAbs_Torus:
        shape, radius = surf.Torus(), surf.Torus().MinorRadius()
    elif kind == GeomAbs_Sphere:
        shape, radius = surf.Sphere(), surf.Sphere().Radius()
    else:
        return False
    bulges_out = shape.Position().Direct() != (face.Orientation() == TopAbs_REVERSED)
    return bulges_out and radius <= radius_mm + 1e-6


def _without_small_rounds(solid: TopoDS_Shape, radius_mm: float) -> TopoDS_Shape | None:
    """The solid with those rounds made sharp again; None when there are none or the kernel cannot do it."""
    rounds = [f for f in get_indexed_faces(solid) if _is_small_round(f, radius_mm)]
    if not rounds:
        return None
    try:
        tool = BRepAlgoAPI_Defeaturing()
        tool.SetShape(solid)
        for f in rounds:
            tool.AddFaceToRemove(f)
        tool.Build()
        found = _solids(tool.Shape()) if tool.IsDone() else []
    except Exception:
        return None
    return found[0] if len(found) == 1 and BRepCheck_Analyzer(found[0]).IsValid() else None


def _smaller(solid: TopoDS_Shape, by_mm: float, joins: Sequence) -> TopoDS_Shape | None:
    """Everything inside ``solid`` that is at least ``by_mm`` away from its surface, or None.

    The kernel's ways differ in what they manage and may leave a part out: the first answer that keeps the distance
    and holds every point farther away counts, else the largest one that keeps the distance."""
    faces = _compound(get_indexed_faces(solid))
    deep = _deep_points(solid, faces, 1.1 * by_mm)
    sharp = _without_small_rounds(solid, by_mm)
    best, best_volume = None, 0.0
    for meet in (False, True):
        for source, join in ((source, join) for source in (sharp, solid) for join in joins):
            if source is None:
                continue
            try:
                maker = BRepOffsetAPI_MakeOffsetShape()
                maker.PerformByJoin(source, -by_mm, 1e-4, BRepOffset_Mode.BRepOffset_Skin, meet, False, join)
                if not maker.IsDone():
                    continue
                parts = []
                for shell in _parts(maker.Shape(), TopAbs_SHELL):
                    part = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(shell)).Solid()
                    BRepLib.OrientClosedSolid_s(part)
                    parts.append(part)
                inner = parts[0] if len(parts) == 1 else _compound(parts)
                volume = _volume(inner)
                if not parts or not BRepCheck_Analyzer(inner).IsValid() or not 1e-6 < volume < _volume(solid):
                    continue
                if volume <= best_volume:
                    continue
                if _wall(inner, faces) >= by_mm - WALL_TOL_MM:
                    best, best_volume = inner, volume
                    classify = BRepClass3d_SolidClassifier(inner)
                    if all(_state(classify, p) == TopAbs_IN for p in deep):
                        return best
            except Exception:  # a kernel failure: the next way
                continue
    return best


def _outward(face: TopoDS_Face) -> gp_Vec | None:
    """The outward normal of a flat face, else None."""
    surf = BRepAdaptor_Surface(face, True)
    if surf.GetType() != GeomAbs_Plane:
        return None
    pos = surf.Plane().Position()
    n = gp_Vec(pos.Direction())
    return n if pos.Direct() != (face.Orientation() == TopAbs_REVERSED) else n.Reversed()


def _opening(face: TopoDS_Face, others: Sequence[TopoDS_Face], thickness_mm: float, joins: Sequence) -> TopoDS_Shape | None:
    """What to cut away below the flat open ``face``: as deep as the wall, a wall away from the edges of the face
    (not from an edge it shares with another open face)."""
    normal = _outward(face)
    if normal is None:
        return None
    # the block below the face made smaller all round, then moved up until it ends at the face
    block = BRepPrimAPI_MakePrism(face, normal.Multiplied(-3.0 * thickness_mm))
    grown = [block.Shape()]
    for edge in _parts(face, TopAbs_EDGE):
        for other in others:
            if not any(edge.IsSame(e) for e in _parts(other, TopAbs_EDGE)):
                continue
            way = _outward(other)
            if way is None or BRepAdaptor_Curve(TopoDS.Edge_s(edge)).GetType() != GeomAbs_Line:
                return None
            for side in block.Generated(edge):
                grown.append(BRepPrimAPI_MakePrism(side, way.Multiplied(2.0 * thickness_mm)).Shape())
    shape = grown[0] if len(grown) == 1 else _unified(_combine(grown[0], grown[1:], False))
    found = _solids(shape)
    inner = _smaller(found[0], thickness_mm, joins) if len(found) == 1 else None
    if inner is None:
        return None
    up = gp_Trsf()
    up.SetTranslation(normal.Multiplied(thickness_mm))
    return moved(inner, up)


def _unified(shape: TopoDS_Shape) -> TopoDS_Shape:
    tool = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    tool.Build()
    return tool.Shape()


def _shell_by_parts(
    solid: TopoDS_Shape, open_faces: Sequence[TopoDS_Face], thickness_mm: float, joins: Sequence
) -> Iterator[TopoDS_Shape]:
    """The hollow and the openings made on their own and cut away, not checked. The kernel's cut can go wrong for one
    order of the steps and not for another."""
    inner = _smaller(solid, thickness_mm, joins)
    if inner is None:
        return
    openings = [_opening(f, [o for o in open_faces if o is not f], thickness_mm, joins) for f in open_faces]
    if any(o is None for o in openings):
        return

    def with_void() -> TopoDS_Shape:
        maker = BRepBuilderAPI_MakeSolid(TopoDS.Solid_s(solid))
        for shell in _parts(inner, TopAbs_SHELL):
            maker.Add(TopoDS.Shell_s(shell.Reversed()))
        return _combine(maker.Solid(), openings, True)

    for order in (
        lambda: _combine(solid, [_unified(_combine(inner, openings, False))], True),
        with_void,
        lambda: _combine(_combine(solid, openings, True), [inner], True),
    ):
        try:
            yield order()
        except Exception:  # a kernel failure: the next order
            continue


def _runs_smoothly_on(solid: TopoDS_Shape, open_faces: Sequence[TopoDS_Face]) -> bool:
    """Does an open face run without an edge into a closed one (a rounded edge)? The kernel's own way always fails."""
    for f in get_indexed_faces(solid):
        if any(f.IsSame(o) for o in open_faces):
            continue
        for edge in _parts(f, TopAbs_EDGE):
            for o in open_faces:
                if any(edge.IsSame(e) for e in _parts(o, TopAbs_EDGE)) and BRep_Tool.HasContinuity_s(
                    TopoDS.Edge_s(edge), f, o
                ) and BRep_Tool.Continuity_s(TopoDS.Edge_s(edge), f, o) != GeomAbs_C0:
                    return True
    return False


def _try_shell(
    solid: TopoDS_Shape, open_faces: Sequence[TopoDS_Face], thickness_mm: float, care: int = 0
) -> TopoDS_Shape | None:
    """The hollowed solid, or None when no way gives a real shell. ``care``, after the kernel crashed: 1 leaves out the
    walls that are made longer until they meet, which it was in most crashes, 2 also the kernel's own shells."""
    faces = [f for f in get_indexed_faces(solid) if not any(f.IsSame(o) for o in open_faces)]
    if not faces:
        return None
    kept = _compound(faces)
    # Clearly no room inside: the kernel would look for it for half a minute and longer. (The grid of points is coarse.)
    if not _deep_points(solid, kept, 0.8 * thickness_mm):
        return None
    joins = (GeomAbs_Arc, GeomAbs_Intersection) if care == 0 else (GeomAbs_Arc,)
    # a sharp inner corner may be up to 1.5 walls away from the outside
    deep = _deep_points(solid, kept, 1.5 * thickness_mm)
    by_kernel = care < 2 and not _runs_smoothly_on(solid, open_faces)

    def ways() -> Iterator[TopoDS_Shape]:
        if by_kernel:
            yield from _kernel_shell(solid, open_faces, thickness_mm, False, joins)
        try:
            yield from _shell_by_parts(solid, open_faces, thickness_mm, joins)
        except Exception:  # a kernel failure: the next way
            pass
        if by_kernel:
            yield from _kernel_shell(solid, open_faces, thickness_mm, True, joins)

    for result in ways():
        try:
            if _is_shell(solid, result, kept, thickness_mm, deep):
                return result
        except Exception:
            continue
    return None


_remembered: OrderedDict[tuple[str, tuple[int, ...], float], TopoDS_Shape | None] = OrderedDict()


_NO_HELPER = object()


def _in_helper(body: bytes, opened: Sequence[int], thickness_mm: float) -> TopoDS_Shape | None | object:
    """``_try_shell`` in a process of its own, where a crash of the kernel does no harm; ``_NO_HELPER`` when there is none."""
    for care in (0, 1, 2):
        try:
            return kernel_helper.ask("shell", body, opened, thickness_mm, care=care)
        except kernel_helper.TookTooLong:
            return None
        except kernel_helper.HelperCrashed:
            continue
        except kernel_helper.NoHelper as exc:
            _log.warning("Shell without a helper process: %s", exc)
            return _NO_HELPER
    return None


def _shell_of(solid: TopoDS_Shape, open_faces: Sequence[TopoDS_Face], thickness_mm: float) -> TopoDS_Shape | None:
    """``_try_shell``, worked out once for the same body, faces and thickness."""
    text = kernel_helper.as_text(solid)
    opened = tuple(i for i, f in enumerate(get_indexed_faces(solid)) if any(f.IsSame(o) for o in open_faces))
    key = (hashlib.sha256(text).hexdigest(), opened, float(thickness_mm))
    if key in _remembered:
        _remembered.move_to_end(key)
    else:
        result = _in_helper(text, opened, thickness_mm)
        _remembered[key] = _try_shell(solid, open_faces, thickness_mm) if result is _NO_HELPER else result  # type: ignore[assignment]
        if len(_remembered) > REMEMBER:
            _remembered.popitem(last=False)
    result = _remembered[key]
    # a copy: whoever gets it may put a display mesh on it, which must not come back with the next one
    return None if result is None else BRepBuilderAPI_Copy(result, True, False).Shape()


def _why_not(
    solid: TopoDS_Shape, open_faces: Sequence[TopoDS_Face], thickness_mm: float, rounded_by: Sequence[str]
) -> str:
    """What to do about a shell that failed, in plain words."""
    kept = [f for f in get_indexed_faces(solid) if not any(f.IsSame(o) for o in open_faces)]
    if not kept or not _deep_points(solid, _compound(kept), thickness_mm):
        return f"Could not hollow the part: walls of {thickness_mm:g} mm leave no room inside. Type a thinner wall."
    text = f"Could not hollow the part with {thickness_mm:g} mm walls. First try a slightly thinner or thicker wall."
    if rounded_by:
        names = ", ".join(f'"{n}"' for n in rounded_by)
        them = "it" if len(rounded_by) == 1 else "them"
        return f"{text} If that does not help: Cancel, delete {names} in Feature History, add the Shell, then add {them} again."
    return f"{text} If that does not help, leave another face open, or add the Shell before the small details."


def apply_shell(
    shape: TopoDS_Shape, open_faces: Sequence[TopoDS_Face], thickness_mm: float, *, rounded_by: Sequence[str] = ()
) -> TopoDS_Shape:
    """Hollow the solid(s) of ``shape`` the ``open_faces`` belong to, with walls ``thickness_mm`` thick measured to
    the inside; the open faces are taken away. ``FeatureError`` (plain words) when that cannot be done;
    ``rounded_by``: names of the fillets and chamfers in the part, for its advice."""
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
        result = _shell_of(solid, faces, thickness_mm)
        if result is None:
            raise FeatureError(_why_not(solid, faces, thickness_mm, rounded_by))
        out.append(result)
    return out[0] if len(out) == 1 else _compound(out)

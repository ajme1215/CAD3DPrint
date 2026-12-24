"""Copies of features or of the whole body (stage 2: Mirror and the patterns).

While the history is rebuilt, every extrude / revolve / hole records what it added or cut (``ToolStep``). A copy moves
those shapes and adds / cuts them again, so a copied hole is a real hole at its new place. With no source features the
whole body is copied and joined.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopoDS import TopoDS_Edge, TopoDS_Shape
from OCP.TopTools import TopTools_ListOfShape
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from cad_core.modeling.edge_refs import EdgeRef
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.operations import _parts, _run_boolean, _volume, exact_box
from cad_core.modeling.placement import Placement
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.tool_features import MAX_COPIES, MIN_COPIES, MoveFeature

Vec3 = tuple[float, float, float]
_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ToolStep:
    """What one feature did to the body: ``shape`` was added, or cut when ``cut``.

    ``long_shape``: for a Through All cut, the same tool long enough to go through the body from any side (the
    recorded one ends where the body ended, which is too short once it is turned)."""

    cut: bool
    shape: TopoDS_Shape
    long_shape: Callable[[], TopoDS_Shape] | None = None
    #: For holes: (body, move) -> (copies, how many touch or cross an edge, how many start under material)
    fit: Callable[[TopoDS_Shape, gp_Trsf], tuple[int, int, int]] | None = None

    def tool(self) -> TopoDS_Shape:
        return self.long_shape() if self.long_shape is not None else self.shape


def _bounds(shape: TopoDS_Shape) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return (x0, y0, z0), (x1, y1, z1)


def reach_mm(target: TopoDS_Shape) -> float:
    """A length that passes through ``target`` from any plane near it."""
    lo, hi = _bounds(target)
    return 4.0 * sum(max(abs(a), abs(b)) for a, b in zip(lo, hi)) + 10.0


def reach_box(target: TopoDS_Shape) -> TopoDS_Shape:
    """A box around ``target`` whose far sides are ``reach_mm`` away (the "body" for a long Through All tool)."""
    r = reach_mm(target)
    return BRepPrimAPI_MakeBox(gp_Pnt(-r, -r, -r), gp_Pnt(r, r, r)).Shape()


def mirror_move(plane: SketchPlane) -> gp_Trsf:
    trsf = gp_Trsf()
    trsf.SetMirror(gp_Ax2(gp_Pnt(*plane.origin_mm), gp_Dir(*plane.normal), gp_Dir(*plane.x_dir)))
    return trsf


def _check_count(count: int) -> None:
    if not MIN_COPIES <= count <= MAX_COPIES:
        raise FeatureError(f"The number of copies must be {MIN_COPIES} to {MAX_COPIES} (the original counts as one)")


def circular_moves(point: Vec3, direction: Vec3, angle_deg: float, count: int) -> list[gp_Trsf]:
    """Where the copies 2 .. ``count`` of a circular pattern go: a full turn is divided evenly, a smaller angle is
    from the first to the last."""
    _check_count(count)
    if not math.isfinite(angle_deg) or not 0.0 < angle_deg <= 360.0 + 1e-9:
        raise FeatureError("The angle must be more than 0 and at most 360 degrees")
    step = angle_deg / (count if angle_deg >= 360.0 - 1e-9 else count - 1)
    out = []
    for i in range(1, count):
        trsf = gp_Trsf()
        trsf.SetRotation(gp_Ax1(gp_Pnt(*point), gp_Dir(*direction)), math.radians(i * step))
        out.append(trsf)
    return out


def linear_moves(direction: Vec3, spacing_mm: float, count: int) -> list[gp_Trsf]:
    """Where the copies 2 .. ``count`` of a linear pattern go."""
    _check_count(count)
    if not math.isfinite(spacing_mm) or spacing_mm <= 0.0:
        raise FeatureError("The spacing must be greater than zero")
    out = []
    for i in range(1, count):
        trsf = gp_Trsf()
        trsf.SetTranslation(gp_Vec(*(i * spacing_mm * d for d in direction)))
        out.append(trsf)
    return out


def axis_of(
    axis: str, edge: TopoDS_Edge | None, picked: EdgeRef | None, *, round_ok: bool, since: Placement = Placement(),
) -> tuple[Vec3, Vec3]:
    """(point, unit direction) of a pattern's axis: X / Y / Z through the origin, or the found ``edge``: along a
    straight one, or (``round_ok``) through the centre of a round one. A straight edge keeps the direction it had when
    it was picked, and a round one turns the same way round. ``since``: how the part was moved since then."""
    if axis in ("X", "Y", "Z"):
        i = "XYZ".index(axis)
        return (0.0, 0.0, 0.0), (float(i == 0), float(i == 1), float(i == 2))
    if edge is None:
        raise FeatureError("Click an edge for the direction")
    curve = BRepAdaptor_Curve(edge)
    if curve.GetType() == GeomAbs_Line:
        line = curve.Line()
        p, d = line.Location(), line.Direction()
        v = (d.X(), d.Y(), d.Z())
        want = since.direction(tuple(b - a for a, b in zip(picked.start_mm, picked.end_mm))) if picked is not None else v
        sign = -1.0 if sum(a * b for a, b in zip(v, want)) < 0.0 else 1.0
    elif round_ok and curve.GetType() == GeomAbs_Circle:
        pos = curve.Circle().Position()
        p, d = pos.Location(), pos.Direction()
        v = (d.X(), d.Y(), d.Z())
        sign = -1.0 if max(since.inverse().direction(v), key=abs) < 0.0 else 1.0
    else:
        raise FeatureError("Click a straight or a round edge" if round_ok else "The direction needs a straight edge")
    return (p.X(), p.Y(), p.Z()), (sign * v[0], sign * v[1], sign * v[2])


def moved(shape: TopoDS_Shape, move: gp_Trsf) -> TopoDS_Shape:
    return BRepBuilderAPI_Transform(shape, move, True).Shape()


def moved_step(step: ToolStep, move: Placement) -> ToolStep:
    """``step`` after the body it belongs to was moved."""
    long = step.long_shape
    return ToolStep(
        step.cut, move.shape(step.shape), None if long is None else lambda: move.shape(long()), _moved_fit(step.fit, move.trsf()),
    )


def move_of(feat: MoveFeature, body: TopoDS_Shape) -> Placement:
    """What a Move does to ``body``."""
    turn = np.eye(3)
    for axis, degrees in enumerate(feat.turn_deg):
        a, (i, j) = math.radians(degrees), ((axis + 1) % 3, (axis + 2) % 3)
        one = np.eye(3)
        one[i, i] = one[j, j] = math.cos(a)
        one[i, j], one[j, i] = -math.sin(a), math.sin(a)
        turn = one @ turn
    middle = np.zeros(3)
    if feat.about == "middle" and any(feat.turn_deg):
        middle = np.round(exact_box(body).mean(axis=0), 6)
    return Placement.of(turn, middle - turn @ middle + np.array(feat.shift_mm))


def solid_count(shape: TopoDS_Shape) -> int:
    return len(_parts(shape, TopAbs_SOLID))


def _shape_list(shapes: Sequence[TopoDS_Shape]) -> TopTools_ListOfShape:
    out = TopTools_ListOfShape()
    for s in shapes:
        out.Append(s)
    return out


def _overlap(shapes: Sequence[TopoDS_Shape]) -> bool:
    """Do the boxes of any two of them overlap?"""
    lo, hi = (np.asarray(c) for c in zip(*(_bounds(s) for s in shapes)))
    meet = np.all((lo[:, None] <= hi[None]) & (lo[None] <= hi[:, None]), axis=2)
    return bool(meet.sum() > len(shapes))


def _joined(shapes: Sequence[TopoDS_Shape]) -> list[TopoDS_Shape]:
    """One shape of them all, joined two by two: many that overlap each other in one step take the kernel minutes."""
    left = list(shapes)
    while len(left) > 1:
        left = [_combine(a, left[i + 1:i + 2], False) if left[i + 1:i + 2] else a for i, a in enumerate(left) if i % 2 == 0]
    return left


def _combine(target: TopoDS_Shape, tools: Sequence[TopoDS_Shape], cut: bool) -> TopoDS_Shape:
    """Add / cut all ``tools`` in one step (they may overlap each other)."""
    algo = BRepAlgoAPI_Cut() if cut else BRepAlgoAPI_Fuse()
    algo.SetArguments(_shape_list([target]))
    algo.SetTools(_shape_list(_joined(tools) if len(tools) > 2 and _overlap(tools) else tools))
    return _run_boolean(algo, "Cut" if cut else "Fuse")


@dataclass(frozen=True, slots=True)
class CopyResult:
    shape: TopoDS_Shape
    warning: str
    #: The sources and their copies, so that a pattern can be copied again
    steps: list[ToolStep]


def copy_steps(target: TopoDS_Shape, steps: Sequence[ToolStep], moves: Sequence[gp_Trsf]) -> CopyResult:
    """Repeat ``steps`` on ``target`` at every one of ``moves`` (the original stays where it is)."""
    tools = [ToolStep(s.cut, s.tool(), fit=s.fit) for s in steps]
    copies = [ToolStep(s.cut, moved(s.shape, m), fit=_moved_fit(s.fit, m)) for m in moves for s in tools]
    kinds = {s.cut for s in copies}
    if len(kinds) == 1:
        result = _combine(target, [s.shape for s in copies], kinds.pop())
    else:  # adding and cutting: one copy after the other, in the order of the history
        result = target
        for s in copies:
            result = _combine(result, [s.shape], s.cut)
    if solid_count(result) == 0:
        raise FeatureError("The copies remove the whole body - nothing would be left")
    warnings: list[str] = []
    if all(s.cut for s in copies):
        lo, hi = _bounds(target)
        body = Bnd_Box(gp_Pnt(*lo), gp_Pnt(*hi))
        outside = sum(1 for s in copies if body.IsOut(Bnd_Box(*(gp_Pnt(*p) for p in _bounds(s.shape)))))
        if _volume(target) - _volume(result) <= 1e-6:
            why = "they miss the body" if outside == len(copies) else "there is no material where they land"
            warnings.append(f"the copies cut nothing ({why})")
        else:
            if outside:
                warnings.append(f"{outside} of {len(copies)} copies miss the body")
            warnings.extend(_holes_warning(target, tools, moves))
    warnings.extend(_pieces_warning(target, result))
    return CopyResult(result, "; ".join(warnings), [*tools, *copies])


def _moved_fit(fit, first: gp_Trsf):
    return None if fit is None else lambda body, move: fit(body, move.Multiplied(first))


def _holes_warning(target: TopoDS_Shape, tools: Sequence[ToolStep], moves: Sequence[gp_Trsf]) -> list[str]:
    """What is wrong with copied holes. A check that fails is no reason to fail the copies."""
    try:
        counts = [s.fit(target, m) for s in tools if s.fit is not None for m in moves]
    except Exception:
        _log.warning("Could not check if the copied holes fit", exc_info=True)
        return []
    if not counts:
        return []
    n, crossing, covered = (sum(c) for c in zip(*counts))
    out = []
    if crossing:
        what = "touches or crosses" if crossing == 1 else "touch or cross"
        out.append(f"{crossing} of {n} copied holes {what} an edge")
    if covered:
        what = "is" if covered == 1 else "are"
        out.append(f"{covered} of {n} copied holes {what} not open at the start: material of the body covers the place")
    return out


def copy_body(target: TopoDS_Shape, moves: Sequence[gp_Trsf]) -> CopyResult:
    """Copies of the whole body at every one of ``moves``, joined to it."""
    result = _combine(target, [moved(target, m) for m in moves], False)
    return CopyResult(result, "; ".join(_pieces_warning(target, result)), [])


def _pieces_warning(before: TopoDS_Shape, after: TopoDS_Shape) -> list[str]:
    n = solid_count(after)
    return [f"the part is {n} separate pieces now"] if n > max(1, solid_count(before)) else []

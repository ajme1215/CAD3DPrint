"""Hole wizard geometry (Phase 3B run 2): hole centres of a sketch and the tool solid a ``HoleFeature`` cuts.

``build_hole`` returns the union of one tool per hole centre: a revolved profile around the hole axis (the sketch
normal through the centre) made of the counterbore / countersink, the full-diameter shaft and, for a blind hole
with ``drill_point``, a 118 deg cone. The rebuild (``PartDocument.rebuild``) cuts it from the body. Plain
``FeatureError`` messages for bad dimensions (a counterbore not wider than the hole, a counterbore deeper than a
blind hole, ...), no centres, or holes that miss the body (a warning when only some miss).

Geometry notes:

- Each tool is one ``BRepPrimAPI_MakeRevol`` of a closed (radius, depth) polygon whose first edge lies on the hole
  axis, so a hole has exactly one cylindrical wall (plus one counterbore wall, one countersink cone, one drill-point
  cone or a flat floor).
- The tool starts exactly on the sketch plane, with no margin behind it: the fuzzy booleans handle the coplanar
  start face cleanly (one circular edge on the face, no sliver faces), and a tool that started behind the plane
  would cut into material on the far side of a datum-plane sketch that lies inside a body.
- Through All ends ``THROUGH_ALL_MARGIN_MM`` beyond the body's far extent along the hole direction (and beyond the
  counterbore / countersink): there is no material past the far extent, so the margin cannot cut anything extra
  and the far end never ends coplanar with a face of the body.
- Hit / miss per hole: a hole whose axis passes through the body's interior (a point classifier, cheap) cuts it;
  only the others are checked with a boolean common of the tool and the body (positive volume = a hit; a failed
  common counts as a hit so a kernel failure never silently drops a hole: the real cut decides).
- Tools that can overlap (centres up to two tool radii apart, transitively) are grouped; each group is fused in
  one multi-argument boolean and the groups are put in one compound.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

from OCP.Bnd import Bnd_Box
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_IN
from OCP.TopoDS import TopoDS_Shape
from OCP.TopTools import TopTools_ListOfShape
from OCP.gp import gp_Ax1, gp_Dir, gp_Lin, gp_Pnt, gp_Trsf, gp_Vec

from cad_core.modeling.errors import FeatureError
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.features import ExtrudeDirection, ExtrudeExtent, HoleFeature, HoleType, SketchFeature
from cad_core.modeling.hole_fit import WALL_TOL_MM, HoleRoom, describe_misfit
from cad_core.modeling.operations import _compound, _volume
from cad_core.modeling.solid_ops import _linear_range

_log = logging.getLogger(__name__)

#: Included angle (deg) of a drill point
DRILL_POINT_DEG = 118.0
#: Two hole centres closer than this (mm) are the same hole
CENTER_MERGE_TOL_MM = 1e-6
#: Through All: how far (mm) the tool goes past the body's far extent (nothing to cut there)
THROUGH_ALL_MARGIN_MM = 1.0
#: A hole whose tool shares less volume than this (mm^3) with the body misses it (touching only)
MISS_VOLUME_MM3 = 1e-6
#: Lengths (mm) closer than this are equal (validation, side tests)
_TOL_MM = 1e-6
#: Fuzzy value (mm) of the hit / miss booleans, as in ``operations._run_boolean``
_FUZZY_MM = 1e-5
#: Where (fractions of the axis length from the sketch plane to the end of the shaft) the fast hit test probes the
#: hole axis: a probe strictly inside the body proves the hole cuts it, before any boolean is tried
_PROBE_FRACTIONS = (0.5, 0.1, 0.9)


@dataclass(slots=True)
class HoleBuild:
    """``build_hole``'s result: the tool to cut, the hole centres used (sketch coordinates) and a warning (e.g.
    "2 of 4 holes miss the body") or "".

    ``centers_2d`` lists the centres of the holes that touch the body (the ones the tool cuts), in
    ``hole_centers`` order; missed holes are left out of the tool and only counted in the warning."""

    tool: TopoDS_Shape
    centers_2d: list[tuple[float, float]] = field(default_factory=list)
    warning: str = ""


def hole_centers(sketch_feature: SketchFeature) -> list[tuple[float, float]]:
    """Hole centres of a sketch, in sketch coordinates: the centre of every circle (construction circles too), then
    every standalone point (a point no entity uses, other than the sketch origin), in sketch order. Centres closer
    than ``CENTER_MERGE_TOL_MM`` to an earlier one are dropped."""
    return [(x, y) for x, y, _ in _centers_with_points(sketch_feature)]


def _centers_with_points(sketch_feature: SketchFeature) -> list[tuple[float, float, str]]:
    """``hole_centers`` with the id of the sketch point of each centre."""
    from cad_core.sketch.editor import ORIGIN_POINT_ID
    from cad_core.sketch.entities import SketchCircle

    sk = sketch_feature.sketch
    out: list[tuple[float, float, str]] = []

    def add(x: float, y: float, pid: str) -> None:
        for ox, oy, _ in out:
            if abs(ox - x) <= CENTER_MERGE_TOL_MM and abs(oy - y) <= CENTER_MERGE_TOL_MM:
                return
        out.append((float(x), float(y), pid))

    used: set[str] = {ORIGIN_POINT_ID}
    for ent in sk.entities.values():
        for attr in ("center_id", "start_id", "end_id", "major_id", "minor_id"):
            pid = getattr(ent, attr, None)
            if pid:
                used.add(pid)
        for pid in getattr(ent, "control_point_ids", None) or []:
            used.add(pid)
        if isinstance(ent, SketchCircle):
            c = sk.points.get(ent.center_id)
            if c is not None:
                add(c.x, c.y, ent.center_id)
    for pid, p in sk.points.items():
        if pid not in used:
            add(p.x, p.y, pid)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Direction
# ----------------------------------------------------------------------------------------------------------------


def _hole_dir(sketch_feature: SketchFeature, direction: ExtrudeDirection) -> tuple[float, float, float]:
    """Unit hole direction: along the sketch normal for NORMAL, against it otherwise."""
    n = sketch_feature.plane.normal
    if direction == ExtrudeDirection.NORMAL:
        return (n[0], n[1], n[2])
    return (-n[0], -n[1], -n[2])


def _body_sides(
    sketch_feature: SketchFeature, target: TopoDS_Shape, centers: list[tuple[float, float]]
) -> tuple[bool, bool]:
    """(body on the + side, body on the - side) of the sketch plane along the normal lines through ``centers``.

    The body's faces are intersected with each line; a crossing at (about) the plane itself counts for neither
    side. No crossing at all: falls back to the body's extent along the normal."""
    plane = sketch_feature.plane
    n = plane.normal
    s_min, s_max = _linear_range(target, plane.origin_mm, n)
    span = max(abs(s_min), abs(s_max)) + 1.0
    inter = IntCurvesFace_ShapeIntersector()
    inter.Load(target, 1e-7)
    plus = minus = hit = False
    for u, v in centers:
        c = plane.to_3d_tuple(u, v)
        inter.Perform(gp_Lin(gp_Pnt(*c), gp_Dir(*n)), -span, span)
        if not inter.IsDone():
            continue
        for i in range(1, inter.NbPnt() + 1):
            w = inter.WParameter(i)
            hit = True
            if w > 1e-6:
                plus = True
            elif w < -1e-6:
                minus = True
    if not hit:
        plus = s_max > 1e-6
        minus = s_min < -1e-6
    return plus, minus


def default_direction(sketch_feature: SketchFeature, target: TopoDS_Shape | None) -> ExtrudeDirection:
    """The side a new hole goes: into the body. A sketch on a face (outward normal) -> REVERSE; a datum-plane sketch:
    the side of the plane the body lies on (REVERSE when it is on both sides or there is no body).

    "The side the body lies on" is looked up along the sketch normal through each hole centre (the body's extent
    along the normal when no such line meets the body, or the sketch has no centres): body only on the + side ->
    NORMAL; only on the - side, on both sides (a datum plane inside the body), or no body -> REVERSE. A face sketch
    gets REVERSE from the same rule (its body is behind the face's outward normal).
    """
    if target is None or target.IsNull():
        return ExtrudeDirection.REVERSE
    try:
        plus, minus = _body_sides(sketch_feature, target, hole_centers(sketch_feature))
    except FeatureError:  # empty body
        return ExtrudeDirection.REVERSE
    return ExtrudeDirection.NORMAL if plus and not minus else ExtrudeDirection.REVERSE


# ----------------------------------------------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------------------------------------------


def countersink_depth_mm(feature: HoleFeature) -> float:
    """Depth (mm) of the countersink cone, from ``csk_diameter`` at the sketch plane down to ``diameter``
    (0 when the hole has no usable countersink)."""
    if feature.csk_diameter is None:
        return 0.0
    half = 0.5 * feature.csk_angle.degrees
    if not 0.0 < half < 90.0:
        return 0.0
    return max(0.5 * (feature.csk_diameter.mm - feature.diameter.mm), 0.0) / math.tan(math.radians(half))


def drill_point_depth_mm(diameter_mm: float) -> float:
    """Height (mm) of the ``DRILL_POINT_DEG`` cone at the bottom of a blind hole of ``diameter_mm``."""
    return 0.5 * diameter_mm / math.tan(math.radians(0.5 * DRILL_POINT_DEG))


def validate_hole(feature: HoleFeature) -> None:
    """``FeatureError`` (plain words) when the hole's dimensions cannot make a hole.

    Checks: diameter > 0; Blind or Through All only, with a depth > 0 for Blind; Normal or Reverse (not
    Symmetric); a counterbore hole needs its diameter (larger than the hole) and depth (> 0 and, for a blind hole,
    less than the hole depth); a countersink hole needs its diameter (larger than the hole), an angle strictly
    between 0 and 180 deg, and, for a blind hole, a cone less deep than the hole. ``drill_point`` with Through All
    is not an error: it is ignored (a through hole has no bottom). Counterbore / countersink values on a hole of
    another type are ignored too.
    """
    d = feature.diameter.mm
    if not d > 0.0:
        raise FeatureError(f"the hole diameter must be greater than zero (got {d:g} mm)")
    if feature.extent not in (ExtrudeExtent.BLIND, ExtrudeExtent.THROUGH_ALL):
        raise FeatureError("a hole is either Blind (a depth) or Through All")
    blind = feature.extent == ExtrudeExtent.BLIND
    depth = feature.depth.mm
    if blind and not depth > 0.0:
        raise FeatureError(f"the hole depth must be greater than zero (got {depth:g} mm)")
    if feature.direction == ExtrudeDirection.SYMMETRIC:
        raise FeatureError("a hole goes one way: choose Normal or Reverse")
    if feature.hole_type == HoleType.COUNTERBORE:
        if feature.cbore_diameter is None or feature.cbore_depth is None:
            raise FeatureError("a counterbore hole needs the counterbore diameter and depth")
        cd, ch = feature.cbore_diameter.mm, feature.cbore_depth.mm
        if not cd > d + _TOL_MM:
            raise FeatureError(
                f"the counterbore diameter ({cd:g} mm) must be larger than the hole diameter ({d:g} mm)"
            )
        if not ch > 0.0:
            raise FeatureError(f"the counterbore depth must be greater than zero (got {ch:g} mm)")
        if blind and not ch < depth - _TOL_MM:
            raise FeatureError(f"the counterbore depth ({ch:g} mm) must be less than the hole depth ({depth:g} mm)")
    elif feature.hole_type == HoleType.COUNTERSINK:
        if feature.csk_diameter is None:
            raise FeatureError("a countersink hole needs the countersink diameter")
        kd, ang = feature.csk_diameter.mm, feature.csk_angle.degrees
        if not kd > d + _TOL_MM:
            raise FeatureError(
                f"the countersink diameter ({kd:g} mm) must be larger than the hole diameter ({d:g} mm)"
            )
        if not 0.0 < ang < 180.0:
            raise FeatureError(f"the countersink angle must be between 0 and 180 degrees (got {ang:g} deg)")
        kh = countersink_depth_mm(feature)
        if blind and not kh < depth - _TOL_MM:
            raise FeatureError(
                f"the countersink is {kh:.3g} mm deep, deeper than the hole ({depth:g} mm): "
                "make the hole deeper, the countersink smaller or its angle wider"
            )


# ----------------------------------------------------------------------------------------------------------------
# Tool
# ----------------------------------------------------------------------------------------------------------------


def _profile(feature: HoleFeature, end_mm: float) -> list[tuple[float, float]]:
    """The half-section (radius, depth along the hole direction) of one hole, starting at the axis on the sketch
    plane; the closing edge runs back up the axis. ``end_mm``: where the full-diameter shaft ends."""
    r = 0.5 * feature.diameter.mm
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    cbore = feature.cbore_diameter is not None and feature.cbore_depth is not None
    if feature.hole_type == HoleType.COUNTERBORE and cbore:
        assert feature.cbore_diameter is not None and feature.cbore_depth is not None
        rc, hc = 0.5 * feature.cbore_diameter.mm, feature.cbore_depth.mm
        pts += [(rc, 0.0), (rc, hc), (r, hc)]
    elif feature.hole_type == HoleType.COUNTERSINK and feature.csk_diameter is not None:
        pts += [(0.5 * feature.csk_diameter.mm, 0.0), (r, countersink_depth_mm(feature))]
    else:
        pts.append((r, 0.0))
    pts.append((r, end_mm))
    if feature.drill_point and feature.extent == ExtrudeExtent.BLIND:
        pts.append((0.0, end_mm + drill_point_depth_mm(feature.diameter.mm)))
    else:
        pts.append((0.0, end_mm))
    return pts


def _tool_radius(feature: HoleFeature) -> float:
    r = 0.5 * feature.diameter.mm
    if feature.hole_type == HoleType.COUNTERBORE and feature.cbore_diameter is not None:
        r = max(r, 0.5 * feature.cbore_diameter.mm)
    elif feature.hole_type == HoleType.COUNTERSINK and feature.csk_diameter is not None:
        r = max(r, 0.5 * feature.csk_diameter.mm)
    return r


def _revolve(
    profile: list[tuple[float, float]],
    center: tuple[float, float, float],
    axis: tuple[float, float, float],
    radial: tuple[float, float, float],
) -> TopoDS_Shape:
    poly = BRepBuilderAPI_MakePolygon()
    for r, s in profile:
        poly.Add(gp_Pnt(*(center[i] + s * axis[i] + r * radial[i] for i in range(3))))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    revol = BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(*center), gp_Dir(*axis)), 2.0 * math.pi, True)
    revol.Build()
    if not revol.IsDone():
        raise FeatureError("the hole shape could not be made: check the hole dimensions")
    return revol.Shape()


def _touches(
    target: TopoDS_Shape,
    target_box: Bnd_Box,
    classifier: BRepClass3d_SolidClassifier,
    tool: TopoDS_Shape,
    probes: list[tuple[float, float, float]],
) -> bool:
    """Does ``tool`` share material (more than ``MISS_VOLUME_MM3``) with ``target``? Touching only is a miss.

    ``probes``: points strictly inside the tool (on the hole axis); one of them strictly inside the body proves a
    hit without a boolean. Otherwise a boolean common decides; a failed common counts as a hit."""
    box = Bnd_Box()
    BRepBndLib.Add_s(tool, box)
    if target_box.IsOut(box):
        return False
    for p in probes:
        classifier.Perform(gp_Pnt(*p), _FUZZY_MM)
        if classifier.State() == TopAbs_IN:
            return True
    try:
        common = BRepAlgoAPI_Common(target, tool)
        common.SetFuzzyValue(_FUZZY_MM)
        common.Build()
        if not common.IsDone() or common.Shape().IsNull():
            return True
        return _volume(common.Shape()) > MISS_VOLUME_MM3
    except Exception:  # kernel failure: keep the hole, the real cut decides
        return True


def _is_covered(
    classifier: BRepClass3d_SolidClassifier,
    center: tuple[float, float, float],
    axis: tuple[float, float, float],
    plane: SketchPlane,
    radius: float,
) -> bool:
    """Is there material just before the start of a hole, at its middle or near its edge?"""
    x, y = plane.x_dir, plane.y_dir
    for r in (0.0, 0.5 * radius, 0.98 * radius):
        for k in range(16 if r else 1):
            a = 2.0 * math.pi * k / 16
            p = (center[i] - 0.02 * axis[i] + r * (math.cos(a) * x[i] + math.sin(a) * y[i]) for i in range(3))
            classifier.Perform(gp_Pnt(*p), _TOL_MM)
            if classifier.State() == TopAbs_IN:
                return True
    return False


def _fuse_all(shapes: list[TopoDS_Shape]) -> TopoDS_Shape:
    """One multi-argument fuse of ``shapes`` (with the same fuzzy value and clean-up as ``operations``)."""
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(shapes[0])
    for sh in shapes[1:]:
        tools.Append(sh)
    algo = BRepAlgoAPI_Fuse()
    algo.SetArguments(args)
    algo.SetTools(tools)
    algo.SetFuzzyValue(_FUZZY_MM)
    algo.Build()
    if not algo.IsDone() or algo.Shape().IsNull():
        raise FeatureError("the overlapping holes could not be combined: move them apart or change their size")
    unifier = ShapeUpgrade_UnifySameDomain(algo.Shape(), True, True, True)
    unifier.Build()
    out = unifier.Shape()
    return out if not out.IsNull() else algo.Shape()


def _groups(centers_3d: list[tuple[float, float, float]], reach: float) -> list[list[int]]:
    """Indices grouped so that centres closer than ``reach`` (transitively) share a group; groups and their members
    in first-index order (deterministic)."""
    parent = list(range(len(centers_3d)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(centers_3d)):
        for j in range(i + 1, len(centers_3d)):
            if math.dist(centers_3d[i], centers_3d[j]) <= reach:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    groups: dict[int, list[int]] = {}
    for i in range(len(centers_3d)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _combine(tools: list[TopoDS_Shape], centers_3d: list[tuple[float, float, float]], radius: float) -> TopoDS_Shape:
    """One shape of all tools: each group of tools that can overlap fused, the groups in a compound."""
    if len(tools) == 1:
        return tools[0]
    parts = [
        tools[g[0]] if len(g) == 1 else _fuse_all([tools[i] for i in g])
        for g in _groups(centers_3d, 2.0 * radius + 1e-3)
    ]
    return parts[0] if len(parts) == 1 else _compound(parts)


def _first_bottom(room: HoleRoom, at: tuple[float, float]) -> float:
    """Where the material a hole starts in ends (mm deep); infinite when it does not start in material."""
    return next((stop for start, stop in room.material(at) if start <= _FUZZY_MM), math.inf)


def _seat_depth_mm(feature: HoleFeature) -> float:
    """How deep the place for the screw head goes; 0 without one."""
    if feature.hole_type == HoleType.COUNTERBORE and feature.cbore_depth is not None:
        return feature.cbore_depth.mm
    return countersink_depth_mm(feature) if feature.hole_type == HoleType.COUNTERSINK else 0.0


def copied_misfits(sketch: SketchFeature, feature: HoleFeature, target: TopoDS_Shape, move: gp_Trsf) -> tuple[int, int, int]:
    """(copies, copies that touch or cross an edge, copies that start under material) of the holes of ``feature``."""
    def turned(v: tuple[float, float, float]) -> tuple[float, float, float]:
        t = gp_Vec(*v).Transformed(move)
        return (t.X(), t.Y(), t.Z())

    p = gp_Pnt(*sketch.plane.origin_mm).Transformed(move)
    plane = SketchPlane((p.X(), p.Y(), p.Z()), turned(sketch.plane.normal), turned(sketch.plane.x_dir))
    axis = turned(_hole_dir(sketch, feature.direction))
    through = feature.extent == ExtrudeExtent.THROUGH_ALL
    end = max(_linear_range(target, plane.origin_mm, axis)[1], 0.0) + THROUGH_ALL_MARGIN_MM if through else feature.depth.mm
    radius = _tool_radius(feature)
    room = HoleRoom(target, plane, axis, end, radius, 0.5 * feature.diameter.mm)
    classifier = BRepClass3d_SolidClassifier(target)
    centers = hole_centers(sketch)
    crossing = covered = 0
    for u, v in centers:
        c = sketch.plane.to_3d(u, v).Transformed(move)
        at = plane.project_3d(c)
        if _is_covered(classifier, (c.X(), c.Y(), c.Z()), axis, plane, radius):
            covered += 1
        elif -2.0 * radius < room.margin(at, in_a_hole=True) <= WALL_TOL_MM:  # farther out it misses the body
            crossing += 1
    return len(centers), crossing, covered


def _misfits(
    sketch: SketchFeature, feature: HoleFeature, target: TopoDS_Shape, axis: tuple[float, float, float], end: float,
    hits: list[tuple[float, float]], units: Any,
) -> str:
    """Every hole that does not fit, by its number in the sketch, or "". A check that fails is no reason to fail the hole."""
    centers = _centers_with_points(sketch)
    try:
        room = HoleRoom(target, sketch.plane, axis, end, _tool_radius(feature), 0.5 * feature.diameter.mm)
        found = []
        for n, (u, v, pid) in enumerate(centers, start=1):
            which = "The hole" if len(centers) == 1 else f"Hole {n}"
            missed = (u, v) not in hits
            text = describe_misfit(room, sketch, (u, v), pid, which, missed=missed, text=lambda mm: _fmt_len(mm, units))
            if not text and feature.extent == ExtrudeExtent.BLIND:
                bottom = _first_bottom(room, (u, v))
                point = drill_point_depth_mm(feature.diameter.mm) if feature.drill_point else 0.0
                if feature.depth.mm + point >= bottom - WALL_TOL_MM:
                    text = f"{which} goes all the way through"
                    if bottom > point:
                        text += f": the largest depth that does not is just under {_fmt_len(bottom - point, units)}"
            if not text and _seat_depth_mm(feature) >= _first_bottom(room, (u, v)) - WALL_TOL_MM:
                text = f"{which} is as wide as the screw head all the way: nothing is left for the screw head to rest on"
            if text:
                found.append(text)
        reach = 2.0 * _tool_radius(feature) + WALL_TOL_MM
        for i, (u, v, _pid) in enumerate(centers):
            for j, (u2, v2, _pid2) in enumerate(centers[i + 1:], start=i + 1):
                if math.dist((u, v), (u2, v2)) <= reach:
                    found.append(f"Hole {i + 1} and Hole {j + 1} touch or overlap")
        return "; ".join(found)
    except Exception:
        _log.warning("Could not check if the holes of '%s' fit", feature.name, exc_info=True)
        return ""


def build_hole(
    sketch_feature: SketchFeature, feature: HoleFeature, target: TopoDS_Shape | None, *, check_fit: bool = True, units: Any = None
) -> HoleBuild:
    """The tool solid of ``feature`` on ``sketch_feature`` (solved, plane already resolved) for body ``target``.

    Raises ``FeatureError`` when the dimensions are invalid (``validate_hole``), the sketch has no hole centres,
    there is no body, or every hole misses the body. When only some miss, they are left out and ``warning`` says
    how many ("2 of 4 holes miss the body").

    ``check_fit``: also say which holes touch or cross an edge, and which distance would fit (``hole_fit``), with lengths
    in ``units`` (a ``DocumentUnits``) when given, else mm.
    """
    validate_hole(feature)
    centers = hole_centers(sketch_feature)
    if not centers:
        raise FeatureError(
            f"Sketch '{sketch_feature.name}' has no hole positions: draw a circle (or a point) where each hole goes"
        )
    if target is None or target.IsNull():
        raise FeatureError("A hole needs a body to cut into: extrude or revolve a solid first")
    plane = sketch_feature.plane
    axis = _hole_dir(sketch_feature, feature.direction)
    if feature.extent == ExtrudeExtent.THROUGH_ALL:
        _, s_far = _linear_range(target, plane.origin_mm, axis)
        extra = 0.0
        if feature.hole_type == HoleType.COUNTERBORE and feature.cbore_depth is not None:
            extra = feature.cbore_depth.mm
        elif feature.hole_type == HoleType.COUNTERSINK:
            extra = countersink_depth_mm(feature)
        end = max(s_far, extra, 0.0) + THROUGH_ALL_MARGIN_MM
    else:
        end = feature.depth.mm
    profile = _profile(feature, end)

    target_box = Bnd_Box()
    BRepBndLib.Add_s(target, target_box)
    target_box.Enlarge(_FUZZY_MM)
    classifier = BRepClass3d_SolidClassifier(target)
    tools: list[TopoDS_Shape] = []
    used: list[tuple[float, float]] = []
    used_3d: list[tuple[float, float, float]] = []
    for u, v in centers:
        c = plane.to_3d_tuple(u, v)
        tool = _revolve(profile, c, axis, plane.x_dir)
        probes = [tuple(c[i] + f * end * axis[i] for i in range(3)) for f in _PROBE_FRACTIONS]
        if _touches(target, target_box, classifier, tool, probes):
            tools.append(tool)
            used.append((u, v))
            used_3d.append(c)
    misfits = _misfits(sketch_feature, feature, target, axis, end, used, units) if check_fit else ""
    if not tools:
        what = "None of the holes touch the body: check the sketch's position and the hole direction"
        raise FeatureError(f"{what}. {misfits}" if misfits else what)
    missed = len(centers) - len(tools)
    warning = f"{missed} of {len(centers)} holes miss the body" if missed else ""
    linked = sketch_feature.face_ref is not None and sketch_feature.face_ref.is_linked
    if linked or feature.extent == ExtrudeExtent.THROUGH_ALL:
        # A hole starts on its face. If the body has grown over that place, the hole ends under the new material.
        # And one through everything is meant to be open at both ends.
        covered = sum(_is_covered(classifier, c, axis, plane, _tool_radius(feature)) for c in used_3d)
        if covered:
            what = "The hole is" if len(centers) == 1 else f"{covered} of {len(centers)} holes are"
            note = f"{what} not open at the start: material of the body covers the place"
            warning = f"{warning}; {note}" if warning else note
    warning = "; ".join(w for w in (warning, misfits) if w)
    return HoleBuild(tool=_combine(tools, used_3d, _tool_radius(feature)), centers_2d=used, warning=warning)


# ----------------------------------------------------------------------------------------------------------------
# Text
# ----------------------------------------------------------------------------------------------------------------


def _fmt_len(mm: float, units: Any) -> str:
    """A length for text: display units when ``units`` (a ``DocumentUnits``) is given, trailing zeros dropped."""
    if units is None:
        value, suffix, decimals = mm, "mm", 3
    else:
        value = units.to_display(mm)
        suffix = units.display_unit.suffix
        decimals = 3 if suffix == "mm" else 4
    text = f"{round(value, decimals):.{decimals}f}".rstrip("0").rstrip(".")
    return f"{'0' if text in ('', '-0') else text} {suffix}"


def describe_hole(feature: HoleFeature, count: int | None = None, units: Any = None) -> str:
    """Short text for the tree / status bar, e.g. "4 x M3 clearance (normal), 3.4 mm, counterbore 6.5 mm x 3.3 mm,
    through all" or "custom, 5 mm, 8 mm deep, drill point". The preset name is shown while the dimensions still
    match it (``preset_matches``), else "custom". Lengths in ``units`` (a ``DocumentUnits``) when given, else mm.
    """
    from cad_core.modeling.hole_standards import preset_matches, size_label

    what = "custom"
    if preset_matches(feature):
        try:
            what = size_label(feature.size, feature.fit)
        except KeyError:
            pass
    parts = [f"{count} x {what}" if count is not None else what, _fmt_len(feature.diameter.mm, units)]
    if feature.hole_type == HoleType.COUNTERBORE and feature.cbore_diameter is not None:
        depth = _fmt_len(feature.cbore_depth.mm, units) if feature.cbore_depth is not None else "?"
        parts.append(f"counterbore {_fmt_len(feature.cbore_diameter.mm, units)} x {depth}")
    elif feature.hole_type == HoleType.COUNTERSINK and feature.csk_diameter is not None:
        parts.append(f"countersink {_fmt_len(feature.csk_diameter.mm, units)} x {feature.csk_angle.degrees:g} deg")
    if feature.extent == ExtrudeExtent.THROUGH_ALL:
        parts.append("through all")
    else:
        parts.append(f"{_fmt_len(feature.depth.mm, units)} deep")
        if feature.drill_point:
            parts.append("drill point")
    return ", ".join(parts)

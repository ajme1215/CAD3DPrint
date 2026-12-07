"""Hole wizard geometry (Phase 3B run 2): hole centres of a sketch and the tool solid a ``HoleFeature`` cuts.

``build_hole`` returns the union of one tool per hole centre: a revolved profile around the hole axis (the sketch
normal through the centre) made of the counterbore / countersink, the full-diameter shaft and, for a blind hole
with ``drill_point``, a 118 deg cone. The rebuild (``PartDocument.rebuild``) cuts it from the body. Plain
``FeatureError`` messages for bad dimensions (a counterbore not wider than the hole, a counterbore deeper than a
blind hole, ...), no centres, or holes that miss the body (a warning when only some miss).

Step 0 (interface skeleton): ``hole_centers`` works; ``build_hole`` makes simple straight holes only (blind or
through all) and ``validate_hole`` checks positive sizes only (slice S1 implements the rest).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.TopoDS import TopoDS_Shape
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt

from cad_core.modeling.errors import FeatureError
from cad_core.modeling.features import ExtrudeDirection, ExtrudeExtent, HoleFeature, SketchFeature
from cad_core.modeling.solid_ops import extrude_profile

#: Included angle (deg) of a drill point
DRILL_POINT_DEG = 118.0
#: Two hole centres closer than this (mm) are the same hole
CENTER_MERGE_TOL_MM = 1e-6


@dataclass(slots=True)
class HoleBuild:
    """``build_hole``'s result: the tool to cut, the hole centres used (sketch coordinates) and a warning (e.g.
    "2 of 4 holes miss the body") or ""."""

    tool: TopoDS_Shape
    centers_2d: list[tuple[float, float]] = field(default_factory=list)
    warning: str = ""


def hole_centers(sketch_feature: SketchFeature) -> list[tuple[float, float]]:
    """Hole centres of a sketch, in sketch coordinates: the centre of every circle (construction circles too), then
    every standalone point (a point no entity uses, other than the sketch origin), in sketch order. Centres closer
    than ``CENTER_MERGE_TOL_MM`` to an earlier one are dropped."""
    from cad_core.sketch.editor import ORIGIN_POINT_ID
    from cad_core.sketch.entities import SketchCircle

    sk = sketch_feature.sketch
    out: list[tuple[float, float]] = []

    def add(x: float, y: float) -> None:
        for ox, oy in out:
            if abs(ox - x) <= CENTER_MERGE_TOL_MM and abs(oy - y) <= CENTER_MERGE_TOL_MM:
                return
        out.append((float(x), float(y)))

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
                add(c.x, c.y)
    for pid, p in sk.points.items():
        if pid not in used:
            add(p.x, p.y)
    return out


def default_direction(sketch_feature: SketchFeature, target: TopoDS_Shape | None) -> ExtrudeDirection:
    """The side a new hole goes: into the body. A sketch on a face (outward normal) -> REVERSE; a datum-plane sketch:
    the side of the plane the body lies on (REVERSE when it is on both sides or there is no body).

    Step 0: always REVERSE.
    """
    return ExtrudeDirection.REVERSE


def validate_hole(feature: HoleFeature) -> None:
    """``FeatureError`` (plain words) when the hole's dimensions cannot make a hole.

    Step 0: positive diameter / depth only.
    """
    if not feature.diameter.mm > 0.0:
        raise FeatureError(f"the hole diameter must be greater than zero (got {feature.diameter.mm:g} mm)")
    if feature.extent == ExtrudeExtent.BLIND and not feature.depth.mm > 0.0:
        raise FeatureError(f"the hole depth must be greater than zero (got {feature.depth.mm:g} mm)")
    if feature.extent not in (ExtrudeExtent.BLIND, ExtrudeExtent.THROUGH_ALL):
        raise FeatureError("a hole is either Blind (a depth) or Through All")
    if feature.direction == ExtrudeDirection.SYMMETRIC:
        raise FeatureError("a hole goes one way: choose Normal or Reverse")


def build_hole(sketch_feature: SketchFeature, feature: HoleFeature, target: TopoDS_Shape | None) -> HoleBuild:
    """The tool solid of ``feature`` on ``sketch_feature`` (solved, plane already resolved) for body ``target``.

    Raises ``FeatureError`` when the sketch has no hole centres, the dimensions are invalid, Through All has no body,
    or every hole misses the body. Step 0: simple straight holes only.
    """
    validate_hole(feature)
    centers = hole_centers(sketch_feature)
    if not centers:
        raise FeatureError(
            f"Sketch '{sketch_feature.name}' has no hole positions: draw a circle (or a point) where each hole goes"
        )
    plane = sketch_feature.plane
    n = plane.normal
    faces = []
    r = 0.5 * feature.diameter.mm
    for u, v in centers:
        c = plane.to_3d_tuple(u, v)
        circ = gp_Circ(gp_Ax2(gp_Pnt(*c), gp_Dir(*n)), r)
        wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(circ).Edge()).Wire()
        faces.append(BRepBuilderAPI_MakeFace(wire, True).Face())
    tool = extrude_profile(
        faces,
        plane,
        distance_mm=feature.depth.mm,
        direction=feature.direction,
        extent=feature.extent,
        target=target,
    )
    return HoleBuild(tool=tool, centers_2d=centers)


def describe_hole(feature: HoleFeature, count: int | None = None, units: Any = None) -> str:
    """Short text for the tree / status bar, e.g. "4 x M3 clearance (normal), 3.4 mm through all".

    Step 0: minimal.
    """
    what = f"{feature.size} {feature.fit}".strip() or "custom"
    n = f"{count} x " if count is not None else ""
    depth = "through all" if feature.extent == ExtrudeExtent.THROUGH_ALL else f"{feature.depth.mm:.3g} mm deep"
    return f"{n}{what}, {feature.diameter.mm:.3g} mm {feature.hole_type.value}, {depth}"

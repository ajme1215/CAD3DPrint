"""Phase 3B solid operations: extrude extents (blind / through all / up to face), draft, revolve direction.

Blind extrudes without draft and plain revolves go through the Phase 1 operations (``extrude_faces`` /
``revolve_faces``) unchanged; the other modes are built here (slice S1, see HANDOFF.md, Phase 3B).

Semantics (all deterministic, no randomness):

* Every extrude is described as a *span* along the sketch-plane normal ``n``: from ``-d_neg`` to ``+d_pos``
  (NORMAL = ``(0, d)``, REVERSE = ``(d, 0)``, SYMMETRIC = ``(d/2, d/2)``).
* Draft is a property of the tool solid, whatever the boolean that follows: a positive angle narrows the profile
  away from the sketch plane in *each* half of the span (a symmetric drafted extrude is widest at the sketch
  plane), a negative angle widens it; holes in the profile go the opposite way (they widen with a positive
  draft), because the whole profile region is offset in its plane. So a positive-draft cut from a top face is a
  pocket that is wider at the top, like a moulded pocket.
* Through All ends exactly at the target's extreme extent along the normal (no margin, so an added Through All
  is flush with the body); with a draft it is allowed as long as the profile does not collapse before the
  body's far side (else ``FeatureError``).
* Up To Face ignores NORMAL / REVERSE: the side is the one the plane lies on. The tool is extruded past the
  plane and trimmed by it, so it reaches the plane beyond the face's edges, and an inclined plane gives a
  wedge-shaped end.
* To Point makes a pyramid (profile of straight lines) or a cone (circle) with the tip over the centroid of the
  profile. The sides are exact planes / a conical surface. The draft angle is not used.

Known limitations of drafted walls: they are ruled lofts between each loop and its in-plane offset, so their
surfaces may be B-splines rather than planes / cones (volumes are exact). When an offset makes an edge vanish
(a short edge between two convex corners), the loft pairs mismatched edges and the walls twist slightly (about
0.07 % volume error in the reviewer's probe). A concave profile whose offset splits in two is refused.
"""

from __future__ import annotations

import math

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
    BRepBuilderAPI_Transform,
)
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset, BRepOffsetAPI_ThruSections
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeHalfSpace, BRepPrimAPI_MakePrism
from OCP.BRepLib import BRepLib
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_Circle, GeomAbs_Intersection, GeomAbs_Line
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_EDGE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX, TopAbs_WIRE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Edge, TopoDS_Face, TopoDS_Shape, TopoDS_Wire
from OCP.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Circ, gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec

from cad_core.modeling.errors import FeatureError
from cad_core.modeling.features import ExtrudeDirection, ExtrudeExtent
from cad_core.modeling.operations import (
    _combine_shapes,
    analyze_shape,
    boolean_common,
    boolean_cut,
    boolean_fuse,
    extrude_faces,
    revolve_faces,
)
from cad_core.modeling.planes import SketchPlane

#: Largest accepted |draft| (degrees); at 90 deg the side walls would lie in the sketch plane.
MAX_DRAFT_DEG = 89.0
#: Geometric tolerance (mm) for "on the plane" / "on the axis" tests.
_TOL_MM = 1e-5
#: A profile reaching past the revolve axis by more than this (mm) crosses it (``BRepPrimAPI_MakeRevol`` fails
#: on far smaller crossings than ``_TOL_MM``).
_AXIS_TOL_MM = 1e-7
#: Below this |cos| between two directions they are treated as perpendicular.
_PARALLEL_TOL = 1e-6


# ----------------------------------------------------------------------------------------------------------------
# Small geometric helpers
# ----------------------------------------------------------------------------------------------------------------


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _translated(shape: TopoDS_Shape, vec: tuple[float, float, float]) -> TopoDS_Shape:
    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(*vec))
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def _linear_range(
    shape: TopoDS_Shape, origin: tuple[float, float, float], direction: tuple[float, float, float]
) -> tuple[float, float]:
    """Exact-ish (min, max) of ``(p - origin) . direction`` over ``shape`` (``direction`` must be unit length).

    The shape is expressed in a frame whose Z axis is ``direction`` and its optimal bounding box is taken there,
    so circles and arcs are bounded by their true extremes, not by a loose world-axis box.
    """
    frame = gp_Ax3(gp_Pnt(*origin), gp_Dir(*direction))
    trsf = gp_Trsf()
    trsf.SetTransformation(frame)
    local = BRepBuilderAPI_Transform(shape, trsf, True).Shape()
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(local, box, False, False)
    if box.IsVoid():
        raise FeatureError("the profile is empty")
    _, _, zmin, _, _, zmax = box.Get()
    return float(zmin), float(zmax)


def _face_area(face: TopoDS_Face) -> float:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return abs(float(props.Mass()))


def _wires_of(shape: TopoDS_Shape) -> list[TopoDS_Wire]:
    wires: list[TopoDS_Wire] = []
    exp = TopExp_Explorer(shape, TopAbs_WIRE)
    while exp.More():
        wires.append(TopoDS.Wire_s(exp.Current()))
        exp.Next()
    return wires


def _count_solids(shape: TopoDS_Shape) -> int:
    n = 0
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        n += 1
        exp.Next()
    return n


def _faces_compound(faces: list[TopoDS_Face]) -> TopoDS_Shape:
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    for f in faces:
        builder.Add(comp, f)
    return comp


# ----------------------------------------------------------------------------------------------------------------
# Tool solids
# ----------------------------------------------------------------------------------------------------------------


def _straight_span(
    faces: list[TopoDS_Face], normal: tuple[float, float, float], d_neg: float, d_pos: float
) -> TopoDS_Shape:
    """Straight-walled prism of each face from ``-d_neg`` to ``+d_pos`` along ``normal`` (faces fused)."""
    nx, ny, nz = normal
    length = d_neg + d_pos
    solids: list[TopoDS_Shape] = []
    for face in faces:
        base: TopoDS_Shape = face
        if d_neg > 0.0:
            base = _translated(face, (-d_neg * nx, -d_neg * ny, -d_neg * nz))
        prism = BRepPrimAPI_MakePrism(base, gp_Vec(length * nx, length * ny, length * nz), False, True)
        prism.Build()
        if not prism.IsDone():
            raise RuntimeError("OpenCascade BRepPrimAPI_MakePrism failed")
        solids.append(prism.Shape())
    return _combine_shapes(solids)


def _loop_region(wire: TopoDS_Wire, normal: tuple[float, float, float]) -> TopoDS_Face:
    """The planar region bounded by ``wire``, as a face whose normal is ``normal`` (the sketch normal).

    The offset direction of ``BRepOffsetAPI_MakeOffset`` is only consistent for faces oriented like the
    sketch, so the face is made on a plane with the sketch normal (the wire is turned to bound the finite
    region; a hole wire is wound clockwise), and checked.
    """
    exp = TopExp_Explorer(wire, TopAbs_VERTEX)
    if not exp.More():
        raise RuntimeError("profile loop without vertices")
    on_plane = BRep_Tool.Pnt_s(TopoDS.Vertex_s(exp.Current()))
    pln = gp_Pln(on_plane, gp_Dir(*normal))
    for candidate in (wire, TopoDS.Wire_s(wire.Reversed())):
        region = BRepBuilderAPI_MakeFace(pln, candidate, True)
        if not region.IsDone():
            raise RuntimeError("OpenCascade could not make a face from a profile loop")
        face = region.Face()
        # True outward normal of the face (accounts for an indirect plane frame and the face orientation).
        probe = BRepGProp_Face(face)
        u0, u1, v0, v1 = probe.Bounds()
        pnt, vec = gp_Pnt(), gp_Vec()
        probe.Normal(0.5 * (u0 + u1), 0.5 * (v0 + v1), pnt, vec)
        if vec.X() * normal[0] + vec.Y() * normal[1] + vec.Z() * normal[2] > 0.0:
            return face
    raise RuntimeError("OpenCascade could not orient a profile loop")


def _full_circle(wire: TopoDS_Wire) -> tuple[gp_Circ, float, float] | None:
    """(circle, first parameter, last parameter) of a loop made of one closed circular edge, else None."""
    edges: list[TopoDS_Edge] = []
    exp = TopExp_Explorer(wire, TopAbs_EDGE)
    while exp.More():
        edges.append(TopoDS.Edge_s(exp.Current()))
        exp.Next()
    if len(edges) != 1:
        return None
    curve = BRepAdaptor_Curve(edges[0])
    if curve.GetType() != GeomAbs_Circle:
        return None
    if abs(curve.LastParameter() - curve.FirstParameter() - 2.0 * math.pi) > 1e-9:
        return None
    return curve.Circle(), curve.FirstParameter(), curve.LastParameter()


def _offset_shape(region_face: TopoDS_Face, delta: float) -> TopoDS_Shape | None:
    """``BRepOffsetAPI_MakeOffset`` of a planar region, sharp joins first, round joins as a fallback.

    Sharp (intersection) joins keep polygon corners sharp; they fail on smooth closed curves whose seam has a
    tiny kink (closed splines), where round (arc) joins work. None when neither gives a wire.
    """
    for join in (GeomAbs_Intersection, GeomAbs_Arc):
        try:
            maker = BRepOffsetAPI_MakeOffset(region_face, join)
            maker.Perform(delta)
            if not maker.IsDone():
                continue
            result = maker.Shape()
        except Exception:  # noqa: BLE001 - a kernel failure here means "try the next join / give up"
            continue
        if not result.IsNull() and _wires_of(result):
            return result
    return None


def _offset_loop(wire: TopoDS_Wire, normal: tuple[float, float, float], delta: float, what: str) -> TopoDS_Wire:
    """Offset a closed planar loop in its plane by ``delta`` (> 0 grows the region it bounds, < 0 shrinks it).

    Sharp corners stay sharp (intersection joins), so a drafted polygon is a frustum with straight edges.
    Raises ``FeatureError`` when the loop collapses or splits.

    A full circle is offset analytically (same axis, radius + ``delta``): in cadquery-ocp 7.9.3,
    ``BRepOffsetAPI_MakeOffset`` on a single full circle of radius <= 1 mm with an inward offset crashes the
    process (access violation), so it is never called for full circles.
    """
    too_large = FeatureError(f"draft angle too large for this depth (the {what} collapses)")
    full = _full_circle(wire)
    if full is not None:
        circle, first, last = full
        radius = circle.Radius() + delta
        if radius <= 1e-6 * max(circle.Radius(), 1.0):
            raise too_large
        # Same frame and parameter range, so the seams line up and the ruled wall is a true cone, not twisted.
        edge = BRepBuilderAPI_MakeEdge(gp_Circ(circle.Position(), radius), first, last).Edge()
        return BRepBuilderAPI_MakeWire(edge).Wire()

    region_face = _loop_region(wire, normal)
    area0 = _face_area(region_face)
    result = _offset_shape(region_face, delta)
    if result is None:
        if delta < 0.0:
            raise too_large
        # Growing a loop cannot collapse it: this is a kernel limitation, not the user's angle.
        raise FeatureError(f"could not taper the side walls of this {what} (the outline could not be offset)")
    wires = _wires_of(result)
    if len(wires) != 1:
        raise too_large
    out = wires[0]
    face1 = BRepBuilderAPI_MakeFace(out, True)
    if not face1.IsDone():
        raise too_large
    area1 = _face_area(face1.Face())
    if area1 <= 1e-9 * max(area0, 1.0):
        raise too_large
    # The offset must move the loop the requested way (guards against an inverted result).
    if (delta < 0.0 and area1 >= area0) or (delta > 0.0 and area1 <= area0):
        raise too_large
    return out


def _ruled_loft(bottom: TopoDS_Wire, top: TopoDS_Wire) -> TopoDS_Shape:
    loft = BRepOffsetAPI_ThruSections(True, True, 1e-6)
    loft.AddWire(bottom)
    loft.AddWire(top)
    loft.CheckCompatibility(True)
    loft.Build()
    if not loft.IsDone():
        raise RuntimeError("OpenCascade BRepOffsetAPI_ThruSections failed")
    return loft.Shape()


def _straight_cap(
    wire: TopoDS_Wire, normal: tuple[float, float, float], vec: tuple[float, float, float]
) -> TopoDS_Shape:
    """Straight prism of the region bounded by ``wire`` along ``vec`` (the undrafted margin past a drafted end)."""
    prism = BRepPrimAPI_MakePrism(_loop_region(wire, normal), gp_Vec(*vec), False, True)
    prism.Build()
    if not prism.IsDone():
        raise RuntimeError("OpenCascade BRepPrimAPI_MakePrism failed")
    return prism.Shape()


def _drafted_half(
    face: TopoDS_Face,
    normal: tuple[float, float, float],
    sign: float,
    height: float,
    draft_deg: float,
    extra: float = 0.0,
) -> TopoDS_Shape:
    """One face extruded ``height`` towards ``sign * normal`` with tapered walls (narrowing for draft > 0).

    ``extra`` > 0 continues the far end with straight (undrafted) walls for that length: the trim margin past an
    inclined up-to plane, which must not count against the draft's depth.
    """
    delta = -height * math.tan(math.radians(draft_deg))  # region offset at the far end
    move = (sign * height * normal[0], sign * height * normal[1], sign * height * normal[2])
    extra_vec = (sign * extra * normal[0], sign * extra * normal[1], sign * extra * normal[2])
    # Work on a copy: the loft and the booleans share (and may update) the edges of their inputs, which must not
    # leak into the caller's sketch faces or into the other half of a symmetric extrude.
    face = TopoDS.Face_s(BRepBuilderAPI_Copy(face, True, False).Shape())
    outer = BRepTools.OuterWire_s(face)
    outer_top = TopoDS.Wire_s(_translated(_offset_loop(outer, normal, delta, "profile"), move))
    solid = _ruled_loft(outer, outer_top)
    if extra > 0.0:
        solid = boolean_fuse(solid, _straight_cap(outer_top, normal, extra_vec))
    for wire in _wires_of(face):
        if wire.IsSame(outer):
            continue
        # The hole is the complement: it grows when the region shrinks.
        hole_top = TopoDS.Wire_s(_translated(_offset_loop(wire, normal, -delta, "hole"), move))
        hole = _ruled_loft(wire, hole_top)
        if extra > 0.0:
            hole = boolean_fuse(hole, _straight_cap(hole_top, normal, extra_vec))
        solid = boolean_cut(solid, hole)
    return solid


def _drafted_span(
    faces: list[TopoDS_Face],
    normal: tuple[float, float, float],
    d_neg: float,
    d_pos: float,
    draft_deg: float,
    extra_neg: float = 0.0,
    extra_pos: float = 0.0,
) -> TopoDS_Shape:
    parts: list[TopoDS_Shape] = []
    for face in faces:
        for sign, height, extra in ((1.0, d_pos, extra_pos), (-1.0, d_neg, extra_neg)):
            if height > 0.0:
                parts.append(_drafted_half(face, normal, sign, height, draft_deg, extra))
    shape = _combine_shapes(parts)
    metrics = analyze_shape(shape)
    if not metrics.is_valid or metrics.volume_mm3 <= 0.0:
        raise FeatureError(
            "could not build the drafted extrusion: the draft angle is probably too large for this depth or profile"
        )
    return shape


def _span(
    faces: list[TopoDS_Face],
    plane: SketchPlane,
    d_neg: float,
    d_pos: float,
    draft_deg: float,
    extra_neg: float = 0.0,
    extra_pos: float = 0.0,
) -> TopoDS_Shape:
    """Tool from ``-d_neg`` to ``+d_pos`` (drafted), continued straight by ``extra_neg`` / ``extra_pos``."""
    if abs(draft_deg) <= 1e-9:
        return _straight_span(faces, plane.normal, d_neg + extra_neg, d_pos + extra_pos)
    return _drafted_span(faces, plane.normal, d_neg, d_pos, draft_deg, extra_neg, extra_pos)


def _through_all_span(
    plane: SketchPlane, direction: ExtrudeDirection, target: TopoDS_Shape | None
) -> tuple[float, float]:
    """``(d_neg, d_pos)``: from the sketch plane to the body's far extent on the requested side(s)."""
    if target is None or target.IsNull():
        raise FeatureError("Through All needs an existing body to cut or extend into")
    # Extent of the body along the normal, measured from the sketch plane (the profile lies at 0). The tool ends
    # exactly there, with no margin: an ADD then stays flush with the body (the caller does not tell us the
    # operation), and a CUT's far cap only touches the body's extreme face / edge / point, which the fuzzy
    # booleans handle.
    s_min, s_max = _linear_range(target, plane.origin_mm, plane.normal)
    fwd = max(s_max, 0.0)
    back = max(-s_min, 0.0)
    if direction == ExtrudeDirection.NORMAL:
        if s_max <= _TOL_MM * 10:
            raise FeatureError("Through All: the body is not on this side of the sketch (try the other direction)")
        return 0.0, fwd
    if direction == ExtrudeDirection.REVERSE:
        if s_min >= -_TOL_MM * 10:
            raise FeatureError("Through All: the body is not on this side of the sketch (try the other direction)")
        return back, 0.0
    return back, fwd


def _up_to_face(
    faces: list[TopoDS_Face], plane: SketchPlane, up_to_plane: SketchPlane, draft_deg: float
) -> TopoDS_Shape:
    n = plane.normal
    m = up_to_plane.normal
    cos_nm = _dot(n, m)
    if abs(cos_nm) < _PARALLEL_TOL:
        raise FeatureError("the up-to face is parallel to the extrude direction, so it is never reached")
    # Signed distances of the profile from the up-to plane; the extrude height that reaches the plane from a
    # profile point p is t(p) = -dist(p) / (n . m).
    d_min, d_max = _linear_range(_faces_compound(faces), up_to_plane.origin_mm, m)
    t_a, t_b = -d_min / cos_nm, -d_max / cos_nm
    t_lo, t_hi = min(t_a, t_b), max(t_a, t_b)
    if abs(t_lo) <= _TOL_MM and abs(t_hi) <= _TOL_MM:
        raise FeatureError("the up-to face lies on the sketch plane")
    if t_lo < -_TOL_MM and t_hi > _TOL_MM:
        raise FeatureError("the up-to face passes through the sketch profile, so the side to extrude is ambiguous")
    sign = 1.0 if t_hi > _TOL_MM else -1.0
    t_far = max(abs(t_lo), abs(t_hi))

    sin_nm = math.sqrt(max(0.0, 1.0 - cos_nm * cos_nm))
    if sin_nm < _PARALLEL_TOL:
        # Up-to plane parallel to the sketch plane: an exact blind extrude, no trim needed.
        if sign > 0:
            return _span(faces, plane, 0.0, t_far, draft_deg)
        return _span(faces, plane, t_far, 0.0, draft_deg)

    # Inclined plane: extrude past it and trim. With an outward (negative) draft the walls move sideways by
    # tan|draft| per unit height while the plane rises by tan(tilt) per unit of sideways travel.
    slope = math.tan(math.radians(abs(draft_deg))) * (sin_nm / abs(cos_nm)) if draft_deg < 0.0 else 0.0
    if slope >= 0.95:
        raise FeatureError("with this draft the extrusion never reaches the up-to face")
    # The drafted part stops at ``needed`` (no point of the drafted footprint sees the plane farther away: with
    # a positive draft the footprint only shrinks); a straight margin past it keeps the trim off the end cap.
    needed = t_far / (1.0 - slope)
    margin = max(0.5, 0.02 * needed)
    if sign > 0:
        tool = _span(faces, plane, 0.0, needed, draft_deg, 0.0, margin)
    else:
        tool = _span(faces, plane, needed, 0.0, draft_deg, margin, 0.0)

    # Keep the half space on the sketch side of the up-to plane.
    probe = _profile_inner_point(faces)
    half = BRepPrimAPI_MakeHalfSpace(BRepBuilderAPI_MakeFace(gp_Pln(up_to_plane.to_gp_ax3())).Face(), gp_Pnt(*probe))
    trimmed = boolean_common(tool, half.Solid())
    if trimmed.IsNull() or _count_solids(trimmed) == 0:
        raise FeatureError("the extrusion does not reach the up-to face")
    return trimmed


def _pointed(face: TopoDS_Face, normal: tuple[float, float, float], height: float) -> TopoDS_Shape:
    """Pyramid or cone on ``face`` with its tip ``height`` along the unit vector ``normal`` over the centroid."""
    wires = _wires_of(face)
    if len(wires) != 1:
        raise FeatureError("To a Point needs an outline without a hole in it")
    middle = _profile_inner_point([face])
    circle = _full_circle(wires[0])
    if circle is not None:
        return BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*middle), gp_Dir(*normal)), circle[0].Radius(), 0.0, height).Shape()

    corners: list[gp_Pnt] = []
    walk = BRepTools_WireExplorer(wires[0])
    while walk.More():
        if BRepAdaptor_Curve(walk.Current()).GetType() != GeomAbs_Line:
            raise FeatureError("To a Point needs an outline of straight lines, or a circle")
        corners.append(BRep_Tool.Pnt_s(walk.CurrentVertex()))
        walk.Next()
    # Seen from the middle, the outline has to go round one way only. Otherwise the sides would cut each other.
    turns = []
    center = gp_Pnt(*middle)
    for a, b in zip(corners, corners[1:] + corners[:1]):
        turns.append(gp_Vec(center, a).Crossed(gp_Vec(center, b)).Dot(gp_Vec(*normal)))
    if not (min(turns) > _TOL_MM or max(turns) < -_TOL_MM):
        raise FeatureError("To a Point needs an outline whose sides can all be seen from its middle")

    tip = gp_Pnt(*(m + height * n for m, n in zip(middle, normal)))
    sewing = BRepBuilderAPI_Sewing(_TOL_MM)
    base = BRepBuilderAPI_MakePolygon()
    for corner in corners:
        base.Add(corner)
    base.Close()
    sewing.Add(BRepBuilderAPI_MakeFace(base.Wire(), True).Face())
    for a, b in zip(corners, corners[1:] + corners[:1]):
        sewing.Add(BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakePolygon(a, b, tip, True).Wire(), True).Face())
    sewing.Perform()
    shells = TopExp_Explorer(sewing.SewedShape(), TopAbs_SHELL)
    if not shells.More():
        raise FeatureError("could not close the sides of the pyramid")
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(shells.Current())).Solid()
    BRepLib.OrientClosedSolid_s(solid)
    # That may only mark the solid as reversed, and then no fillet or chamfer works on it: turn its shell instead
    outside = TopExp_Explorer(solid, TopAbs_SHELL)
    return BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(outside.Current())).Solid()


def _to_point(
    faces: list[TopoDS_Face], plane: SketchPlane, height_mm: float, direction: ExtrudeDirection
) -> TopoDS_Shape:
    if not math.isfinite(height_mm) or height_mm <= 0.0:
        raise FeatureError(f"the height of the point must be greater than zero (got {height_mm:g} mm)")
    if direction == ExtrudeDirection.SYMMETRIC:
        raise FeatureError("To a Point goes one way: choose Normal or Reverse")
    n = plane.normal if direction == ExtrudeDirection.NORMAL else tuple(-c for c in plane.normal)
    shape = _combine_shapes([_pointed(face, n, height_mm) for face in faces])  # type: ignore[arg-type]
    metrics = analyze_shape(shape)
    expected = sum(_face_area(face) for face in faces) * height_mm / 3.0
    if not metrics.is_valid or abs(metrics.volume_mm3 - expected) > 1e-6 * expected + 1e-9:
        raise FeatureError("could not build a clean point on this outline")
    return shape


def _profile_inner_point(faces: list[TopoDS_Face]) -> tuple[float, float, float]:
    """A point strictly inside the profile region: the centroid of the first face.

    Used as the "keep this side" point when trimming with the up-to plane; that plane does not pass through
    the profile (checked before), so the centroid is strictly on the sketch side even when the plane touches
    the profile along an edge.
    """
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(faces[0], props)
    c = props.CentreOfMass()
    return (c.X(), c.Y(), c.Z())


# ----------------------------------------------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------------------------------------------


def extrude_profile(
    faces: list[TopoDS_Face],
    plane: SketchPlane,
    *,
    distance_mm: float,
    direction: ExtrudeDirection = ExtrudeDirection.NORMAL,
    extent: ExtrudeExtent = ExtrudeExtent.BLIND,
    draft_deg: float = 0.0,
    target: TopoDS_Shape | None = None,
    up_to_plane: SketchPlane | None = None,
) -> TopoDS_Shape:
    """Extrude sketch faces into a tool solid (added to / cut from ``target`` by the caller).

    - ``BLIND``: ``distance_mm`` along the plane normal (``REVERSE``: against it; ``SYMMETRIC``: half each way).
    - ``THROUGH_ALL``: through all of ``target``, ending exactly at its far extent (``SYMMETRIC`` = both ways;
      ``distance_mm`` ignored).
      Raises ``FeatureError`` when ``target`` is None.
    - ``UP_TO_FACE``: from the sketch plane up to ``up_to_plane`` (the extrusion is trimmed by that plane, so it
      reaches the face's plane even past the face's edges); the side is the one the plane lies on.
      ``SYMMETRIC`` is refused; a plane coincident with the sketch plane, parallel to the extrude direction,
      through the profile, or never reached raises ``FeatureError``; a parallel plane at a distance is an exact
      blind extrude to it.
    - ``TO_POINT``: a pyramid or a cone; ``distance_mm`` is the straight height of the tip over the centroid of the
      profile, which must be made of straight lines or be a circle. ``SYMMETRIC`` is refused, the draft is not used.
    - ``draft_deg``: taper of the side walls; positive narrows the profile away from the sketch plane, negative
      widens it (holes in the profile go the opposite way). 0 = straight walls.
      Works with every extent and direction (symmetric: each half tapers away from the sketch plane);
      |draft| must be below 89 deg, and a draft that collapses the profile within the depth raises
      ``FeatureError`` (the depth is where the tool must reach: the body's far side for Through All, the up-to
      plane for Up To Face; the small trim margin past an inclined up-to plane has straight walls and does not
      count).
    """
    if not faces:
        raise FeatureError("the sketch has no closed profile to extrude")
    if not math.isfinite(draft_deg) or abs(draft_deg) >= MAX_DRAFT_DEG:
        raise FeatureError(f"the draft angle must be between -{MAX_DRAFT_DEG:g} and {MAX_DRAFT_DEG:g} degrees")

    if extent == ExtrudeExtent.BLIND:
        if not math.isfinite(distance_mm) or distance_mm <= 0.0:
            raise FeatureError(f"the extrude distance must be greater than zero (got {distance_mm:g} mm)")
        if abs(draft_deg) <= 1e-9:
            return extrude_faces(faces, plane, distance_mm, direction)
        if direction == ExtrudeDirection.NORMAL:
            return _span(faces, plane, 0.0, distance_mm, draft_deg)
        if direction == ExtrudeDirection.REVERSE:
            return _span(faces, plane, distance_mm, 0.0, draft_deg)
        half = 0.5 * distance_mm
        return _span(faces, plane, half, half, draft_deg)

    if extent == ExtrudeExtent.THROUGH_ALL:
        d_neg, d_pos = _through_all_span(plane, direction, target)
        return _span(faces, plane, d_neg, d_pos, draft_deg)

    if extent == ExtrudeExtent.UP_TO_FACE:
        if up_to_plane is None:
            raise FeatureError("Up To Face needs a face to extrude up to")
        if direction == ExtrudeDirection.SYMMETRIC:
            raise FeatureError("Up To Face cannot be symmetric (it goes to one face, on one side)")
        return _up_to_face(faces, plane, up_to_plane, draft_deg)

    if extent == ExtrudeExtent.TO_POINT:
        return _to_point(faces, plane, distance_mm, direction)

    raise FeatureError(f"unknown extrude extent {extent!r}")


def _axis_3d(
    plane: SketchPlane, axis_origin_2d: tuple[float, float], axis_dir_2d: tuple[float, float]
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    ux, uy = float(axis_dir_2d[0]), float(axis_dir_2d[1])
    mag2d = math.hypot(ux, uy)
    if not math.isfinite(mag2d):
        raise FeatureError("the revolve axis direction is not a valid number")
    if mag2d < 1e-9:
        raise FeatureError("the revolve axis has no direction (its two points coincide)")
    ux, uy = ux / mag2d, uy / mag2d
    xd, yd = plane.x_dir, plane.y_dir
    a = (ux * xd[0] + uy * yd[0], ux * xd[1] + uy * yd[1], ux * xd[2] + uy * yd[2])
    origin = plane.to_3d_tuple(float(axis_origin_2d[0]), float(axis_origin_2d[1]))
    return origin, a


def revolve_profile(
    faces: list[TopoDS_Face],
    plane: SketchPlane,
    axis_origin_2d: tuple[float, float],
    axis_dir_2d: tuple[float, float],
    angle_deg: float,
    direction: ExtrudeDirection = ExtrudeDirection.NORMAL,
) -> TopoDS_Shape:
    """Revolve sketch faces around a 2D axis on ``plane``.

    ``NORMAL``: +``angle_deg`` (right-hand rule about the axis direction); ``REVERSE``: the other way;
    ``SYMMETRIC``: half each way. A profile that crosses the axis raises ``FeatureError``.
    ``angle_deg`` must be in (0, 360]; 360 is a full revolve whatever the direction. Each face is checked on
    its own: a face with material on both sides of the axis line is refused, a face touching the axis is fine.
    """
    if not faces:
        raise FeatureError("the sketch has no closed profile to revolve")
    if not math.isfinite(angle_deg) or angle_deg <= 1e-6 or angle_deg > 360.0 + 1e-9:
        raise FeatureError(f"the revolve angle must be greater than 0 and at most 360 degrees (got {angle_deg:g})")
    origin, axis = _axis_3d(plane, axis_origin_2d, axis_dir_2d)
    n = plane.normal
    # In-plane perpendicular to the axis: the profile must stay on one side of it.
    perp = (
        axis[1] * n[2] - axis[2] * n[1],
        axis[2] * n[0] - axis[0] * n[2],
        axis[0] * n[1] - axis[1] * n[0],
    )
    near_axis = False
    for face in faces:
        g_min, g_max = _linear_range(face, origin, perp)
        if g_min < -_AXIS_TOL_MM and g_max > _AXIS_TOL_MM:
            raise FeatureError("the profile crosses the revolve axis")
        near_axis = near_axis or min(abs(g_min), abs(g_max)) <= _TOL_MM
    try:
        return _revolve_directed(faces, plane, axis_origin_2d, axis_dir_2d, angle_deg, direction, origin, axis)
    except RuntimeError as exc:
        if near_axis:
            # The profile touches the axis within tolerance: the kernel sees a (tiny) crossing.
            raise FeatureError("the profile crosses the revolve axis") from exc
        raise


def _revolve_directed(
    faces: list[TopoDS_Face],
    plane: SketchPlane,
    axis_origin_2d: tuple[float, float],
    axis_dir_2d: tuple[float, float],
    angle_deg: float,
    direction: ExtrudeDirection,
    origin: tuple[float, float, float],
    axis: tuple[float, float, float],
) -> TopoDS_Shape:
    full = angle_deg >= 360.0 - 1e-9
    if full or direction == ExtrudeDirection.NORMAL:
        return revolve_faces(faces, plane, axis_origin_2d, axis_dir_2d, 360.0 if full else angle_deg)
    if direction == ExtrudeDirection.REVERSE:
        return revolve_faces(faces, plane, axis_origin_2d, (-axis_dir_2d[0], -axis_dir_2d[1]), angle_deg)
    # SYMMETRIC: turn the profile back by half the angle, then revolve the whole angle forwards.
    trsf = gp_Trsf()
    trsf.SetRotation(gp_Ax1(gp_Pnt(*origin), gp_Dir(*axis)), -0.5 * math.radians(angle_deg))
    rotated = [TopoDS.Face_s(BRepBuilderAPI_Transform(f, trsf, True).Shape()) for f in faces]
    # revolve_faces maps the 2D axis through ``plane``; the axis itself is unchanged by the rotation.
    return revolve_faces(rotated, plane, axis_origin_2d, axis_dir_2d, angle_deg)

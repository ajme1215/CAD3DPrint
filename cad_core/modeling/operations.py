"""Pure OpenCascade (OCP) B-Rep solid modeling and topological inspection operations."""

from __future__ import annotations

import hashlib
import logging
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_Transform
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.GeomAbs import (
    GeomAbs_BSplineCurve,
    GeomAbs_BSplineSurface,
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Ellipse,
    GeomAbs_Line,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Edge, TopoDS_Face, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from cad_core.modeling import kernel_helper
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.features import EdgeSelector, ExtrudeDirection
from cad_core.modeling.planes import SketchPlane, outward_normal
from cad_core.modeling.remember import Remembered


@dataclass(frozen=True, slots=True)
class ShapeMetrics:
    is_valid: bool
    volume_mm3: float
    surface_area_mm2: float
    bbox_min_mm: tuple[float, float, float]
    bbox_max_mm: tuple[float, float, float]
    face_count: int
    edge_count: int


@dataclass(frozen=True, slots=True)
class FaceInfo:
    face_index: int
    surface_type: str
    area_mm2: float
    centroid_mm: tuple[float, float, float]
    normal: tuple[float, float, float] | None = None
    radius_mm: float | None = None


@dataclass(frozen=True, slots=True)
class EdgeInfo:
    edge_index: int
    curve_type: str
    length_mm: float
    start_mm: tuple[float, float, float]
    end_mm: tuple[float, float, float]
    radius_mm: float | None = None


def _combine_shapes(shapes: list[TopoDS_Shape]) -> TopoDS_Shape:
    if not shapes:
        raise ValueError("No shapes to combine")
    result = shapes[0]
    for nxt in shapes[1:]:
        result = boolean_fuse(result, nxt)
    return result


def extrude_faces(
    faces: list[TopoDS_Face],
    plane: SketchPlane,
    distance_mm: float,
    direction: ExtrudeDirection = ExtrudeDirection.NORMAL,
) -> TopoDS_Shape:
    """Extrude planar TopoDS_Faces along the SketchPlane normal."""
    if distance_mm <= 0:
        raise ValueError(f"Extrude distance must be positive, got {distance_mm}")
    if not faces:
        raise ValueError("Cannot extrude empty face list")

    nx, ny, nz = plane.normal
    solids: list[TopoDS_Shape] = []

    for face in faces:
        base_face: TopoDS_Shape = face
        vec_scale = distance_mm
        if direction == ExtrudeDirection.REVERSE:
            vec_scale = -distance_mm
        elif direction == ExtrudeDirection.SYMMETRIC:
            trsf = gp_Trsf()
            trsf.SetTranslation(gp_Vec(-0.5 * distance_mm * nx, -0.5 * distance_mm * ny, -0.5 * distance_mm * nz))
            base_face = BRepBuilderAPI_Transform(face, trsf, True).Shape()

        prism = BRepPrimAPI_MakePrism(
            base_face,
            gp_Vec(vec_scale * nx, vec_scale * ny, vec_scale * nz),
            False,
            True,
        )
        prism.Build()
        if not prism.IsDone():
            raise RuntimeError("OpenCascade BRepPrimAPI_MakePrism failed")
        solids.append(prism.Shape())

    return _combine_shapes(solids)


def revolve_faces(
    faces: list[TopoDS_Face],
    plane: SketchPlane,
    axis_origin_2d: tuple[float, float],
    axis_dir_2d: tuple[float, float],
    angle_deg: float,
) -> TopoDS_Shape:
    """Revolve planar TopoDS_Faces around a 2D axis defined on SketchPlane."""
    if abs(angle_deg) <= 1e-6:
        raise ValueError(f"Revolve angle must be non-zero, got {angle_deg}")
    if not faces:
        raise ValueError("Cannot revolve empty face list")

    p0 = plane.to_3d(axis_origin_2d[0], axis_origin_2d[1])
    yd = plane.y_dir
    ax_dir_3d = (
        axis_dir_2d[0] * plane.x_dir[0] + axis_dir_2d[1] * yd[0],
        axis_dir_2d[0] * plane.x_dir[1] + axis_dir_2d[1] * yd[1],
        axis_dir_2d[0] * plane.x_dir[2] + axis_dir_2d[1] * yd[2],
    )
    mag = math.sqrt(ax_dir_3d[0] ** 2 + ax_dir_3d[1] ** 2 + ax_dir_3d[2] ** 2)
    if mag < 1e-9:
        raise ValueError(f"Invalid revolve axis direction: {axis_dir_2d!r}")
    ax1 = gp_Ax1(p0, gp_Dir(ax_dir_3d[0] / mag, ax_dir_3d[1] / mag, ax_dir_3d[2] / mag))
    angle_rad = math.radians(angle_deg)

    solids: list[TopoDS_Shape] = []
    for face in faces:
        revol = BRepPrimAPI_MakeRevol(face, ax1, angle_rad, False)
        revol.Build()
        if not revol.IsDone():
            raise RuntimeError("OpenCascade BRepPrimAPI_MakeRevol failed")
        solids.append(revol.Shape())
    return _combine_shapes(solids)


def _run_boolean(algo: BRepAlgoAPI_Fuse | BRepAlgoAPI_Cut | BRepAlgoAPI_Common, op_name: str) -> TopoDS_Shape:
    algo.SetFuzzyValue(1e-5)
    algo.Build()
    if not algo.IsDone():
        raise RuntimeError(f"OpenCascade boolean {op_name} failed")
    shape = algo.Shape()
    if shape.IsNull():
        raise RuntimeError(f"OpenCascade boolean {op_name} returned null shape")
    unifier = ShapeUpgrade_UnifySameDomain(shape, True, True, True)
    unifier.Build()
    unified = unifier.Shape()
    if not unified.IsNull():
        shape = unified
    BRepLib.SameParameter_s(shape, 1e-5)
    return shape


def boolean_fuse(target: TopoDS_Shape, tool: TopoDS_Shape) -> TopoDS_Shape:
    return _run_boolean(BRepAlgoAPI_Fuse(target, tool), "Fuse")


def boolean_cut(target: TopoDS_Shape, tool: TopoDS_Shape) -> TopoDS_Shape:
    return _run_boolean(BRepAlgoAPI_Cut(target, tool), "Cut")


def boolean_common(target: TopoDS_Shape, tool: TopoDS_Shape) -> TopoDS_Shape:
    return _run_boolean(BRepAlgoAPI_Common(target, tool), "Common")


def get_indexed_edges(shape: TopoDS_Shape) -> list[TopoDS_Edge]:
    emap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, emap)
    return [TopoDS.Edge_s(emap.FindKey(i)) for i in range(1, emap.Extent() + 1)]


def _parts(shape: TopoDS_Shape, kind) -> list[TopoDS_Shape]:
    """The pieces of one kind (``TopAbs_SOLID`` ...); one shared by two others is listed twice."""
    out, exp = [], TopExp_Explorer(shape, kind)
    while exp.More():
        out.append(exp.Current())
        exp.Next()
    return out


def _compound(shapes: Sequence[TopoDS_Shape]) -> TopoDS_Shape:
    comp, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(comp)
    for s in shapes:
        builder.Add(comp, s)
    return comp


#: Faces computed point by point (threads) make the kernel's measuring slow. From this many on, it stops at an accuracy that
#: changes the result by a few millionths and takes a quarter of the time
_MANY_COMPUTED = 20
_QUICK_ACCURACY = 1e-3


def _has_thread(shape: TopoDS_Shape) -> bool:
    computed = (BRepAdaptor_Surface(f, False).GetType() == GeomAbs_BSplineSurface for f in get_indexed_faces(shape))
    return sum(computed) >= _MANY_COMPUTED


def _measured(measure: Callable[..., Any], shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    if _has_thread(shape):
        measure(shape, props, _QUICK_ACCURACY)
    else:
        measure(shape, props)
    return abs(float(props.Mass()))


def _volume(shape: TopoDS_Shape) -> float:
    return _measured(BRepGProp.VolumeProperties_s, shape)


def _area(shape: TopoDS_Shape) -> float:
    return _measured(BRepGProp.SurfaceProperties_s, shape)


def touching_edges(shape: TopoDS_Shape) -> int:
    """How many edges have more than two faces: there the part only touches itself, and no slicer takes it."""
    faces = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, faces)
    return sum(1 for i in range(1, faces.Extent() + 1) if faces.FindFromIndex(i).Extent() > 2)


def get_indexed_faces(shape: TopoDS_Shape) -> list[TopoDS_Face]:
    fmap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
    return [TopoDS.Face_s(fmap.FindKey(i)) for i in range(1, fmap.Extent() + 1)]


def select_edges(
    shape: TopoDS_Shape,
    selector: EdgeSelector,
    explicit_indices: list[int] | None = None,
    z_mm: float | None = None,
    tol: float = 0.05,
) -> list[TopoDS_Edge]:
    """Deterministically select B-Rep edges using an explicit index list or geometric predicate."""
    edges = get_indexed_edges(shape)
    if not edges:
        return []

    if selector == EdgeSelector.EXPLICIT:
        idx_list = explicit_indices or []
        return [edges[i] for i in idx_list if 0 <= i < len(edges)]

    # Build edge -> incident faces map so seam edges (1 unique face) are excluded
    ef_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef_map)

    def _is_feature_edge(edge: TopoDS_Edge) -> bool:
        if not ef_map.Contains(edge):
            return False
        faces_list = ef_map.FindFromKey(edge)
        if faces_list.Extent() != 2:  # more: two bodies that touch along a line
            return False
        first_face = TopoDS.Face_s(faces_list.First())
        return not BRep_Tool.IsClosed_s(edge, first_face)

    if selector == EdgeSelector.ALL_EDGES:
        return [e for e in edges if _is_feature_edge(e)]

    bbox = Bnd_Box()
    BRepBndLib.Add_s(shape, bbox)
    xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()

    selected: list[TopoDS_Edge] = []
    for edge in edges:
        if not _is_feature_edge(edge):
            continue
        adaptor = BRepAdaptor_Curve(edge)
        u0 = adaptor.FirstParameter()
        u1 = adaptor.LastParameter()
        p0 = adaptor.Value(u0)
        pm = adaptor.Value(0.5 * (u0 + u1))
        p1 = adaptor.Value(u1)

        if selector == EdgeSelector.VERTICAL_EDGES:
            dx = abs(p1.X() - p0.X())
            dy = abs(p1.Y() - p0.Y())
            dz = abs(p1.Z() - p0.Z())
            if adaptor.GetType() == GeomAbs_Line and dz > 1e-3 and math.hypot(dx, dy) < 1e-3:
                selected.append(edge)
        elif selector == EdgeSelector.TOP_EDGES:
            if abs(p0.Z() - zmax) <= tol and abs(pm.Z() - zmax) <= tol and abs(p1.Z() - zmax) <= tol:
                selected.append(edge)
        elif selector == EdgeSelector.BOTTOM_EDGES:
            if abs(p0.Z() - zmin) <= tol and abs(pm.Z() - zmin) <= tol and abs(p1.Z() - zmin) <= tol:
                selected.append(edge)
        elif selector == EdgeSelector.BY_Z_PLANE:
            target_z = 0.0 if z_mm is None else z_mm
            if (
                abs(p0.Z() - target_z) <= tol
                and abs(pm.Z() - target_z) <= tol
                and abs(p1.Z() - target_z) <= tol
            ):
                selected.append(edge)

    return selected


#: When a fillet / chamfer on several edges fails, each edge is tried alone to say which ones cannot be done (only up
#: to this many edges: every try is a full fillet / chamfer, and a failing preview pays for them; past it, and for a
#: single edge, the message stays general)
BLEND_DIAGNOSE_MAX_EDGES = 12
#: A fillet exactly as big as the material crashes the kernel or is refused (a full round): then this little less is tried
_FILLET_LESS_MM = 1e-6
_BLENDS_REMEMBERED = 32
_log = logging.getLogger("cad3dprint.kernel")


def _try_blend(
    make: type[BRepFilletAPI_MakeFillet] | type[BRepFilletAPI_MakeChamfer],
    shape: TopoDS_Shape,
    edges: Sequence[TopoDS_Edge],
    size_mm: float,
) -> TopoDS_Shape | None:
    """One ``BRepFilletAPI_Make*`` on all ``edges`` (tangent chains propagate); None when OpenCascade fails: not done,
    an exception, a null or an invalid (``BRepCheck_Analyzer``) result."""
    try:
        mk = make(shape)
        for edge in edges:
            mk.Add(size_mm, edge)
        mk.Build()
        if not mk.IsDone():
            return None
        res = mk.Shape()
        if res is None or res.IsNull() or not BRepCheck_Analyzer(res).IsValid():
            return None
        return res
    except Exception:  # kernel failure: diagnosed by the caller
        return None


_blended: OrderedDict[tuple, TopoDS_Shape | None] = OrderedDict()


def _safe_blend(
    make: type[BRepFilletAPI_MakeFillet] | type[BRepFilletAPI_MakeChamfer],
    shape: TopoDS_Shape,
    edges: Sequence[TopoDS_Edge],
    size_mm: float,
) -> TopoDS_Shape | None:
    """``_try_blend`` where a crash of the kernel does no harm, worked out once for the same body, edges and size."""
    body = kernel_helper.as_text(shape)
    emap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, emap)
    picked = tuple(emap.FindIndex(e) - 1 for e in edges)
    if min(picked) < 0:  # not an edge of this body
        return None
    fillet = make is BRepFilletAPI_MakeFillet
    key = (hashlib.sha256(body).hexdigest(), fillet, picked, float(size_mm))
    if key not in _blended:
        _blended[key] = None
        for size in (size_mm, size_mm - _FILLET_LESS_MM) if fillet else (size_mm,):
            try:
                _blended[key] = kernel_helper.ask("blend", body, picked, size, fillet=fillet)
            except kernel_helper.HelperCrashed:
                pass
            except kernel_helper.NoHelper as exc:
                _log.warning("Fillet / chamfer without a helper process: %s", exc)
                _blended[key] = _try_blend(make, shape, edges, size)
            if _blended[key] is not None:
                break
        if len(_blended) > _BLENDS_REMEMBERED:
            _blended.popitem(last=False)
    _blended.move_to_end(key)
    result = _blended[key]
    # a copy: whoever gets it may put a display mesh on it, which must not come back with the next one
    return None if result is None else BRepBuilderAPI_Copy(result, True, False).Shape()


def _blend_failure(
    make: type[BRepFilletAPI_MakeFillet] | type[BRepFilletAPI_MakeChamfer],
    shape: TopoDS_Shape,
    edges: Sequence[TopoDS_Edge],
    size_mm: float,
    edge_labels: Sequence[str] | None,
) -> FeatureError:
    """A plain-words error for a fillet / chamfer that failed. With 2 .. ``BLEND_DIAGNOSE_MAX_EDGES`` edges each edge
    is tried alone to say which ones cannot be done (named with ``edge_labels`` when given, parallel to ``edges``).
    The size is the usual cause but not the only one (e.g. an edge between two smoothly joined faces), so the
    message says the edge could not be done at that size and suggests a smaller one."""
    fillet = make is BRepFilletAPI_MakeFillet
    what = "radius" if fillet else "distance"
    verb = "round" if fillet else "chamfer"
    size = f"{what} {size_mm:g} mm"
    n = len(edges)
    if n == 1:
        name = f" ({edge_labels[0]})" if edge_labels is not None and len(edge_labels) == 1 else ""
        return FeatureError(f"Could not {verb} this edge{name} at {size} (try a smaller {what})")
    if n > BLEND_DIAGNOSE_MAX_EDGES:
        return FeatureError(f"Could not {verb} the {n} edges at {size} (try a smaller {what} or fewer edges)")
    bad = [i for i, edge in enumerate(edges) if _safe_blend(make, shape, [edge], size_mm) is None]
    names = ""
    if bad and edge_labels is not None and len(edge_labels) == n:
        names = ": " + "; ".join(str(edge_labels[i]) for i in bad)
    if len(bad) == n:
        return FeatureError(f"Could not {verb} any of the {n} edges at {size}{names} (try a smaller {what})")
    if bad:
        return FeatureError(
            f"Could not {verb} {len(bad)} of the {n} edges at {size}{names} (try a smaller {what} or fewer edges)"
        )
    return FeatureError(
        f"Could not {verb} the {n} edges together at {size}, although each works alone (where they meet the shape "
        f"is too tight: try a smaller {what} or fewer edges)"
    )


def apply_fillet(
    shape: TopoDS_Shape,
    edges: list[TopoDS_Edge],
    radius_mm: float,
    edge_labels: Sequence[str] | None = None,
) -> TopoDS_Shape:
    """Round ``edges`` of ``shape`` with one ``BRepFilletAPI_MakeFillet`` (tangent chains propagate).

    Raises ``FeatureError`` (plain words) for a radius <= 0, no edges, or when OpenCascade cannot make a valid
    result; then (2 .. ``BLEND_DIAGNOSE_MAX_EDGES`` edges) each edge is tried alone to say which ones cannot be
    rounded (named with ``edge_labels``, parallel to ``edges``, when given).
    """
    if radius_mm <= 0:
        raise FeatureError(f"Fillet radius must be positive, got {radius_mm}")
    if not edges:
        raise FeatureError("No edges selected for fillet")
    res = _safe_blend(BRepFilletAPI_MakeFillet, shape, edges, radius_mm)
    if res is None:
        raise _blend_failure(BRepFilletAPI_MakeFillet, shape, edges, radius_mm, edge_labels)
    return res


def apply_chamfer(
    shape: TopoDS_Shape,
    edges: list[TopoDS_Edge],
    distance_mm: float,
    edge_labels: Sequence[str] | None = None,
) -> TopoDS_Shape:
    """Chamfer ``edges`` of ``shape`` (equal distance) with one ``BRepFilletAPI_MakeChamfer``.

    Raises ``FeatureError`` (plain words) for a distance <= 0, no edges, or when OpenCascade cannot make a valid
    result (see ``apply_fillet``).
    """
    if distance_mm <= 0:
        raise FeatureError(f"Chamfer distance must be positive, got {distance_mm}")
    if not edges:
        raise FeatureError("No edges selected for chamfer")
    res = _safe_blend(BRepFilletAPI_MakeChamfer, shape, edges, distance_mm)
    if res is None:
        raise _blend_failure(BRepFilletAPI_MakeChamfer, shape, edges, distance_mm, edge_labels)
    return res


def add_exact_box(shape: TopoDS_Shape, box: Bnd_Box, use_tolerance: bool) -> None:
    """``AddOptimal`` of the kernel, without the seconds it takes for a thread: a computed face that does not stick out, even by
    the quick box that is always large enough, is skipped."""
    faces = get_indexed_faces(shape)
    computed = [f for f in faces if BRepAdaptor_Surface(f, False).GetType() == GeomAbs_BSplineSurface]
    if len(computed) < 20 or len(computed) == len(faces):
        BRepBndLib.AddOptimal_s(shape, box, False, use_tolerance)
        return
    skipped = {id(f) for f in computed}
    BRepBndLib.AddOptimal_s(_compound([f for f in faces if id(f) not in skipped]), box, False, use_tolerance)
    outside = []
    for face in computed:
        quick = Bnd_Box()
        BRepBndLib.Add_s(face, quick, False)
        outside.append((quick, face))
    # the ones that stick out farthest first: they make most of the others unnecessary
    outside.sort(key=lambda pair: -_sticks_out(pair[0], box))
    for quick, face in outside:
        if _sticks_out(quick, box) > 0.0:
            BRepBndLib.AddOptimal_s(face, box, False, use_tolerance)


def exact_box(shape: TopoDS_Shape) -> np.ndarray:
    """(lowest corner, highest corner) in mm."""
    box = Bnd_Box()
    add_exact_box(shape, box, False)
    return np.array(box.Get()).reshape(2, 3)


def _sticks_out(inner: Bnd_Box, outer: Bnd_Box) -> float:
    a, b = inner.Get(), outer.Get()
    return max([b[i] - a[i] for i in range(3)] + [a[i] - b[i] for i in range(3, 6)])


_MEASURED: Remembered[ShapeMetrics] = Remembered()


def analyze_shape(shape: TopoDS_Shape) -> ShapeMetrics:
    """Volume, area and outer size. A part with a thread takes a second or more, so it is measured once."""
    return _MEASURED.get(shape, None, lambda: _analyze(shape)) if _has_thread(shape) else _analyze(shape)


def _analyze(shape: TopoDS_Shape) -> ShapeMetrics:
    checker = BRepCheck_Analyzer(shape)
    is_valid = bool(checker.IsValid())

    vol = _volume(shape)

    area = _area(shape)

    quick, exact = Bnd_Box(), Bnd_Box()
    BRepBndLib.Add_s(shape, quick)
    add_exact_box(shape, exact, True)
    # the quick box can be millimeters too large around fillets and cones; else it stays as it always was
    off = max(abs(a - b) for a, b in zip(quick.Get(), exact.Get()))
    xmin, ymin, zmin, xmax, ymax, zmax = (exact if off > 1e-3 else quick).Get()

    faces = get_indexed_faces(shape)
    edges = get_indexed_edges(shape)
    return ShapeMetrics(
        is_valid=is_valid,
        volume_mm3=vol,
        surface_area_mm2=area,
        bbox_min_mm=(float(xmin), float(ymin), float(zmin)),
        bbox_max_mm=(float(xmax), float(ymax), float(zmax)),
        face_count=len(faces),
        edge_count=len(edges),
    )


def inspect_face(shape: TopoDS_Shape, face_index: int) -> FaceInfo:
    faces = get_indexed_faces(shape)
    if face_index < 0 or face_index >= len(faces):
        raise IndexError(f"Face index {face_index} out of range (0..{len(faces) - 1})")
    face = faces[face_index]
    adaptor = BRepAdaptor_Surface(face, True)
    stype = adaptor.GetType()

    sprops = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, sprops)
    area = float(sprops.Mass())
    c_pnt = sprops.CentreOfMass()
    centroid = (float(c_pnt.X()), float(c_pnt.Y()), float(c_pnt.Z()))

    normal: tuple[float, float, float] | None = None
    radius: float | None = None
    type_name = "Other"

    if stype == GeomAbs_Plane:
        type_name = "Plane"
        normal = outward_normal(face)
    elif stype == GeomAbs_Cylinder:
        type_name = "Cylinder"
        cyl = adaptor.Cylinder()
        radius = float(cyl.Radius())
        d = cyl.Axis().Direction()
        normal = (float(d.X()), float(d.Y()), float(d.Z()))
    elif stype == GeomAbs_Cone:
        type_name = "Cone"
    elif stype == GeomAbs_Sphere:
        type_name = "Sphere"
        radius = float(adaptor.Sphere().Radius())
    elif stype == GeomAbs_Torus:
        type_name = "Torus"
        radius = float(adaptor.Torus().MinorRadius())
    elif stype == GeomAbs_BSplineSurface:
        type_name = "BSplineSurface"

    return FaceInfo(
        face_index=face_index,
        surface_type=type_name,
        area_mm2=area,
        centroid_mm=centroid,
        normal=normal,
        radius_mm=radius,
    )


def inspect_edge(shape: TopoDS_Shape, edge_index: int) -> EdgeInfo:
    edges = get_indexed_edges(shape)
    if edge_index < 0 or edge_index >= len(edges):
        raise IndexError(f"Edge index {edge_index} out of range (0..{len(edges) - 1})")
    edge = edges[edge_index]
    adaptor = BRepAdaptor_Curve(edge)
    ctype = adaptor.GetType()

    u0 = adaptor.FirstParameter()
    u1 = adaptor.LastParameter()
    p0 = adaptor.Value(u0)
    p1 = adaptor.Value(u1)
    length_mm = float(GCPnts_AbscissaPoint.Length_s(adaptor))

    radius: float | None = None
    type_name = "Other"
    if ctype == GeomAbs_Line:
        type_name = "Line"
    elif ctype == GeomAbs_Circle:
        type_name = "Circle/Arc"
        radius = float(adaptor.Circle().Radius())
    elif ctype == GeomAbs_Ellipse:
        type_name = "Ellipse"
    elif ctype == GeomAbs_BSplineCurve:
        type_name = "BSpline"

    return EdgeInfo(
        edge_index=edge_index,
        curve_type=type_name,
        length_mm=length_mm,
        start_mm=(float(p0.X()), float(p0.Y()), float(p0.Z())),
        end_mm=(float(p1.X()), float(p1.Y()), float(p1.Z())),
        radius_mm=radius,
    )

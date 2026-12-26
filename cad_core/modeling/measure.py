"""Exact measurements between picked edges / faces of the model (stage 2: Measure)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane, GeomAbs_Sphere
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopoDS import TopoDS, TopoDS_Shape

from cad_core.modeling.errors import FeatureError
from cad_core.units import DocumentUnits

Vec3 = tuple[float, float, float]

#: Directions count as parallel within this angle (degrees)
PARALLEL_TOL_DEG = 1e-4
#: The closest distance is only listed next to another distance when it differs by more than this (mm)
SAME_DISTANCE_MM = 1e-6


@dataclass(frozen=True, slots=True)
class MeasureRow:
    label: str
    kind: str  # "length" (mm) | "area" (mm^2) | "angle" (degrees)
    value: float

    def format(self, units: DocumentUnits) -> str:
        if self.kind == "area":
            return f"{self.value * units.area_scale():,.3f} {units.area_suffix()}"
        if self.kind == "angle":
            return f"{self.value:.2f} deg"
        return units.format_length(self.value)


@dataclass(frozen=True, slots=True)
class Measurement:
    """``rows``: the results, the main one first. ``line``: the two points the main distance is between, if any."""

    rows: tuple[MeasureRow, ...]
    line: tuple[Vec3, Vec3] | None = None

    def format(self, units: DocumentUnits) -> str:
        return ", ".join(f"{r.label} {r.format(units)}" for r in self.rows)


@dataclass(frozen=True, slots=True)
class _Geom:
    """What an edge / face is: ``kind`` "line" | "circle" | "plane" | "cylinder" | "other" with a point on it (the
    centre of a circle, a point on a cylinder's axis) and its direction (a normal for a plane / circle)."""

    kind: str
    point: np.ndarray
    direction: np.ndarray


def _a(v) -> np.ndarray:
    return np.array([v.X(), v.Y(), v.Z()], dtype=np.float64)


def _t(v: np.ndarray) -> Vec3:
    return (float(v[0]), float(v[1]), float(v[2]))


def _is_edge(shape: TopoDS_Shape) -> bool:
    return shape.ShapeType() == TopAbs_EDGE


def _geom(shape: TopoDS_Shape) -> _Geom:
    zero = np.zeros(3)
    if _is_edge(shape):
        curve = BRepAdaptor_Curve(TopoDS.Edge_s(shape))
        if curve.GetType() == GeomAbs_Line:
            pos = curve.Line().Position()
            return _Geom("line", _a(pos.Location()), _a(pos.Direction()))
        if curve.GetType() == GeomAbs_Circle:
            pos = curve.Circle().Position()
            return _Geom("circle", _a(pos.Location()), _a(pos.Direction()))
        return _Geom("other", zero, zero)
    surf = BRepAdaptor_Surface(TopoDS.Face_s(shape), True)
    if surf.GetType() == GeomAbs_Plane:
        pos = surf.Plane().Position()
        return _Geom("plane", _a(pos.Location()), _a(pos.Direction()))
    if surf.GetType() == GeomAbs_Cylinder:
        pos = surf.Cylinder().Position()
        return _Geom("cylinder", _a(pos.Location()), _a(pos.Direction()))
    return _Geom("other", zero, zero)


def _single(shape: TopoDS_Shape) -> Measurement:
    if _is_edge(shape):
        curve = BRepAdaptor_Curve(TopoDS.Edge_s(shape))
        length = float(GCPnts_AbscissaPoint.Length_s(curve))
        if curve.GetType() == GeomAbs_Circle:
            radius = float(curve.Circle().Radius())
            if abs(curve.LastParameter() - curve.FirstParameter()) >= 2.0 * math.pi - 1e-9:
                return Measurement((MeasureRow("Diameter", "length", 2.0 * radius),
                                    MeasureRow("Circumference", "length", length)))
            return Measurement((MeasureRow("Radius", "length", radius), MeasureRow("Arc length", "length", length)))
        return Measurement((MeasureRow("Length", "length", length),))
    face = TopoDS.Face_s(shape)
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    area = MeasureRow("Area", "area", abs(float(props.Mass())))
    surf = BRepAdaptor_Surface(face, True)
    if surf.GetType() == GeomAbs_Cylinder:
        return Measurement((MeasureRow("Diameter", "length", 2.0 * float(surf.Cylinder().Radius())), area))
    if surf.GetType() == GeomAbs_Sphere:
        return Measurement((MeasureRow("Diameter", "length", 2.0 * float(surf.Sphere().Radius())), area))
    return Measurement((area,))


def _to_axis(point: np.ndarray, g: _Geom) -> tuple[float, np.ndarray]:
    """(distance, foot point) of ``point`` to the endless line of ``g``."""
    foot = g.point + float((point - g.point) @ g.direction) * g.direction
    return float(np.linalg.norm(point - foot)), foot


def _to_plane(point: np.ndarray, g: _Geom) -> tuple[float, np.ndarray]:
    d = float((point - g.point) @ g.direction)
    return abs(d), point - d * g.direction


def _pair(a: TopoDS_Shape, b: TopoDS_Shape) -> Measurement:
    dist = BRepExtrema_DistShapeShape(a, b)
    if not dist.IsDone() or dist.NbSolution() < 1:
        raise FeatureError("The distance between the two picks could not be measured")
    closest = float(dist.Value())
    line = (_t(_a(dist.PointOnShape1(1))), _t(_a(dist.PointOnShape2(1))))
    ga, gb = _geom(a), _geom(b)
    rows: list[MeasureRow] = []
    main: float | None = None
    angle: float | None = None
    flat = ("line", "plane")
    round_ = ("circle", "cylinder")

    if ga.kind in flat and gb.kind in flat:
        lean = math.degrees(math.acos(min(1.0, abs(float(ga.direction @ gb.direction)))))
        if ga.kind != gb.kind:  # a line against a plane: the angle to the plane, not to its normal
            lean = 90.0 - lean
        if lean > PARALLEL_TOL_DEG:
            angle = lean
        else:
            other, plane = (gb, ga) if ga.kind == "plane" else (ga, gb)
            main = (_to_plane(other.point, plane) if plane.kind == "plane" else _to_axis(ga.point, gb))[0]
            rows.append(MeasureRow("Distance", "length", main))
    elif ga.kind in round_ and gb.kind in round_:
        if ga.kind == "circle" and gb.kind == "circle":
            main, line = float(np.linalg.norm(ga.point - gb.point)), (_t(ga.point), _t(gb.point))
        else:
            lean = math.degrees(math.acos(min(1.0, abs(float(ga.direction @ gb.direction)))))
            if ga.kind == "circle" or gb.kind == "circle" or lean <= PARALLEL_TOL_DEG:
                centre, axis = (ga, gb) if ga.kind == "circle" else (gb, ga)
                main, foot = _to_axis(centre.point, axis)
                line = (_t(centre.point), _t(foot))
        if main is not None:
            rows.append(MeasureRow("Between centres", "length", main))
    elif {ga.kind, gb.kind} & set(round_) and {ga.kind, gb.kind} & set(flat):
        centre, other = (ga, gb) if ga.kind in round_ else (gb, ga)
        lean = abs(float(centre.direction @ other.direction))
        axis_ok = centre.kind == "circle" or (  # a cylinder's axis has one distance only when it runs along the other
            lean <= 1e-6 if other.kind == "plane" else lean >= 1.0 - 1e-12
        )
        if axis_ok:
            main, foot = (_to_plane if other.kind == "plane" else _to_axis)(centre.point, other)
            line = (_t(centre.point), _t(foot))
            rows.append(MeasureRow("From centre", "length", main))
    if angle is not None:
        rows.append(MeasureRow("Angle", "angle", angle))
        if 90.0 - angle > PARALLEL_TOL_DEG:  # a 120 degree bend is one of 60 degrees from the other side
            rows.append(MeasureRow("Angle on the other side", "angle", 180.0 - angle))
    if main is None or abs(main - closest) > SAME_DISTANCE_MM:
        rows.append(MeasureRow("Closest distance" if rows else "Distance", "length", closest))
    return Measurement(tuple(rows), line)


def measure(shapes: list[TopoDS_Shape]) -> Measurement:
    """Measure one edge / face (length, diameter, area) or two (distance, distance between centres, angle)."""
    if len(shapes) == 1:
        return _single(shapes[0])
    if len(shapes) == 2:
        return _pair(shapes[0], shapes[1])
    raise FeatureError("Measure needs one or two edges / faces")

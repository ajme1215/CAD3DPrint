"""Printable metric threads (``docs/PRINT_TOOLS_PLAN.md`` part 3).

A cut along a screw line is where the kernel fails, sometimes without saying so. So nothing is cut along one here: the threaded
stretch is computed as a body of its own that runs out into a plain circle at both ends. For a rod, that stretch of the rod is
taken out and the body put in its place. For a hole, the stretch is filled and the body cut out of it. The kernel only ever
meets flat faces, circles and plain cylinders. Every step is compared with the volume worked out by formula.

The room between a printed screw and a printed nut (``gap``) is the shortest distance between their surfaces, on every side of
the thread. Each part gives half of it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
    BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepLib import BRepLib
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCP.Geom import Geom_BSplineSurface
from OCP.GeomAbs import GeomAbs_BSplineSurface, GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Plane
from OCP.TColgp import TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SHELL, TopAbs_VERTEX
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCP.gp import gp_Ax2, gp_Ax3, gp_Circ, gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec
from scipy.interpolate import make_interp_spline

from cad_core.modeling.errors import FeatureError
from cad_core.modeling.hole_standards import all_presets
from cad_core.modeling.operations import (
    _area,
    _parts,
    _volume,
    analyze_shape,
    boolean_common,
    boolean_cut,
    boolean_fuse,
    get_indexed_faces,
    touching_edges,
)
from cad_core.modeling.placement import Placement, Places, Put, carry
from cad_core.modeling.planes import outward_normal
from cad_core.modeling.features import Feature, SketchFeature
from cad_core.modeling.remember import Remembered, fresh_copy
from cad_core.modeling.tool_features import RoundPick, ThreadFeature
from cad_core.sketch.entities import SketchCircle

#: Size -> (diameter over the crests of the screw, pitch) in mm: the ISO coarse series
THREADS: dict[str, tuple[float, float]] = {
    "M4": (4.0, 0.7), "M5": (5.0, 0.8), "M6": (6.0, 1.0), "M8": (8.0, 1.25), "M10": (10.0, 1.5), "M12": (12.0, 1.75),
    "M14": (14.0, 2.0), "M16": (16.0, 2.0), "M18": (18.0, 2.5), "M20": (20.0, 2.5), "M22": (22.0, 2.5), "M24": (24.0, 3.0),
    "M27": (27.0, 3.0), "M30": (30.0, 3.5),
}
MAX_GAP_MM = 1.0
MAX_TURNS = 120
#: Less of the thread than this share holding is worth a warning
LITTLE_HOLD = 0.3
#: What must be left of a hollow rod under its thread
MIN_WALL_MM = 0.4
#: A thinner wall around a threaded hole is worth a warning
THIN_WALL_MM = 0.8
_SAME_WALL_MM = 0.05
#: Points per turn of the computed surface for a radius of up to 6 mm: off by less than 0.0001 mm. A wider one needs more, or its
#: ends do not meet the circles they are joined to
_PER_TURN = 36
#: The narrowest flat of the thread form, as a share of the pitch: a sharp crest is cut off here
_FLAT = 0.04
_AXIS_MM = 1e-3
_TAN30, _COS30 = math.tan(math.radians(30.0)), math.cos(math.radians(30.0))


# ---- The form of a thread --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Form:
    """Half of the cut through a tooth: ``root`` and ``crest`` radius, and half the width of the tooth there. For a hole this is
    the body that is cut out, so the crest is the bottom of the thread in the wall."""

    pitch: float
    root: float
    crest: float
    root_half: float
    crest_half: float


def thread_form(size: str, gap_mm: float, inside: bool) -> Form:
    """The ISO form of ``size``, every surface moved by half the gap: a screw gets thinner, what is cut out of a nut thicker."""
    diameter, pitch = THREADS[size]
    radius, off = diameter / 2, gap_mm / 2 if inside else -gap_mm / 2
    depth = 5.0 / 16.0 * math.sqrt(3.0) * pitch

    def half(r: float) -> float:
        return pitch / 16 + (radius - r) * _TAN30 + off / _COS30

    def at(half_width: float) -> float:
        return radius - (half_width - pitch / 16 - off / _COS30) / _TAN30

    root, crest, flat = radius - depth + off, radius + off, _FLAT * pitch
    if half(crest) < flat:
        crest = at(flat)
    if pitch / 2 - half(root) < flat:
        root = at(pitch / 2 - flat)
    return Form(pitch, root, crest, half(root), half(crest))


def hold(size: str, gap_mm: float) -> float:
    """How much of the thread of a screw and a nut with this gap still lies behind each other, as a share of the full depth."""
    screw, nut = thread_form(size, gap_mm, False), thread_form(size, gap_mm, True)
    return (screw.crest - nut.root) / (5.0 / 16.0 * math.sqrt(3.0) * screw.pitch)


def _fade(form: Form, length: float) -> float:
    return min(form.pitch, length / 2)


def thread_volume(form: Form, length: float, inside: bool) -> float:
    """The volume of ``thread_body`` by formula. The radius goes in straight lines along the turn and along the run-out."""
    fade, rise = _fade(form, length), form.crest - form.root
    once = (form.root_half + form.crest_half) / form.pitch
    twice = 2 * (form.crest_half + (form.root_half - form.crest_half) / 3) / form.pitch
    start = form.root
    if inside:
        start, rise, once, twice = form.crest, -rise, 1 - once, 1 - 2 * once + twice
    return math.pi * (start**2 * length + 2 * start * rise * once * (length - fade) + rise**2 * twice * (length - 4 * fade / 3))


# ---- The threaded body ------------------------------------------------------------------------------------------


def _knots(all_knots: np.ndarray) -> tuple[TColStd_Array1OfReal, TColStd_Array1OfInteger]:
    values, counts = np.unique(all_knots, return_counts=True)
    knots, times = TColStd_Array1OfReal(1, len(values)), TColStd_Array1OfInteger(1, len(values))
    for i, (value, count) in enumerate(zip(values, counts), start=1):
        knots.SetValue(i, float(value))
        times.SetValue(i, int(count))
    return knots, times


def _surface(points: np.ndarray) -> Geom_BSplineSurface:
    """The smooth surface through a grid of points. The knots depend on the number of points only, so two strips with the same
    points along their border have exactly the same border: that is what closes the body."""
    rows, columns = points.shape[:2]
    along = make_interp_spline(np.linspace(0.0, 1.0, rows), points, 3, axis=0)
    across = make_interp_spline(np.linspace(0.0, 1.0, columns), np.swapaxes(along.c, 0, 1), 3, axis=0)
    poles = TColgp_Array2OfPnt(1, rows, 1, columns)
    for j, column in enumerate(across.c.tolist(), start=1):
        for i, xyz in enumerate(column, start=1):
            poles.SetValue(i, j, gp_Pnt(*xyz))
    (u, u_times), (v, v_times) = _knots(along.t), _knots(across.t)
    return Geom_BSplineSurface(poles, u, v, u_times, v_times, 3, 3)


def thread_body(form: Form, length: float, inside: bool) -> TopoDS_Shape:
    """A right-handed threaded rod along Z from 0 to ``length``. At both ends the thread runs out over one turn: down to the root
    (a rod, so a nut finds its way on), or out to the crest (``inside``: the mouth of a hole)."""
    fade, pitch = _fade(form, length), form.pitch
    middle = length - 2 * fade
    pieces = max(1, round(middle / pitch)) if middle > 1e-6 else 0
    stops = [0.0, fade, *(fade + middle * (i + 1) / pieces for i in range(pieces)), length]
    # the four strips of one turn: crest, flank, root, flank; how far up the tooth each border is
    borders = [-form.crest_half, form.crest_half, form.root_half, pitch - form.root_half, pitch - form.crest_half]
    turns, up = [b / pitch for b in borders], [1.0, 1.0, 0.0, 0.0, 1.0]
    per_turn = _PER_TURN * max(1.0, form.crest / 6.0) ** 0.25
    sewing = BRepBuilderAPI_Sewing(2e-4)
    for low, high in zip(stops, stops[1:]):
        rows = max(6, math.ceil(per_turn * (high - low) / pitch)) + 1
        z = np.linspace(low, high, rows)
        full = np.clip(np.minimum(z, length - z) / fade, 0.0, 1.0)[:, None]
        for k in range(4):
            columns = max(4, math.ceil(per_turn * (turns[k + 1] - turns[k]))) + 1
            tooth = np.linspace(up[k], up[k + 1], columns)
            if inside:
                radius = form.crest - (form.crest - form.root) * (1.0 - tooth) * full
            else:
                radius = form.root + (form.crest - form.root) * tooth * full
            angle = 2 * math.pi * (z[:, None] / pitch - np.linspace(turns[k], turns[k + 1], columns)[None, :])
            grid = np.stack([radius * np.cos(angle), radius * np.sin(angle), np.broadcast_to(z[:, None], radius.shape)], axis=2)
            sewing.Add(BRepBuilderAPI_MakeFace(_surface(grid), 1e-7).Face())
    for z_end in (0.0, length):
        circle = gp_Circ(gp_Ax2(gp_Pnt(0, 0, z_end), gp_Dir(0, 0, 1)), form.crest if inside else form.root)
        rim = BRepBuilderAPI_MakeWire()
        for k in range(4):
            first, last = (2 * math.pi * (z_end / pitch - turns[i]) for i in (k + 1, k))
            rim.Add(BRepBuilderAPI_MakeEdge(circle, first, last).Edge())
        sewing.Add(BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, z_end), gp_Dir(0, 0, 1)), rim.Wire()).Face())
    sewing.Perform()
    shells = _parts(sewing.SewedShape(), TopAbs_SHELL)
    if len(shells) != 1 or sewing.NbFreeEdges():
        raise FeatureError(_FAILED)
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(shells[0])).Solid()
    BRepLib.OrientClosedSolid_s(solid)
    return solid


_FAILED = "This thread could not be made on this part: try another length or gap"


# ---- The round face it goes on ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RoundFace:
    """A rod or a hole: its axis (``frame``: Z along it), where it starts and ends along the axis, its radius."""

    frame: gp_Ax2
    low: float
    high: float
    radius: float
    inside: bool


def _read_round(face: TopoDS_Face) -> RoundFace | None:
    surface = BRepAdaptor_Surface(face, True)
    if surface.GetType() != GeomAbs_Cylinder:
        return None
    cylinder = surface.Cylinder()
    pos = cylinder.Position()
    inside = pos.Direct() == (face.Orientation() == TopAbs_REVERSED)
    # both signs of a left-handed frame are taken care of: only the axis and its way are used
    frame = gp_Ax2(pos.Location(), pos.Direction())
    return RoundFace(frame, surface.FirstVParameter(), surface.LastVParameter(), cylinder.Radius(), inside)


def _along(frame: gp_Ax2, point: gp_Pnt) -> tuple[float, float]:
    """(how far along the axis, how far from it) of a point."""
    p, o, d = point, frame.Location(), frame.Direction()
    v = (p.X() - o.X(), p.Y() - o.Y(), p.Z() - o.Z())
    along = v[0] * d.X() + v[1] * d.Y() + v[2] * d.Z()
    return along, math.sqrt(max(0.0, sum(c * c for c in v) - along * along))


def _after(sketch_id: str, made_by: str, places: Places) -> Placement:
    """How what was made from a sketch was moved after it. The sketch itself may be on something that was moved before."""
    return places.get(sketch_id, Placement()).inverse().then(places.get(made_by, Placement()))


def _drawn(features: Iterable[Feature], places: Places) -> list[tuple[str | None, SketchFeature]]:
    """The sketches where the part shows them. One whose feature was moved after it is there with that feature (its id), and as it
    was drawn only if something else uses it too."""
    features, out = list(features), []
    for sketch in features:
        if not isinstance(sketch, SketchFeature):
            continue
        users = [f.id for f in features if getattr(f, "sketch_id", None) == sketch.id]
        if not users or any(fid not in places for fid in users):
            out.append((None, sketch))
        out += [(fid, replace(sketch, plane=_after(sketch.id, fid, places).plane(sketch.plane))) for fid in users if fid in places]
    return out


def round_pick(
    shape: TopoDS_Shape, index: int, features: Iterable[Feature] = (), places: Places | None = None, put: Put | None = None,
) -> RoundPick:
    """What to remember of a clicked rod or hole. ``FeatureError`` for any other face. ``features``: those the part is made
    of; a circle or point of their sketches on the axis is remembered too, so the thread moves along when it is moved.
    ``places``: what was moved; ``put``: where the body was moved to (``moved_parts.put_at``)."""
    found = _read_round(get_indexed_faces(shape)[index])
    if found is None:
        raise FeatureError("that face is not round: click the side of a rod or the wall of a hole")
    middle = found.frame.Location().Translated(_vec(found.frame, (found.low + found.high) / 2))
    d = found.frame.Direction()
    pick = RoundPick((middle.X(), middle.Y(), middle.Z()), (d.X(), d.Y(), d.Z()), found.radius, found.inside, put=put)
    link = _center_on_axis(pick, _drawn(features, places or {}))
    if link is not None:
        made_by, sketch, point_id = link
        origin, normal = _center(sketch, point_id)
        along = float((np.asarray(pick.point_mm) - origin) @ normal)
        pick = replace(pick, axis=tuple(normal.tolist()), sketch_id=sketch.id, point_id=point_id, along_mm=along, made_by=made_by)
    places = _places(shape, pick)
    at = next(i for i, (one, _face) in enumerate(places) if _same_round(one, found))
    return replace(pick, place=at, places=len(places))


def _center(sketch: SketchFeature, point_id: str) -> tuple[np.ndarray, np.ndarray]:
    """(where a point of a sketch is, the normal of the sketch)."""
    p = sketch.sketch.points[point_id]
    return np.asarray(sketch.plane.to_world([[p.x, p.y]])[0], dtype=float), np.asarray(sketch.plane.normal, dtype=float)


def _center_on_axis(pick: RoundPick, drawn: list[tuple[str | None, SketchFeature]]) -> tuple[str | None, SketchFeature, str] | None:
    """The circle this rod or hole was drawn with, else a point on its axis (a hole is placed by a point)."""
    circles, points = [], []
    for made_by, sketch in reversed(drawn):
        if abs(float(np.dot(sketch.plane.normal, pick.axis))) < 1 - 1e-9:
            continue
        same = {
            e.center_id for e in sketch.sketch.entities.values()
            if isinstance(e, SketchCircle) and not e.construction and abs(e.radius - pick.radius_mm) < _AXIS_MM
        }
        for point_id in sketch.sketch.points:
            origin, normal = _center(sketch, point_id)
            if np.linalg.norm(np.cross(np.asarray(pick.point_mm) - origin, normal)) < _AXIS_MM:
                (circles if point_id in same else points).append((made_by, sketch, point_id))
    return next(iter(circles + points), None)


def follow_sketch(pick: RoundPick, sketches: Mapping[str, SketchFeature], places: Places | None = None) -> RoundPick:
    """``pick`` where its sketch, and what was moved since (``places``), have it now."""
    places = places or {}
    sketch = sketches.get(pick.sketch_id or "")
    if sketch is None or pick.point_id not in sketch.sketch.points:
        return carry(pick, places)
    origin, normal = _center(sketch, pick.point_id)
    move = _after(sketch.id, pick.made_by, places) if pick.made_by is not None else Placement()
    origin, normal = move.points(origin), move.directions(normal)
    return replace(pick, point_mm=tuple((origin + pick.along_mm * normal).tolist()), axis=tuple(normal.tolist()))


def _vec(frame: gp_Ax2, length: float) -> gp_Vec:
    return gp_Vec(frame.Direction()).Multiplied(length)


def _ends(one: RoundFace, frame: gp_Ax2) -> tuple[float, float]:
    """Where ``one`` starts and stops along the axis of ``frame``."""
    a, b = (_along(frame, one.frame.Location().Translated(_vec(one.frame, v)))[0] for v in (one.low, one.high))
    return min(a, b), max(a, b)


def _same_round(a: RoundFace, b: RoundFace) -> bool:
    """Two faces on one axis that go around the same stretch: a rod drawn as two arcs has two."""
    return abs(a.radius - b.radius) < _AXIS_MM and max(abs(p - q) for p, q in zip(_ends(a, a.frame), _ends(b, a.frame))) < _AXIS_MM


def _places(shape: TopoDS_Shape, pick: RoundPick) -> list[tuple[RoundFace, TopoDS_Face]]:
    """Every rod (or every hole) on the axis of ``pick``, in order along it."""
    axis = gp_Ax2(gp_Pnt(*pick.point_mm), gp_Dir(*pick.axis))
    out: list[tuple[RoundFace, TopoDS_Face]] = []
    for face in get_indexed_faces(shape):
        found = _read_round(face)
        if found is None or found.inside != pick.inside or abs(found.frame.Direction().Dot(axis.Direction())) < 1 - 1e-9:
            continue
        if _along(axis, found.frame.Location())[1] > _AXIS_MM or any(_same_round(one, found) for one, _face in out):
            continue
        out.append((found, face))
    return sorted(out, key=lambda pair: sum(_ends(pair[0], axis)))


def find_round(shape: TopoDS_Shape, pick: RoundPick) -> tuple[TopoDS_Face | None, bool]:
    """(the picked rod or hole on the part as it is now, is it surely that one?). It is on the same axis, and of several it is
    the same one in the row. When their number changed, the one closest in width and then in place is taken."""
    places = _places(shape, pick)
    if not places:
        return None, False
    if len(places) == pick.places:
        return places[pick.place][1], True
    axis = gp_Ax2(gp_Pnt(*pick.point_mm), gp_Dir(*pick.axis))

    def rank(pair: tuple[RoundFace, TopoDS_Face]) -> tuple[float, float]:
        low, high = _ends(pair[0], axis)
        return round(abs(pair[0].radius - pick.radius_mm), 3), max(low, -high, 0.0)

    return min(places, key=rank)[1], len(places) == 1


def suggest_size(pick: RoundPick) -> str:
    """The size whose screw, or whose tap hole for a hole, is closest to what was clicked."""
    width = 2 * pick.radius_mm
    if pick.inside:  # a tap hole of Solid > Hole is meant for its own size: 5 mm is M6
        for preset in all_presets():
            if preset.fit == "tap" and preset.size in THREADS and abs(preset.diameter_mm - width) < 1e-6:
                return preset.size

    def off(size: str) -> float:
        diameter, pitch = THREADS[size]
        return min([abs(width - diameter)] + ([abs(width - diameter + pitch)] if pick.inside else []))

    return min(THREADS, key=off)


def _check_size(feat: ThreadFeature, face: RoundFace) -> None:
    diameter, pitch = THREADS[feat.size]
    width, what = 2 * face.radius, "hole" if face.inside else "rod"
    smallest, largest = diameter - (1.6 if face.inside else 1.0) * pitch, diameter + pitch
    if smallest <= width <= largest:
        return
    if width < THREADS["M4"][0] - (1.6 if face.inside else 1.0) * THREADS["M4"][1]:
        raise FeatureError(
            f"This {what} is only {width:.4g} mm wide, and the smallest printed thread is M4. For a metal screw, Solid > Hole "
            "has tap holes and holes for heat-set inserts"
        )
    if width > THREADS["M30"][0] + THREADS["M30"][1]:
        raise FeatureError(f"This {what} is {width:.4g} mm wide, and the largest thread is M30: it needs a {what} about 30 mm wide")
    raise FeatureError(f"{feat.size} needs a {what} about {diameter:g} mm wide. This one is {width:.4g} mm: choose another size")


@dataclass(frozen=True, slots=True)
class _End:
    """One end of a round face. ``open``: a nut or a screw can come in here. ``beyond``: the length of the chamfer, countersink or
    other tip after it. ``blocked``: the radius of what stands in the way after that."""

    open: bool
    beyond: float = 0.0
    blocked: float | None = None


def _outline(face: TopoDS_Face, frame: gp_Ax2) -> np.ndarray:
    """(along the axis, away from it) of points on the border of a face, a pointed end included."""
    points = [BRep_Tool.Pnt_s(TopoDS.Vertex_s(v)) for v in _parts(face, TopAbs_VERTEX)]
    for edge in _parts(face, TopAbs_EDGE):
        if not BRep_Tool.Degenerated_s(TopoDS.Edge_s(edge)):
            curve = BRepAdaptor_Curve(TopoDS.Edge_s(edge))
            points += [curve.Value(t) for t in np.linspace(curve.FirstParameter(), curve.LastParameter(), 9)]
    return np.array([_along(frame, p) for p in points])


def _look_at_end(shape: TopoDS_Shape, face: TopoDS_Face, found: RoundFace, at: float, way: float, size: str, gap: float) -> _End:
    """What comes after the round face at ``at``, going ``way`` (1 or -1) along the axis."""
    neighbours = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, neighbours)
    d, inside = found.frame.Direction(), found.inside
    own, other = thread_form(size, gap, inside), thread_form(size, gap, not inside)
    clear = own.crest if inside else own.root  # the tip is trimmed to this radius,
    passes = other.crest if inside else other.root  # and this must get past it

    def rims(of: TopoDS_Face) -> Iterator[tuple[float, float, TopoDS_Face]]:
        """(along, radius, the face behind it) of every circle around the axis on the border of a face."""
        for edge in _parts(of, TopAbs_EDGE):
            if BRep_Tool.Degenerated_s(TopoDS.Edge_s(edge)):
                continue
            curve = BRepAdaptor_Curve(TopoDS.Edge_s(edge))
            if curve.GetType() != GeomAbs_Circle:
                continue
            along, aside = _along(found.frame, curve.Circle().Location())
            for behind in neighbours.FindFromKey(edge):
                if aside < 1e-4 and not behind.IsSame(of):
                    yield along, curve.Circle().Radius(), TopoDS.Face_s(behind)

    beyond, radius, current = 0.0, found.radius, face
    for _step in range(8):
        place = at + way * beyond
        after = next((f for z, r, f in rims(current) if abs(z - place) < 1e-4 and abs(r - radius) < 1e-4), None)
        if after is None:
            return _End(False)
        if BRepAdaptor_Surface(after, True).GetType() == GeomAbs_Plane:
            n = outward_normal(after)
            if way * (n[0] * d.X() + n[1] * d.Y() + n[2] * d.Z()) < 0.5:
                return _End(False)
            for _z, r, behind in rims(after):  # a thinner rod on the end face, or a counterbore
                far = (way * (_outline(behind, found.frame)[:, 0] - place)).max()
                if far > 1e-4 and (radius < r < passes if inside else passes < r < radius):
                    return _End(True, beyond, r)
            return _End(True, beyond)
        outline = _outline(after, found.frame)
        far = way * (outline[:, 0] - place)
        length = float(far.max())
        opens = (outline[:, 1] >= radius - 1e-4).all() if inside else (outline[:, 1] <= radius + 1e-4).all()
        if length < 1e-4 or not opens or np.ptp(outline[:, 1]) < 1e-4:
            return _End(False)
        last = outline[far > length - 1e-4, 1]
        beyond, radius, current = beyond + length, float(last.min() if inside else last.max()), after
        if radius >= clear - 1e-6 if inside else radius <= clear + 1e-6:
            return _End(True, beyond)
    return _End(False)


# ---- The feature --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ThreadResult:
    shape: TopoDS_Shape
    #: (cut?, body) in order, for patterns of the thread
    steps: tuple[tuple[bool, TopoDS_Shape], ...]
    inside: bool
    length_mm: float
    warning: str


_REMEMBERED: Remembered[ThreadResult] = Remembered()


def apply_thread(target: TopoDS_Shape, feat: ThreadFeature) -> ThreadResult:
    """``target`` with the thread of ``feat`` on its rod or in its hole."""
    if feat.face is None:
        raise FeatureError("Click the side of a rod or the wall of a hole")
    if feat.size not in THREADS:
        raise FeatureError(f"There is no thread size {feat.size}")
    gap = feat.gap.mm
    if not (math.isfinite(gap) and 0.0 <= gap <= MAX_GAP_MM):
        raise FeatureError(f"The gap must be 0 to {MAX_GAP_MM:g} mm")
    if hold(feat.size, gap) <= 0.0:
        raise FeatureError(f"With a gap of {gap:g} mm an {feat.size} screw would slide through its nut: type a smaller gap")
    rest = (feat.face, feat.size, gap, feat.metal, feat.whole, None if feat.whole else feat.length.mm, feat.other_end)
    made = _REMEMBERED.get(target, rest, lambda: _apply(target, feat))
    return replace(made, shape=fresh_copy(made.shape))


def _stretch(found: RoundFace, ends: tuple[_End, _End], feat: ThreadFeature) -> tuple[float, float]:
    """(from, to) of the thread along the axis."""
    low, high = found.low, found.high
    if feat.whole:
        return low, high
    if not (math.isfinite(feat.length.mm) and feat.length.mm > 0.0):
        raise FeatureError("The length must be more than 0")
    if feat.length.mm >= high - low - 1e-6:
        return low, high
    d = found.frame.Direction()
    up = max((d.Z(), d.Y(), d.X()), key=abs) > 0  # both ends the same: from the upper one
    from_high = (ends[1].open if ends[0].open != ends[1].open else up) != feat.other_end
    return (high - feat.length.mm, high) if from_high else (low, low + feat.length.mm)


def _apply(target: TopoDS_Shape, feat: ThreadFeature) -> ThreadResult:
    face, sure = find_round(target, feat.face)
    if face is None:
        raise FeatureError("The rod or hole of this thread is not there any more: edit the thread and click it again")
    found = _read_round(face)
    assert found is not None
    _check_size(feat, found)
    inside, what = found.inside, "hole" if found.inside else "rod"
    whole = 2 * math.pi * found.radius * (found.high - found.low)
    around = sum(
        _area(f) for f in get_indexed_faces(target)
        if (one := _read_round(f)) is not None and one.inside == inside and _on_axis(one, found) and _same_round(one, found)
    )
    if abs(around - whole) > 1e-4 * whole:
        raise FeatureError(
            "A thread needs a plain round face with straight ends, and something cuts into this one. Add the thread before that step"
        )
    gap = feat.gap.mm * (2 if feat.metal else 1)  # each part gives half, and a metal one gives nothing
    ends = tuple(_look_at_end(target, face, found, at, way, feat.size, gap) for at, way in ((found.low, -1.0), (found.high, 1.0)))
    low, high = _stretch(found, ends, feat)
    length, pitch = high - low, THREADS[feat.size][1]
    if length < 2 * pitch - 1e-6:
        raise FeatureError(f"{feat.size} needs at least {2 * pitch:g} mm of length for two turns; there are {length:.4g} mm")
    if length > MAX_TURNS * pitch:
        raise FeatureError(f"The thread is too long: at most {MAX_TURNS * pitch:g} mm for {feat.size}. Type a shorter length")

    form = thread_form(feat.size, gap, inside)
    o, d = found.frame.Location(), found.frame.Direction()

    def cylinder(radius: float, start: float, end: float) -> TopoDS_Shape:
        base = gp_Ax2(o.Translated(_vec(found.frame, start)), d)
        return BRepPrimAPI_MakeCylinder(base, radius, end - start).Shape()

    place = gp_Trsf()
    place.SetTransformation(gp_Ax3(gp_Ax2(o.Translated(_vec(found.frame, low)), d, found.frame.XDirection())), gp_Ax3())
    thread = BRepBuilderAPI_Transform(thread_body(form, length, inside), place, True).Shape()
    size = _volume(thread)
    if abs(size - thread_volume(form, length, inside)) > 1e-4 * size:
        raise FeatureError(_FAILED)

    # tips and countersinks next to the thread, made free for the other part
    tips = [(low - ends[0].beyond, low)] * (low == found.low and ends[0].beyond > 0)
    tips += [(high, high + ends[1].beyond)] * (high == found.high and ends[1].beyond > 0)
    trims = []
    for a, b in tips:
        if not inside:
            trims.append(boolean_cut(cylinder(found.radius + 0.01, a, b), cylinder(form.root, a, b)))
        elif form.crest > found.radius:
            trims.append(cylinder(form.crest, a, b))
    body = target
    for trim in trims:
        body = _checked_cut(body, trim)

    stretch = math.pi * found.radius**2 * length
    exact = 1e-3 + 1e-7 * _volume(target)  # for flat and plain round faces; the thread itself is a little less exact
    core = cylinder(found.radius, low, high)
    within = boolean_common(body, core)
    if inside:
        thread, size, solid = _without(thread, size, within, 0.0, form.root - _SAME_WALL_MM, cylinder, low, high, exact)
        filled = boolean_fuse(body, core)
        _expect(_volume(filled), _volume(body) + stretch - solid, exact)
        for wall, short in ((0.0, "not enough material"), (THIN_WALL_MM, "")):
            ring = cylinder(max(form.crest, found.radius) + wall, low, high)
            thin = abs(_volume(boolean_common(filled, ring)) - _volume(ring)) > exact
            if thin and short:
                raise FeatureError(
                    f"There is not enough material around this hole: {feat.size} needs {2 * form.crest:.4g} mm and a wall around it"
                )
        result = boolean_cut(filled, thread)
        want = _volume(filled) - size
        steps = [(True, trim) for trim in trims] + [(False, core), (True, thread)]
    else:
        thin = False
        hollow = boolean_cut(core, body)
        thread, size, _gone = _without(thread, size, hollow, stretch - _filled(within), form.root - MIN_WALL_MM, cylinder, low, high, exact)
        rest = _checked_cut(body, core)
        empty = not get_indexed_faces(rest)
        result = thread if empty else boolean_fuse(rest, thread)
        want = size + (0.0 if empty else _volume(rest))
        steps = [(True, trim) for trim in trims] + [(True, core), (False, thread)]
    measured = analyze_shape(result)
    _expect(measured.volume_mm3, want, exact + 1e-5 * size)
    if not measured.is_valid or touching_edges(result) > touching_edges(target):
        raise FeatureError(_FAILED)

    notes = []
    if not sure:
        notes.append(f"the part has changed, and another {what} lies in line with this one: check that the thread is on the right one")
    if not feat.whole and feat.length.mm > found.high - found.low + 1e-6:
        notes.append(f"the {what} is only {found.high - found.low:.4g} mm long, so the thread is too")
    notes += _entry_note(found, ends, low, high, form, feat, gap)
    if thin:
        notes.append(f"the wall around the thread is thinner than {THIN_WALL_MM:g} mm in places")
    if hold(feat.size, feat.gap.mm) < LITTLE_HOLD:
        notes.append(f"with this gap an {feat.size} screw and nut hold each other only a little: try a smaller gap or a larger size")
    return ThreadResult(result, tuple(steps), inside, length, "; ".join(notes))


def _on_axis(one: RoundFace, found: RoundFace) -> bool:
    parallel = abs(one.frame.Direction().Dot(found.frame.Direction())) > 1 - 1e-9
    return parallel and _along(found.frame, one.frame.Location())[1] < _AXIS_MM


def _filled(shape: TopoDS_Shape) -> float:
    return _volume(shape) if get_indexed_faces(shape) else 0.0


def _checked_cut(body: TopoDS_Shape, tool: TopoDS_Shape) -> TopoDS_Shape:
    """``body`` without ``tool``; refused when the kernel took away more or less than what the two have in common."""
    result, start = boolean_cut(body, tool), _volume(body)
    _expect(_filled(result), start - _filled(boolean_common(body, tool)), 1e-3 + 1e-7 * start)
    return result


def _without(
    thread: TopoDS_Shape, size: float, other: TopoDS_Shape, missing: float, reach: float,
    cylinder: Callable[[float, float, float], TopoDS_Shape], low: float, high: float, exact: float,
) -> tuple[TopoDS_Shape, float, float]:
    """(the threaded body without ``other``, its volume, the volume of ``other``): a bore or a recess in the rod, a pin in the
    hole. ``reach``: the radius it may go to. ``missing``: its volume worked out the other way, 0 when there is none."""
    volume = _filled(other)
    if missing and abs(volume - missing) > exact:
        raise FeatureError(_FAILED)
    if volume <= exact:
        if missing > exact:
            raise FeatureError(_FAILED)
        return thread, size, 0.0
    if reach <= 0 or _filled(boolean_cut(other, cylinder(reach, low, high))) > exact:
        raise FeatureError(
            f"Something inside the rod or hole comes too close to the thread: it must stay within {max(2 * reach, 0.0):.3g} mm "
            "around the middle. Use a larger size, or make it smaller"
        )
    return boolean_cut(thread, other), size - volume, volume


def _entry_note(
    found: RoundFace, ends: tuple[_End, _End], low: float, high: float, form: Form, feat: ThreadFeature, gap: float
) -> list[str]:
    """Said when the other part cannot get to the thread from any side."""
    inside = found.inside
    partner = thread_form(feat.size, gap, not inside)
    # the plain rest of the hole or rod between the thread and the end
    free = found.radius >= partner.crest if inside else found.radius <= partner.root
    reached = [end for end, at_end in zip(ends, (low == found.low, high == found.high)) if end.open and (at_end or free)]
    if any(end.blocked is None for end in reached):
        return []
    who, how = ("screw", "into") if inside else ("nut", "onto")
    if reached:
        need = f"{2 * (partner.crest if inside else partner.root):.3g} mm"
        there = f"the opening in front of it is {2 * reached[0].blocked:.3g} mm wide and must be more than {need}"
        if not inside:
            there = f"the rod in front of it is {2 * reached[0].blocked:.3g} mm wide and must be less than {need}"
        return [f"no {who} gets {how} this thread: {there}"]
    return [f"no {who} gets {how} this thread: neither end of it is open"]


def beside_thread(shape: TopoDS_Shape, edges: Iterable[TopoDS_Shape]) -> bool:
    """Does one of ``edges`` border on a threaded surface?"""
    neighbours = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, neighbours)
    return any(
        BRepAdaptor_Surface(TopoDS.Face_s(face), False).GetType() == GeomAbs_BSplineSurface
        for edge in edges if neighbours.Contains(edge) for face in neighbours.FindFromKey(edge)
    )


def _expect(volume: float, want: float, near: float) -> None:
    if abs(volume - want) > near:
        raise FeatureError(_FAILED)

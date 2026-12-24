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
from dataclasses import dataclass, replace

import numpy as np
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
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Plane
from OCP.TColgp import TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SHELL
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCP.gp import gp_Ax2, gp_Ax3, gp_Circ, gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec
from scipy.interpolate import make_interp_spline

from cad_core.modeling.errors import FeatureError
from cad_core.modeling.operations import (
    _area,
    _parts,
    _volume,
    boolean_common,
    boolean_cut,
    boolean_fuse,
    get_indexed_faces,
    touching_edges,
)
from cad_core.modeling.planes import outward_normal
from cad_core.modeling.remember import Remembered, fresh_copy
from cad_core.modeling.tool_features import RoundPick, ThreadFeature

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
#: Points per turn of the computed surface: off by less than 0.0001 mm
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
    sewing = BRepBuilderAPI_Sewing(2e-4)
    for low, high in zip(stops, stops[1:]):
        rows = max(6, math.ceil(_PER_TURN * (high - low) / pitch)) + 1
        z = np.linspace(low, high, rows)
        full = np.clip(np.minimum(z, length - z) / fade, 0.0, 1.0)[:, None]
        for k in range(4):
            columns = max(4, math.ceil(_PER_TURN * (turns[k + 1] - turns[k]))) + 1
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


def round_pick(shape: TopoDS_Shape, index: int) -> RoundPick:
    """What to remember of a clicked rod or hole. ``FeatureError`` for any other face."""
    found = _read_round(get_indexed_faces(shape)[index])
    if found is None:
        raise FeatureError("that face is not round: click the side of a rod or the wall of a hole")
    middle = found.frame.Location().Translated(_vec(found.frame, (found.low + found.high) / 2))
    d = found.frame.Direction()
    return RoundPick((middle.X(), middle.Y(), middle.Z()), (d.X(), d.Y(), d.Z()), found.radius, found.inside)


def _vec(frame: gp_Ax2, length: float) -> gp_Vec:
    return gp_Vec(frame.Direction()).Multiplied(length)


def find_round(shape: TopoDS_Shape, pick: RoundPick) -> TopoDS_Face | None:
    """The picked rod or hole on the part as it is now: on the same axis, hole or rod as before. Its width and length may have
    changed; of several, the one closest in width and then in place is meant."""
    best: tuple[tuple[float, float], TopoDS_Face] | None = None
    for face in get_indexed_faces(shape):
        found = _read_round(face)
        if found is None or found.inside != pick.inside:
            continue
        d = found.frame.Direction()
        along, aside = _along(found.frame, gp_Pnt(*pick.point_mm))
        if abs(d.X() * pick.axis[0] + d.Y() * pick.axis[1] + d.Z() * pick.axis[2]) < 1 - 1e-9 or aside > _AXIS_MM:
            continue
        rank = (round(abs(found.radius - pick.radius_mm), 3), max(found.low - along, along - found.high, 0.0))
        if best is None or rank < best[0]:
            best = (rank, face)
    return best[1] if best is not None else None


def suggest_size(pick: RoundPick) -> str:
    """The size whose screw, or whose tap hole for a hole, is closest to what was clicked."""
    width = 2 * pick.radius_mm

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
    raise FeatureError(f"{feat.size} needs a {what} about {diameter:g} mm wide. This one is {width:.4g} mm: choose another size")


@dataclass(frozen=True, slots=True)
class _End:
    """One end of a round face. ``open``: a nut or a screw can come in here. ``beyond``: the length of a chamfer or countersink
    after it."""

    open: bool
    beyond: float = 0.0


def _look_at_end(shape: TopoDS_Shape, face: TopoDS_Face, found: RoundFace, at: float, way: float) -> _End:
    neighbours = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, neighbours)
    d = found.frame.Direction()

    def next_face(of: TopoDS_Face, place: float, radius: float) -> TopoDS_Face | None:
        for edge in _parts(of, TopAbs_EDGE):
            curve = BRepAdaptor_Curve(TopoDS.Edge_s(edge))
            if curve.GetType() != GeomAbs_Circle:
                continue
            along, _aside = _along(found.frame, curve.Circle().Location())
            if abs(along - place) > 1e-4 or abs(curve.Circle().Radius() - radius) > 1e-4:
                continue
            for other in neighbours.FindFromKey(edge):
                if not other.IsSame(of):
                    return TopoDS.Face_s(other)
        return None

    def looks_away(flat: TopoDS_Face) -> bool:
        n = outward_normal(flat)
        return way * (n[0] * d.X() + n[1] * d.Y() + n[2] * d.Z()) > 0.5

    after = next_face(face, at, found.radius)
    if after is None:
        return _End(False)
    if BRepAdaptor_Surface(after, True).GetType() == GeomAbs_Plane:
        return _End(looks_away(after))
    for edge in _parts(after, TopAbs_EDGE):  # a chamfer or a rounding: where does it end, and is that the end of the part?
        curve = BRepAdaptor_Curve(TopoDS.Edge_s(edge))
        if curve.GetType() != GeomAbs_Circle:
            continue
        circle = curve.Circle()
        far, aside = _along(found.frame, circle.Location())
        opens = circle.Radius() > found.radius + 1e-4 if found.inside else circle.Radius() < found.radius - 1e-4
        if aside < 1e-4 and way * (far - at) > 1e-4 and opens:
            last = next_face(after, far, circle.Radius())
            if last is not None and BRepAdaptor_Surface(last, True).GetType() == GeomAbs_Plane and looks_away(last):
                return _End(True, abs(far - at))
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
    rest = (feat.face, feat.size, gap, feat.whole, None if feat.whole else feat.length.mm, feat.other_end)
    made = _REMEMBERED.get(target, rest, lambda: _apply(target, feat))
    return replace(made, shape=fresh_copy(made.shape))


def _stretch(shape: TopoDS_Shape, face: TopoDS_Face, found: RoundFace, feat: ThreadFeature) -> tuple[float, float, float, float]:
    """(from, to, chamfer before, chamfer after) of the thread along the axis."""
    ends = [_look_at_end(shape, face, found, found.low, -1.0), _look_at_end(shape, face, found, found.high, 1.0)]
    low, high = found.low, found.high
    if not feat.whole:
        if not (math.isfinite(feat.length.mm) and feat.length.mm > 0.0):
            raise FeatureError("The length must be more than 0")
        if feat.length.mm < high - low - 1e-6:
            d = found.frame.Direction()
            up = max((d.Z(), d.Y(), d.X()), key=abs) > 0  # both ends the same: from the upper one
            from_high = (ends[1].open if ends[0].open != ends[1].open else up) != feat.other_end
            low, high = (high - feat.length.mm, high) if from_high else (low, low + feat.length.mm)
    before = ends[0].beyond if low == found.low else 0.0
    after = ends[1].beyond if high == found.high else 0.0
    return low, high, before, after


def _apply(target: TopoDS_Shape, feat: ThreadFeature) -> ThreadResult:
    face = find_round(target, feat.face)
    if face is None:
        raise FeatureError("The rod or hole of this thread is not there any more: edit the thread and click it again")
    found = _read_round(face)
    assert found is not None
    _check_size(feat, found)
    whole = 2 * math.pi * found.radius * (found.high - found.low)
    if abs(_area(face) - whole) > 1e-4 * whole:
        raise FeatureError(
            "A thread needs a plain round face with straight ends, and something cuts into this one. Add the thread before that step"
        )
    low, high, before, after = _stretch(target, face, found, feat)
    length, pitch = high - low, THREADS[feat.size][1]
    if length < 2 * pitch - 1e-6:
        raise FeatureError(f"{feat.size} needs at least {2 * pitch:g} mm of length for two turns; there are {length:.4g} mm")
    if length > MAX_TURNS * pitch:
        raise FeatureError(f"The thread is too long: at most {MAX_TURNS * pitch:g} mm for {feat.size}. Type a shorter length")

    form, inside = thread_form(feat.size, feat.gap.mm, found.inside), found.inside
    o, d = found.frame.Location(), found.frame.Direction()

    def cylinder(radius: float, start: float, end: float) -> TopoDS_Shape:
        base = gp_Ax2(o.Translated(_vec(found.frame, start)), d)
        return BRepPrimAPI_MakeCylinder(base, radius, end - start).Shape()

    place = gp_Trsf()
    place.SetTransformation(gp_Ax3(gp_Ax2(o.Translated(_vec(found.frame, low)), d, found.frame.XDirection())), gp_Ax3())
    thread = BRepBuilderAPI_Transform(thread_body(form, length, inside), place, True).Shape()
    size = thread_volume(form, length, inside)
    near = 1e-4 * size
    if abs(_volume(thread) - size) > near:
        raise FeatureError(_FAILED)

    stretch = math.pi * found.radius**2 * length
    body, start = target, _volume(target)
    chamfers = [(low - before, low)] * (before > 0) + [(high, high + after)] * (after > 0)
    if inside:
        if form.crest > found.radius:
            for a, b in chamfers:  # what is left of a countersink next to the thread would stop the screw
                body = boolean_cut(body, cylinder(form.crest, a, b))
            start = _volume(body)
        plug = cylinder(found.radius, low, high)
        filled = boolean_fuse(body, plug)
        _expect(filled, start + stretch, near)
        core = cylinder(max(form.crest, found.radius), low, high)
        if abs(_volume(boolean_common(filled, core)) - _volume(core)) > near:
            raise FeatureError(
                f"There is not enough material around this hole: {feat.size} needs {2 * form.crest:.4g} mm and a wall around it"
            )
        result = boolean_cut(filled, thread)
        _expect(result, start + stretch - size, near)
        steps = ((False, plug), (True, thread))
    else:
        rod = cylinder(found.radius, low - before, high + after)
        rest = boolean_cut(body, rod)
        empty = not get_indexed_faces(rest)
        left = 0.0 if empty else _volume(rest)
        chamfered = start - left - stretch  # by formula only for a plain end
        most = math.pi * found.radius**2 * (before + after)
        if not -near <= chamfered <= most + near:
            raise FeatureError(_FAILED)
        for a, b in chamfers:  # the plain tip a nut slides on
            thread = boolean_fuse(thread, cylinder(form.root, a, b))
            size += math.pi * form.root**2 * (b - a)
        result = thread if empty else boolean_fuse(rest, thread)
        _expect(result, left + size, near)
        steps = ((True, rod), (False, thread))
    if not BRepCheck_Analyzer(result).IsValid() or touching_edges(result) > touching_edges(target):
        raise FeatureError(_FAILED)
    warning = ""
    if hold(feat.size, feat.gap.mm) < LITTLE_HOLD:
        warning = f"with this gap an {feat.size} screw and nut hold each other only a little: try a smaller gap or a larger size"
    return ThreadResult(result, steps, inside, length, warning)


def _expect(shape: TopoDS_Shape, volume: float, near: float) -> None:
    if abs(_volume(shape) - volume) > near:
        raise FeatureError(_FAILED)

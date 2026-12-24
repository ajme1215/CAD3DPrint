"""Raised and cut text: the letters of a ``TextFeature`` as solids on a flat face (``docs/PRINT_TOOLS_PLAN.md`` part 2).

The kernel can lose a piece without saying so. So the volume of the part after the text is compared with what the letters
add or take away, and a result that does not fit is refused.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Sequence

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeWire
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GProp import GProp_GProps
from OCP.Geom import Geom_BezierCurve
from OCP.GeomAbs import GeomAbs_Plane
from OCP.TColgp import TColgp_Array1OfPnt
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCP.TopoDS import TopoDS_Face, TopoDS_Shape
from OCP.gp import gp_Pnt, gp_Vec

from cad_core.modeling import kernel_helper
from cad_core.modeling.copy_ops import _pieces_warning, _shape_list
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.font_outlines import Segment, clean_text, missing_characters, program_font
from cad_core.modeling.operations import _compound, _run_boolean, _volume, boolean_common, get_indexed_edges, get_indexed_faces
from cad_core.modeling.planes import SketchPlane, outward_normal
from cad_core.modeling.tool_features import TextFeature

MIN_LETTER_MM = 1.0
MAX_LETTER_MM = 500.0
MAX_CHARACTERS = 100
#: A face belongs to the plane of the text when it is this close to it (mm)
_ON_PLANE_MM = 1e-3
#: The least room between two letters, as a share of the height of a capital letter
_MIN_GAP = 0.03
_STRIP = 20
#: Texts remembered: every change of the part rebuilds all features, and a long text can take seconds
REMEMBER = 16
#: Volumes and areas are the same within this share
_SAME = 1e-3

Outline = list[Segment]


@dataclass(frozen=True, slots=True)
class Letter:
    """One letter in the plane of the text, in mm: every outline with the holes in it."""

    char: str
    shapes: list[list[Outline]]


@dataclass(frozen=True, slots=True)
class TextResult:
    shape: TopoDS_Shape
    #: What was added or cut, for mirrors and patterns
    tool: TopoDS_Shape
    warning: str


def _outline_points(outline: Sequence[Segment]) -> np.ndarray:
    """Points along an outline; curves get a few in between."""
    out = []
    for seg in outline:
        if len(seg) == 2:
            out.append(seg[0])
        else:
            a, b, c = (np.asarray(p) for p in seg)
            out.extend((1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c for t in (0.0, 0.25, 0.5, 0.75))
    return np.asarray(out, dtype=float)


def _signed_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _inside(point: np.ndarray, polygon: np.ndarray) -> bool:
    x, y = point
    a, b = polygon, np.roll(polygon, -1, axis=0)
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    a, b = a[crosses], b[crosses]
    return bool(np.sum(a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1]) > x) % 2)


def _with_holes(outlines: Sequence[Outline]) -> list[list[Outline]]:
    """Every outer outline with the holes that lie in it. In a TrueType font outer ones run clockwise, holes the other way."""
    looked = [(o, p := _outline_points(o), _signed_area(p)) for o in outlines]
    outer = sorted(((o, p, -a) for o, p, a in looked if a < 0), key=lambda t: t[2])
    out = [[o] for o, _p, _a in outer]
    for o, p, a in looked:
        if a > 0:
            home = next((i for i, (_o, q, _a) in enumerate(outer) if _inside(p[0], q)), None)
            if home is not None:
                out[home].append(o)
    return out


@lru_cache(maxsize=512)
def _sides(char: str) -> dict[int, tuple[float, float]]:
    """How far a letter reaches to the left and right, in strips of ``_STRIP`` font units from the bottom up. Every strip
    counts what is in the strips next to it too."""
    strips: dict[int, tuple[float, float]] = {}
    for contour in program_font().glyph(char).contours:
        for seg in contour:
            ends = np.asarray(seg)
            t = np.linspace(0.0, 1.0, 2 + int(np.abs(np.diff(ends, axis=0)).sum() / (_STRIP / 4)))[:, None]
            if len(seg) == 2:
                points = ends[0] + t * (ends[1] - ends[0])
            else:
                points = (1 - t) ** 2 * ends[0] + 2 * t * (1 - t) * ends[1] + t * t * ends[2]
            for x, y in points:
                for strip in range(int(y // _STRIP) - 1, int(y // _STRIP) + 2):
                    low, high = strips.get(strip, (x, x))
                    strips[strip] = (min(low, x), max(high, x))
    return strips


def _gap(left: dict[int, tuple[float, float]], left_pen: float, right: dict[int, tuple[float, float]], pen: float) -> float:
    """The room between two letters at the same height, in font units."""
    shared = left.keys() & right.keys()
    return min((right[s][0] + pen - left[s][1] - left_pen for s in shared), default=math.inf)


def text_letters(text: str, height_mm: float) -> list[Letter]:
    """The letters of ``text`` in mm. The middle of the text (across: of what is drawn; up: of a capital letter) is at 0, 0."""
    font = program_font()
    scale = height_mm / font.cap_height
    pen, placed, before = 0.0, [], None
    for char in text:
        glyph = font.glyph(char)
        if glyph.contours:
            sides = _sides(char)
            if before is not None:  # some letters of this font touch their neighbour in one line ("AA"): no slicer takes that
                pen += max(0.0, _MIN_GAP * font.cap_height - _gap(*before, sides, pen))
            placed.append((char, pen, glyph.contours))
            before = (sides, pen)
        pen += glyph.advance
    if not placed:
        return []
    xs = [x + at for _c, at, contours in placed for c in contours for x in _outline_points(c)[:, 0]]
    middle = 0.5 * (min(xs) + max(xs))
    out = []
    for char, at, contours in placed:
        moved = [
            [tuple(((x + at - middle) * scale, (y - font.cap_height / 2) * scale) for x, y in seg) for seg in contour]
            for contour in contours
        ]
        out.append(Letter(char, _with_holes(moved)))
    return out


def _wire(outline: Outline, corner) -> TopoDS_Shape:
    """``corner``: a point of the text -> its place in the room. Neighbours share their end point exactly."""
    ends = [BRepBuilderAPI_MakeVertex(corner(seg[0])).Vertex() for seg in outline]
    make = BRepBuilderAPI_MakeWire()
    for i, seg in enumerate(outline):
        a, b = ends[i], ends[(i + 1) % len(ends)]
        if len(seg) == 2:
            edge = BRepBuilderAPI_MakeEdge(a, b)
        else:
            poles = TColgp_Array1OfPnt(1, 3)
            for k, p in enumerate(seg):
                poles.SetValue(k + 1, corner(p))
            edge = BRepBuilderAPI_MakeEdge(Geom_BezierCurve(poles), a, b)
        make.Add(edge.Edge())
    return make.Wire()


def _face(outlines: list[Outline], corner) -> TopoDS_Face:
    make = BRepBuilderAPI_MakeFace(_wire(outlines[0], corner), True)
    for hole in outlines[1:]:
        make.Add(_wire(hole, corner))
    return make.Face()


def _area(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props)
    return abs(float(props.Mass()))


def _faces_on(target: TopoDS_Shape, plane: SketchPlane) -> list[TopoDS_Face]:
    """The faces of ``target`` that lie on ``plane`` and look the same way."""
    out = []
    for face in get_indexed_faces(target):
        surface = BRepAdaptor_Surface(face, True)
        if surface.GetType() != GeomAbs_Plane:
            continue
        flat = surface.Plane()
        if sum(a * b for a, b in zip(outward_normal(face), plane.normal)) < 1.0 - 1e-9:
            continue
        at = flat.Location()
        if abs(plane.signed_distance((at.X(), at.Y(), at.Z()))) <= _ON_PLANE_MM:
            out.append(face)
    return out


def _edge_points(face: TopoDS_Face) -> np.ndarray:
    """Points along the edges of a flat face."""
    out = []
    for edge in get_indexed_edges(face):
        curve = BRepAdaptor_Curve(edge)
        first, last = curve.FirstParameter(), curve.LastParameter()
        out.extend(curve.Value(first + (last - first) * i / 24) for i in range(25))
    return np.asarray([(p.X(), p.Y(), p.Z()) for p in out])


def face_middle(shape: TopoDS_Shape, index: int, plane: SketchPlane) -> tuple[float, float]:
    """The middle of a flat face between its ends, on ``plane``."""
    uv = plane.to_local(_edge_points(get_indexed_faces(shape)[index]))
    u, v = 0.5 * (uv.min(axis=0) + uv.max(axis=0))
    return float(u), float(v)


def face_under(shape: TopoDS_Shape, plane: SketchPlane, u: float, v: float) -> int | None:
    """The face of ``shape`` on ``plane`` that is nearest to a point of the plane."""
    vertex = BRepBuilderAPI_MakeVertex(plane.to_3d(u, v)).Vertex()
    on = _faces_on(shape, plane)
    if not on:
        return None
    best = min(on, key=lambda f: BRepExtrema_DistShapeShape(vertex, f).Value())
    return next(i for i, f in enumerate(get_indexed_faces(shape)) if f.IsSame(best))


def check_text(feat: TextFeature) -> str:
    """The text as it is drawn; a ``FeatureError`` in plain words for one that cannot be made."""
    text = clean_text(feat.text)
    if not text:
        raise FeatureError("Type the text")
    if len(text) > MAX_CHARACTERS:
        raise FeatureError(f"The text is too long: {len(text)} characters, {MAX_CHARACTERS} are possible")
    missing = missing_characters(text)
    if missing:
        raise FeatureError(f"The font cannot write: {' '.join(missing)}")
    if not MIN_LETTER_MM <= feat.height.mm <= MAX_LETTER_MM:
        raise FeatureError(f"The letters must be {MIN_LETTER_MM:g} to {MAX_LETTER_MM:g} mm high")
    if not (math.isfinite(feat.depth.mm) and feat.depth.mm > 0.0):
        raise FeatureError("The depth must be more than 0")
    return text


_remembered: OrderedDict[tuple, TextResult] = OrderedDict()


def apply_text(target: TopoDS_Shape, feat: TextFeature, plane: SketchPlane) -> TextResult:
    """``target`` with the letters of ``feat`` added on ``plane`` or cut into it; worked out once for the same part and text."""
    text = check_text(feat)
    key = (
        hashlib.sha256(kernel_helper.as_text(target)).hexdigest(), text, feat.cut, feat.height.mm, feat.depth.mm,
        feat.x.mm, feat.y.mm, feat.angle.degrees, plane.origin_mm, plane.normal, plane.x_dir,
    )
    if key not in _remembered:
        _remembered[key] = _apply_text(target, text, feat, plane)
        if len(_remembered) > REMEMBER:
            _remembered.popitem(last=False)
    _remembered.move_to_end(key)
    made = _remembered[key]
    # a copy: whoever gets it may put a display mesh on it, which must not come back with the next one
    return replace(made, shape=BRepBuilderAPI_Copy(made.shape, True, False).Shape())


def _apply_text(target: TopoDS_Shape, text: str, feat: TextFeature, plane: SketchPlane) -> TextResult:
    turn = feat.angle.radians
    cos, sin = math.cos(turn), math.sin(turn)

    def corner(p) -> gp_Pnt:
        return plane.to_3d(feat.x.mm + cos * p[0] - sin * p[1], feat.y.mm + sin * p[0] + cos * p[1])

    support = _faces_on(target, plane)
    if not support:
        raise FeatureError("There is no flat face at the text any more: edit it and click the face again")
    ground = _compound(support)
    letters = text_letters(text, feat.height.mm)
    faces = [[_face(shape, corner) for shape in letter.shapes] for letter in letters]
    if not all(BRepCheck_Analyzer(f).IsValid() for group in faces for f in group):
        raise FeatureError("The letters could not be drawn at this size")
    over, off, on_face = [], [], 0.0
    for letter, group in zip(letters, faces):
        size = sum(_area(f) for f in group)
        held = sum(_area(_flat_common(f, ground)) for f in group)
        on_face += held
        if held <= _SAME * size:
            off.append(letter.char)
        elif held < (1.0 - _SAME) * size:
            over.append(letter.char)
    if len(off) == len(letters):
        raise FeatureError("The text is not on the face: click where it goes, or change its position")

    way = -feat.depth.mm if feat.cut else feat.depth.mm
    solids = [
        BRepPrimAPI_MakePrism(f, gp_Vec(*(way * c for c in plane.normal))).Shape() for group in faces for f in group
    ]
    tool = _compound(solids) if len(solids) > 1 else solids[0]
    result = _with_letters(target, solids, feat.cut)
    if not get_indexed_faces(result):
        raise FeatureError("The text cuts away the whole part - nothing would be left")
    _check_volume(target, result, solids, feat.cut)
    warnings = []
    if over or off:
        n = len(over) + len(off)
        what = "letter does" if n == 1 else "letters do"
        warnings.append(f"{n} {what} not lie fully on the face ({' '.join([*over, *off])})")
    if feat.cut and _volume(target) - _volume(result) < 0.99 * on_face * feat.depth.mm:
        warnings.append("the letters go all the way through, or into a hollow")
    warnings.extend(_pieces_warning(target, result))
    return TextResult(result, tool, "; ".join(warnings))


def _flat_common(a: TopoDS_Shape, b: TopoDS_Shape) -> TopoDS_Shape:
    """What two flat shapes on one plane share. (Not ``boolean_common``: joining its pieces changes the area a little.)"""
    algo = BRepAlgoAPI_Common(a, b)
    if not algo.IsDone() or algo.Shape().IsNull():
        raise FeatureError("It could not be checked if the text fits on the face")
    return algo.Shape()


def _touching_edges(shape: TopoDS_Shape) -> int:
    """How many edges have more than two faces: there the part only touches itself, and no slicer takes it."""
    faces = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, faces)
    return sum(1 for i in range(1, faces.Extent() + 1) if faces.FindFromIndex(i).Extent() > 2)


def _with_letters(body: TopoDS_Shape, letters: Sequence[TopoDS_Shape], cut: bool) -> TopoDS_Shape:
    """All letters in one step: each one meets at most its neighbours, so joining them first only costs time."""
    algo = BRepAlgoAPI_Cut() if cut else BRepAlgoAPI_Fuse()
    algo.SetArguments(_shape_list([body]))
    algo.SetTools(_shape_list(letters))
    return _run_boolean(algo, "Cut" if cut else "Fuse")


def _check_volume(before: TopoDS_Shape, after: TopoDS_Shape, letters: Sequence[TopoDS_Shape], cut: bool) -> None:
    """Refuse a result that is not the part with these letters. Most are right at once: no letter meets anything else."""
    change = abs(_volume(after) - _volume(before))
    size = sum(_volume(s) for s in letters)
    right = abs(change - size) <= _SAME * size
    if not right:  # letters that touch each other, or that lie partly in the air (cut) or in the part (raised)
        whole = _with_letters(letters[0], letters[1:], False) if len(letters) > 1 else letters[0]
        size = _volume(whole)
        shared = _volume(boolean_common(whole, before))
        right = abs(change - (shared if cut else size - shared)) <= _SAME * size
    if change <= _SAME * size:
        raise FeatureError("The text would change nothing here: the letters lie in the part, or in the air")
    if _touching_edges(after) > _touching_edges(before):
        raise FeatureError("A letter touches an edge in one line, which cannot be printed: move the text a little")
    if not right or not BRepCheck_Analyzer(after).IsValid():
        raise FeatureError("This text could not be made on this part: change its place, size or depth a little")

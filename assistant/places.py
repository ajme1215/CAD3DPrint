"""Where the holes of an order go on the part: which side, its corners, its middle, the clicked point. Ordinary code, no AI.

What is not clear becomes a question, and a hole that does not fit is never placed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

from OCP.TopoDS import TopoDS_Shape

from assistant.order import COUNTERBORE, EVENLY, MIDDLE, THROUGH, Order, Place, Question
from assistant.phrases import OPPOSITE, ROW_WAYS
from cad_core.modeling.face_outline import FaceOutline, face_outline, faces_looking
from cad_core.modeling.hole_fit import WALL_TOL_MM, HoleRoom
from cad_core.modeling.operations import inspect_face
from cad_core.modeling.placement import Placement

Vec3 = tuple[float, float, float]
WAYS: dict[str, Vec3] = {"top": (0, 0, 1), "bottom": (0, 0, -1), "left": (-1, 0, 0), "right": (1, 0, 0), "front": (0, -1, 0), "back": (0, 1, 0)}
_FAR = 1e7
_SEEN_ORDER = ("left", "right", "front", "back", "top", "bottom")


@dataclass(frozen=True, slots=True)
class Click:
    """Where the user clicked on the part: ``face`` in ``get_indexed_faces`` order, ``point`` in mm as the part is drawn."""

    face: int
    point: Vec3 | None = None


@dataclass(frozen=True, slots=True)
class Found:
    """``centers``: the middles of the holes, empty until everything about them is known. ``lit``: places to light up. ``question``: what
    has to be answered first: "face" (click a side), "click" (click a point), "corners", "middle", "along" (which way a row runs), "which_edge"
    and "other_edge" (what it is measured from), or a size that does not fit."""

    face: int | None = None
    side: str = ""  # in words, for the card
    centers: tuple[Vec3, ...] = ()
    lit: tuple[Vec3, ...] = ()
    question: Question | None = None
    notes: tuple[str, ...] = ()


def find(order: Order, shape: TopoDS_Shape, click: Click | None, text: Callable[[float], str], *, shown: Placement = Placement(), thinnest_mm: float = 0.0) -> Found:
    """``click``: the side or the point that is selected in the view. ``text``: a length in words. ``shown``: how the part stands in the
    view, so that "top" is what the user sees there. ``thinnest_mm``: a wall below this is mentioned."""
    if order.refused or order.place is None:
        return Found()
    where = _side(order, shape, click, shown)
    if where.question is not None or where.face is None:
        return where
    outline = face_outline(shape, where.face)
    if order.place is Place.EACH_CORNER:
        return _in_corners(order, shape, where, outline, text, thinnest_mm)
    if order.place is Place.HERE:
        assert click is not None and click.point is not None
        u, v = outline.plane.to_local(click.point)
        return _placed(order, shape, where, outline, [(float(u), float(v))], text, thinnest_mm)
    if order.place in (Place.ROW, Place.FROM_ONE_EDGE):
        return _measured(order, shape, where, outline, text, thinnest_mm, shown)
    if not outline.evenly and not order.middle_ok:
        lit = (outline.plane.to_3d_tuple(*outline.middle),)
        return replace(where, lit=lit, question=Question("middle", "This side has no clear middle. Is the lit point right?", ("Yes, there", "Where I click")))
    return _placed(order, shape, where, outline, [outline.middle], text, thinnest_mm)


def _is_flat(shape: TopoDS_Shape, face: int) -> bool:
    return inspect_face(shape, face).surface_type == "Plane"


def _side(order: Order, shape: TopoDS_Shape, click: Click | None, shown: Placement) -> Found:
    if order.place is Place.HERE and (click is None or click.point is None):
        return Found(question=Question("click", "Click on the part where the hole goes."))
    if click is not None and not _is_flat(shape, click.face):
        return Found(question=Question("click" if order.place is Place.HERE else "face", "That side is not flat. Click a flat side."))
    way = shown.inverse().direction(WAYS[order.side or "top"])
    looking = faces_looking(shape, way) if click is None or order.side else []  # (slow for a part with very many faces)
    if click is not None:
        if order.side and click.face not in looking:
            return Found(question=Question("click" if order.place is Place.HERE else "face", f"You typed {order.side}, but another side is selected. Click the side you mean."))
        normal = shown.direction(inspect_face(shape, click.face).normal or (0.0, 0.0, 0.0))
        name = next((n for n, w in WAYS.items() if sum(a * b for a, b in zip(normal, w, strict=True)) > 1.0 - 1e-6), "")
        if order.place is Place.HERE:
            return Found(click.face, f"the {name} side" if name else "that side")  # ("where you clicked" is said beside it)
        return Found(click.face, f"the {name} side, which you clicked" if name else "the side you clicked")
    if len(looking) == 1:
        side = order.side or "top"
        return Found(looking[0], f"the {side} side", notes=() if order.side else ("You typed no side, so it is the top.",))
    if order.side:
        text = f"Several flat sides look to the {order.side}. Click the one you mean." if looking else f"No flat side looks to the {order.side}. Click the side you mean."
    else:
        text = "Which side? Click it."
    return Found(question=Question("face", text))


def _in_corners(order: Order, shape: TopoDS_Shape, where: Found, outline: FaceOutline, text: Callable[[float], str], thinnest_mm: float) -> Found:
    corners, plane = outline.corners, outline.plane
    n = len(corners)
    if not n:
        return replace(where, question=Question("face", "This side has no corners between straight edges. Click another side."))
    where = replace(where, lit=tuple(plane.to_3d_tuple(*c.at) for c in corners))
    if order.corners != n:
        curved = f" ({outline.odd} more at a curved edge cannot be used)" if outline.odd else ""
        if order.count is not None and order.count != n:
            words = f"You typed {order.count} holes, but this side has {n} corners{curved}. A hole in each of them?"
            return replace(where, question=Question("corners", words, (f"Yes, {n} holes",), found=n))
        if n != 4 or outline.odd:
            return replace(where, question=Question("corners", f"This side has {n} corners{curved}, they are lit. A hole in each of them?", (f"Yes, {n} holes",), found=n))
    if order.edge is None:
        return where
    spots = [c.inside(order.edge) for c in corners]
    if any(outline.nearest_side(at) < order.edge - 1e-6 * max(1.0, order.edge) for at in spots):
        return replace(where, question=Question("edge", f"{text(order.edge)} from the edges is too far: another edge would be nearer. How far from the edges?"))
    return _placed(order, shape, where, outline, spots, text, thinnest_mm)


def _measured(order: Order, shape: TopoDS_Shape, where: Found, outline: FaceOutline, text: Callable[[float], str], thinnest_mm: float, shown: Placement) -> Found:
    """A row, or one hole measured from named edges."""
    ways = _ways_on(outline, shown)
    row = order.place is Place.ROW
    if row and order.along not in ways:
        choices = tuple(words for way, words in ROW_WAYS.items() if way in ways)
        if not choices:
            return replace(where, question=Question("face", "On this side I can't tell which way a row runs. Click another side."))
        return replace(where, question=Question("along", "Which way does the row run?", choices))
    lines = {side: found[0] for side, way in ways.items() if len(found := outline.edges_facing(way)) == 1}
    question = _edge_question(order, outline, ways, lines)
    if question is not None:
        return replace(where, question=question)
    fixed = {of: mm for of, mm in ((order.edge_of, order.edge), (order.edge2_of, order.edge2)) if of in lines and mm is not None}
    if len(fixed) < len({order.edge_of, order.edge2_of} - {"", MIDDLE}):
        return where  # a distance is still missing
    first = order.along if row else order.edge_of
    along = (-ways[first][0], -ways[first][1])  # the way the row runs, or away from the first edge
    across = next((way for side, way in ways.items() if abs(way[0] * along[0] + way[1] * along[1]) < 0.5), (-along[1], along[0]))
    middle = [outline.middle[0] * w[0] + outline.middle[1] * w[1] for w in (along, across)]
    start = next((side for side in fixed if side in (first, OPPOSITE[first])), "")  # what the first hole is measured from
    beside = next((side for side in fixed if side != start), "")
    if not (start and beside) and not outline.evenly and not order.middle_ok:
        return replace(where, question=Question("middle", "This side has no clear middle, and the place is measured from it. Take the middle of its area?", ("Yes",)))

    def at_edge(side: str, way: tuple[float, float]) -> float:
        """The place along ``way`` that is the typed distance from the edge."""
        sign = ways[side][0] * way[0] + ways[side][1] * way[1]
        return sign * (lines[side] - fixed[side])

    v = at_edge(beside, across) if beside else middle[1]
    notes = list(where.notes)
    if not row:
        places = [at_edge(start, along)]
    else:
        n, (low, high) = order.count or 0, outline.reach(along)
        if n < 2 or order.spacing is None:
            return where
        gap = order.spacing
        if gap == EVENLY:
            gap = (high - low - 2.0 * fixed[start]) / (n - 1) if start else (high - low) / (n + 1)
            if gap <= 0.0:
                return replace(where, question=Question(_field_of(order, start), f"{text(fixed[start])} from the {start} edge leaves no room for the row. {_how_far(start)}"))
            notes.append(f"Spread evenly: {text(round(gap, 2))} from middle to middle.")
        if start:
            way = 1.0 if start == first else -1.0
            places = [at_edge(start, along) + way * i * float(gap) for i in range(n)]
            notes.append(f"The first hole is {text(fixed[start])} from the {start} edge.")
        else:
            places = [middle[0] + (i - (n - 1) / 2.0) * float(gap) for i in range(n)]
        notes.append(f"The row is {text(fixed[beside])} from the {beside} edge." if beside else "The row goes through the middle of the side.")
    spots = [(u * along[0] + v * across[0], u * along[1] + v * across[1]) for u in places]
    return _placed(order, shape, replace(where, notes=tuple(notes)), outline, spots, text, thinnest_mm, ask=_at_fault(order, outline, ways, fixed, row))


def _ways_on(outline: FaceOutline, shown: Placement) -> dict[str, tuple[float, float]]:
    """The ways that are seen as left, right, front ... and lie in this side, in its own coordinates."""
    out, back, plane = {}, shown.inverse(), outline.plane
    for side in _SEEN_ORDER:
        way = back.direction(WAYS[side])
        if abs(sum(a * b for a, b in zip(way, plane.normal, strict=True))) < 1e-6:
            out[side] = (sum(a * b for a, b in zip(way, plane.x_dir, strict=True)), sum(a * b for a, b in zip(way, plane.y_dir, strict=True)))
    return out


def _edge_question(order: Order, outline: FaceOutline, ways: dict[str, tuple[float, float]], lines: dict[str, float]) -> Question | None:
    """What is not clear about the edges it is measured from. An edge counts only if it is straight and the only one that looks that way."""
    row = order.place is Place.ROW
    if row and order.edge is None and not order.edge_of:
        return None  # a row in the middle

    def missing(side: str) -> str:
        if side not in ways:
            return f"This side has no {side} edge."
        return f"There are several edges at the {side} of this side." if outline.edges_facing(ways[side]) else f"There is no straight edge at the {side} of this side."

    if order.edge_of not in lines:
        if not lines:
            return Question("face", f"{missing(order.edge_of) if order.edge_of else 'This side has no straight edges to measure from.'} Click another side.")
        return Question("which_edge", f"{missing(order.edge_of) + ' ' if order.edge_of else ''}Which edge is it measured from?", tuple(side.capitalize() for side in lines))
    second = order.edge2_of
    if second == MIDDLE or second in lines and second not in (order.edge_of, OPPOSITE[order.edge_of]) or row and not second:
        return None
    others = [side for side in lines if side not in (order.edge_of, OPPOSITE[order.edge_of])]
    text = "And the other way?"
    if second == OPPOSITE[order.edge_of]:
        text = f"The {order.edge_of} and the {second} edge lie opposite each other, so only the {order.edge_of} one is used. And the other way?"
    elif second:
        text = f"{missing(second)} What is it measured from the other way?" if second not in lines else f"The {second} edge was typed twice. And the other way?"
    return Question("other_edge", text, ("In the middle", *(f"From the {side} edge" for side in others)))


def _how_far(side: str) -> str:
    return f"How far from the {side} edge?"


def _field_of(order: Order, side: str) -> str:
    return "edge" if side == order.edge_of else "edge2"


def _at_fault(order: Order, outline: FaceOutline, ways: dict[str, tuple[float, float]], fixed: dict[str, float], row: bool) -> Question:
    """What to ask again when the holes do not fit: the distance that is too short or too long, else the space between them."""
    wide = max(order.size or 0.0, order.rim_width or 0.0)
    for side, mm in fixed.items():
        low, high = outline.reach(ways[side])
        if mm <= wide / 2.0 + WALL_TOL_MM or mm >= high - low - wide / 2.0 - WALL_TOL_MM:
            return Question(_field_of(order, side), _how_far(side))
    if row:
        return Question("spacing", "How far apart, from middle to middle?", ("Spread them evenly",) if order.spacing != EVENLY else ())
    side = next(iter(fixed))
    return Question(_field_of(order, side), _how_far(side))


def _placed(
    order: Order, shape: TopoDS_Shape, where: Found, outline: FaceOutline, spots: list[tuple[float, float]], text: Callable[[float], str], thinnest_mm: float, *,
    ask: Question | None = None,
) -> Found:  # fmt: skip
    """``ask``: what is asked again when a hole does not fit there; without it, the usual question for the place."""
    plane = outline.plane
    points = tuple(plane.to_3d_tuple(*at) for at in spots)
    where = replace(where, lit=where.lit or points)
    if ask is None and order.place is Place.EACH_CORNER:
        ask = Question("edge", "How far from the edges?")

    def again(problem: str, other: Question) -> Found:
        question = ask or other
        return replace(where, question=replace(question, text=f"{problem} {question.text}"))

    head = order.rim_width if order.rim and order.rim_width is not None else 0.0
    radius, wide = (order.size or 0.0) / 2.0, max(order.size or 0.0, head)
    axis = tuple(-c for c in plane.normal)
    room = HoleRoom(shape, plane, axis, _FAR if order.depth in (None, THROUGH) else float(order.depth), wide / 2.0, radius)
    rooms = [room.room_at_the_start(at) for at in spots]
    if min(rooms) <= WALL_TOL_MM:
        words = "There is no material there." if len(spots) == 1 else "At that distance there is no material for one of the holes."
        return again(words, Question("click", "Click where the hole goes."))
    if order.size is None:
        return where
    wall = min(room.margin(at) for at in spots)
    what = f"A hole of {text(order.size)}" if wide == order.size else f"The room for the screw head, {text(round(wide, 2))} wide,"
    if wall <= WALL_TOL_MM:
        return again(f"{what} touches an edge there.", Question("size", "How wide is the hole?") if wide == order.size else Question("rim_width", "How wide is it?"))
    between = min((math.dist(a, b) - wide for i, a in enumerate(spots) for b in spots[i + 1 :]), default=math.inf)
    if between <= WALL_TOL_MM:
        return again(f"{'Holes of ' + text(order.size) if wide == order.size else 'The places for the screw heads'} touch each other there.", Question("edge", "How far from the edges?"))
    if order.depth is None or order.rim and order.rim_width is None:
        return where
    pieces = [room.material(at) for at in spots]
    bottom = min((p[0][1] for p in pieces if p), default=math.inf)
    question = _depth_question(order, bottom, text)
    if question is not None:
        return replace(where, question=question)
    notes = list(where.notes)
    thin = min(wall, between)
    if thin < thinnest_mm:
        notes.append(f"Only {text(thin)} of wall is left beside a hole. For your printer it should be {text(thinnest_mm)}.")
    if order.depth == THROUGH:
        walls = max(len(p) for p in pieces)
        if walls > 1:
            notes.append(f"All the way through goes through {walls} walls.")
    else:
        if float(order.depth) >= bottom - WALL_TOL_MM:
            notes.append(f"{text(float(order.depth))} deep goes all the way through: the part is {text(bottom)} thick there.")
        walls = max(sum(start < float(order.depth) - WALL_TOL_MM for start, _end in p) for p in pieces)
        if walls > 1:
            notes.append(f"{text(float(order.depth))} deep cuts into {walls} walls.")
    return replace(where, centers=points, notes=tuple(notes))


def _depth_question(order: Order, bottom: float, text: Callable[[float], str]) -> Question | None:
    """A depth that goes through although it must not, or that does not go with the room for the screw head. ``bottom``: how thick the part is there."""
    if order.blind and order.depth != THROUGH and float(order.depth) >= bottom - WALL_TOL_MM:  # type: ignore[arg-type]
        return Question("depth", f"{text(float(order.depth))} deep goes through: the part is {text(bottom)} thick there. How deep?")  # type: ignore[arg-type]
    if not order.rim or order.rim_width is None or order.size is None:
        return None
    if order.rim == COUNTERBORE:
        head = order.rim_depth or 0.0
    else:
        head = (order.rim_width - order.size) / 2.0 / math.tan(math.radians(order.rim_angle / 2.0))
    if head >= bottom - WALL_TOL_MM:
        thick = f"The part is {text(bottom)} thick there, so nothing is left for the screw head to rest on."
        return Question("rim_depth", f"{thick} How deep is the recess?") if order.rim == COUNTERBORE else Question("rim_width", f"{thick} How wide is the slanted rim?")
    if order.depth != THROUGH and float(order.depth) <= head + WALL_TOL_MM:  # type: ignore[arg-type]
        return Question("depth", f"The room for the screw head alone is {text(round(head, 2))} deep. How deep is the whole hole, measured from the surface?")
    return None

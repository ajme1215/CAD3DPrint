"""Where the holes of an order go on the part: which side, its corners, its middle, the clicked point. Ordinary code, no AI.

What is not clear becomes a question, and a hole that does not fit is never placed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

from OCP.TopoDS import TopoDS_Shape

from assistant.order import COUNTERBORE, EVENLY, MIDDLE, SEEN_FROM, THROUGH, Order, Place, Question
from assistant.phrases import OPPOSITE, ROW_WAYS
from cad_core.modeling.face_outline import FaceOutline, face_outline, faces_looking
from cad_core.modeling.hole_fit import WALL_TOL_MM, HoleRoom
from cad_core.modeling.operations import inspect_face
from cad_core.modeling.placement import Placement

Vec3 = tuple[float, float, float]
UV = tuple[float, float]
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
    # to round or slant (``assistant/edges.py``), in ``get_indexed_edges`` order; ``lit_edges``: also while something is still asked
    edges: tuple[int, ...] = ()
    lit_edges: tuple[int, ...] = ()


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

    def inside(other: Order) -> list[UV]:
        """Empty when another edge would be nearer."""
        mm = other.edge or 0.0
        spots = [c.inside(mm) for c in corners]
        return [] if any(outline.nearest_side(at) < mm - 1e-6 * max(1.0, mm) for at in spots) else spots

    spots = inside(order)
    if not spots:
        return replace(where, question=Question("edge", f"{text(order.edge)} from the edges is too far: another edge would be nearer. How far from the edges?"))
    edge = {"edge": ("How far from the edges?", _to_try(0.0, max(b - a for a, b in (outline.reach((1.0, 0.0)), outline.reach((0.0, 1.0)))) / 2.0))}
    return _placed(order, shape, where, outline, spots, text, thinnest_mm, _Again(inside, edge))


def _measured(order: Order, shape: TopoDS_Shape, where: Found, outline: FaceOutline, text: Callable[[float], str], thinnest_mm: float, shown: Placement) -> Found:
    """A row, or one hole measured from named edges."""
    ways, row = _ways_on(outline, shown), order.place is Place.ROW
    behind = "back" not in ways and sum(a * b for a, b in zip(shown.direction(outline.plane.normal), WAYS["back"], strict=True)) > 0.0
    if behind and "left" in ways and "right" in ways and {order.edge_of, order.edge2_of} & {"left", "right"}:
        if not order.seen_from:
            return replace(where, question=Question("seen_from", "This is the back of the part. Left and right as you see them from where?", SEEN_FROM))
        if order.seen_from == "back":
            ways["left"], ways["right"] = ways["right"], ways["left"]
    if row and order.along not in ways:
        choices = tuple(words for way, words in ROW_WAYS.items() if way in ways)
        if not choices:
            return replace(where, question=Question("face", "On this side I can't tell which way a row runs. Click another side."))
        return replace(where, question=Question("along", "Which way does the row run?", choices))
    lines = {side: found[0] for side, way in ways.items() if len(found := outline.edges_facing(way)) == 1}
    question = _edge_question(order, outline, ways, lines)
    if question is not None:
        return replace(where, question=question)
    if order.edge is None and order.edge_of or order.edge2 is None and order.edge2_of not in ("", MIDDLE):
        return where  # a distance is still missing
    if row and (order.count is None or order.count < 2 or order.spacing is None):
        return where
    axes = _axes(order, ways)
    if not (axes.start and axes.beside) and not outline.evenly and not order.middle_ok:
        return replace(where, question=Question("middle", "This side has no clear middle, and the place is measured from it. Take the middle of its area?", ("Yes",)))
    spots = _spots(order, outline, axes, ways, lines)
    notes = list(where.notes)
    if row:
        if order.spacing == EVENLY and len(spots) > 1:
            notes.append(f"Spread evenly: {text(round(math.dist(spots[0], spots[1]), 2))} from middle to middle.")
        if axes.start:
            notes.append(f"The first hole is {text(_fixed(order)[axes.start])} from the {axes.start} edge.")
        notes.append(f"The row is {text(_fixed(order)[axes.beside])} from the {axes.beside} edge." if axes.beside else "The row goes through the middle of the side.")
    again = _Again(lambda o: _spots(o, outline, axes, ways, lines), _keys(order, outline, ways), tuple(side.capitalize() for side in lines if side not in (order.along, OPPOSITE.get(order.along))))
    return _placed(order, shape, replace(where, notes=tuple(notes)), outline, spots, text, thinnest_mm, again)


@dataclass(frozen=True, slots=True)
class _Axes:
    """``along``: the way the row runs, or away from the first edge. ``start``: the edge the first hole is measured from, ``beside``: the one
    the whole row is measured from; "" for the middle."""

    along: UV
    across: UV
    start: str
    beside: str


def _fixed(order: Order) -> dict[str, float]:
    return {of: mm for of, mm in ((order.edge_of, order.edge), (order.edge2_of, order.edge2)) if of not in ("", MIDDLE) and mm is not None}


def _axes(order: Order, ways: dict[str, UV]) -> _Axes:
    first = order.along if order.place is Place.ROW else order.edge_of
    along = (-ways[first][0], -ways[first][1])
    across = next((way for way in ways.values() if abs(way[0] * along[0] + way[1] * along[1]) < 0.5), (-along[1], along[0]))
    start = next((side for side in _fixed(order) if side in (first, OPPOSITE[first])), "")
    return _Axes(along, across, start, next((side for side in _fixed(order) if side != start), ""))


def _spots(order: Order, outline: FaceOutline, axes: _Axes, ways: dict[str, UV], lines: dict[str, float]) -> list[UV]:
    """The middles of the holes; empty when there is no room at all for the row."""
    fixed, along, across = _fixed(order), axes.along, axes.across

    def at_edge(side: str, way: UV) -> float:
        """The place along ``way`` that is the typed distance from the edge."""
        return (ways[side][0] * way[0] + ways[side][1] * way[1]) * (lines[side] - fixed[side])

    middle = [outline.middle[0] * w[0] + outline.middle[1] * w[1] for w in (along, across)]
    v = at_edge(axes.beside, across) if axes.beside else middle[1]
    if order.place is not Place.ROW:
        places = [at_edge(axes.start, along)]
    else:
        n, gap = order.count or 0, order.spacing
        first = at_edge(axes.start, along) if axes.start else 0.0
        way = 1.0 if axes.start in ("", order.along) else -1.0
        if gap == EVENLY:
            low, high = outline.inside(along, across, v, first if axes.start else middle[0])
            gap = ((high - first if way > 0 else first - low) - fixed[axes.start]) / (n - 1) if axes.start else (high - low) / (n + 1)
            if gap <= 0.0:
                return []
            first = first if axes.start else low + gap
        elif not axes.start:
            first = middle[0] - (n - 1) / 2.0 * float(gap)  # type: ignore[arg-type]
        places = [first + way * i * float(gap) for i in range(n)]  # type: ignore[arg-type]
    return [(u * along[0] + v * across[0], u * along[1] + v * across[1]) for u in places]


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


@dataclass(frozen=True, slots=True)
class _Again:
    """What can be asked again when the holes do not fit. ``spots``: where they would go with another order. ``keys``: the questions, the
    likeliest first, each with sizes to try. ``edges``: what a row can be measured from instead."""

    spots: Callable[[Order], list[UV]]
    keys: dict[str, tuple[str, list[float]]]
    edges: tuple[str, ...] = ()


def _to_try(low: float, high: float) -> list[float]:
    return [low + (high - low) * k / 24.0 for k in range(1, 25)] if high > low else []


def _keys(order: Order, outline: FaceOutline, ways: dict[str, UV]) -> dict[str, tuple[str, list[float]]]:
    wide = max(order.size or 0.0, order.rim_width or 0.0)
    out: dict[str, tuple[str, list[float]]] = {}
    if order.place is Place.ROW:
        low, high = outline.reach(ways[order.along])
        out["spacing"] = ("How far apart, from middle to middle?", _to_try(wide, high - low))
    for key, side in (("edge", order.edge_of), ("edge2", order.edge2_of)):
        if side not in ("", MIDDLE):
            low, high = outline.reach(ways[side])
            out[key] = (f"How far from the {side} edge?", _to_try(wide / 2.0, high - low))
    if order.place is Place.ROW:
        out["how_many"] = ("How many holes are in the row?", [float(n) for n in range(2, order.count or 0)])
    return out


def _ask_again(order: Order, again: _Again, fits: Callable[[Order], bool]) -> Question:
    """A question that has an answer: with one of the sizes that are tried the holes do fit."""
    for key, (words, values) in again.keys.items():
        orders = [replace(order, count=int(v)) if key == "how_many" else replace(order, **{key: v}) for v in values]
        choices = ("Spread them evenly",) if key == "spacing" and order.spacing != EVENLY else ()
        if any(fits(o) for o in orders):
            return Question(key, words, choices)
    if order.size is not None:
        if order.rim and order.rim_width is not None and any(fits(replace(order, rim_width=order.size + (order.rim_width - order.size) * k)) for k in (0.9, 0.6, 0.3, 0.1)):
            return Question("rim_width", "How wide is it?")
        if any(fits(replace(order, size=order.size * k, rim_width=None)) for k in (0.9, 0.7, 0.5, 0.3, 0.1, 0.03)):
            return Question("size", "How wide is the hole?")
    if order.place in (Place.HERE, Place.MIDDLE):
        return Question("click", "Click where the hole goes.")
    if order.place is Place.ROW and not order.edge_of and again.edges:
        return Question("which_edge", "Which edge should the row be measured from?", again.edges)
    return Question("face", "Click another side.")


def _misfit(order: Order, room: HoleRoom, spots: list[UV], text: Callable[[float], str]) -> str:
    """Why the holes cannot be there, in words; "" when they can."""
    if not spots:
        return "There is no room for the row."
    if any(room.room_at_the_start(at) <= WALL_TOL_MM for at in spots):
        return "There is no material there." if len(spots) == 1 else "At that distance there is no material for one of the holes."
    if order.size is None:
        return ""
    head = order.rim_width if order.rim and order.rim_width is not None else 0.0
    wide = max(order.size, head)
    if any(room.margin(at) <= WALL_TOL_MM for at in spots):
        return f"{f'A hole of {text(order.size)}' if wide == order.size else f'The room for the screw head, {text(round(wide, 2))} wide,'} touches an edge there."
    if _between(spots, wide) <= WALL_TOL_MM:
        return f"{f'Holes of {text(order.size)}' if wide == order.size else 'The places for the screw heads'} touch each other there."
    return ""


def _between(spots: list[UV], wide: float) -> float:
    return min((math.dist(a, b) - wide for i, a in enumerate(spots) for b in spots[i + 1 :]), default=math.inf)


def _placed(
    order: Order, shape: TopoDS_Shape, where: Found, outline: FaceOutline, spots: list[UV], text: Callable[[float], str], thinnest_mm: float, again: _Again | None = None,
) -> Found:  # fmt: skip
    """``again``: what is asked again when a hole does not fit there; without it, the usual questions for the place."""
    plane = outline.plane
    points = tuple(plane.to_3d_tuple(*at) for at in spots)
    where = replace(where, lit=where.lit or points)
    again = again or _Again(lambda _order: spots, {})
    axis = tuple(-c for c in plane.normal)
    room = HoleRoom(shape, plane, axis, _FAR if order.depth in (None, THROUGH) else float(order.depth), 0.0, 0.0)

    def misfit(other: Order, there: list[UV]) -> str:
        room.radius = (other.size or 0.0) / 2.0
        room.start_radius = max(room.radius, (other.rim_width or 0.0) / 2.0 if other.rim else 0.0)
        return _misfit(other, room, there, text)

    problem = misfit(order, spots)
    if problem:
        question = _ask_again(order, again, lambda other: not misfit(other, again.spots(other)))
        return replace(where, question=replace(question, text=f"{problem} {question.text}"))
    if order.size is None or order.depth is None or order.rim and order.rim_width is None:
        return where
    question = _depth_question(order, room, spots, text)
    if question is not None:
        return replace(where, question=question)
    notes = list(where.notes)
    thin = min(min(room.margin(at) for at in spots), _between(spots, 2.0 * room.start_radius))
    if thin < thinnest_mm:
        notes.append(f"Only {text(thin)} of wall is left beside a hole. For your printer it should be {text(thinnest_mm)}.")
    pieces = [room.material(at) for at in spots]
    if order.depth == THROUGH:
        walls = max(len(p) for p in pieces)
        if walls > 1:
            notes.append(f"All the way through goes through {walls} walls.")
    else:
        bottom = min(room.thickness(at, room.radius) for at in spots)
        if float(order.depth) >= bottom - WALL_TOL_MM:
            notes.append(f"{text(float(order.depth))} deep goes all the way through: the part is {text(bottom)} thick there.")
        walls = max(sum(start < float(order.depth) - WALL_TOL_MM for start, _end in p) for p in pieces)
        if walls > 1:
            notes.append(f"{text(float(order.depth))} deep cuts into {walls} walls.")
    return replace(where, centers=points, notes=tuple(notes))


def _depth_question(order: Order, room: HoleRoom, spots: list[UV], text: Callable[[float], str]) -> Question | None:
    """A depth that goes through although it must not, or that does not go with the room for the screw head."""
    if order.blind and order.depth != THROUGH:
        bottom = min(room.thickness(at, room.radius) for at in spots)
        if float(order.depth) >= bottom - WALL_TOL_MM:  # type: ignore[arg-type]
            return Question("depth", f"{text(float(order.depth))} deep goes through: the part is {text(bottom)} thick there. How deep?")  # type: ignore[arg-type]
    if not order.rim or order.rim_width is None or order.size is None:
        return None
    bore = order.rim == COUNTERBORE
    head = (order.rim_depth or 0.0) if bore else (order.rim_width - order.size) / 2.0 / math.tan(math.radians(order.rim_angle / 2.0))
    if any(room.head_breaks_out(at, head, straight=bore) for at in spots):
        thick = f"The part is {text(min(room.thickness(at, room.start_radius) for at in spots))} thick there, so nothing is left for the screw head to rest on."
        return Question("rim_depth", f"{thick} How deep is the recess?") if bore else Question("rim_width", f"{thick} How wide is the slanted rim?")
    if order.depth != THROUGH and float(order.depth) <= head + WALL_TOL_MM:  # type: ignore[arg-type]
        return Question("depth", f"The room for the screw head alone is {text(round(head, 2))} deep. How deep is the whole hole, measured from the surface?")
    return None

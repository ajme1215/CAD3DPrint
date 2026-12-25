"""Where the holes of an order go on the part: which side, its corners, its middle, the clicked point. Ordinary code, no AI.

What is not clear becomes a question, and a hole that does not fit is never placed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

from OCP.TopoDS import TopoDS_Shape

from assistant.order import THROUGH, Order, Place, Question
from cad_core.modeling.face_outline import FaceOutline, face_outline, faces_looking
from cad_core.modeling.hole_fit import WALL_TOL_MM, HoleRoom
from cad_core.modeling.operations import inspect_face
from cad_core.modeling.placement import Placement

Vec3 = tuple[float, float, float]
WAYS: dict[str, Vec3] = {"top": (0, 0, 1), "bottom": (0, 0, -1), "left": (-1, 0, 0), "right": (1, 0, 0), "front": (0, -1, 0), "back": (0, 1, 0)}
_FAR = 1e7


@dataclass(frozen=True, slots=True)
class Click:
    """Where the user clicked on the part: ``face`` in ``get_indexed_faces`` order, ``point`` in mm as the part is drawn."""

    face: int
    point: Vec3 | None = None


@dataclass(frozen=True, slots=True)
class Found:
    """``centers``: the middles of the holes, empty until everything about them is known. ``lit``: places to light up. ``question``: what
    has to be answered first: "face" (click a side), "click" (click a point), "corners", "middle", or a size that does not fit."""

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


def _placed(order: Order, shape: TopoDS_Shape, where: Found, outline: FaceOutline, spots: list[tuple[float, float]], text: Callable[[float], str], thinnest_mm: float) -> Found:
    plane = outline.plane
    points = tuple(plane.to_3d_tuple(*at) for at in spots)
    where = replace(where, lit=where.lit or points)
    corners = order.place is Place.EACH_CORNER
    elsewhere = "face" if corners else "click"
    radius = (order.size or 0.0) / 2.0
    axis = tuple(-c for c in plane.normal)
    room = HoleRoom(shape, plane, axis, _FAR if order.depth in (None, THROUGH) else float(order.depth), radius, radius)
    rooms = [room.room_at_the_start(at) for at in spots]
    if min(rooms) <= WALL_TOL_MM:
        words = "At that distance from the edges there is no material for one of the holes. How far from the edges?" if corners else "There is no material there. Click where the hole goes."
        return replace(where, question=Question("edge" if corners else elsewhere, words))
    if order.size is None:
        return where
    size = text(order.size)
    wall = min(room.margin(at) for at in spots)
    if wall <= WALL_TOL_MM:
        if corners:
            return replace(where, question=Question("edge", f"A hole of {size} touches an edge there. How far from the edges?"))
        return replace(where, question=Question("size", f"A hole of {size} touches an edge there. How wide is the hole?"))
    between = min((math.dist(a, b) - order.size for i, a in enumerate(spots) for b in spots[i + 1 :]), default=math.inf)
    if between <= WALL_TOL_MM:
        return replace(where, question=Question("edge", f"Holes of {size} touch each other there. How far from the edges?"))
    if order.depth is None:
        return where
    notes = list(where.notes)
    thin = min(wall, between)
    if thin < thinnest_mm:
        notes.append(f"Only {text(thin)} of wall is left beside a hole. For your printer it should be {text(thinnest_mm)}.")
    pieces = [room.material(at) for at in spots]
    if order.depth == THROUGH:
        walls = max(len(p) for p in pieces)
        if walls > 1:
            notes.append(f"All the way through goes through {walls} walls.")
    else:
        bottom = min((p[0][1] for p in pieces if p), default=math.inf)
        if float(order.depth) >= bottom - WALL_TOL_MM:
            notes.append(f"{text(float(order.depth))} deep goes all the way through: the part is {text(bottom)} thick there.")
        walls = max(sum(start < float(order.depth) - WALL_TOL_MM for start, _end in p) for p in pieces)
        if walls > 1:
            notes.append(f"{text(float(order.depth))} deep cuts into {walls} walls.")
    return replace(where, centers=points, notes=tuple(notes))

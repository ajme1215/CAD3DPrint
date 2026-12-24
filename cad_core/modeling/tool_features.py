"""Stage 2 features of the history tree: Measure, and the tools that follow it."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from cad_core.modeling.edge_refs import EdgeRef
from cad_core.modeling.face_picks import FacePick
from cad_core.modeling.placement import Placement, Put
from cad_core.modeling.references import FaceRef
from cad_core.units import Angle, Length

#: An edge or a face the user clicked
Pick = EdgeRef | FacePick

#: Directions / axes of a pattern: through the origin along X, Y, Z, or a clicked edge (``edge``)
AXES = ("X", "Y", "Z", "edge")
MIN_COPIES, MAX_COPIES = 2, 200


def pick_to_dict(pick: Pick) -> dict[str, Any]:
    return {"kind": "edge" if isinstance(pick, EdgeRef) else "face", **pick.to_dict()}


def pick_from_dict(data: dict[str, Any]) -> Pick:
    return EdgeRef.from_dict(data) if data["kind"] == "edge" else FacePick.from_dict(data)


@dataclass(slots=True)
class MeasureFeature:
    """One or two picked edges / faces. Measured again at every rebuild, on the body as it is at this place in the
    history; it never changes the body. The result is in ``BuildResult.measurements``."""

    id: str
    name: str
    picks: list[Pick] = field(default_factory=list)
    body_name: str = "Main"
    suppressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "measure",
            "id": self.id,
            "name": self.name,
            "picks": [pick_to_dict(p) for p in self.picks],
            "body_name": self.body_name,
            "suppressed": self.suppressed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeasureFeature:
        return cls(
            id=data["id"],
            name=data["name"],
            picks=[pick_from_dict(p) for p in data.get("picks") or []],
            body_name=data.get("body_name", "Main"),
            suppressed=bool(data.get("suppressed", False)),
        )


@dataclass(slots=True)
class MirrorFeature:
    """A mirrored copy of features (``sources``: their ids) or, with no sources, of the whole body, added to it.
    ``plane``: an origin plane (a fixed reference) or a flat face of the model."""

    id: str
    name: str
    plane: FaceRef
    sources: list[str] = field(default_factory=list)
    body_name: str = "Main"
    suppressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "mirror",
            "id": self.id,
            "name": self.name,
            "plane": self.plane.to_dict(),
            "sources": list(self.sources),
            "body_name": self.body_name,
            "suppressed": self.suppressed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MirrorFeature:
        return cls(
            id=data["id"],
            name=data["name"],
            plane=FaceRef.from_dict(data["plane"]),
            sources=[str(s) for s in data.get("sources") or []],
            body_name=data.get("body_name", "Main"),
            suppressed=bool(data.get("suppressed", False)),
        )


@dataclass(slots=True)
class LinearPatternFeature:
    """``count`` times the source features (or the whole body with no sources), the original included, ``spacing``
    apart along ``axis`` (``AXES``; "edge": the straight ``edge``), or against it when ``reverse``."""

    id: str
    name: str
    spacing: Length
    count: int = 2
    axis: str = "X"
    edge: EdgeRef | None = None
    reverse: bool = False
    sources: list[str] = field(default_factory=list)
    body_name: str = "Main"
    suppressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "linear_pattern",
            "id": self.id,
            "name": self.name,
            "spacing": self.spacing.to_dict(),
            "count": self.count,
            "axis": self.axis,
            "edge": self.edge.to_dict() if self.edge is not None else None,
            "reverse": self.reverse,
            "sources": list(self.sources),
            "body_name": self.body_name,
            "suppressed": self.suppressed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LinearPatternFeature:
        edge = data.get("edge")
        return cls(
            id=data["id"],
            name=data["name"],
            spacing=Length.from_dict(data["spacing"]),
            count=int(data.get("count", 2)),
            axis=str(data.get("axis", "X")),
            edge=EdgeRef.from_dict(edge) if edge else None,
            reverse=bool(data.get("reverse", False)),
            sources=[str(s) for s in data.get("sources") or []],
            body_name=data.get("body_name", "Main"),
            suppressed=bool(data.get("suppressed", False)),
        )


@dataclass(slots=True)
class CircularPatternFeature:
    """``count`` times the source features (or the whole body with no sources), the original included, spread over
    ``angle`` about ``axis`` (``AXES``; "edge": along a straight ``edge`` or through the centre of a round one). A full
    turn spaces them evenly all round; a smaller angle goes from the first to the last."""

    id: str
    name: str
    angle: Angle = field(default_factory=lambda: Angle.from_degrees(360.0))
    count: int = 4
    axis: str = "Z"
    edge: EdgeRef | None = None
    reverse: bool = False
    sources: list[str] = field(default_factory=list)
    body_name: str = "Main"
    suppressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "circular_pattern",
            "id": self.id,
            "name": self.name,
            "angle": self.angle.to_dict(),
            "count": self.count,
            "axis": self.axis,
            "edge": self.edge.to_dict() if self.edge is not None else None,
            "reverse": self.reverse,
            "sources": list(self.sources),
            "body_name": self.body_name,
            "suppressed": self.suppressed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CircularPatternFeature:
        edge = data.get("edge")
        return cls(
            id=data["id"],
            name=data["name"],
            angle=Angle.from_dict(data["angle"]),
            count=int(data.get("count", 4)),
            axis=str(data.get("axis", "Z")),
            edge=EdgeRef.from_dict(edge) if edge else None,
            reverse=bool(data.get("reverse", False)),
            sources=[str(s) for s in data.get("sources") or []],
            body_name=data.get("body_name", "Main"),
            suppressed=bool(data.get("suppressed", False)),
        )


@dataclass(slots=True)
class ShellFeature:
    """The body hollowed with walls of ``thickness``, measured to the inside; the picked faces (``picks``) are open."""

    id: str
    name: str
    thickness: Length
    picks: list[FacePick] = field(default_factory=list)
    body_name: str = "Main"
    suppressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "shell",
            "id": self.id,
            "name": self.name,
            "thickness": self.thickness.to_dict(),
            "faces": [p.to_dict() for p in self.picks],
            "body_name": self.body_name,
            "suppressed": self.suppressed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShellFeature:
        return cls(
            id=data["id"],
            name=data["name"],
            thickness=Length.from_dict(data["thickness"]),
            picks=[FacePick.from_dict(p) for p in data.get("faces") or []],
            body_name=data.get("body_name", "Main"),
            suppressed=bool(data.get("suppressed", False)),
        )


@dataclass(slots=True)
class PlaneFeature:
    """A plane ``offset`` away from ``base`` (an origin plane, a flat face or another offset plane), along the base's
    normal; negative goes the other way. It is there to sketch on and to mirror about; it never changes a body."""

    id: str
    name: str
    base: FaceRef
    offset: Length
    suppressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "plane",
            "id": self.id,
            "name": self.name,
            "base": self.base.to_dict(),
            "offset": self.offset.to_dict(),
            "suppressed": self.suppressed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlaneFeature:
        return cls(
            id=data["id"],
            name=data["name"],
            base=FaceRef.from_dict(data["base"]),
            offset=Length.from_dict(data["offset"]),
            suppressed=bool(data.get("suppressed", False)),
        )


@dataclass(slots=True)
class TextFeature:
    """Letters on a flat ``face``, standing ``depth`` out of it or, with ``cut``, going that deep into it. ``height``: of a
    capital letter. ``x`` / ``y``: the middle of the text on the plane of the face, like a point of a sketch on that face;
    ``angle`` turns the text about it, against the clock. ``face`` is None until a face is clicked."""

    id: str
    name: str
    text: str
    height: Length
    depth: Length
    cut: bool = False
    x: Length = field(default_factory=lambda: Length.from_mm(0.0))
    y: Length = field(default_factory=lambda: Length.from_mm(0.0))
    angle: Angle = field(default_factory=lambda: Angle.from_degrees(0.0))
    face: FaceRef | None = None
    body_name: str = "Main"
    suppressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "text",
            "id": self.id,
            "name": self.name,
            "text": self.text,
            "height": self.height.to_dict(),
            "depth": self.depth.to_dict(),
            "cut": self.cut,
            "x": self.x.to_dict(),
            "y": self.y.to_dict(),
            "angle": self.angle.to_dict(),
            "face": self.face.to_dict() if self.face is not None else None,
            "body_name": self.body_name,
            "suppressed": self.suppressed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextFeature:
        face = data.get("face")
        return cls(
            id=data["id"],
            name=data["name"],
            text=str(data["text"]),
            height=Length.from_dict(data["height"]),
            depth=Length.from_dict(data["depth"]),
            cut=bool(data.get("cut", False)),
            x=Length.from_dict(data["x"]),
            y=Length.from_dict(data["y"]),
            angle=Angle.from_dict(data["angle"]),
            face=FaceRef.from_dict(face) if face else None,
            body_name=data.get("body_name", "Main"),
            suppressed=bool(data.get("suppressed", False)),
        )


@dataclass(frozen=True, slots=True)
class RoundPick:
    """A clicked rod or hole: a point on its axis halfway along, the axis, its radius, and which of the two it is. It is found
    again by its axis, so its width and length may change (``thread_ops.find_round``), and it moves with its sketch
    (``thread_ops.follow_sketch``)."""

    point_mm: tuple[float, float, float]
    axis: tuple[float, float, float]
    radius_mm: float
    inside: bool
    #: Which one in the row of rods (or holes) on this axis, and how many there were
    place: int = 0
    places: int = 0
    #: The sketch point the axis goes through, and how far from the sketch ``point_mm`` is
    sketch_id: str | None = None
    point_id: str | None = None
    along_mm: float = 0.0
    #: Where its body had been moved to when it was picked (None: it was not)
    put: Put | None = None
    #: The feature that used the sketch, when that was moved after it: the sketch itself stays where it is
    made_by: str | None = None

    def moved(self, move: Placement) -> RoundPick:
        return replace(self, point_mm=move.point(self.point_mm), axis=move.direction(self.axis))

    def to_dict(self) -> dict[str, Any]:
        data = {
            "point_mm": list(self.point_mm), "axis": list(self.axis), "radius_mm": self.radius_mm, "inside": self.inside,
            "place": self.place, "places": self.places, "sketch_id": self.sketch_id, "point_id": self.point_id,
            "along_mm": self.along_mm,
        }
        if self.put is not None:
            data["put"] = self.put.to_dict()
        if self.made_by is not None:
            data["made_by"] = self.made_by
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoundPick:
        point, axis = (tuple(float(v) for v in data[key]) for key in ("point_mm", "axis"))
        return cls(  # type: ignore[arg-type]
            point, axis, float(data["radius_mm"]), bool(data["inside"]), int(data.get("place", 0)), int(data.get("places", 0)),
            data.get("sketch_id"), data.get("point_id"), float(data.get("along_mm", 0.0)), Put.from_dict(data.get("put")),
            data.get("made_by"),
        )


@dataclass(slots=True)
class ThreadFeature:
    """A metric thread on a rod or in a hole. ``gap``: the room between a printed screw and a printed nut, on every side of the
    thread; each part gives half of it. Along the ``whole`` face, or ``length`` from its open end (``other_end``: from the
    other one). ``metal``: the other part is a metal one, so this part gives the whole gap."""

    id: str
    name: str
    size: str
    gap: Length
    length: Length
    whole: bool = True
    other_end: bool = False
    metal: bool = False
    face: RoundPick | None = None
    body_name: str = "Main"
    suppressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "thread",
            "id": self.id,
            "name": self.name,
            "size": self.size,
            "gap": self.gap.to_dict(),
            "length": self.length.to_dict(),
            "whole": self.whole,
            "other_end": self.other_end,
            "metal": self.metal,
            "face": self.face.to_dict() if self.face is not None else None,
            "body_name": self.body_name,
            "suppressed": self.suppressed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThreadFeature:
        face = data.get("face")
        return cls(
            id=data["id"],
            name=data["name"],
            size=str(data["size"]),
            gap=Length.from_dict(data["gap"]),
            length=Length.from_dict(data["length"]),
            whole=bool(data.get("whole", True)),
            other_end=bool(data.get("other_end", False)),
            metal=bool(data.get("metal", False)),
            face=RoundPick.from_dict(face) if face else None,
            body_name=data.get("body_name", "Main"),
            suppressed=bool(data.get("suppressed", False)),
        )


#: What a Move turns the body about
TURN_ABOUT = ("middle", "origin")


def _no_turn() -> Angle:
    return Angle.from_degrees(0.0)


@dataclass(slots=True)
class MoveFeature:
    """Moves the whole body: turned by ``rx``, then ``ry``, then ``rz`` about lines along X, Y and Z through its ``middle`` or the
    ``origin`` (``about``), against the clock when looking at the tip of the arrow; then shifted by ``dx``, ``dy``, ``dz``."""

    id: str
    name: str
    dx: Length = field(default_factory=lambda: Length.from_mm(0.0))
    dy: Length = field(default_factory=lambda: Length.from_mm(0.0))
    dz: Length = field(default_factory=lambda: Length.from_mm(0.0))
    rx: Angle = field(default_factory=_no_turn)
    ry: Angle = field(default_factory=_no_turn)
    rz: Angle = field(default_factory=_no_turn)
    about: str = "middle"
    body_name: str = "Main"
    suppressed: bool = False

    def __post_init__(self) -> None:
        if self.about not in TURN_ABOUT:
            raise ValueError(f"Unknown middle of a turn {self.about!r} (expected one of {TURN_ABOUT})")

    @property
    def shift_mm(self) -> tuple[float, float, float]:
        return self.dx.mm, self.dy.mm, self.dz.mm

    @property
    def turn_deg(self) -> tuple[float, float, float]:
        return self.rx.degrees, self.ry.degrees, self.rz.degrees

    def to_dict(self) -> dict[str, Any]:
        numbers = {key: getattr(self, key).to_dict() for key in ("dx", "dy", "dz", "rx", "ry", "rz")}
        return {
            "type": "move", "id": self.id, "name": self.name, **numbers, "about": self.about, "body_name": self.body_name,
            "suppressed": self.suppressed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MoveFeature:
        return cls(
            data["id"], data["name"], *(Length.from_dict(data[key]) for key in ("dx", "dy", "dz")),
            *(Angle.from_dict(data[key]) for key in ("rx", "ry", "rz")), about=str(data.get("about", "middle")),
            body_name=data.get("body_name", "Main"), suppressed=bool(data.get("suppressed", False)),
        )

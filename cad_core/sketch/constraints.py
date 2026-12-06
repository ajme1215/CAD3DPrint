"""2D geometric and dimensional constraints for parametric sketches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cad_core.units import Angle, Length


@dataclass(slots=True)
class CoincidentConstraint:
    id: str
    point_a_id: str
    point_b_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": "coincident", "id": self.id, "point_a_id": self.point_a_id, "point_b_id": self.point_b_id}


@dataclass(slots=True)
class FixedPointConstraint:
    id: str
    point_id: str
    x: float
    y: float

    def to_dict(self) -> dict[str, Any]:
        return {"type": "fixed_point", "id": self.id, "point_id": self.point_id, "x": self.x, "y": self.y}


@dataclass(slots=True)
class HorizontalConstraint:
    id: str
    line_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": "horizontal", "id": self.id, "line_id": self.line_id}


@dataclass(slots=True)
class VerticalConstraint:
    id: str
    line_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": "vertical", "id": self.id, "line_id": self.line_id}


@dataclass(slots=True)
class PerpendicularConstraint:
    id: str
    line_a_id: str
    line_b_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": "perpendicular", "id": self.id, "line_a_id": self.line_a_id, "line_b_id": self.line_b_id}


@dataclass(slots=True)
class ParallelConstraint:
    id: str
    line_a_id: str
    line_b_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": "parallel", "id": self.id, "line_a_id": self.line_a_id, "line_b_id": self.line_b_id}


@dataclass(slots=True)
class TangentConstraint:
    """Enforces tangency between a line and a circle/arc (or two circles/arcs)."""

    id: str
    entity_a_id: str
    entity_b_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": "tangent", "id": self.id, "entity_a_id": self.entity_a_id, "entity_b_id": self.entity_b_id}


@dataclass(slots=True)
class EqualConstraint:
    """Enforces equal length (lines) or equal radius (circles/arcs)."""

    id: str
    entity_a_id: str
    entity_b_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": "equal", "id": self.id, "entity_a_id": self.entity_a_id, "entity_b_id": self.entity_b_id}


@dataclass(slots=True)
class ConcentricConstraint:
    id: str
    entity_a_id: str
    entity_b_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": "concentric", "id": self.id, "entity_a_id": self.entity_a_id, "entity_b_id": self.entity_b_id}


@dataclass(slots=True)
class PointOnLineConstraint:
    id: str
    point_id: str
    line_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": "point_on_line", "id": self.id, "point_id": self.point_id, "line_id": self.line_id}


@dataclass(slots=True)
class PointOnCircleConstraint:
    id: str
    point_id: str
    circle_or_arc_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "point_on_circle",
            "id": self.id,
            "point_id": self.point_id,
            "circle_or_arc_id": self.circle_or_arc_id,
        }


@dataclass(slots=True)
class DistanceConstraint:
    id: str
    point_a_id: str
    point_b_id: str
    distance: Length
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "distance",
            "id": self.id,
            "point_a_id": self.point_a_id,
            "point_b_id": self.point_b_id,
            "distance": self.distance.to_dict(),
            "name": self.name,
        }


@dataclass(slots=True)
class LineLengthConstraint:
    id: str
    line_id: str
    length: Length
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "line_length",
            "id": self.id,
            "line_id": self.line_id,
            "length": self.length.to_dict(),
            "name": self.name,
        }


@dataclass(slots=True)
class HorizontalDistanceConstraint:
    """Signed or unsigned horizontal delta: x_b - x_a == distance."""

    id: str
    point_a_id: str
    point_b_id: str
    distance: Length
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "horizontal_distance",
            "id": self.id,
            "point_a_id": self.point_a_id,
            "point_b_id": self.point_b_id,
            "distance": self.distance.to_dict(),
            "name": self.name,
        }


@dataclass(slots=True)
class VerticalDistanceConstraint:
    """Signed vertical delta: y_b - y_a == distance."""

    id: str
    point_a_id: str
    point_b_id: str
    distance: Length
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "vertical_distance",
            "id": self.id,
            "point_a_id": self.point_a_id,
            "point_b_id": self.point_b_id,
            "distance": self.distance.to_dict(),
            "name": self.name,
        }


@dataclass(slots=True)
class RadiusConstraint:
    id: str
    entity_id: str
    radius: Length
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "radius",
            "id": self.id,
            "entity_id": self.entity_id,
            "radius": self.radius.to_dict(),
            "name": self.name,
        }


@dataclass(slots=True)
class DiameterConstraint:
    id: str
    entity_id: str
    diameter: Length
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "diameter",
            "id": self.id,
            "entity_id": self.entity_id,
            "diameter": self.diameter.to_dict(),
            "name": self.name,
        }


@dataclass(slots=True)
class AngleConstraint:
    """Unsigned angle between two lines in degrees (0..180)."""

    id: str
    line_a_id: str
    line_b_id: str
    angle: Angle
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "angle",
            "id": self.id,
            "line_a_id": self.line_a_id,
            "line_b_id": self.line_b_id,
            "angle": self.angle.to_dict(),
            "name": self.name,
        }


@dataclass(slots=True)
class MidpointConstraint:
    """The point lies at the midpoint of the line (2 equations)."""

    id: str
    point_id: str
    line_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": "midpoint", "id": self.id, "point_id": self.point_id, "line_id": self.line_id}


@dataclass(slots=True)
class SymmetricConstraint:
    """Points a and b are mirror images about the (infinite) line (2 equations)."""

    id: str
    point_a_id: str
    point_b_id: str
    line_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "symmetric",
            "id": self.id,
            "point_a_id": self.point_a_id,
            "point_b_id": self.point_b_id,
            "line_id": self.line_id,
        }


@dataclass(slots=True)
class HorizontalPointsConstraint:
    """Two points share the same y (horizontally aligned)."""

    id: str
    point_a_id: str
    point_b_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": "horizontal_points", "id": self.id, "point_a_id": self.point_a_id, "point_b_id": self.point_b_id}


@dataclass(slots=True)
class VerticalPointsConstraint:
    """Two points share the same x (vertically aligned)."""

    id: str
    point_a_id: str
    point_b_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": "vertical_points", "id": self.id, "point_a_id": self.point_a_id, "point_b_id": self.point_b_id}


@dataclass(slots=True)
class FixedRadiusConstraint:
    """Locks a circle's radius (used by Fix on a circle, together with a FixedPoint on its center)."""

    id: str
    entity_id: str
    radius: float

    def to_dict(self) -> dict[str, Any]:
        return {"type": "fixed_radius", "id": self.id, "entity_id": self.entity_id, "radius": self.radius}


@dataclass(slots=True)
class DirectionAngleConstraint:
    """Undirected angle of a line against the sketch +X axis, in degrees (a line at 30 deg also satisfies 210)."""

    id: str
    line_id: str
    angle: Angle
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "direction_angle",
            "id": self.id,
            "line_id": self.line_id,
            "angle": self.angle.to_dict(),
            "name": self.name,
        }


@dataclass(slots=True)
class PointLineDistanceConstraint:
    """Perpendicular distance from a point to the (infinite) line through a line entity."""

    id: str
    point_id: str
    line_id: str
    distance: Length
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "point_line_distance",
            "id": self.id,
            "point_id": self.point_id,
            "line_id": self.line_id,
            "distance": self.distance.to_dict(),
            "name": self.name,
        }


@dataclass(slots=True)
class OffsetConstraint:
    """One linked offset distance for a whole chain: each (source, offset) entity pair is ``distance`` apart.

    Line pairs: the offset line's start point is ``distance`` from the source line (pair it with a
    ParallelConstraint). Circle / arc pairs: their radii differ by ``distance`` (pair with Concentric).
    """

    id: str
    pairs: list[tuple[str, str]]
    distance: Length
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "offset",
            "id": self.id,
            "pairs": [list(p) for p in self.pairs],
            "distance": self.distance.to_dict(),
            "name": self.name,
        }


SketchConstraint = (
    CoincidentConstraint
    | FixedPointConstraint
    | HorizontalConstraint
    | VerticalConstraint
    | PerpendicularConstraint
    | ParallelConstraint
    | TangentConstraint
    | EqualConstraint
    | ConcentricConstraint
    | PointOnLineConstraint
    | PointOnCircleConstraint
    | DistanceConstraint
    | LineLengthConstraint
    | HorizontalDistanceConstraint
    | VerticalDistanceConstraint
    | RadiusConstraint
    | DiameterConstraint
    | AngleConstraint
    | MidpointConstraint
    | SymmetricConstraint
    | HorizontalPointsConstraint
    | VerticalPointsConstraint
    | FixedRadiusConstraint
    | DirectionAngleConstraint
    | PointLineDistanceConstraint
    | OffsetConstraint
)

DimensionalConstraint = (
    DistanceConstraint
    | LineLengthConstraint
    | HorizontalDistanceConstraint
    | VerticalDistanceConstraint
    | RadiusConstraint
    | DiameterConstraint
    | AngleConstraint
    | DirectionAngleConstraint
    | PointLineDistanceConstraint
    | OffsetConstraint
)

# Concrete classes of DimensionalConstraint (for isinstance checks).
DIMENSIONAL_TYPES: tuple[type, ...] = (
    DistanceConstraint,
    LineLengthConstraint,
    HorizontalDistanceConstraint,
    VerticalDistanceConstraint,
    RadiusConstraint,
    DiameterConstraint,
    AngleConstraint,
    DirectionAngleConstraint,
    PointLineDistanceConstraint,
    OffsetConstraint,
)


def constraint_from_dict(data: dict[str, Any]) -> SketchConstraint:
    ctype = data["type"]
    if ctype == "coincident":
        return CoincidentConstraint(id=data["id"], point_a_id=data["point_a_id"], point_b_id=data["point_b_id"])
    if ctype == "fixed_point":
        return FixedPointConstraint(id=data["id"], point_id=data["point_id"], x=float(data["x"]), y=float(data["y"]))
    if ctype == "horizontal":
        return HorizontalConstraint(id=data["id"], line_id=data["line_id"])
    if ctype == "vertical":
        return VerticalConstraint(id=data["id"], line_id=data["line_id"])
    if ctype == "perpendicular":
        return PerpendicularConstraint(id=data["id"], line_a_id=data["line_a_id"], line_b_id=data["line_b_id"])
    if ctype == "parallel":
        return ParallelConstraint(id=data["id"], line_a_id=data["line_a_id"], line_b_id=data["line_b_id"])
    if ctype == "tangent":
        return TangentConstraint(id=data["id"], entity_a_id=data["entity_a_id"], entity_b_id=data["entity_b_id"])
    if ctype == "equal":
        return EqualConstraint(id=data["id"], entity_a_id=data["entity_a_id"], entity_b_id=data["entity_b_id"])
    if ctype == "concentric":
        return ConcentricConstraint(id=data["id"], entity_a_id=data["entity_a_id"], entity_b_id=data["entity_b_id"])
    if ctype == "point_on_line":
        return PointOnLineConstraint(id=data["id"], point_id=data["point_id"], line_id=data["line_id"])
    if ctype == "point_on_circle":
        return PointOnCircleConstraint(
            id=data["id"], point_id=data["point_id"], circle_or_arc_id=data["circle_or_arc_id"]
        )
    if ctype == "distance":
        return DistanceConstraint(
            id=data["id"],
            point_a_id=data["point_a_id"],
            point_b_id=data["point_b_id"],
            distance=Length.from_dict(data["distance"]),
            name=data.get("name"),
        )
    if ctype == "line_length":
        return LineLengthConstraint(
            id=data["id"],
            line_id=data["line_id"],
            length=Length.from_dict(data["length"]),
            name=data.get("name"),
        )
    if ctype == "horizontal_distance":
        return HorizontalDistanceConstraint(
            id=data["id"],
            point_a_id=data["point_a_id"],
            point_b_id=data["point_b_id"],
            distance=Length.from_dict(data["distance"]),
            name=data.get("name"),
        )
    if ctype == "vertical_distance":
        return VerticalDistanceConstraint(
            id=data["id"],
            point_a_id=data["point_a_id"],
            point_b_id=data["point_b_id"],
            distance=Length.from_dict(data["distance"]),
            name=data.get("name"),
        )
    if ctype == "radius":
        return RadiusConstraint(
            id=data["id"],
            entity_id=data["entity_id"],
            radius=Length.from_dict(data["radius"]),
            name=data.get("name"),
        )
    if ctype == "diameter":
        return DiameterConstraint(
            id=data["id"],
            entity_id=data["entity_id"],
            diameter=Length.from_dict(data["diameter"]),
            name=data.get("name"),
        )
    if ctype == "angle":
        return AngleConstraint(
            id=data["id"],
            line_a_id=data["line_a_id"],
            line_b_id=data["line_b_id"],
            angle=Angle.from_dict(data["angle"]),
            name=data.get("name"),
        )
    if ctype == "midpoint":
        return MidpointConstraint(id=data["id"], point_id=data["point_id"], line_id=data["line_id"])
    if ctype == "symmetric":
        return SymmetricConstraint(
            id=data["id"], point_a_id=data["point_a_id"], point_b_id=data["point_b_id"], line_id=data["line_id"]
        )
    if ctype == "horizontal_points":
        return HorizontalPointsConstraint(id=data["id"], point_a_id=data["point_a_id"], point_b_id=data["point_b_id"])
    if ctype == "vertical_points":
        return VerticalPointsConstraint(id=data["id"], point_a_id=data["point_a_id"], point_b_id=data["point_b_id"])
    if ctype == "fixed_radius":
        return FixedRadiusConstraint(id=data["id"], entity_id=data["entity_id"], radius=float(data["radius"]))
    if ctype == "direction_angle":
        return DirectionAngleConstraint(
            id=data["id"], line_id=data["line_id"], angle=Angle.from_dict(data["angle"]), name=data.get("name")
        )
    if ctype == "point_line_distance":
        return PointLineDistanceConstraint(
            id=data["id"],
            point_id=data["point_id"],
            line_id=data["line_id"],
            distance=Length.from_dict(data["distance"]),
            name=data.get("name"),
        )
    if ctype == "offset":
        return OffsetConstraint(
            id=data["id"],
            pairs=[(str(a), str(b)) for a, b in data["pairs"]],
            distance=Length.from_dict(data["distance"]),
            name=data.get("name"),
        )
    raise ValueError(f"Unknown constraint type: {ctype!r}")

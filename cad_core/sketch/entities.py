"""2D constrained parametric sketch entities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class SketchPoint:
    """A 2D point in sketch coordinates (millimeters)."""

    id: str
    x: float
    y: float
    fixed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"type": "point", "id": self.id, "x": self.x, "y": self.y, "fixed": self.fixed}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SketchPoint:
        return cls(id=data["id"], x=float(data["x"]), y=float(data["y"]), fixed=bool(data.get("fixed", False)))


@dataclass(slots=True)
class SketchLine:
    """A 2D line segment connecting two SketchPoints."""

    id: str
    start_id: str
    end_id: str
    construction: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "line",
            "id": self.id,
            "start_id": self.start_id,
            "end_id": self.end_id,
            "construction": self.construction,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SketchLine:
        return cls(
            id=data["id"],
            start_id=data["start_id"],
            end_id=data["end_id"],
            construction=bool(data.get("construction", False)),
        )


@dataclass(slots=True)
class SketchCircle:
    """A 2D circle defined by center point and radius in millimeters."""

    id: str
    center_id: str
    radius: float
    construction: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "circle",
            "id": self.id,
            "center_id": self.center_id,
            "radius": self.radius,
            "construction": self.construction,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SketchCircle:
        return cls(
            id=data["id"],
            center_id=data["center_id"],
            radius=float(data["radius"]),
            construction=bool(data.get("construction", False)),
        )


@dataclass(slots=True)
class SketchArc:
    """A 2D circular arc from start_id to end_id around center_id."""

    id: str
    center_id: str
    start_id: str
    end_id: str
    ccw: bool = True
    construction: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "arc",
            "id": self.id,
            "center_id": self.center_id,
            "start_id": self.start_id,
            "end_id": self.end_id,
            "ccw": self.ccw,
            "construction": self.construction,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SketchArc:
        return cls(
            id=data["id"],
            center_id=data["center_id"],
            start_id=data["start_id"],
            end_id=data["end_id"],
            ccw=bool(data.get("ccw", True)),
            construction=bool(data.get("construction", False)),
        )


@dataclass(slots=True)
class SketchSpline:
    """A 2D B-spline curve interpolated/guided by SketchPoints."""

    id: str
    control_point_ids: list[str] = field(default_factory=list)
    degree: int = 3
    closed: bool = False
    construction: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "spline",
            "id": self.id,
            "control_point_ids": list(self.control_point_ids),
            "degree": self.degree,
            "closed": self.closed,
            "construction": self.construction,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SketchSpline:
        return cls(
            id=data["id"],
            control_point_ids=list(data["control_point_ids"]),
            degree=int(data.get("degree", 3)),
            closed=bool(data.get("closed", False)),
            construction=bool(data.get("construction", False)),
        )


SketchEntity = SketchLine | SketchCircle | SketchArc | SketchSpline


def entity_from_dict(data: dict[str, Any]) -> SketchEntity:
    etype = data["type"]
    if etype == "line":
        return SketchLine.from_dict(data)
    if etype == "circle":
        return SketchCircle.from_dict(data)
    if etype == "arc":
        return SketchArc.from_dict(data)
    if etype == "spline":
        return SketchSpline.from_dict(data)
    raise ValueError(f"Unknown sketch entity type: {etype!r}")

"""Parametric feature definitions for the CAD3DPrint history tree."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import FaceRef
from cad_core.sketch.solver import Sketch
from cad_core.units import Angle, Length


class OperationType(str, Enum):
    NEW_BODY = "new_body"
    ADD = "add"
    CUT = "cut"


class ExtrudeDirection(str, Enum):
    NORMAL = "normal"
    REVERSE = "reverse"
    SYMMETRIC = "symmetric"


class ExtrudeExtent(str, Enum):
    """How far an extrude goes (Phase 3B): a distance, through the whole body, or up to a face's plane."""

    BLIND = "blind"
    THROUGH_ALL = "through_all"
    UP_TO_FACE = "up_to_face"


class BooleanOp(str, Enum):
    UNION = "union"
    DIFFERENCE = "difference"
    INTERSECTION = "intersection"


class EdgeSelector(str, Enum):
    EXPLICIT = "explicit"
    ALL_EDGES = "all_edges"
    VERTICAL_EDGES = "vertical_edges"
    TOP_EDGES = "top_edges"
    BOTTOM_EDGES = "bottom_edges"
    BY_Z_PLANE = "by_z_plane"


@dataclass(slots=True)
class SketchFeature:
    id: str
    name: str
    plane: SketchPlane
    sketch: Sketch
    suppressed: bool = False
    # Phase 3B: the face this sketch sits on (None = a datum / fixed plane). When linked, the rebuild re-derives
    # ``plane`` from the producing feature so the sketch follows its face.
    face_ref: FaceRef | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "type": "sketch",
            "id": self.id,
            "name": self.name,
            "plane": self.plane.to_dict(),
            "sketch": self.sketch.to_dict(),
            "suppressed": self.suppressed,
        }
        if self.face_ref is not None:
            data["face_ref"] = self.face_ref.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SketchFeature:
        return cls(
            id=data["id"],
            name=data["name"],
            plane=SketchPlane.from_dict(data["plane"]),
            sketch=Sketch.from_dict(data["sketch"]),
            suppressed=bool(data.get("suppressed", False)),
            face_ref=FaceRef.from_dict(data["face_ref"]) if data.get("face_ref") else None,
        )


@dataclass(slots=True)
class ExtrudeFeature:
    id: str
    name: str
    sketch_id: str
    distance: Length
    operation: OperationType = OperationType.ADD
    direction: ExtrudeDirection = ExtrudeDirection.NORMAL
    body_name: str = "Main"
    suppressed: bool = False
    # Phase 3B (all optional in JSON; pre-3B files load as blind / no draft)
    extent: ExtrudeExtent = ExtrudeExtent.BLIND
    up_to_face: FaceRef | None = None  # required when extent == UP_TO_FACE
    draft: Angle = field(default_factory=lambda: Angle.from_degrees(0.0))  # + narrows away from the sketch

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "extrude",
            "id": self.id,
            "name": self.name,
            "sketch_id": self.sketch_id,
            "distance": self.distance.to_dict(),
            "operation": self.operation.value,
            "direction": self.direction.value,
            "body_name": self.body_name,
            "suppressed": self.suppressed,
            "extent": self.extent.value,
            "up_to_face": self.up_to_face.to_dict() if self.up_to_face is not None else None,
            "draft": self.draft.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExtrudeFeature:
        return cls(
            id=data["id"],
            name=data["name"],
            sketch_id=data["sketch_id"],
            distance=Length.from_dict(data["distance"]),
            operation=OperationType(data.get("operation", "add")),
            direction=ExtrudeDirection(data.get("direction", "normal")),
            body_name=data.get("body_name", "Main"),
            suppressed=bool(data.get("suppressed", False)),
            extent=ExtrudeExtent(data.get("extent", "blind")),
            up_to_face=FaceRef.from_dict(data["up_to_face"]) if data.get("up_to_face") else None,
            draft=Angle.from_dict(data.get("draft", 0.0)),
        )


@dataclass(slots=True)
class RevolveFeature:
    id: str
    name: str
    sketch_id: str
    axis_origin_2d: tuple[float, float] = (0.0, 0.0)
    axis_dir_2d: tuple[float, float] = (0.0, 1.0)
    angle: Angle = field(default_factory=lambda: Angle.from_degrees(360.0))
    operation: OperationType = OperationType.ADD
    body_name: str = "Main"
    suppressed: bool = False
    # Phase 3B (optional in JSON): a sketch line id used as the axis (overrides axis_*_2d and follows the line
    # at every rebuild), and the side of a partial revolve (normal / reverse / symmetric).
    axis_ref: str | None = None
    direction: ExtrudeDirection = ExtrudeDirection.NORMAL

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "revolve",
            "id": self.id,
            "name": self.name,
            "sketch_id": self.sketch_id,
            "axis_origin_2d": list(self.axis_origin_2d),
            "axis_dir_2d": list(self.axis_dir_2d),
            "angle": self.angle.to_dict(),
            "operation": self.operation.value,
            "body_name": self.body_name,
            "suppressed": self.suppressed,
            "axis_ref": self.axis_ref,
            "direction": self.direction.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RevolveFeature:
        return cls(
            id=data["id"],
            name=data["name"],
            sketch_id=data["sketch_id"],
            axis_origin_2d=tuple(float(v) for v in data.get("axis_origin_2d", [0.0, 0.0])),  # type: ignore[arg-type]
            axis_dir_2d=tuple(float(v) for v in data.get("axis_dir_2d", [0.0, 1.0])),  # type: ignore[arg-type]
            angle=Angle.from_dict(data.get("angle", 360.0)),
            operation=OperationType(data.get("operation", "add")),
            body_name=data.get("body_name", "Main"),
            suppressed=bool(data.get("suppressed", False)),
            axis_ref=str(data["axis_ref"]) if data.get("axis_ref") else None,
            direction=ExtrudeDirection(data.get("direction", "normal")),
        )


@dataclass(slots=True)
class FilletFeature:
    id: str
    name: str
    radius: Length
    edge_selector: EdgeSelector = EdgeSelector.EXPLICIT
    edge_indices: list[int] = field(default_factory=list)
    z_plane: Length | None = None
    body_name: str = "Main"
    suppressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "fillet",
            "id": self.id,
            "name": self.name,
            "radius": self.radius.to_dict(),
            "edge_selector": self.edge_selector.value,
            "edge_indices": list(self.edge_indices),
            "z_plane": self.z_plane.to_dict() if self.z_plane is not None else None,
            "body_name": self.body_name,
            "suppressed": self.suppressed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FilletFeature:
        zp = data.get("z_plane")
        return cls(
            id=data["id"],
            name=data["name"],
            radius=Length.from_dict(data["radius"]),
            edge_selector=EdgeSelector(data.get("edge_selector", "explicit")),
            edge_indices=[int(i) for i in data.get("edge_indices", [])],
            z_plane=Length.from_dict(zp) if zp is not None else None,
            body_name=data.get("body_name", "Main"),
            suppressed=bool(data.get("suppressed", False)),
        )


@dataclass(slots=True)
class ChamferFeature:
    id: str
    name: str
    distance: Length
    edge_selector: EdgeSelector = EdgeSelector.EXPLICIT
    edge_indices: list[int] = field(default_factory=list)
    z_plane: Length | None = None
    body_name: str = "Main"
    suppressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "chamfer",
            "id": self.id,
            "name": self.name,
            "distance": self.distance.to_dict(),
            "edge_selector": self.edge_selector.value,
            "edge_indices": list(self.edge_indices),
            "z_plane": self.z_plane.to_dict() if self.z_plane is not None else None,
            "body_name": self.body_name,
            "suppressed": self.suppressed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChamferFeature:
        zp = data.get("z_plane")
        return cls(
            id=data["id"],
            name=data["name"],
            distance=Length.from_dict(data["distance"]),
            edge_selector=EdgeSelector(data.get("edge_selector", "explicit")),
            edge_indices=[int(i) for i in data.get("edge_indices", [])],
            z_plane=Length.from_dict(zp) if zp is not None else None,
            body_name=data.get("body_name", "Main"),
            suppressed=bool(data.get("suppressed", False)),
        )


@dataclass(slots=True)
class BooleanFeature:
    id: str
    name: str
    op: BooleanOp
    target_body: str
    tool_body: str
    keep_tool: bool = False
    suppressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "boolean",
            "id": self.id,
            "name": self.name,
            "op": self.op.value,
            "target_body": self.target_body,
            "tool_body": self.tool_body,
            "keep_tool": self.keep_tool,
            "suppressed": self.suppressed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BooleanFeature:
        return cls(
            id=data["id"],
            name=data["name"],
            op=BooleanOp(data["op"]),
            target_body=data["target_body"],
            tool_body=data["tool_body"],
            keep_tool=bool(data.get("keep_tool", False)),
            suppressed=bool(data.get("suppressed", False)),
        )


Feature = (
    SketchFeature
    | ExtrudeFeature
    | RevolveFeature
    | FilletFeature
    | ChamferFeature
    | BooleanFeature
)


def feature_from_dict(data: dict[str, Any]) -> Feature:
    ftype = data["type"]
    if ftype == "sketch":
        return SketchFeature.from_dict(data)
    if ftype == "extrude":
        return ExtrudeFeature.from_dict(data)
    if ftype == "revolve":
        return RevolveFeature.from_dict(data)
    if ftype == "fillet":
        return FilletFeature.from_dict(data)
    if ftype == "chamfer":
        return ChamferFeature.from_dict(data)
    if ftype == "boolean":
        return BooleanFeature.from_dict(data)
    raise ValueError(f"Unknown feature type: {ftype!r}")

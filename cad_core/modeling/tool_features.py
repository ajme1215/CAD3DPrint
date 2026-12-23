"""Stage 2 features of the history tree: Measure, and the tools that follow it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cad_core.modeling.edge_refs import EdgeRef
from cad_core.modeling.face_picks import FacePick
from cad_core.modeling.references import FaceRef

#: An edge or a face the user clicked
Pick = EdgeRef | FacePick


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

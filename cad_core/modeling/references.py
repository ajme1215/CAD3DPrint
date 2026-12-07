"""Persistent face references (Phase 3B): a face named by the feature that made it, not by its index.

A ``FaceRef`` survives rebuilds: the face's plane is recomputed from the producing feature's current parameters
(e.g. the end cap of an extrude moves when its distance changes), so a sketch on that face, or an extrude
"up to" it, follows the model. ``fallback_plane`` is the plane as it was when the reference was made; it is used
when the reference cannot be resolved (producing feature deleted / suppressed / failed) and, for a sketch, keeps
the sketch's own in-plane X direction and origin (projected onto the resolved plane).

``role == "fixed"`` (``feature_id == ""``) is an unlinked reference: always ``fallback_plane`` (faces made by a
fillet, chamfer or boolean only, or any face whose producer cannot be identified).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cad_core.modeling.planes import SketchPlane

#: Extrude end cap (far side), extrude start cap (on the sketch plane side), extrude side face made from a sketch
#: line (``entity_id`` = that line), the start / end faces of a partial revolve, and an unlinked plane copy.
FACE_ROLES: tuple[str, ...] = ("end_cap", "start_cap", "side", "revolve_start", "revolve_end", "fixed")


@dataclass(frozen=True, slots=True)
class FaceRef:
    feature_id: str
    role: str
    fallback_plane: SketchPlane
    entity_id: str | None = None

    def __post_init__(self) -> None:
        if self.role not in FACE_ROLES:
            raise ValueError(f"Unknown face role {self.role!r} (expected one of {FACE_ROLES})")

    @classmethod
    def fixed(cls, plane: SketchPlane) -> FaceRef:
        """An unlinked reference: always this plane."""
        return cls(feature_id="", role="fixed", fallback_plane=plane)

    @property
    def is_linked(self) -> bool:
        return self.role != "fixed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_id": self.feature_id,
            "role": self.role,
            "entity_id": self.entity_id,
            "fallback_plane": self.fallback_plane.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FaceRef:
        ent = data.get("entity_id")
        return cls(
            feature_id=str(data.get("feature_id", "")),
            role=str(data.get("role", "fixed")),
            fallback_plane=SketchPlane.from_dict(data["fallback_plane"]),
            entity_id=str(ent) if ent is not None else None,
        )

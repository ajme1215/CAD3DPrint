"""Unified 2.5D and multi-view Base Drawing Blueprint schema, reconciliation, and verifier.

GUI-free and zero AI/ML/CAD-kernel dependencies: pure Python stdlib plus ``cad_core.units``
and ``sketch_ingest.contracts``.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from cad_core.files import replacing
from cad_core.units import Length, Unit
from sketch_ingest.contracts import (
    DimensionBinding,
    DimensionCallout,
    IngestResult,
    VectorArc,
    VectorCircle,
    VectorLine,
    VectorizationConfig,
)
from sketch_ingest.solid_parts import SolidReading

BLUEPRINT_SCHEMA_VERSION = "1.0"
DRAWING_MODES: tuple[str, ...] = ("single_2_5d", "multi_view")
VIEW_ROLES: tuple[str, ...] = (
    "single_2_5d",
    "top",
    "front",
    "right",
    "left",
    "bottom",
    "back",
    "isometric",
)
FEATURE_KINDS: tuple[str, ...] = (
    "hole",
    "slot",
    "rect_cutout",
    "circle_boss",
    "polygon_cutout",
)
DIM_KINDS: tuple[str, ...] = (
    "width",
    "height",
    "depth",
    "thickness",
    "diameter",
    "radius",
    "edge_inset_x",
    "edge_inset_y",
    "center_distance",
    "length",
    "angle",
    "section",
)
DIM_PROVENANCE: tuple[str, ...] = (
    "written",
    "inferred",
    "propagated",
    "user_edited",
    "variant_adjusted",
)
PROFILE_SHAPES: tuple[str, ...] = (
    "rectangle",
    "l_shape",
    "rounded_rectangle",
    "circle",
    "polygon",
    "mitered_board",
    "custom",
)

SHORT_EDGE = "short edge"  # what the third size of a mitered board measures

_MISSING_THICKNESS_NOTE = "Part thickness / extrusion depth was not found on the drawing."

_MISSING_NOTCH_NOTE = "Notch depth was not found on the drawing: the notches are marked, but not cut, until it is typed in."
_MISSING_HEIGHT_NOTE = "The height of the long face is not written on the drawing and was estimated from its proportions."

_MISSING_OVERALL_NOTE = "Not written on the drawing, only estimated. Type the real size of: overall "

_AUTHORITATIVE_PROVENANCE = frozenset({"written", "user_edited"})

ESTIMATED_NOTE = "Not written on the sketch: estimated from the drawn "
STEPS_FROM_DRAWING_NOTE = "The outline is not a plain rectangle. Check its step sizes: they come from the drawing."

# Global orthographic axis mapping per view role: (x_global_axis, y_global_axis)
_ORTHO_AXIS_MAP: dict[str, tuple[str, str]] = {
    "top": ("overall_width", "overall_depth"),
    "bottom": ("overall_width", "overall_depth"),
    "front": ("overall_width", "overall_height"),
    "back": ("overall_width", "overall_height"),
    "right": ("overall_depth", "overall_height"),
    "left": ("overall_depth", "overall_height"),
}


def rect_vertices_mm(width_mm: float, height_mm: float) -> list[tuple[float, float]]:
    """Return closed-loop CCW rectangle vertices starting at (0, 0)."""
    w = float(width_mm)
    h = float(height_mm)
    return [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]


def mitered_board_vertices_mm(length_mm: float, width_mm: float) -> list[tuple[float, float]]:
    """A board with its long edge at the bottom, a square end at x = 0 and the other end cut at 45 degrees."""
    length, width = float(length_mm), float(width_mm)
    return [(0.0, 0.0), (length, 0.0), (length - width, width), (0.0, width)]


def _pt_tuple(raw: object) -> tuple[float, float]:
    seq = list(raw)  # type: ignore[arg-type]
    return (float(seq[0]), float(seq[1]))


def _bbox_tuple(raw: object) -> tuple[int, int, int, int]:
    seq = list(raw)  # type: ignore[arg-type]
    return (int(seq[0]), int(seq[1]), int(seq[2]), int(seq[3]))


@dataclass(slots=True)
class BlueprintProfile:
    """Outer 2D boundary contour of a drawing view in millimeter local coordinates."""

    shape: str
    width_mm: float
    height_mm: float
    vertices_mm: list[tuple[float, float]] = field(default_factory=list)
    corner_radii_mm: list[float] = field(default_factory=list)
    corner_styles: list[str] = field(default_factory=list)
    center_mm: tuple[float, float] | None = None
    radius_mm: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "shape": self.shape,
            "width_mm": float(self.width_mm),
            "height_mm": float(self.height_mm),
            "vertices_mm": [[float(x), float(y)] for x, y in self.vertices_mm],
            "corner_radii_mm": [float(r) for r in self.corner_radii_mm],
            "corner_styles": list(self.corner_styles),
            "center_mm": [float(self.center_mm[0]), float(self.center_mm[1])] if self.center_mm is not None else None,
            "radius_mm": float(self.radius_mm) if self.radius_mm is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> BlueprintProfile:
        center = data.get("center_mm")
        rad = data.get("radius_mm")
        return cls(
            shape=str(data.get("shape", "rectangle")),
            width_mm=float(data.get("width_mm", 0.0)),
            height_mm=float(data.get("height_mm", 0.0)),
            vertices_mm=[_pt_tuple(p) for p in list(data.get("vertices_mm", []))],
            corner_radii_mm=[float(r) for r in list(data.get("corner_radii_mm", []))],
            corner_styles=[str(s) for s in list(data.get("corner_styles", []))],
            center_mm=_pt_tuple(center) if center is not None else None,
            radius_mm=float(rad) if rad is not None else None,
        )


@dataclass(slots=True)
class BlueprintFeature:
    """Interior or boss feature inside a drawing view (hole, slot, cutout, boss)."""

    id: str
    kind: str
    center_mm: tuple[float, float]
    diameter_mm: float | None = None
    width_mm: float | None = None
    height_mm: float | None = None
    angle_deg: float = 0.0
    through: bool = True
    depth_mm: float | None = None
    group_id: str | None = None
    symmetry_role: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind,
            "center_mm": [float(self.center_mm[0]), float(self.center_mm[1])],
            "diameter_mm": float(self.diameter_mm) if self.diameter_mm is not None else None,
            "width_mm": float(self.width_mm) if self.width_mm is not None else None,
            "height_mm": float(self.height_mm) if self.height_mm is not None else None,
            "angle_deg": float(self.angle_deg),
            "through": bool(self.through),
            "depth_mm": float(self.depth_mm) if self.depth_mm is not None else None,
            "group_id": self.group_id,
            "symmetry_role": self.symmetry_role,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> BlueprintFeature:
        diam = data.get("diameter_mm")
        width = data.get("width_mm")
        height = data.get("height_mm")
        depth = data.get("depth_mm")
        return cls(
            id=str(data["id"]),
            kind=str(data.get("kind", "hole")),
            center_mm=_pt_tuple(data.get("center_mm", (0.0, 0.0))),
            diameter_mm=float(diam) if diam is not None else None,
            width_mm=float(width) if width is not None else None,
            height_mm=float(height) if height is not None else None,
            angle_deg=float(data.get("angle_deg", 0.0)),
            through=bool(data.get("through", True)),
            depth_mm=float(depth) if depth is not None else None,
            group_id=str(data["group_id"]) if data.get("group_id") is not None else None,
            symmetry_role=str(data["symmetry_role"]) if data.get("symmetry_role") is not None else None,
            notes=str(data.get("notes", "")),
        )


@dataclass(slots=True)
class BlueprintDimension:
    """Dimension annotation attached to a view profile, feature(s), or part thickness."""

    id: str
    view_id: str
    kind: str
    value: float
    unit: Unit = Unit.MM
    target_ids: list[str] = field(default_factory=list)
    raw_text: str = ""
    provenance: str = "written"
    confidence: float = 1.0
    needs_review: bool = False
    check_value: bool = False
    suggested_value: float | None = None
    bbox_px: tuple[int, int, int, int] = (0, 0, 0, 0)
    note: str = ""

    @property
    def value_mm(self) -> float:
        return Length.from_value(self.value, self.unit).mm

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "view_id": self.view_id,
            "kind": self.kind,
            "value": float(self.value),
            "unit": self.unit.value,
            "target_ids": list(self.target_ids),
            "raw_text": self.raw_text,
            "provenance": self.provenance,
            "confidence": float(self.confidence),
            "needs_review": bool(self.needs_review),
            "check_value": bool(self.check_value),
            "suggested_value": float(self.suggested_value) if self.suggested_value is not None else None,
            "bbox_px": list(self.bbox_px),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> BlueprintDimension:
        sug = data.get("suggested_value")
        unit_raw = str(data.get("unit", Unit.MM.value))
        return cls(
            id=str(data["id"]),
            view_id=str(data.get("view_id", "")),
            kind=str(data.get("kind", "length")),
            value=float(data["value"]),
            unit=Unit(unit_raw),
            target_ids=[str(t) for t in list(data.get("target_ids", []))],
            raw_text=str(data.get("raw_text", "")),
            provenance=str(data.get("provenance", "written")),
            confidence=float(data.get("confidence", 1.0)),
            needs_review=bool(data.get("needs_review", False)),
            check_value=bool(data.get("check_value", False)),
            suggested_value=float(sug) if sug is not None else None,
            bbox_px=_bbox_tuple(data.get("bbox_px", (0, 0, 0, 0))),
            note=str(data.get("note", "")),
        )


@dataclass(slots=True)
class BlueprintSection:
    """One stretch along a long part, between two cross lines; ``notched`` ones are cut to the notch depth."""

    start_mm: float
    end_mm: float
    notched: bool = False

    @property
    def size_mm(self) -> float:
        return self.end_mm - self.start_mm

    def to_dict(self) -> dict[str, object]:
        return {"start_mm": float(self.start_mm), "end_mm": float(self.end_mm), "notched": bool(self.notched)}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> BlueprintSection:
        return cls(float(data["start_mm"]), float(data["end_mm"]), bool(data.get("notched", False)))  # type: ignore[arg-type]


@dataclass(slots=True)
class BlueprintView:
    """One 2D orthographic view (or a single 2.5D view with thickness notes)."""

    id: str
    role: str
    profile: BlueprintProfile
    features: list[BlueprintFeature] = field(default_factory=list)
    dimensions: list[BlueprintDimension] = field(default_factory=list)
    source_image_path: str = ""
    source_bbox_px: tuple[int, int, int, int] = (0, 0, 0, 0)
    rotation_applied_deg: int = 0
    implied_symmetry: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    sections: list[BlueprintSection] = field(default_factory=list)  # left to right, without gaps
    notch_depth_mm: float | None = None
    not_understood: str = ""  # why the drawn shape could not be read; then the profile is only a placeholder

    @property
    def is_long_part(self) -> bool:
        """A rail or a board, which is only a few pixels high when all of its length is shown."""
        return bool(self.sections) or self.profile.shape == "mitered_board"

    @property
    def title(self) -> str:
        if self.role != "single_2_5d":
            return self.role.replace("_", " ").upper()
        if self.profile.shape == "mitered_board":
            return "BOARD, ONE END CUT AT 45°"
        return "LONG FACE" if self.sections else "TOP / 2.5D VIEW"

    @property
    def notches(self) -> list[BlueprintSection]:
        return [s for s in self.sections if s.notched]

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "role": self.role,
            "profile": self.profile.to_dict(),
            "features": [f.to_dict() for f in self.features],
            "dimensions": [d.to_dict() for d in self.dimensions],
            "source_image_path": self.source_image_path,
            "source_bbox_px": list(self.source_bbox_px),
            "rotation_applied_deg": int(self.rotation_applied_deg),
            "implied_symmetry": list(self.implied_symmetry),
            "notes": list(self.notes),
            "sections": [s.to_dict() for s in self.sections],
            "notch_depth_mm": float(self.notch_depth_mm) if self.notch_depth_mm is not None else None,
            "not_understood": self.not_understood,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> BlueprintView:
        notch_depth = data.get("notch_depth_mm")
        return cls(
            id=str(data["id"]),
            role=str(data.get("role", "single_2_5d")),
            profile=BlueprintProfile.from_dict(dict(data["profile"])),  # type: ignore[arg-type]
            features=[BlueprintFeature.from_dict(dict(f)) for f in list(data.get("features", []))],  # type: ignore[arg-type]
            dimensions=[BlueprintDimension.from_dict(dict(d)) for d in list(data.get("dimensions", []))],  # type: ignore[arg-type]
            source_image_path=str(data.get("source_image_path", "")),
            source_bbox_px=_bbox_tuple(data.get("source_bbox_px", (0, 0, 0, 0))),
            rotation_applied_deg=int(data.get("rotation_applied_deg", 0)),
            implied_symmetry=[str(s) for s in list(data.get("implied_symmetry", []))],
            notes=[str(n) for n in list(data.get("notes", []))],
            sections=[BlueprintSection.from_dict(dict(s)) for s in list(data.get("sections", []))],  # type: ignore[arg-type]
            notch_depth_mm=float(notch_depth) if notch_depth is not None else None,  # type: ignore[arg-type]
            not_understood=str(data.get("not_understood", "")),
        )


@dataclass(slots=True)
class BlueprintConflict:
    """Validation finding or cross-view disagreement detected deterministically."""

    code: str
    severity: str  # "error" | "warning" | "info"
    message: str
    view_ids: list[str] = field(default_factory=list)
    dimension_ids: list[str] = field(default_factory=list)
    feature_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "view_ids": list(self.view_ids),
            "dimension_ids": list(self.dimension_ids),
            "feature_ids": list(self.feature_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> BlueprintConflict:
        return cls(
            code=str(data["code"]),
            severity=str(data.get("severity", "warning")),
            message=str(data.get("message", "")),
            view_ids=[str(v) for v in list(data.get("view_ids", []))],
            dimension_ids=[str(d) for d in list(data.get("dimension_ids", []))],
            feature_ids=[str(f) for f in list(data.get("feature_ids", []))],
        )


@dataclass(slots=True)
class DrawingBlueprint:
    """Top-level 2D engineering blueprint supporting single 2.5D and multi-view sketches."""

    name: str = "Untitled Drawing"
    drawing_mode: str = "single_2_5d"
    default_unit: Unit = Unit.MM
    ingest_engine: str = "local_ai"
    part_thickness_mm: float | None = None
    thickness_provenance: str = "inferred"
    views: list[BlueprintView] = field(default_factory=list)
    conflicts: list[BlueprintConflict] = field(default_factory=list)
    missing_dimensions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    schema_version: str = BLUEPRINT_SCHEMA_VERSION
    quantity: int = 1  # how many of this part to make ("x4" on the sheet)
    other_parts: list[DrawingBlueprint] = field(default_factory=list)  # separate parts drawn on the same sheet
    solid: SolidReading | None = None  # what the local AI took the object for; ``None`` if it was not asked

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "drawing_mode": self.drawing_mode,
            "default_unit": self.default_unit.value,
            "ingest_engine": self.ingest_engine,
            "part_thickness_mm": float(self.part_thickness_mm) if self.part_thickness_mm is not None else None,
            "thickness_provenance": self.thickness_provenance,
            "views": [v.to_dict() for v in self.views],
            "conflicts": [c.to_dict() for c in self.conflicts],
            "missing_dimensions": list(self.missing_dimensions),
            "warnings": list(self.warnings),
            "quantity": int(self.quantity),
            "other_parts": [p.to_dict() for p in self.other_parts],
            "solid": self.solid.to_dict() if self.solid is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> DrawingBlueprint:
        thick = data.get("part_thickness_mm")
        return cls(
            name=str(data.get("name", "Untitled Drawing")),
            drawing_mode=str(data.get("drawing_mode", "single_2_5d")),
            default_unit=Unit(str(data.get("default_unit", Unit.MM.value))),
            ingest_engine=str(data.get("ingest_engine", "local_ai")),
            part_thickness_mm=float(thick) if thick is not None else None,
            thickness_provenance=str(data.get("thickness_provenance", "inferred")),
            views=[BlueprintView.from_dict(dict(v)) for v in list(data.get("views", []))],  # type: ignore[arg-type]
            conflicts=[BlueprintConflict.from_dict(dict(c)) for c in list(data.get("conflicts", []))],  # type: ignore[arg-type]
            missing_dimensions=[str(m) for m in list(data.get("missing_dimensions", []))],
            warnings=[str(w) for w in list(data.get("warnings", []))],
            schema_version=str(data.get("schema_version", BLUEPRINT_SCHEMA_VERSION)),
            quantity=max(1, int(data.get("quantity", 1))),  # type: ignore[call-overload]
            other_parts=[cls.from_dict(dict(p)) for p in list(data.get("other_parts", []))],  # type: ignore[arg-type]
            solid=SolidReading.from_dict(dict(data["solid"])) if data.get("solid") else None,  # type: ignore[call-overload]
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    @classmethod
    def from_json(cls, text: str) -> DrawingBlueprint:
        raw = json.loads(text)
        if not isinstance(raw, dict):
            raise ValueError("DrawingBlueprint JSON root must be an object.")
        return cls.from_dict(raw)

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = self.to_json(indent=2)
        with replacing(dest) as part:
            part.write_text(text, encoding="utf-8")
        return dest

    @classmethod
    def load(cls, path: str | Path) -> DrawingBlueprint:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Cross-view orthographic dimension reconciliation
# ---------------------------------------------------------------------------


def _is_profile_dimension(dim: BlueprintDimension) -> bool:
    """True when ``dim`` describes the view's overall profile rather than a specific interior feature."""
    return not dim.target_ids or all(t in ("profile", "outline", "part", dim.view_id) for t in dim.target_ids)


def _dim_matches_local_axis(view_role: str, local_axis: str, dim: BlueprintDimension) -> bool:
    if not _is_profile_dimension(dim):
        return False
    if local_axis == "x":
        if view_role in ("right", "left"):
            return dim.kind in ("width", "depth")
        return dim.kind == "width"
    # local_axis == "y"
    if view_role in ("top", "bottom"):
        return dim.kind in ("height", "depth")
    if view_role in ("front", "back", "right", "left"):
        return dim.kind in ("height", "thickness")
    return dim.kind == "height"


def _resize_mitered_board(view: BlueprintView, local_axis: str, target_mm: float) -> None:
    """A board stays cut at 45 degrees whatever its size, so its short edge follows from length and width."""
    profile = view.profile
    if local_axis == "x":
        profile.width_mm = float(target_mm)
    else:
        profile.height_mm = float(target_mm)
    profile.vertices_mm = mitered_board_vertices_mm(profile.width_mm, profile.height_mm)
    short_mm = profile.width_mm - profile.height_mm
    for dim in view.dimensions:
        if SHORT_EDGE in dim.target_ids and abs(dim.value_mm - short_mm) > 1e-3:
            dim.value = round(Length.from_mm(short_mm).to(dim.unit), 4)
            dim.raw_text = f"{dim.value:g} {dim.unit.value}"
            dim.provenance = "inferred"
            dim.check_value = dim.needs_review = False
            dim.note = "Follows from the long edge and the width"


def _resize_circle(view: BlueprintView, diameter_mm: float) -> None:
    """A round part has one size: width, height and radius change together, whichever of them was given."""
    profile = view.profile
    scale = diameter_mm / profile.width_mm if profile.width_mm > 1e-6 else 1.0
    profile.width_mm = profile.height_mm = float(diameter_mm)
    profile.radius_mm = 0.5 * float(diameter_mm)
    profile.vertices_mm = [(x * scale, y * scale) for x, y in profile.vertices_mm]
    if profile.center_mm is not None:
        profile.center_mm = (profile.center_mm[0] * scale, profile.center_mm[1] * scale)
    for feat in view.features:
        feat.center_mm = (feat.center_mm[0] * scale, feat.center_mm[1] * scale)
    for dim in view.dimensions:
        if dim.kind in ("width", "height", "depth") and _is_profile_dimension(dim) and abs(dim.value_mm - diameter_mm) > 1e-3:
            dim.value = round(Length.from_mm(diameter_mm).to(dim.unit), 6)
            dim.raw_text = f"{dim.value:g} {dim.unit.value}"
            dim.provenance = "propagated"
            dim.check_value = dim.needs_review = False
            dim.note = "A round part has one size"


def _scale_view_axis(view: BlueprintView, local_axis: str, target_mm: float) -> None:
    """Proportionally scale a view's profile and feature centers along ``'x'`` or ``'y'``."""
    if target_mm <= 1e-6:
        return
    if view.profile.shape == "mitered_board":
        _resize_mitered_board(view, local_axis, target_mm)
        return
    if view.profile.shape == "circle":
        _resize_circle(view, target_mm)
        return
    if local_axis == "x":
        cur = float(view.profile.width_mm)
        scale = (target_mm / cur) if cur > 1e-6 else 1.0
        _resize_sections(view, target_mm)
        view.profile.width_mm = float(target_mm)
        if view.profile.vertices_mm:
            view.profile.vertices_mm = [(x * scale, y) for x, y in view.profile.vertices_mm]
        else:
            view.profile.vertices_mm = rect_vertices_mm(view.profile.width_mm, view.profile.height_mm)
        if view.profile.center_mm is not None:
            view.profile.center_mm = (view.profile.center_mm[0] * scale, view.profile.center_mm[1])
        for feat in view.features:
            feat.center_mm = (feat.center_mm[0] * scale, feat.center_mm[1])
        _scale_openings(view, "x", scale)
    else:
        cur = float(view.profile.height_mm)
        scale = (target_mm / cur) if cur > 1e-6 else 1.0
        view.profile.height_mm = float(target_mm)
        if view.profile.vertices_mm:
            view.profile.vertices_mm = [(x, y * scale) for x, y in view.profile.vertices_mm]
        else:
            view.profile.vertices_mm = rect_vertices_mm(view.profile.width_mm, view.profile.height_mm)
        if view.profile.center_mm is not None:
            view.profile.center_mm = (view.profile.center_mm[0], view.profile.center_mm[1] * scale)
        for feat in view.features:
            feat.center_mm = (feat.center_mm[0], feat.center_mm[1] * scale)
        _scale_openings(view, "y", scale)


def _scale_openings(view: BlueprintView, local_axis: str, scale: float) -> None:
    """The openings of a frame grow with it: their sizes were taken from the same drawing."""
    word = "width" if local_axis == "x" else "height"
    for dim in view.dimensions:
        if dim.kind != "length" or not any(t.endswith(f", {word}") for t in dim.target_ids):
            continue
        for feat in view.features:
            if feat.kind == "rect_cutout" and f"{feat.id.replace('_', ' ')}, {word}" in dim.target_ids:
                setattr(feat, f"{word}_mm", float(getattr(feat, f"{word}_mm") or 0.0) * scale)
        if abs(scale - 1.0) > 1e-6:
            dim.value = round(dim.value * scale, 4)
            dim.raw_text = f"{dim.value:g} {dim.unit.value}"
            if dim.provenance == "written":
                dim.check_value = dim.needs_review = True
                dim.note = "Was written on the sketch, but changed with the overall size: check it"
            dim.provenance = "inferred"


def _place_sections(view: BlueprintView, sizes: Sequence[float]) -> None:
    """Give the sections new sizes, left to right, and bring their dimensions in line."""
    at = 0.0
    for section, size in zip(view.sections, sizes):
        section.start_mm, section.end_mm = at, at + size
        at += size
    for dim, section in zip((d for d in view.dimensions if d.kind == "section"), view.sections):
        if abs(dim.value_mm - section.size_mm) > 1e-3:
            dim.value = round(Length.from_mm(section.size_mm).to(dim.unit), 4)
            dim.raw_text = f"{dim.value:g} {dim.unit.value}"
            dim.provenance = "inferred"
            dim.note = "Changed to keep the overall length"


def _give_section(view: BlueprintView, keep: int | None) -> int | None:
    """The section that takes up a change in length: the longest plain one that the user did not type."""
    dims = [d for d in view.dimensions if d.kind == "section"]
    typed = {i for i, d in enumerate(dims) if d.provenance == "user_edited"}
    others = [i for i in range(len(view.sections)) if i != keep]
    return max(
        others,
        key=lambda i: (i not in typed, not view.sections[i].notched, view.sections[i].size_mm),
        default=None,
    )


def _resize_sections(view: BlueprintView, length_mm: float) -> None:
    if not view.sections:
        return
    sizes = [s.size_mm for s in view.sections]
    change = length_mm - sum(sizes)
    give = _give_section(view, None)
    if give is not None and sizes[give] + change > 0.0:
        sizes[give] += change
    else:
        sizes = [s * length_mm / sum(sizes) for s in sizes]
    _place_sections(view, sizes)


def set_section_size(view: BlueprintView, index: int, size_mm: float) -> bool:
    """Set one section's size; the overall length stays, so the longest other plain section gives or takes the rest.

    Returns False, changing nothing, when there is no room for that size.
    """
    if not 0 <= index < len(view.sections) or size_mm <= 0.0:
        return False
    sizes = [s.size_mm for s in view.sections]
    give = _give_section(view, index)
    if give is None or sizes[give] - (size_mm - sizes[index]) <= 0.0:
        return False
    sizes[give] -= size_mm - sizes[index]
    sizes[index] = size_mm
    _place_sections(view, sizes)
    return True


def _next_dim_id(view: BlueprintView, prefix: str) -> str:
    existing = {d.id for d in view.dimensions}
    idx = 1
    while f"{view.id}_{prefix}_{idx}" in existing:
        idx += 1
    return f"{view.id}_{prefix}_{idx}"


def reconcile_multiview_dimensions(
    blueprint: DrawingBlueprint,
    *,
    rel_tol: float = 0.02,
    abs_tol_mm: float = 0.5,
) -> DrawingBlueprint:
    """Reconcile shared axes across orthographic views (Top / Front / Right / Left / Back / Bottom).

    Returns a deep-copied blueprint with:
    * Authoritative disagreements recorded as ``cross_view_mismatch`` errors and flagged ``check_value=True``.
    * Consensus values propagated to mating views lacking an authoritative dimension on that axis.
    * ``part_thickness_mm`` populated from consensus ``overall_height`` when unset or inferred.
    """
    bp = copy.deepcopy(blueprint)
    bp.conflicts = [c for c in bp.conflicts if c.code != "cross_view_mismatch"]

    axis_slots: dict[str, list[tuple[BlueprintView, str]]] = {
        "overall_width": [],
        "overall_depth": [],
        "overall_height": [],
    }
    for view in bp.views:
        mapping = _ORTHO_AXIS_MAP.get(view.role)
        if mapping is None:
            continue
        x_axis, y_axis = mapping
        axis_slots[x_axis].append((view, "x"))
        axis_slots[y_axis].append((view, "y"))

    for global_axis, entries in axis_slots.items():
        if not entries:
            continue
        authoritative: list[tuple[BlueprintView, str, BlueprintDimension]] = []
        for view, local_axis in entries:
            for dim in view.dimensions:
                if (
                    dim.provenance in _AUTHORITATIVE_PROVENANCE
                    and not dim.check_value
                    and _dim_matches_local_axis(view.role, local_axis, dim)
                ):
                    authoritative.append((view, local_axis, dim))

        if not authoritative:
            continue

        vals_mm = [d.value_mm for _, _, d in authoritative]
        min_v, max_v = min(vals_mm), max(vals_mm)
        tol = max(float(abs_tol_mm), float(rel_tol) * max_v)
        if len(authoritative) >= 2 and (max_v - min_v) > tol:
            for _, _, dim in authoritative:
                dim.check_value = True
                dim.needs_review = True
            summary = ", ".join(f"{v.id}={d.value_mm:g} mm" for v, _, d in authoritative)
            bp.conflicts.append(
                BlueprintConflict(
                    code="cross_view_mismatch",
                    severity="error",
                    message=f"Views disagree on {global_axis.replace('_', ' ')}: {summary}.",
                    view_ids=list(dict.fromkeys(v.id for v, _, _ in authoritative)),
                    dimension_ids=[d.id for _, _, d in authoritative],
                )
            )
            continue

        consensus_mm = sum(vals_mm) / float(len(vals_mm))
        src_view_id = authoritative[0][0].id
        src_views_with_auth = {v.id for v, _, _ in authoritative}

        for view, local_axis in entries:
            if view.id in src_views_with_auth:
                continue
            _scale_view_axis(view, local_axis, consensus_mm)
            dim_kind = "width" if local_axis == "x" else "height"
            target_unit = bp.default_unit
            display_val = Length.from_mm(consensus_mm).to(target_unit)
            existing_prop = next(
                (
                    d
                    for d in view.dimensions
                    if d.provenance == "propagated" and _dim_matches_local_axis(view.role, local_axis, d)
                ),
                None,
            )
            note = f"Propagated from {src_view_id} ({global_axis.replace('_', ' ')})"
            if existing_prop is not None:
                existing_prop.value = display_val
                existing_prop.unit = target_unit
                existing_prop.note = note
            else:
                view.dimensions.append(
                    BlueprintDimension(
                        id=_next_dim_id(view, f"prop_{dim_kind}"),
                        view_id=view.id,
                        kind=dim_kind,
                        value=display_val,
                        unit=target_unit,
                        target_ids=["profile"],
                        raw_text=f"{display_val:g} {target_unit.value}",
                        provenance="propagated",
                        confidence=1.0,
                        note=note,
                    )
                )

        if global_axis == "overall_height" and (
            bp.part_thickness_mm is None or bp.thickness_provenance in ("inferred", "propagated")
        ):
            bp.part_thickness_mm = consensus_mm
            bp.thickness_provenance = "propagated"

    return bp


# ---------------------------------------------------------------------------
# Deterministic geometry sanity verifier
# ---------------------------------------------------------------------------


def _feature_half_extents(feat: BlueprintFeature) -> tuple[float, float]:
    if feat.kind in ("hole", "circle_boss"):
        r = 0.5 * float(feat.diameter_mm or 0.0)
        return (r, r)
    fw = float(feat.width_mm or feat.diameter_mm or 0.0)
    fh = float(feat.height_mm or feat.diameter_mm or 0.0)
    rad = math.radians(float(feat.angle_deg or 0.0))
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    return (0.5 * (fw * c + fh * s), 0.5 * (fw * s + fh * c))


def _append_unique(target: list[str], message: str) -> None:
    if message not in target:
        target.append(message)


def verify_blueprint_geometry(
    blueprint: DrawingBlueprint,
    *,
    drawn_aspect_ratios: dict[str, float] | None = None,
    aspect_tolerance: float = 1.45,
) -> list[BlueprintConflict]:
    """Run deterministic geometric & sanity checks on every view of ``blueprint``.

    Mutates ``blueprint.missing_dimensions`` (adding plain-English notes without duplicates) and
    flags contradictory aspect-ratio dimensions with ``check_value=True, needs_review=True``.
    Returns the newly detected ``BlueprintConflict`` list (does not discard ``cross_view_mismatch``
    conflicts already stored on ``blueprint``).
    """
    findings: list[BlueprintConflict] = []
    ratios = drawn_aspect_ratios or {}

    for view in blueprint.views:
        w = float(view.profile.width_mm)
        h = float(view.profile.height_mm)
        if w <= 0.0 or h <= 0.0:
            findings.append(
                BlueprintConflict(
                    code="invalid_profile",
                    severity="error",
                    message=f"View '{view.id}' has non-positive dimensions ({w:g} x {h:g} mm).",
                    view_ids=[view.id],
                )
            )
            continue

        if view.profile.shape == "mitered_board" and w <= h:
            findings.append(
                BlueprintConflict(
                    code="board_too_short",
                    severity="error",
                    message="The board is not longer than it is wide, so nothing is left of its short edge. Check both sizes.",
                    view_ids=[view.id],
                )
            )

        if view.id in ratios and ratios[view.id] > 1e-6:
            drawn_ar = float(ratios[view.id])
            w_dims = [
                d
                for d in view.dimensions
                if d.provenance in _AUTHORITATIVE_PROVENANCE and _dim_matches_local_axis(view.role, "x", d)
            ]
            h_dims = [
                d
                for d in view.dimensions
                if d.provenance in _AUTHORITATIVE_PROVENANCE and _dim_matches_local_axis(view.role, "y", d)
            ]
            if w_dims and h_dims:
                stated_ar = w_dims[0].value_mm / max(h_dims[0].value_mm, 1e-6)
                ratio_err = max(stated_ar / drawn_ar, drawn_ar / max(stated_ar, 1e-6))
                if ratio_err > float(aspect_tolerance):
                    for dim in (*w_dims, *h_dims):
                        dim.check_value = True
                        dim.needs_review = True
                        if not dim.note:
                            dim.note = "Check value: stated aspect ratio does not match drawn proportions."
                    findings.append(
                        BlueprintConflict(
                            code="aspect_ratio_mismatch",
                            severity="warning",
                            message=(
                                f"View '{view.id}' stated aspect ratio ({stated_ar:.2f}) differs from "
                                f"drawn proportions ({drawn_ar:.2f})."
                            ),
                            view_ids=[view.id],
                            dimension_ids=[d.id for d in (*w_dims, *h_dims)],
                        )
                    )

        # Feature bounds & wall margins
        circles: list[BlueprintFeature] = []
        for feat in view.features:
            if feat.kind not in ("hole", "slot", "rect_cutout"):
                continue
            rx, ry = _feature_half_extents(feat)
            if rx <= 0.0 or ry <= 0.0:
                continue
            cx, cy = feat.center_mm
            margin_left = cx - rx
            margin_right = w - (cx + rx)
            margin_bottom = cy - ry
            margin_top = h - (cy + ry)
            min_margin = min(margin_left, margin_right, margin_bottom, margin_top)

            if min_margin < -1e-6:
                findings.append(
                    BlueprintConflict(
                        code="hole_wall_overlap",
                        severity="error",
                        message=f"Feature '{feat.id}' in view '{view.id}' extends outside the outer boundary.",
                        view_ids=[view.id],
                        feature_ids=[feat.id],
                    )
                )
            else:
                # The boards around an opening are narrow on purpose
                safe_min = 1.5 if feat.kind == "rect_cutout" else max(1.5, 0.25 * min(2.0 * rx, 2.0 * ry))
                if min_margin < safe_min:
                    findings.append(
                        BlueprintConflict(
                            code="thin_wall",
                            severity="warning",
                            message=(
                                f"Feature '{feat.id}' in view '{view.id}' has a thin wall margin "
                                f"({min_margin:.2f} mm < recommended {safe_min:.2f} mm)."
                            ),
                            view_ids=[view.id],
                            feature_ids=[feat.id],
                        )
                    )
            if feat.kind == "hole":
                circles.append(feat)

        # Pairwise hole overlap check
        for i in range(len(circles)):
            a = circles[i]
            ra = 0.5 * float(a.diameter_mm or 0.0)
            for j in range(i + 1, len(circles)):
                b = circles[j]
                rb = 0.5 * float(b.diameter_mm or 0.0)
                dist = math.hypot(a.center_mm[0] - b.center_mm[0], a.center_mm[1] - b.center_mm[1])
                if dist < (ra + rb - 1e-6):
                    findings.append(
                        BlueprintConflict(
                            code="hole_overlap",
                            severity="error",
                            message=(
                                f"Holes '{a.id}' and '{b.id}' overlap in view '{view.id}' "
                                f"(center spacing {dist:.2f} mm < {ra + rb:.2f} mm)."
                            ),
                            view_ids=[view.id],
                            feature_ids=[a.id, b.id],
                        )
                    )

        # Unwritten feature positions check
        if view.features:
            has_pos_dim = any(
                d.kind in ("edge_inset_x", "edge_inset_y", "center_distance")
                and d.provenance in _AUTHORITATIVE_PROVENANCE
                for d in view.dimensions
            )
            if not has_pos_dim:
                msg = (
                    f"View '{view.id}': feature center positions (edge insets / spacing) were not "
                    "written on the sketch and were estimated from the drawing."
                )
                findings.append(
                    BlueprintConflict(
                        code="unwritten_dimension",
                        severity="info",
                        message=msg,
                        view_ids=[view.id],
                        feature_ids=[f.id for f in view.features],
                    )
                )
                _append_unique(blueprint.missing_dimensions, msg)

    for view in blueprint.views:
        words = [
            word
            for word, axis in (("width", "x"), ("height", "y"))
            if not view.sections
            and any(d.provenance == "inferred" and d.needs_review and _dim_matches_local_axis(view.role, axis, d) for d in view.dimensions)
        ]
        if words:
            where = f" ({view.role} view)" if len(blueprint.views) > 1 else ""
            _append_unique(blueprint.missing_dimensions, _MISSING_OVERALL_NOTE + " and ".join(words) + where + ".")
        if view.sections and any(d.kind == "height" and d.provenance == "inferred" for d in view.dimensions):
            _append_unique(blueprint.missing_dimensions, _MISSING_HEIGHT_NOTE)
        if not view.notches:
            continue
        if view.notch_depth_mm is None:
            _append_unique(blueprint.missing_dimensions, _MISSING_NOTCH_NOTE)
        elif blueprint.part_thickness_mm is not None and view.notch_depth_mm >= blueprint.part_thickness_mm:
            findings.append(
                BlueprintConflict(
                    code="notch_too_deep",
                    severity="error",
                    message="The notch depth must be less than the part thickness, or the part falls into pieces.",
                    view_ids=[view.id],
                )
            )

    thickness = blueprint.part_thickness_mm
    if thickness is None:
        _append_unique(
            blueprint.missing_dimensions,
            _MISSING_THICKNESS_NOTE,
        )
    elif len(blueprint.views) > 1:
        # The 3D build extrudes by the part thickness, so say so when a side view states another height.
        for view in blueprint.views:
            mapping = _ORTHO_AXIS_MAP.get(view.role)
            if mapping is None or mapping[1] != "overall_height":
                continue
            stated = next(
                (
                    d
                    for d in view.dimensions
                    if d.provenance in _AUTHORITATIVE_PROVENANCE and _dim_matches_local_axis(view.role, "y", d)
                ),
                None,
            )
            if stated is None or abs(stated.value_mm - thickness) <= max(0.5, 0.02 * max(stated.value_mm, thickness)):
                continue
            findings.append(
                BlueprintConflict(
                    code="thickness_height_mismatch",
                    severity="warning",
                    message=(
                        f"Part thickness ({thickness:g} mm) differs from the height written in view "
                        f"'{view.id}' ({stated.value_mm:g} mm). The 3D build uses the part thickness."
                    ),
                    view_ids=[view.id],
                    dimension_ids=[stated.id],
                )
            )

    return findings


# Conflict codes that flag their dimensions with ``check_value`` when they are raised.
_DIMENSION_FLAGGING_CODES = frozenset({"cross_view_mismatch", "aspect_ratio_mismatch"})


def recheck_blueprint_after_edit(
    blueprint: DrawingBlueprint,
    edited_dimension_ids: Sequence[str] = (),
) -> DrawingBlueprint:
    """Return a copy of ``blueprint`` with every check re-run after the user edited a value.

    A cross-view mismatch flags its dimensions ``check_value=True``, and ``reconcile_multiview_dimensions``
    ignores flagged dimensions. Those flags are therefore lifted first, so that a disagreement which is
    still there is found again (instead of being hidden or overwritten) and a repaired one goes away.
    An ``aspect_ratio_mismatch`` needs the photo to be re-measured, so it is kept until the user edits one
    of the dimensions it names.
    """
    bp = copy.deepcopy(blueprint)
    edited = set(edited_dimension_ids)
    kept_aspect = [
        c for c in bp.conflicts if c.code == "aspect_ratio_mismatch" and edited.isdisjoint(c.dimension_ids)
    ]
    flagged_ids = {did for c in bp.conflicts if c.code in _DIMENSION_FLAGGING_CODES for did in c.dimension_ids}
    for view in bp.views:
        for dim in view.dimensions:
            if dim.id in flagged_ids:
                dim.check_value = False
                dim.needs_review = dim.provenance != "user_edited" and dim.confidence < 0.80

    if len(bp.views) > 1:
        bp = reconcile_multiview_dimensions(bp)
    cross = [c for c in bp.conflicts if c.code == "cross_view_mismatch"]

    aspect_ids = {did for c in kept_aspect for did in c.dimension_ids}
    for view in bp.views:
        for dim in view.dimensions:
            if dim.id in aspect_ids:
                dim.check_value = True
                dim.needs_review = True

    if bp.part_thickness_mm is not None:
        bp.missing_dimensions = [m for m in bp.missing_dimensions if m != _MISSING_THICKNESS_NOTE]
    # Added again by the check below while they still hold
    bp.missing_dimensions = [
        m
        for m in bp.missing_dimensions
        if m not in (_MISSING_NOTCH_NOTE, _MISSING_HEIGHT_NOTE) and not m.startswith(_MISSING_OVERALL_NOTE)
    ]
    bp.conflicts = cross + kept_aspect + verify_blueprint_geometry(bp)
    return bp


# ---------------------------------------------------------------------------
# May this be built? Never from a shape that was not understood, never from a size nobody gave
# ---------------------------------------------------------------------------

_SAME_FACE = {"top": "bottom", "bottom": "top", "front": "back", "back": "front", "left": "right", "right": "left"}


@dataclass(frozen=True, slots=True)
class MissingSize:
    """A size that is neither written on the sketch nor typed by the user."""

    what: str
    dimension_id: str = ""  # the dimension that holds the estimate; empty for the thickness


def primary_view(blueprint: DrawingBlueprint) -> BlueprintView:
    """The view whose outline is extruded to the part."""
    for role in ("single_2_5d", "top", "front"):
        found = next((v for v in blueprint.views if v.role == role), None)
        if found is not None:
            return found
    return blueprint.views[0]


def not_understood_reason(blueprint: DrawingBlueprint) -> str:
    """Why no part can be made of this drawing, whatever sizes are typed; empty if it was understood."""
    if not blueprint.views:
        return "Nothing was found on it."
    reason = next((v.not_understood for v in blueprint.views if v.not_understood), "")
    if reason:
        return reason
    main = primary_view(blueprint)
    if min(main.profile.width_mm, main.profile.height_mm) <= 0.0:
        return "No closed outline was found."
    for view in blueprint.views:
        if view is main or view.role == _SAME_FACE.get(main.role):
            continue
        if view.features or view.profile.shape not in ("rectangle", "rounded_rectangle"):
            return f"Its {view.role} view shows that the part is not flat."  # a plate is a plain strip from the side
    return "" if _views_line_up(blueprint) else "Its views do not fit together as the views of one flat part."


def _views_line_up(blueprint: DrawingBlueprint) -> bool:
    """Views on one sheet share a scale, so a side they have in common is drawn about equally long in each of them."""
    drawn: dict[tuple[str, str], list[int]] = {}
    for view in blueprint.views:
        for axis, px in zip(_ORTHO_AXIS_MAP.get(view.role, ()), view.source_bbox_px[2:]):
            if px > 0:
                drawn.setdefault((view.source_image_path, axis), []).append(px)
    return all(max(sizes) <= 1.6 * min(sizes) for sizes in drawn.values())


def missing_sizes(blueprint: DrawingBlueprint) -> list[MissingSize]:
    """The sizes that have to be typed before the part can be built.

    Ask this of the drawing as it was read and edited, not of a drawing version: versions round estimates, which then
    look like chosen sizes. Hole positions and the steps of an outline are measured from the drawing and only reported.
    """
    if not blueprint.views:
        return []
    view = primary_view(blueprint)
    # Both sizes are written, but the drawing is out of proportion: that is a warning, the numbers stand
    out_of_proportion = {i for c in blueprint.conflicts if c.code == "aspect_ratio_mismatch" for i in c.dimension_ids}

    def given(dim: BlueprintDimension, used_mm: float) -> bool:
        if dim.provenance == "inferred" and dim.needs_review:
            return False
        if abs(dim.value_mm - used_mm) > max(0.05, 0.01 * used_mm):
            return False  # doubtful, so the drawing was made with another size
        return not dim.check_value or dim.id in out_of_proportion

    missing: list[MissingSize] = []
    for what, axis, used_mm in (
        ("overall width", "x", view.profile.width_mm),
        ("overall height", "y", view.profile.height_mm),
    ):
        dims = [d for d in view.dimensions if _dim_matches_local_axis(view.role, axis, d)]
        if not any(given(d, used_mm) for d in dims):
            missing.append(MissingSize(what, dims[0].id if dims else ""))
    for feat in view.features:
        if feat.kind not in ("hole", "circle_boss"):
            continue
        dims = [d for d in view.dimensions if d.kind == "diameter" and feat.id in d.target_ids]
        if not any(given(d, float(feat.diameter_mm or 0.0)) for d in dims):
            missing.append(MissingSize("hole diameter", dims[0].id if dims else ""))
    for dim in view.dimensions:
        if dim.kind == "section" and dim.provenance == "inferred" and dim.needs_review:
            missing.append(MissingSize("section size", dim.id))
    height_only = view.role in ("front", "back", "left", "right") and blueprint.thickness_provenance == "propagated"
    if not blueprint.part_thickness_mm or blueprint.part_thickness_mm <= 0.0 or height_only:
        missing.append(MissingSize("thickness"))
    return missing


def reasons_not_to_build(blueprint: DrawingBlueprint) -> list[str]:
    """Empty if a part may be built from ``blueprint``."""
    reason = not_understood_reason(blueprint)
    if reason:
        return [reason]
    if overlapping_holes(blueprint):
        return ["Two holes overlap."]
    return [f"The {what} is not known." for what in dict.fromkeys(m.what for m in missing_sizes(blueprint))]


def overlapping_holes(blueprint: DrawingBlueprint) -> bool:
    """Two holes of the outline that is built cross each other: one outline cannot have both."""
    holes = [f for f in primary_view(blueprint).features if f.kind == "hole" and f.diameter_mm]
    return any(
        abs(a.diameter_mm - b.diameter_mm) / 2 < math.dist(a.center_mm, b.center_mm) < (a.diameter_mm + b.diameter_mm) / 2 - 1e-6  # type: ignore[operator]
        for a, b in combinations(holes, 2)
    )


def measured_from_drawing(blueprint: DrawingBlueprint) -> list[str]:
    """What is not written and cannot be typed yet, so it is taken from the drawing at the scale of the given sizes."""
    found = []
    if any(c.code == "unwritten_dimension" for c in blueprint.conflicts):
        found.append("hole positions")
    if STEPS_FROM_DRAWING_NOTE in blueprint.warnings:
        found.append("step sizes")
    return found


def set_view_overall_size(view: BlueprintView, local_axis: str, target_mm: float) -> None:
    """Resize a view along ``"x"`` or ``"y"``; the outline and the feature centers scale together."""
    if local_axis not in ("x", "y"):
        raise ValueError(f"local_axis must be 'x' or 'y', got {local_axis!r}")
    _scale_view_axis(view, local_axis, target_mm)


# ---------------------------------------------------------------------------
# View -> IngestResult adapter (keeps compatibility with existing SketchToCadBinder)
# ---------------------------------------------------------------------------


def _rotate_pt(x: float, y: float, angle_rad: float, cx: float, cy: float) -> tuple[float, float]:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (cx + x * c - y * s, cy + x * s + y * c)


def _emit_profile_loop(
    verts: list[tuple[float, float]],
    corner_radii_mm: list[float],
    corner_styles: list[str],
    lines: list[VectorLine],
    arcs: list[VectorArc],
    profile_line_ids: list[str],
    l_idx: int,
    a_idx: int,
) -> tuple[int, int]:
    """Emit a closed polygon loop with optional per-vertex tangent fillets or chamfers."""
    n = len(verts)
    has_treatments = n >= 3 and any(float(r) > 1e-6 for r in corner_radii_mm[:n])
    if not has_treatments:
        for i in range(n):
            l_idx += 1
            lid = f"line_{l_idx}"
            lines.append(VectorLine(id=lid, start_mm=verts[i], end_mm=verts[(i + 1) % n]))
            profile_line_ids.append(lid)
        return l_idx, a_idx

    radii = [float(corner_radii_mm[i]) if i < len(corner_radii_mm) else 0.0 for i in range(n)]
    styles = [
        (corner_styles[i].strip().lower() if i < len(corner_styles) and corner_styles[i] else ("fillet" if radii[i] > 1e-6 else "sharp"))
        for i in range(n)
    ]

    edge_lens: list[float] = []
    for i in range(n):
        p0, p1 = verts[i], verts[(i + 1) % n]
        edge_lens.append(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))

    u_in_list: list[tuple[float, float]] = []
    u_out_list: list[tuple[float, float]] = []
    thetas: list[float] = []
    trims: list[float] = []

    for i in range(n):
        v = verts[i]
        vp = verts[(i - 1) % n]
        vn = verts[(i + 1) % n]
        len_in = edge_lens[(i - 1) % n]
        len_out = edge_lens[i]
        if len_in < 1e-6 or len_out < 1e-6:
            u_in_list.append((1.0, 0.0))
            u_out_list.append((1.0, 0.0))
            thetas.append(0.0)
            trims.append(0.0)
            continue
        ui = ((vp[0] - v[0]) / len_in, (vp[1] - v[1]) / len_in)
        uo = ((vn[0] - v[0]) / len_out, (vn[1] - v[1]) / len_out)
        u_in_list.append(ui)
        u_out_list.append(uo)
        dot = max(-1.0, min(1.0, ui[0] * uo[0] + ui[1] * uo[1]))
        theta = math.acos(dot)
        thetas.append(theta)

        r_i = radii[i]
        st_i = styles[i]
        if r_i <= 1e-6 or st_i == "sharp" or theta < 1e-3 or abs(theta - math.pi) < 1e-3:
            trims.append(0.0)
            continue
        max_trim = 0.45 * min(len_in, len_out)
        if st_i == "chamfer":
            trims.append(min(r_i, max_trim))
        else:
            tan_half = math.tan(0.5 * theta)
            trims.append(min(r_i / max(tan_half, 1e-6), max_trim))

    # Clamp adjacent trims along every edge so trimmed segments never invert
    for i in range(n):
        j = (i + 1) % n
        elen = edge_lens[i]
        total = trims[i] + trims[j]
        if elen > 1e-6 and total > 0.90 * elen:
            scale = (0.90 * elen) / total
            trims[i] *= scale
            trims[j] *= scale

    p_before: list[tuple[float, float]] = []
    p_after: list[tuple[float, float]] = []
    for i in range(n):
        v = verts[i]
        d = trims[i]
        ui = u_in_list[i]
        uo = u_out_list[i]
        p_before.append((v[0] + ui[0] * d, v[1] + ui[1] * d))
        p_after.append((v[0] + uo[0] * d, v[1] + uo[1] * d))

    for i in range(n):
        j = (i + 1) % n
        seg_s = p_after[i]
        seg_e = p_before[j]
        if math.hypot(seg_e[0] - seg_s[0], seg_e[1] - seg_s[1]) > 1e-6:
            l_idx += 1
            lid = f"line_{l_idx}"
            lines.append(VectorLine(id=lid, start_mm=seg_s, end_mm=seg_e))
            profile_line_ids.append(lid)

        dj = trims[j]
        if dj <= 1e-6:
            continue
        pb = p_before[j]
        pa = p_after[j]
        if styles[j] == "chamfer":
            if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) > 1e-6:
                l_idx += 1
                lines.append(VectorLine(id=f"line_{l_idx}", start_mm=pb, end_mm=pa))
        else:
            theta = thetas[j]
            half_sin = math.sin(0.5 * theta)
            half_tan = math.tan(0.5 * theta)
            r_eff = dj * half_tan
            ui = u_in_list[j]
            uo = u_out_list[j]
            bx, by = ui[0] + uo[0], ui[1] + uo[1]
            blen = math.hypot(bx, by)
            if blen > 1e-9 and half_sin > 1e-6 and r_eff > 1e-6:
                dist_c = r_eff / half_sin
                vj = verts[j]
                cx = vj[0] + (bx / blen) * dist_c
                cy = vj[1] + (by / blen) * dist_c
                cross = (pb[0] - cx) * (pa[1] - cy) - (pb[1] - cy) * (pa[0] - cx)
                a_idx += 1
                arcs.append(
                    VectorArc(
                        id=f"arc_{a_idx}",
                        center_mm=(cx, cy),
                        start_mm=pb,
                        end_mm=pa,
                        ccw=(cross > 0.0),
                    )
                )

    return l_idx, a_idx


def blueprint_view_to_ingest_result(
    view: BlueprintView,
    *,
    part_thickness_mm: float | None = None,
) -> IngestResult:
    """Convert one ``BlueprintView`` into an ``IngestResult`` compatible with existing review/CAD tools."""
    lines: list[VectorLine] = []
    circles: list[VectorCircle] = []
    arcs: list[VectorArc] = []
    callouts: list[DimensionCallout] = []
    bindings: list[DimensionBinding] = []

    profile = view.profile
    l_idx = 0
    c_idx = 0
    a_idx = 0
    profile_line_ids: list[str] = []

    if profile.shape == "circle" and (profile.radius_mm or profile.width_mm > 0):
        c_idx += 1
        r = float(profile.radius_mm if profile.radius_mm is not None else 0.5 * profile.width_mm)
        ctr = profile.center_mm if profile.center_mm is not None else (0.5 * profile.width_mm, 0.5 * profile.height_mm)
        circles.append(VectorCircle(id=f"circle_{c_idx}", center_mm=ctr, radius_mm=r))
    else:
        verts = profile.vertices_mm if len(profile.vertices_mm) >= 3 else rect_vertices_mm(profile.width_mm, profile.height_mm)
        l_idx, a_idx = _emit_profile_loop(
            verts,
            profile.corner_radii_mm,
            profile.corner_styles,
            lines,
            arcs,
            profile_line_ids,
            l_idx,
            a_idx,
        )

    feat_to_prim: dict[str, str] = {}
    for feat in view.features:
        cx, cy = feat.center_mm
        if feat.kind in ("hole", "circle_boss") and feat.diameter_mm and feat.diameter_mm > 0:
            c_idx += 1
            cid = f"circle_{c_idx}"
            circles.append(VectorCircle(id=cid, center_mm=(cx, cy), radius_mm=0.5 * float(feat.diameter_mm)))
            feat_to_prim[feat.id] = cid
        elif feat.kind == "slot" and feat.width_mm and feat.height_mm:
            major = max(float(feat.width_mm), float(feat.height_mm))
            minor = min(float(feat.width_mm), float(feat.height_mm))
            r = 0.5 * minor
            half_span = max(0.0, 0.5 * (major - minor))
            ang = math.radians(float(feat.angle_deg or 0.0) + (90.0 if feat.height_mm > feat.width_mm else 0.0))
            c1 = _rotate_pt(-half_span, 0.0, ang, cx, cy)
            c2 = _rotate_pt(half_span, 0.0, ang, cx, cy)
            p1 = _rotate_pt(-half_span, -r, ang, cx, cy)
            p2 = _rotate_pt(half_span, -r, ang, cx, cy)
            p3 = _rotate_pt(half_span, r, ang, cx, cy)
            p4 = _rotate_pt(-half_span, r, ang, cx, cy)
            l_idx += 1
            lid1 = f"line_{l_idx}"
            lines.append(VectorLine(id=lid1, start_mm=p1, end_mm=p2))
            a_idx += 1
            arcs.append(VectorArc(id=f"arc_{a_idx}", center_mm=c2, start_mm=p2, end_mm=p3, ccw=True))
            l_idx += 1
            lines.append(VectorLine(id=f"line_{l_idx}", start_mm=p3, end_mm=p4))
            a_idx += 1
            arcs.append(VectorArc(id=f"arc_{a_idx}", center_mm=c1, start_mm=p4, end_mm=p1, ccw=True))
            feat_to_prim[feat.id] = lid1
        elif feat.kind == "rect_cutout" and feat.width_mm and feat.height_mm:
            hw, hh = 0.5 * float(feat.width_mm), 0.5 * float(feat.height_mm)
            ang = math.radians(float(feat.angle_deg or 0.0))
            corners = [
                _rotate_pt(-hw, -hh, ang, cx, cy),
                _rotate_pt(hw, -hh, ang, cx, cy),
                _rotate_pt(hw, hh, ang, cx, cy),
                _rotate_pt(-hw, hh, ang, cx, cy),
            ]
            first_lid = ""
            for ci in range(4):
                l_idx += 1
                lid = f"line_{l_idx}"
                if ci == 0:
                    first_lid = lid
                lines.append(VectorLine(id=lid, start_mm=corners[ci], end_mm=corners[(ci + 1) % 4]))
            feat_to_prim[feat.id] = first_lid

    # Identify longest bottom horizontal edge and longest extreme vertical edge for linear bindings
    horiz_edge = None
    vert_edge = None
    horiz_len_mm = 0.0
    vert_len_mm = 0.0
    if profile_line_ids:
        p_lines = [ln for ln in lines if ln.id in profile_line_ids]
        horiz_candidates = [ln for ln in p_lines if abs(ln.end_mm[0] - ln.start_mm[0]) >= abs(ln.end_mm[1] - ln.start_mm[1])]
        vert_candidates = [ln for ln in p_lines if ln not in horiz_candidates]
        if horiz_candidates:
            chosen_h = max(
                horiz_candidates,
                key=lambda ln: (
                    round(abs(ln.end_mm[0] - ln.start_mm[0]), 3),
                    -0.5 * (ln.start_mm[1] + ln.end_mm[1]),
                ),
            )
            horiz_edge = chosen_h.id
            horiz_len_mm = abs(chosen_h.end_mm[0] - chosen_h.start_mm[0])
        if vert_candidates:
            chosen_v = max(
                vert_candidates,
                key=lambda ln: (
                    round(abs(ln.end_mm[1] - ln.start_mm[1]), 3),
                    0.5 * (ln.start_mm[0] + ln.end_mm[0]),
                ),
            )
            vert_edge = chosen_v.id
            vert_len_mm = abs(chosen_v.end_mm[1] - chosen_v.start_mm[1])

    width_tol = max(0.05, 0.005 * max(profile.width_mm, 1.0))
    height_tol = max(0.05, 0.005 * max(profile.height_mm, 1.0))
    horiz_matches_full = horiz_edge is not None and abs(horiz_len_mm - float(profile.width_mm)) <= width_tol
    vert_matches_full = vert_edge is not None and abs(vert_len_mm - float(profile.height_mm)) <= height_tol

    for dim in view.dimensions:
        prefix = "diameter" if dim.kind == "diameter" else "radius" if dim.kind == "radius" else ""
        callout = DimensionCallout(
            id=dim.id,
            raw_text=dim.raw_text or f"{dim.value:g} {dim.unit.value}",
            value=float(dim.value),
            unit=dim.unit,
            bbox_px=dim.bbox_px,
            confidence=dim.confidence,
            prefix=prefix,
            needs_review=dim.needs_review,
            check_value=dim.check_value,
            suggested_value=dim.suggested_value,
            note=dim.note,
        )
        callouts.append(callout)

        if dim.kind == "width" and _is_profile_dimension(dim) and horiz_matches_full and horiz_edge is not None:
            bindings.append(DimensionBinding(dim.id, horiz_edge, "horizontal_distance", name="width"))
        elif dim.kind in ("height", "depth") and _is_profile_dimension(dim) and vert_matches_full and vert_edge is not None:
            bindings.append(DimensionBinding(dim.id, vert_edge, "vertical_distance", name="height"))
        elif dim.kind == "diameter":
            for tid in dim.target_ids:
                prim_id = feat_to_prim.get(tid)
                if prim_id is not None and prim_id.startswith("circle_"):
                    bindings.append(DimensionBinding(dim.id, prim_id, "diameter", name=f"dia_{tid}"))

    # 0 = not known: enough to show the drawing, and refused by ``ingest_to_part_document``
    depth_mm = float(part_thickness_mm) if (part_thickness_mm is not None and part_thickness_mm > 0.0) else 0.0
    cfg = VectorizationConfig(extrude_depth_mm=depth_mm)
    return IngestResult(
        lines=lines,
        circles=circles,
        arcs=arcs,
        callouts=callouts,
        bindings=bindings,
        config=cfg,
    )

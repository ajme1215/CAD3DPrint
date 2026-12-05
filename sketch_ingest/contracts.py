"""Typed contracts for Phase 2 deterministic paper-sketch vectorization & OCR binding.

Zero runtime OpenCV, Tesseract, or AI/ML dependencies are imported here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from cad_core.units import Unit


@dataclass(frozen=True, slots=True)
class RawSketchImage:
    """Input image descriptor for paper-sketch ingestion."""

    source_path: Path
    width_px: int
    height_px: int
    dpi: float = 300.0
    calibration_mm_per_px: float | None = None


@dataclass(frozen=True, slots=True)
class VectorLine:
    """Vectorized 2D line segment in millimeter sketch coordinates."""

    id: str
    start_mm: tuple[float, float]
    end_mm: tuple[float, float]
    construction: bool = False


@dataclass(frozen=True, slots=True)
class VectorCircle:
    """Vectorized 2D circle in millimeter sketch coordinates."""

    id: str
    center_mm: tuple[float, float]
    radius_mm: float
    construction: bool = False


@dataclass(frozen=True, slots=True)
class VectorArc:
    """Vectorized 2D circular arc in millimeter sketch coordinates."""

    id: str
    center_mm: tuple[float, float]
    start_mm: tuple[float, float]
    end_mm: tuple[float, float]
    ccw: bool = True
    construction: bool = False


@dataclass(frozen=True, slots=True)
class DimensionCallout:
    """Handwritten or printed dimension callout extracted deterministically via OCR."""

    id: str
    raw_text: str
    value: float
    unit: Unit
    bbox_px: tuple[int, int, int, int]
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class DimensionBinding:
    """Association between an extracted DimensionCallout and vectorized primitive(s)."""

    callout_id: str
    target_primitive_id: str
    kind: str  # "line_length", "horizontal_distance", "vertical_distance", "radius", "diameter", "angle"
    name: str | None = None


@dataclass(frozen=True, slots=True)
class VectorizationConfig:
    """Deterministic OpenCV + OCR ingestion configuration."""

    snap_tolerance_mm: float = 0.75
    ortho_angle_tolerance_deg: float = 3.5
    auto_snap_orthogonal: bool = True
    default_unit: Unit = Unit.MM


@dataclass(slots=True)
class IngestResult:
    """Complete output of deterministic paper-sketch vectorization + dimension binding."""

    image: RawSketchImage | None = None
    lines: list[VectorLine] = field(default_factory=list)
    circles: list[VectorCircle] = field(default_factory=list)
    arcs: list[VectorArc] = field(default_factory=list)
    callouts: list[DimensionCallout] = field(default_factory=list)
    bindings: list[DimensionBinding] = field(default_factory=list)
    config: VectorizationConfig = field(default_factory=VectorizationConfig)

"""Typed contracts for Phase 2 deterministic paper-sketch vectorization & OCR binding.

Zero OpenCV, Tesseract, or AI/ML dependencies are imported in this module.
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
class VectorSpline:
    """Vectorized 2D freeform spline curve in millimeter sketch coordinates."""

    id: str
    control_points_mm: list[tuple[float, float]]
    degree: int = 3
    closed: bool = False
    construction: bool = False


@dataclass(frozen=True, slots=True)
class TesseractStatus:
    """Discovery result for local Tesseract OCR executable."""

    available: bool
    executable_path: str | None
    version: str | None
    install_hint: str = "winget install -e --id UB-Mannheim.TesseractOCR"


@dataclass(frozen=True, slots=True)
class TextRegion:
    """Isolated text/callout region extracted during preprocessing."""

    id: str
    bbox_px: tuple[int, int, int, int]  # (x, y, w, h)
    orientation_hint: str = "horizontal"  # "horizontal" | "vertical"
    crop_gray: object | None = None


@dataclass(slots=True)
class PreprocessedSketch:
    """Deterministic OpenCV preprocessing output passed to vectorizer and OCR."""

    source_image: RawSketchImage
    width_px: int
    height_px: int
    scale_factor: float
    perspective_corrected: bool
    normalized_gray: object
    binary_ink: object
    structural_mask: object
    text_regions: list[TextRegion] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class DimensionCallout:
    """Handwritten or printed dimension callout extracted deterministically via OCR."""

    id: str
    raw_text: str
    value: float
    unit: Unit
    bbox_px: tuple[int, int, int, int]
    confidence: float = 1.0
    prefix: str = ""  # "", "diameter", "radius"
    multiplicity: int = 1
    needs_review: bool = False
    center_mm: tuple[float, float] | None = None
    # Sanity check against the drawing (``sanity_check_callouts``): the read does not fit the drawn proportions.
    check_value: bool = False
    suggested_value: float | None = None  # closest other read of the same label, if any
    candidates: tuple[float, ...] = ()  # distinct values the label was read as, best first
    note: str = ""  # human-readable reason (shown as a tooltip in the review dialog)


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
    ortho_angle_tolerance_deg: float = 8.0
    auto_snap_orthogonal: bool = True
    default_unit: Unit = Unit.MM
    enable_deskew: bool = True
    straightness_ratio: float = 0.035
    corner_angle_threshold_deg: float = 25.0
    corner_snap_tolerance_deg: float = 8.0
    parallel_angle_tolerance_deg: float = 5.0
    circle_fit_tolerance: float = 0.05
    hole_circle_fit_tolerance: float = 0.14
    hole_min_circularity: float = 0.48
    hole_max_oval_ratio: float = 1.95
    arc_fit_tolerance: float = 0.05
    min_ocr_confidence: float = 0.70
    extrude_depth_mm: float = 10.0
    tesseract_cmd: str | None = None


@dataclass(slots=True)
class IngestResult:
    """Complete output of deterministic paper-sketch vectorization + dimension binding."""

    image: RawSketchImage | None = None
    lines: list[VectorLine] = field(default_factory=list)
    circles: list[VectorCircle] = field(default_factory=list)
    arcs: list[VectorArc] = field(default_factory=list)
    splines: list[VectorSpline] = field(default_factory=list)
    callouts: list[DimensionCallout] = field(default_factory=list)
    bindings: list[DimensionBinding] = field(default_factory=list)
    config: VectorizationConfig = field(default_factory=VectorizationConfig)
    mm_per_px: float = 25.4 / 300.0
    image_width_px: int = 0
    image_height_px: int = 0
    perspective_corrected: bool = False
    preprocessed: PreprocessedSketch | None = None
    warnings: list[str] = field(default_factory=list)
    tesseract_status: TesseractStatus | None = None

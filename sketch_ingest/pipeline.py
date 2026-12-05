"""Deterministic Phase 2 pipeline boundaries and SketchToCadBinder."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

from cad_core.sketch.constraints import (
    DiameterConstraint,
    HorizontalConstraint,
    HorizontalDistanceConstraint,
    LineLengthConstraint,
    RadiusConstraint,
    VerticalConstraint,
    VerticalDistanceConstraint,
)
from cad_core.sketch.entities import SketchPoint
from cad_core.sketch.solver import Sketch
from cad_core.units import Length
from sketch_ingest.contracts import (
    DimensionBinding,
    DimensionCallout,
    IngestResult,
    RawSketchImage,
    VectorArc,
    VectorCircle,
    VectorLine,
    VectorizationConfig,
)


class ImagePreprocessor(ABC):
    """Phase 2 ABC: deterministic thresholding, deskew, and morphological thinning."""

    @abstractmethod
    def preprocess(self, image: RawSketchImage) -> object:
        raise NotImplementedError("Phase 2: deterministic OpenCV preprocessing not yet implemented")


class PrimitiveVectorizer(ABC):
    """Phase 2 ABC: Hough/contour-based line, circle, and arc vectorization."""

    @abstractmethod
    def vectorize(self, binary_image: object, config: VectorizationConfig) -> tuple[
        list[VectorLine], list[VectorCircle], list[VectorArc]
    ]:
        raise NotImplementedError("Phase 2: deterministic OpenCV vectorization not yet implemented")


class DimensionOcrExtractor(ABC):
    """Phase 2 ABC: deterministic Tesseract OCR + leader-line spatial pairing."""

    @abstractmethod
    def extract(
        self,
        image: RawSketchImage,
        lines: list[VectorLine],
        circles: list[VectorCircle],
        arcs: list[VectorArc],
    ) -> tuple[list[DimensionCallout], list[DimensionBinding]]:
        raise NotImplementedError("Phase 2: deterministic OCR dimension extraction not yet implemented")


class SketchIngestPipeline:
    """Placeholder orchestrator for Phase 2 paper-sketch-to-CAD ingestion."""

    def __init__(
        self,
        preprocessor: ImagePreprocessor | None = None,
        vectorizer: PrimitiveVectorizer | None = None,
        ocr_extractor: DimensionOcrExtractor | None = None,
    ) -> None:
        self.preprocessor = preprocessor
        self.vectorizer = vectorizer
        self.ocr_extractor = ocr_extractor

    def run(self, image: RawSketchImage, config: VectorizationConfig | None = None) -> IngestResult:
        if self.preprocessor is None or self.vectorizer is None or self.ocr_extractor is None:
            raise NotImplementedError(
                "Phase 2: deterministic OpenCV + Tesseract ingestion is not enabled in Phase 1"
            )
        cfg = config or VectorizationConfig()
        pre = self.preprocessor.preprocess(image)
        lines, circles, arcs = self.vectorizer.vectorize(pre, cfg)
        callouts, bindings = self.ocr_extractor.extract(image, lines, circles, arcs)
        return IngestResult(
            image=image,
            lines=lines,
            circles=circles,
            arcs=arcs,
            callouts=callouts,
            bindings=bindings,
            config=cfg,
        )


class SketchToCadBinder:
    """Deterministically binds an IngestResult into a solvable cad_core.sketch.Sketch."""

    def bind(self, result: IngestResult, *, sketch_id: str = "ingested_sketch", name: str = "Ingested Sketch") -> Sketch:
        sketch = Sketch(id=sketch_id, name=name)
        snap_tol = result.config.snap_tolerance_mm
        ortho_tol_rad = math.radians(result.config.ortho_angle_tolerance_deg)

        created_pts: list[SketchPoint] = []

        def get_or_create_point(xy: tuple[float, float]) -> SketchPoint:
            for pt in created_pts:
                if math.hypot(pt.x - xy[0], pt.y - xy[1]) <= snap_tol:
                    return pt
            is_first = len(created_pts) == 0
            pt = sketch.add_point(xy[0], xy[1], fixed=is_first)
            created_pts.append(pt)
            return pt

        entity_map: dict[str, str] = {}

        for vline in result.lines:
            p_start = get_or_create_point(vline.start_mm)
            p_end = get_or_create_point(vline.end_mm)
            ent = sketch.add_line(p_start, p_end, construction=vline.construction, entity_id=vline.id)
            entity_map[vline.id] = ent.id

            if result.config.auto_snap_orthogonal and not vline.construction:
                dx = p_end.x - p_start.x
                dy = p_end.y - p_start.y
                length = math.hypot(dx, dy)
                if length > 1e-6:
                    ang = abs(math.atan2(dy, dx))
                    if ang <= ortho_tol_rad or abs(ang - math.pi) <= ortho_tol_rad:
                        sketch.add_constraint(HorizontalConstraint(f"h_{vline.id}", ent.id))
                    elif abs(ang - 0.5 * math.pi) <= ortho_tol_rad:
                        sketch.add_constraint(VerticalConstraint(f"v_{vline.id}", ent.id))

        for vcirc in result.circles:
            pc = get_or_create_point(vcirc.center_mm)
            ent_c = sketch.add_circle(pc, vcirc.radius_mm, construction=vcirc.construction, entity_id=vcirc.id)
            entity_map[vcirc.id] = ent_c.id

        for varc in result.arcs:
            pc = get_or_create_point(varc.center_mm)
            ps = get_or_create_point(varc.start_mm)
            pe = get_or_create_point(varc.end_mm)
            ent_a = sketch.add_arc(pc, ps, pe, ccw=varc.ccw, construction=varc.construction, entity_id=varc.id)
            entity_map[varc.id] = ent_a.id

        callout_by_id = {c.id: c for c in result.callouts}
        for b_idx, binding in enumerate(result.bindings):
            callout = callout_by_id.get(binding.callout_id)
            if callout is None:
                continue
            target_id = entity_map.get(binding.target_primitive_id)
            if target_id is None:
                continue
            length = Length.from_value(callout.value, callout.unit)
            cid = f"dim_{b_idx}_{callout.id}"
            dim_name = binding.name or callout.id

            if binding.kind == "line_length":
                sketch.add_constraint(LineLengthConstraint(cid, target_id, length, name=dim_name))
            elif binding.kind == "horizontal_distance":
                line_ent = sketch.entities[target_id]
                sketch.add_constraint(
                    HorizontalDistanceConstraint(
                        cid, line_ent.start_id, line_ent.end_id, length, name=dim_name  # type: ignore[attr-defined]
                    )
                )
            elif binding.kind == "vertical_distance":
                line_ent = sketch.entities[target_id]
                sketch.add_constraint(
                    VerticalDistanceConstraint(
                        cid, line_ent.start_id, line_ent.end_id, length, name=dim_name  # type: ignore[attr-defined]
                    )
                )
            elif binding.kind == "radius":
                sketch.add_constraint(RadiusConstraint(cid, target_id, length, name=dim_name))
            elif binding.kind == "diameter":
                sketch.add_constraint(DiameterConstraint(cid, target_id, length, name=dim_name))

        return sketch

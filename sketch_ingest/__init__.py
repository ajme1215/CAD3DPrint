"""sketch_ingest — Phase 2 deterministic OpenCV + Tesseract paper-sketch ingestion."""

from sketch_ingest.contracts import (
    DimensionBinding,
    DimensionCallout,
    IngestResult,
    PreprocessedSketch,
    RawSketchImage,
    TesseractStatus,
    TextRegion,
    VectorArc,
    VectorCircle,
    VectorLine,
    VectorSpline,
    VectorizationConfig,
)
from sketch_ingest.ocr_dimensions import (
    ParsedDimension,
    TesseractDimensionExtractor,
    bind_callouts_to_primitives,
    calibrate_scale_from_bindings,
    find_tesseract_executable,
    get_tesseract_status,
    parse_dimension_text,
)
from sketch_ingest.pipeline import (
    DimensionOcrExtractor,
    ImagePreprocessor,
    PrimitiveVectorizer,
    SketchIngestPipeline,
    SketchToCadBinder,
    ingest_to_part_document,
)
from sketch_ingest.preprocess import OpenCvPreprocessor, load_sketch_image
from sketch_ingest.vectorizer import (
    OpenCvGeometryVectorizer,
    convert_selected_primitives,
    fit_circle_taubin,
)

__all__ = [
    "DimensionBinding",
    "DimensionCallout",
    "DimensionOcrExtractor",
    "ImagePreprocessor",
    "IngestResult",
    "OpenCvGeometryVectorizer",
    "OpenCvPreprocessor",
    "ParsedDimension",
    "PreprocessedSketch",
    "PrimitiveVectorizer",
    "RawSketchImage",
    "SketchIngestPipeline",
    "SketchToCadBinder",
    "TesseractDimensionExtractor",
    "TesseractStatus",
    "TextRegion",
    "VectorArc",
    "VectorCircle",
    "VectorLine",
    "VectorSpline",
    "VectorizationConfig",
    "bind_callouts_to_primitives",
    "calibrate_scale_from_bindings",
    "convert_selected_primitives",
    "find_tesseract_executable",
    "fit_circle_taubin",
    "get_tesseract_status",
    "ingest_to_part_document",
    "load_sketch_image",
    "parse_dimension_text",
]

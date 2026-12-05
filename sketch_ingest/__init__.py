"""sketch_ingest — Phase 2 deterministic OpenCV + OCR ingestion boundary."""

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
from sketch_ingest.pipeline import (
    DimensionOcrExtractor,
    ImagePreprocessor,
    PrimitiveVectorizer,
    SketchIngestPipeline,
    SketchToCadBinder,
)

__all__ = [
    "DimensionBinding",
    "DimensionCallout",
    "DimensionOcrExtractor",
    "ImagePreprocessor",
    "IngestResult",
    "PrimitiveVectorizer",
    "RawSketchImage",
    "SketchIngestPipeline",
    "SketchToCadBinder",
    "VectorArc",
    "VectorCircle",
    "VectorLine",
    "VectorizationConfig",
]

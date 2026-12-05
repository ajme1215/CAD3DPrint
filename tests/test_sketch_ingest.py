"""Tests for Phase 2 sketch_ingest deterministic contracts and SketchToCadBinder."""

from pathlib import Path
import pytest

from cad_core import ExtrudeFeature, OperationType, PartDocument, SketchFeature, SketchPlane, Unit
from cad_core.units import Length
from sketch_ingest import (
    DimensionBinding,
    DimensionCallout,
    IngestResult,
    RawSketchImage,
    SketchIngestPipeline,
    SketchToCadBinder,
    VectorLine,
    VectorizationConfig,
)


def test_phase2_pipeline_stub_raises_not_implemented():
    pipe = SketchIngestPipeline()
    img = RawSketchImage(source_path=Path("dummy.png"), width_px=1000, height_px=800)
    with pytest.raises(NotImplementedError):
        pipe.run(img)


def test_sketch_to_cad_binder_produces_solvable_3d_extrudable_sketch():
    # Simulate noisy vectorized rectangle (2.0 in x 1.0 in) with bound OCR callouts
    ingest = IngestResult(
        lines=[
            VectorLine("l0", (0.0, 0.0), (50.2, 0.4)),
            VectorLine("l1", (50.5, 0.1), (49.9, 25.1)),
            VectorLine("l2", (50.1, 25.3), (0.2, 25.2)),
            VectorLine("l3", (-0.1, 25.0), (0.1, 0.1)),
        ],
        callouts=[
            DimensionCallout("c_w", "2.0 in", 2.0, Unit.INCH, (100, 10, 80, 30)),
            DimensionCallout("c_h", "25.4 mm", 25.4, Unit.MM, (200, 50, 80, 30)),
        ],
        bindings=[
            DimensionBinding("c_w", "l0", "horizontal_distance", name="width"),
            DimensionBinding("c_h", "l3", "vertical_distance", name="height"),
        ],
        config=VectorizationConfig(snap_tolerance_mm=1.0, auto_snap_orthogonal=True),
    )

    binder = SketchToCadBinder()
    sk = binder.bind(ingest)
    res = sk.solve()
    assert res.is_valid
    assert res.max_residual_mm < 1e-6

    doc = PartDocument(name="Ingested Block")
    doc.add_feature(SketchFeature("sk_in", "Ingested Sketch", SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("ext", "Extrude", "sk_in", Length.from_mm(10.0), OperationType.NEW_BODY))
    build = doc.rebuild()
    assert build.success
    assert build.metrics is not None
    assert build.metrics.volume_mm3 == pytest.approx(50.8 * 25.4 * 10.0, rel=1e-3)

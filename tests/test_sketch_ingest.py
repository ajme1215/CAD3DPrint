"""Tests for Phase 2 deterministic OpenCV + Tesseract paper-sketch ingestion."""

import math
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from cad_core import ExtrudeFeature, OperationType, PartDocument, SketchFeature, SketchPlane, Unit, tessellate_shape
from cad_core.units import Length
from print_export import export_3mf, validate_mesh
from sketch_ingest import (
    DimensionBinding,
    DimensionCallout,
    IngestResult,
    SketchIngestPipeline,
    SketchToCadBinder,
    VectorArc,
    VectorCircle,
    VectorLine,
    VectorSpline,
    VectorizationConfig,
    convert_selected_primitives,
    get_tesseract_status,
    ingest_to_part_document,
    parse_dimension_text,
)


def test_parse_dimension_text_formats_and_units():
    d1 = parse_dimension_text("80 mm")
    assert d1 is not None and d1.value == pytest.approx(80.0) and d1.unit == Unit.MM and not d1.ambiguous

    d2 = parse_dimension_text('3/4"')
    assert d2 is not None and d2.value == pytest.approx(0.75) and d2.unit == Unit.INCH

    d3 = parse_dimension_text("1-1/2 in")
    assert d3 is not None and d3.value == pytest.approx(1.5) and d3.unit == Unit.INCH

    d4 = parse_dimension_text("2x Ø6.5 mm")
    assert d4 is not None and d4.multiplicity == 2 and d4.prefix == "diameter" and d4.value == pytest.approx(6.5)

    d5 = parse_dimension_text("R20")
    assert d5 is not None and d5.prefix == "radius" and d5.value == pytest.approx(20.0) and d5.unit == Unit.MM

    d6 = parse_dimension_text("2O.5 mm")
    assert d6 is not None and d6.value == pytest.approx(20.5) and d6.ambiguous


def test_sketch_to_cad_binder_produces_solvable_3d_extrudable_sketch():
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


def test_missing_tesseract_handled_gracefully(tmp_path):
    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (80, 60), (320, 240), (15, 15, 15), 4)
    p = tmp_path / "rect_no_tess.png"
    cv2.imwrite(str(p), img)

    cfg = VectorizationConfig(tesseract_cmd="__nonexistent_tesseract_bin__")
    pipe = SketchIngestPipeline()
    res = pipe.run(p, config=cfg)
    assert res.tesseract_status is not None and not res.tesseract_status.available
    assert any("Tesseract OCR not found" in w for w in res.warnings)
    assert len(res.lines) == 4
    doc = ingest_to_part_document(res)
    assert doc.rebuild().success


def test_end_to_end_orthogonal_plate_with_holes_and_ocr(tmp_path):
    assert get_tesseract_status().available, "Tesseract OCR must be installed for Phase 2 OCR tests"

    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (180, 150), (580, 400), (20, 20, 20), 4)
    cv2.circle(img, (260, 275), 25, (20, 20, 20), 4)
    cv2.circle(img, (500, 275), 25, (20, 20, 20), 4)
    cv2.putText(img, "80 mm", (330, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 15, 15), 2, cv2.LINE_AA)
    cv2.putText(img, "50 mm", (605, 285), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 15, 15), 2, cv2.LINE_AA)
    cv2.putText(img, "DIA 10", (200, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (15, 15, 15), 2, cv2.LINE_AA)

    src = tmp_path / "plate_with_holes.png"
    cv2.imwrite(str(src), img)

    res = SketchIngestPipeline().run(src)
    assert len(res.lines) == 4
    assert len(res.circles) == 2
    values = sorted(round(c.value, 1) for c in res.callouts)
    assert 80.0 in values
    assert 50.0 in values
    assert any(c.prefix == "diameter" and c.value == pytest.approx(10.0) for c in res.callouts)

    doc = ingest_to_part_document(res, part_name="Ingested Plate", extrude_depth=Length.from_mm(8.0))
    build = doc.rebuild()
    assert build.success and build.shape is not None
    assert build.metrics is not None and build.metrics.is_valid

    _, pm = tessellate_shape(build.shape)
    rep = validate_mesh(pm)
    assert rep.is_print_ready
    out_3mf = tmp_path / "plate.3mf"
    export_3mf(build.shape, out_3mf, object_name="Ingested Plate")
    assert out_3mf.exists() and out_3mf.stat().st_size > 0


def test_end_to_end_angled_noisy_photo_deskew(tmp_path):
    # Draw crisp sketch on white sheet, then warp onto dark desk + add illumination gradient
    sheet = np.full((600, 700, 3), 245, dtype=np.uint8)
    # Slight hand-drawn wobble on lines via small polyline offsets
    pts = np.array([[140, 140], [340, 143], [540, 138], [543, 300], [538, 440], [340, 442], [142, 439], [138, 290]], np.int32)
    cv2.polylines(sheet, [pts], isClosed=True, color=(20, 20, 20), thickness=5)
    cv2.putText(sheet, "60 mm", (290, 105), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)

    src_quad = np.array([[0, 0], [699, 0], [699, 599], [0, 599]], dtype=np.float32)
    dst_quad = np.array([[110, 75], [760, 115], [710, 650], [70, 610]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src_quad, dst_quad)

    desk = np.full((720, 860, 3), 38, dtype=np.uint8)
    warped = cv2.warpPerspective(sheet, mat, (860, 720), dst=desk, borderMode=cv2.BORDER_TRANSPARENT)

    # Apply subtle directional lighting gradient across photo
    grad = np.linspace(0.82, 1.0, 860, dtype=np.float32)[None, :, None]
    noisy = np.clip(warped.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    p_photo = tmp_path / "angled_photo.jpg"
    cv2.imwrite(str(p_photo), noisy)

    res = SketchIngestPipeline().run(p_photo)
    assert res.perspective_corrected is True
    assert len(res.lines) == 4
    doc = ingest_to_part_document(res, part_name="Deskewed Block")
    build = doc.rebuild()
    assert build.success and build.shape is not None
    assert build.metrics is not None and build.metrics.is_valid
    _, pm = tessellate_shape(build.shape)
    assert validate_mesh(pm).is_print_ready


def test_end_to_end_curved_arch_profile_preserves_arcs(tmp_path):
    img = np.full((600, 700, 3), 255, dtype=np.uint8)
    cv2.line(img, (200, 450), (440, 450), (20, 20, 20), 4)
    cv2.line(img, (440, 450), (440, 270), (20, 20, 20), 4)
    cv2.ellipse(img, (320, 270), (120, 120), 0, 180, 360, (20, 20, 20), 4)
    cv2.line(img, (200, 270), (200, 450), (20, 20, 20), 4)
    cv2.circle(img, (320, 270), 36, (20, 20, 20), 4)
    cv2.putText(img, "R20", (445, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 2, cv2.LINE_AA)

    p_arch = tmp_path / "arch_profile.png"
    cv2.imwrite(str(p_arch), img)

    res = SketchIngestPipeline().run(p_arch)
    assert len(res.arcs) >= 1, "Curved arch must be preserved as VectorArc, not flattened into lines"
    assert len(res.circles) >= 1
    assert any(c.prefix == "radius" and c.value == pytest.approx(20.0) for c in res.callouts)

    doc = ingest_to_part_document(res, part_name="Arch Bracket")
    build = doc.rebuild()
    assert build.success and build.shape is not None
    assert build.metrics is not None and build.metrics.is_valid

    _, pm = tessellate_shape(build.shape)
    assert validate_mesh(pm).is_print_ready
    out_3mf = tmp_path / "arch.3mf"
    export_3mf(build.shape, out_3mf, object_name="Arch Bracket")
    assert out_3mf.exists()


def test_noisy_curve_heavy_sketch_fast_and_valid(tmp_path):
    """Regression test: noisy, curve-heavy hand-drawn sketch must solve & rebuild in < 2s."""
    rng = np.random.default_rng(42)
    img = np.full((700, 900, 3), 242, dtype=np.uint8)

    # Hand-jittered curve-heavy cam/lobed contour with sinusoidal wavy top and rounded ends
    pts = []
    for k in range(36):
        ang = math.pi * (k / 35.0) - 0.5 * math.pi  # right semicircle
        r = 120.0 + rng.uniform(-3.0, 3.0)
        pts.append([560 + r * math.cos(ang), 340 + r * math.sin(ang)])
    for k in range(30):
        t = k / 29.0
        x = 560 - 240 * t
        y = 460 + 22 * math.sin(2.0 * math.pi * t) + rng.uniform(-3.0, 3.0)
        pts.append([x, y])
    for k in range(36):
        ang = 0.5 * math.pi + math.pi * (k / 35.0)  # left semicircle
        r = 120.0 + rng.uniform(-3.0, 3.0)
        pts.append([320 + r * math.cos(ang), 340 + r * math.sin(ang)])
    for k in range(30):
        t = k / 29.0
        x = 320 + 240 * t
        y = 220 - 18 * math.sin(2.0 * math.pi * t) + rng.uniform(-3.0, 3.0)
        pts.append([x, y])

    poly = np.asarray(pts, dtype=np.int32)
    cv2.polylines(img, [poly], isClosed=True, color=(18, 18, 18), thickness=5)
    cv2.circle(img, (320, 340), 32, (18, 18, 18), 4)
    cv2.circle(img, (560, 340), 32, (18, 18, 18), 4)
    cv2.putText(img, "DIA 12", (280, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2, cv2.LINE_AA)
    cv2.putText(img, "90 mm", (390, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 2, cv2.LINE_AA)

    # Add realistic paper grain + faint speckles
    noise = rng.normal(0, 6.0, img.shape).astype(np.int16)
    noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    p = tmp_path / "noisy_curve_heavy.jpg"
    cv2.imwrite(str(p), noisy)

    res = SketchIngestPipeline().run(p)
    for sp in res.splines:
        assert len(sp.control_points_mm) <= 12

    t0 = time.perf_counter()
    doc = ingest_to_part_document(res, part_name="Noisy Curve Part")
    build = doc.rebuild()
    elapsed = time.perf_counter() - t0

    assert elapsed < 2.0, f"ingest_to_part_document + rebuild took too long: {elapsed:.2f}s"
    assert build.success and build.shape is not None
    assert build.metrics is not None and build.metrics.is_valid


def test_parse_dimension_text_handprint_normalizations():
    d1 = parse_dimension_text("I0 MM DIA")
    assert d1 is not None and d1.value == pytest.approx(10.0) and d1.unit == Unit.MM
    assert d1.prefix == "diameter" and d1.ambiguous

    d2 = parse_dimension_text("l0 mm")
    assert d2 is not None and d2.value == pytest.approx(10.0) and d2.unit == Unit.MM and d2.ambiguous

    d3 = parse_dimension_text("2O mm")
    assert d3 is not None and d3.value == pytest.approx(20.0) and d3.unit == Unit.MM and d3.ambiguous

    d4 = parse_dimension_text("50 mn")
    assert d4 is not None and d4.value == pytest.approx(50.0) and d4.unit == Unit.MM and d4.ambiguous

    d5 = parse_dimension_text("10 MM DIA")
    assert d5 is not None and d5.value == pytest.approx(10.0) and d5.unit == Unit.MM
    assert d5.prefix == "diameter" and d5.ambiguous


def test_real_hand_sketch_benchmark(tmp_path):
    """Benchmark on real lined-notebook sketch photo: clean outer profile, 4 hole circles, valid 3D solid."""
    sample_path = Path(__file__).resolve().parent / "fixtures" / "sample_hand_sketch.jpg"
    assert sample_path.exists()

    res = SketchIngestPipeline().run(sample_path)
    assert 4 <= len(res.lines) <= 6
    assert len(res.circles) >= 3
    assert len(res.splines) == 0

    for c in res.callouts:
        assert c.value > 0.0
        if c.confidence < res.config.min_ocr_confidence:
            assert c.needs_review

    t0 = time.perf_counter()
    doc = ingest_to_part_document(res, part_name="Hand Sketch Plate", extrude_depth=Length.from_mm(20.0))
    build = doc.rebuild()
    elapsed = time.perf_counter() - t0

    assert elapsed < 2.0, f"ingest_to_part_document + rebuild took too long: {elapsed:.2f}s"
    assert build.success and build.shape is not None
    assert build.metrics is not None and build.metrics.is_valid
    assert all(s.success for s in build.feature_statuses)

    _, pm = tessellate_shape(build.shape)
    rep = validate_mesh(pm)
    assert rep.is_print_ready

    out_3mf = tmp_path / "hand_sketch_plate.3mf"
    export_3mf(build.shape, out_3mf, object_name="Hand Sketch Plate")
    assert out_3mf.exists() and out_3mf.stat().st_size > 0


def test_oval_and_wobbly_hand_drawn_holes_with_leader_ticks(tmp_path):
    """Wobbly, oval, leader-touched, and slightly open hand-drawn holes classify as VectorCircle; rectangles stay lines."""
    rng = np.random.default_rng(7)
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (80, 70), (720, 530), (15, 15, 15), 5)

    # 1. Slightly oval wobbly hand-drawn hole rotated 20 deg
    theta = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    ang_rot = math.radians(20.0)
    ca, sa = math.cos(ang_rot), math.sin(ang_rot)
    oval_pts = []
    for t in theta:
        rx = (30.0 + rng.uniform(-2.5, 2.5)) * math.cos(t)
        ry = (20.0 + rng.uniform(-2.5, 2.5)) * math.sin(t)
        x = 200.0 + rx * ca - ry * sa
        y = 190.0 + rx * sa + ry * ca
        oval_pts.append([int(round(x)), int(round(y))])
    cv2.polylines(img, [np.asarray(oval_pts, dtype=np.int32)], isClosed=True, color=(15, 15, 15), thickness=4)

    # 2. Wobbly circular hole with attached short leader/arrow tick touching outer rim
    circ_pts = []
    for t in theta:
        r = 25.0 + rng.uniform(-2.2, 2.2)
        circ_pts.append([int(round(560.0 + r * math.cos(t))), int(round(190.0 + r * math.sin(t)))])
    cv2.polylines(img, [np.asarray(circ_pts, dtype=np.int32)], isClosed=True, color=(15, 15, 15), thickness=4)
    cv2.line(img, (584, 190), (632, 178), (15, 15, 15), 4)
    cv2.line(img, (595, 181), (584, 190), (15, 15, 15), 3)
    cv2.line(img, (597, 196), (584, 190), (15, 15, 15), 3)

    # 3. Slightly open hand-drawn circle (~335 deg arc with ~6 px pen-lift gap)
    open_pts = []
    for t in np.linspace(math.radians(15.0), math.radians(350.0), 42):
        r = 24.0 + rng.uniform(-1.5, 1.5)
        open_pts.append([int(round(200.0 + r * math.cos(t))), int(round(400.0 + r * math.sin(t)))])
    cv2.polylines(img, [np.asarray(open_pts, dtype=np.int32)], isClosed=False, color=(15, 15, 15), thickness=4)

    # 4. Crisp rectangular interior cutout (must stay 4 lines, NOT classified as a circle)
    cv2.rectangle(img, (480, 355), (550, 405), (15, 15, 15), 4)

    src = tmp_path / "hand_holes.png"
    cv2.imwrite(str(src), img)

    res = SketchIngestPipeline().run(src, config=VectorizationConfig(tesseract_cmd="__skip__"))
    assert len(res.circles) == 3, f"Expected 3 hole circles, got {len(res.circles)} (arcs={len(res.arcs)}, splines={len(res.splines)})"
    assert len(res.lines) >= 8

    doc = ingest_to_part_document(res, part_name="Wobbly Holes Plate", extrude_depth=Length.from_mm(10.0))
    build = doc.rebuild()
    assert build.success and build.shape is not None
    assert build.metrics is not None and build.metrics.is_valid
    _, pm = tessellate_shape(build.shape)
    assert validate_mesh(pm).is_print_ready


def test_plain_paper_wobbly_plate_strips_dim_bars_coalesces_holes_and_scales_solid(tmp_path):
    """Overhaul test: wobbly ~7 deg tilted plate + external dim bars + broken 2-arc hole -> exact 80x50x20 solid."""
    rng = np.random.default_rng(12)
    img = np.full((700, 950, 3), 248, dtype=np.uint8)
    pts = []
    for k in range(25):
        t = k / 24.0
        pts.append([120 + 620 * t, 140 + 4 * math.sin(3 * math.pi * t) + rng.uniform(-3, 3)])
    for k in range(1, 20):
        t = k / 19.0
        pts.append([740 - 45 * t + rng.uniform(-3, 3), 140 + 380 * t])
    for k in range(1, 25):
        t = k / 24.0
        pts.append([695 - 575 * t, 520 + 4 * math.sin(2 * math.pi * t) + rng.uniform(-3, 3)])
    for k in range(1, 19):
        t = k / 18.0
        pts.append([120 + rng.uniform(-3, 3), 520 - 380 * t])
    cv2.polylines(img, [np.asarray(pts, dtype=np.int32)], isClosed=True, color=(20, 20, 20), thickness=5)

    # External dimension bars + extension lines that must be stripped from structural geometry
    cv2.line(img, (120, 580), (695, 580), (25, 25, 25), 3)
    cv2.line(img, (120, 560), (120, 600), (25, 25, 25), 3)
    cv2.line(img, (695, 560), (695, 600), (25, 25, 25), 3)
    cv2.line(img, (790, 140), (790, 520), (25, 25, 25), 3)
    cv2.line(img, (770, 140), (810, 140), (25, 25, 25), 3)
    cv2.line(img, (770, 520), (810, 520), (25, 25, 25), 3)

    # 3 wobbly holes + 1 fragmented hole drawn as two separate curved strokes
    for cx, cy in [(200, 220), (620, 220), (200, 440)]:
        th = np.linspace(0, 2 * math.pi, 36, endpoint=False)
        hp = [[int(cx + (24 + rng.uniform(-3, 3)) * math.cos(t)), int(cy + (20 + rng.uniform(-3, 3)) * math.sin(t))] for t in th]
        cv2.polylines(img, [np.asarray(hp, dtype=np.int32)], isClosed=True, color=(20, 20, 20), thickness=4)
    for a0, a1 in [(20, 165), (200, 345)]:
        hp = [[int(600 + 24 * math.cos(math.radians(a))), int(440 + 24 * math.sin(math.radians(a)))] for a in range(a0, a1, 8)]
        cv2.polylines(img, [np.asarray(hp, dtype=np.int32)], isClosed=False, color=(20, 20, 20), thickness=4)

    src = tmp_path / "wobbly_plate_with_bars.png"
    cv2.imwrite(str(src), img)

    res = SketchIngestPipeline().run(src, config=VectorizationConfig(tesseract_cmd="__skip__"))
    assert len(res.lines) == 4
    assert len(res.circles) == 4
    assert len(res.arcs) == 0
    assert len(res.splines) == 0

    horiz = max(res.lines, key=lambda l: abs(l.end_mm[0] - l.start_mm[0]))
    vert = max(res.lines, key=lambda l: abs(l.end_mm[1] - l.start_mm[1]))
    res.callouts = [
        DimensionCallout("manual_1", "Assigned", 80.0, Unit.MM, (0, 0, 0, 0), confidence=1.0),
        DimensionCallout("manual_2", "Assigned", 50.0, Unit.MM, (0, 0, 0, 0), confidence=1.0),
    ] + [
        DimensionCallout(f"manual_{i + 3}", "Assigned", 10.0, Unit.MM, (0, 0, 0, 0), confidence=1.0, prefix="diameter")
        for i, _ in enumerate(res.circles)
    ]
    res.bindings = [
        DimensionBinding("manual_1", horiz.id, "horizontal_distance", name="manual_1"),
        DimensionBinding("manual_2", vert.id, "vertical_distance", name="manual_2"),
    ] + [
        DimensionBinding(f"manual_{i + 3}", c.id, "diameter", name=f"manual_{i + 3}")
        for i, c in enumerate(res.circles)
    ]

    doc = ingest_to_part_document(res, part_name="Clean Wobbly Plate", extrude_depth=Length.from_mm(20.0))
    build = doc.rebuild()
    assert build.success and build.shape is not None
    assert build.metrics is not None and build.metrics.is_valid

    bmin, bmax = build.metrics.bbox_min_mm, build.metrics.bbox_max_mm
    assert (bmax[0] - bmin[0]) == pytest.approx(80.0, abs=0.1)
    assert (bmax[1] - bmin[1]) == pytest.approx(50.0, abs=0.1)
    assert (bmax[2] - bmin[2]) == pytest.approx(20.0, abs=0.1)

    sk = doc.features[0].sketch  # type: ignore[attr-defined]
    dim_names = {getattr(c, "name", None) for c in sk.constraints if getattr(c, "name", None)}
    assert {"width", "height", "hole_1_dia", "hole_2_dia", "hole_3_dia", "hole_4_dia"}.issubset(dim_names)
    for eid, ent in sk.entities.items():
        if hasattr(ent, "radius"):
            assert (2.0 * ent.radius) == pytest.approx(10.0, abs=0.05)
            pt_c = sk.points[ent.center_id]
            assert 5.0 <= pt_c.x <= 75.0 and 5.0 <= pt_c.y <= 45.0

    _, pm = tessellate_shape(build.shape)
    assert validate_mesh(pm).is_print_ready


def test_real_hand_sketch_user_dimensions_produce_exact_scaled_solid():
    """Applying 80x50x20 + 4x 10mm DIA to real hand-sketch photo yields an exact, valid 80x50x20 plate."""
    sample_path = Path(__file__).resolve().parent / "fixtures" / "sample_hand_sketch.jpg"
    res = SketchIngestPipeline().run(sample_path, config=VectorizationConfig(tesseract_cmd="__skip__"))
    assert len(res.lines) == 4
    assert len(res.circles) == 4
    assert len(res.arcs) == 0
    assert len(res.splines) == 0

    horiz = max(res.lines, key=lambda l: abs(l.end_mm[0] - l.start_mm[0]))
    vert = max(res.lines, key=lambda l: abs(l.end_mm[1] - l.start_mm[1]))
    res.callouts = [
        DimensionCallout("manual_1", "Assigned", 80.0, Unit.MM, (0, 0, 0, 0), confidence=1.0),
        DimensionCallout("manual_2", "Assigned", 50.0, Unit.MM, (0, 0, 0, 0), confidence=1.0),
    ] + [
        DimensionCallout(f"manual_{i + 3}", "Assigned", 10.0, Unit.MM, (0, 0, 0, 0), confidence=1.0, prefix="diameter")
        for i, _ in enumerate(res.circles)
    ]
    res.bindings = [
        DimensionBinding("manual_1", horiz.id, "horizontal_distance", name="manual_1"),
        DimensionBinding("manual_2", vert.id, "vertical_distance", name="manual_2"),
    ] + [
        DimensionBinding(f"manual_{i + 3}", c.id, "diameter", name=f"manual_{i + 3}")
        for i, c in enumerate(res.circles)
    ]

    doc = ingest_to_part_document(res, part_name="Hand Sketch Scaled Plate", extrude_depth=Length.from_mm(20.0))
    build = doc.rebuild()
    assert build.success and build.shape is not None
    assert build.metrics is not None and build.metrics.is_valid

    bmin, bmax = build.metrics.bbox_min_mm, build.metrics.bbox_max_mm
    assert (bmax[0] - bmin[0]) == pytest.approx(80.0, abs=0.1)
    assert (bmax[1] - bmin[1]) == pytest.approx(50.0, abs=0.1)
    assert (bmax[2] - bmin[2]) == pytest.approx(20.0, abs=0.1)

    sk = doc.features[0].sketch  # type: ignore[attr-defined]
    for ent in sk.entities.values():
        if hasattr(ent, "radius"):
            assert (2.0 * ent.radius) == pytest.approx(10.0, abs=0.05)

    _, pm = tessellate_shape(build.shape)
    assert validate_mesh(pm).is_print_ready


def test_convert_selected_primitives_all_six_shapes_and_3d_rebuild():
    """Deterministic Taubin/PCA conversions support Line, Circle, Arc, Rectangle, Slot, Spline & build 3D."""
    # 1. Line conversion (collinear jagged strokes -> 1 orthogonal VectorLine)
    res_l = IngestResult(
        lines=[
            VectorLine("l1", (0.0, 0.2), (25.0, -0.3)),
            VectorLine("l2", (25.0, -0.3), (60.0, 0.4)),
        ],
        config=VectorizationConfig(auto_snap_orthogonal=True, ortho_angle_tolerance_deg=8.0),
    )
    new_l = convert_selected_primitives(res_l, ["l1", "l2"], "line")
    assert len(new_l) == 1 and len(res_l.lines) == 1
    assert res_l.lines[0].start_mm[1] == pytest.approx(res_l.lines[0].end_mm[1], abs=1e-6)
    assert abs(res_l.lines[0].end_mm[0] - res_l.lines[0].start_mm[0]) == pytest.approx(60.0, abs=0.5)

    # 2. Arc conversion (short straight fragments along a 90 deg arc -> 1 VectorArc)
    pts_arc = [(40.0 + 15.0 * math.cos(a), 25.0 + 15.0 * math.sin(a)) for a in np.linspace(0.0, 0.5 * math.pi, 7)]
    res_a = IngestResult(
        lines=[VectorLine(f"a{i}", pts_arc[i], pts_arc[i + 1]) for i in range(len(pts_arc) - 1)]
    )
    new_a = convert_selected_primitives(res_a, [f"a{i}" for i in range(len(pts_arc) - 1)], "arc")
    assert len(new_a) == 1 and len(res_a.arcs) == 1 and len(res_a.lines) == 0
    assert res_a.arcs[0].center_mm[0] == pytest.approx(40.0, abs=0.25)
    assert res_a.arcs[0].center_mm[1] == pytest.approx(25.0, abs=0.25)

    # 3. Spline conversion (ordered jagged stroke fragments -> 1 capped VectorSpline)
    pts_sp = [(float(x), 5.0 * math.sin(0.2 * x)) for x in range(0, 41, 4)]
    res_sp = IngestResult(lines=[VectorLine(f"s{i}", pts_sp[i], pts_sp[i + 1]) for i in range(len(pts_sp) - 1)])
    new_sp = convert_selected_primitives(res_sp, [f"s{i}" for i in range(len(pts_sp) - 1)], "spline")
    assert len(new_sp) == 1 and len(res_sp.splines) == 1 and len(res_sp.lines) == 0
    assert len(res_sp.splines[0].control_points_mm) <= 10

    # 4. Combined plate: messy outer -> Rectangle (80x50), jagged inner 1 -> Circle (10 DIA), jagged inner 2 -> Slot (24x8)
    messy_outer = [
        VectorLine("o1", (-2.0, 1.0), (42.0, -1.5)),
        VectorLine("o2", (42.0, -1.5), (78.0, 0.8)),
        VectorLine("o3", (78.0, 0.8), (81.0, 51.0)),
        VectorLine("o4", (81.0, 51.0), (1.0, 49.0)),
        VectorLine("o5", (1.0, 49.0), (-2.0, 1.0)),
    ]
    circle_arcs = [
        VectorArc(
            "hc1",
            (20.0, 25.0),
            (25.0, 25.0),
            (15.0, 25.0),
            ccw=True,
        ),
        VectorArc(
            "hc2",
            (20.0, 25.0),
            (15.0, 25.0),
            (25.0, 25.0),
            ccw=True,
        ),
    ]
    slot_box = [
        VectorLine("sb1", (40.0, 21.0), (64.0, 21.0)),
        VectorLine("sb2", (64.0, 21.0), (64.0, 29.0)),
        VectorLine("sb3", (64.0, 29.0), (40.0, 29.0)),
        VectorLine("sb4", (40.0, 29.0), (40.0, 21.0)),
    ]
    res_full = IngestResult(lines=messy_outer + slot_box, arcs=circle_arcs)

    rect_ids = convert_selected_primitives(res_full, ["o1", "o2", "o3", "o4", "o5"], "rectangle", width_mm=80.0, height_mm=50.0)
    assert len(rect_ids) == 4
    circ_ids = convert_selected_primitives(res_full, ["hc1", "hc2"], "circle", diameter_mm=10.0)
    assert len(circ_ids) == 1 and len(res_full.circles) == 1
    assert res_full.circles[0].radius_mm == pytest.approx(5.0, abs=1e-3)
    slot_ids = convert_selected_primitives(res_full, ["sb1", "sb2", "sb3", "sb4"], "slot", width_mm=24.0, height_mm=8.0)
    assert len(slot_ids) == 4 and len(res_full.arcs) == 2 and len(res_full.lines) == 6

    doc = ingest_to_part_document(res_full, part_name="Converted Plate Slot", extrude_depth=Length.from_mm(10.0))
    build = doc.rebuild()
    assert build.success and build.shape is not None
    assert build.metrics is not None and build.metrics.is_valid
    bmin, bmax = build.metrics.bbox_min_mm, build.metrics.bbox_max_mm
    assert (bmax[0] - bmin[0]) == pytest.approx(80.0, abs=0.05)
    assert (bmax[1] - bmin[1]) == pytest.approx(50.0, abs=0.05)
    assert (bmax[2] - bmin[2]) == pytest.approx(10.0, abs=0.05)
    _, pm = tessellate_shape(build.shape)
    assert validate_mesh(pm).is_print_ready

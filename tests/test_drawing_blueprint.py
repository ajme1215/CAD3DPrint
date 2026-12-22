"""Offline tests for Phase B: preprocess vertical rules/views, DrawingBlueprint, and 4-stage VLM harness."""

from __future__ import annotations

import ast
from pathlib import Path

import cv2
import numpy as np
import pytest

from cad_core.units import Unit
from sketch_ingest import (
    BlueprintConflict,
    BlueprintDimension,
    BlueprintFeature,
    BlueprintProfile,
    BlueprintView,
    DrawingBlueprint,
    DrawingIngestHarness,
    LocalAiSetupRequiredError,
    OpenCvGeometryVectorizer,
    OpenCvPreprocessor,
    RawSketchImage,
    VectorizationConfig,
    assemble_blueprint_from_vlm,
    blueprint_view_to_ingest_result,
    detect_ruled_orientation_deg,
    extract_raw_with_vlm,
    ingest_to_blueprint_non_ai,
    prepare_harness_image,
    reconcile_multiview_dimensions,
    rect_vertices_mm,
    rotate_image_cw,
    segment_candidate_views,
    verify_blueprint_geometry,
    verify_low_confidence_crops,
)
from sketch_ingest.local_ai import JsonFileSettingsStore, LocalAiSettingsManager
from sketch_ingest.preprocess import _normalize_illumination_and_binarize

ROOT = Path(__file__).resolve().parents[1]
IMG_5988 = ROOT / "IMG_5988.jpeg"
IMG_5991 = ROOT / "IMG_5991.jpg"
IMG_5992 = ROOT / "IMG_5992.jpg"


class _MockVlmClient:
    """Deterministic fake LocalVlmClient recording prompts/images and returning canned JSON."""

    def __init__(self, responses: list[dict[str, object]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        images=(),
        json_schema: dict[str, object],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        max_side_px: int = 1600,
    ) -> dict[str, object]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "n_images": len(images),
                "schema_keys": list(json_schema.get("required", ())),
                "temperature": temperature,
            }
        )
        assert self._responses, f"Unexpected extra VLM call #{len(self.calls)}: {user_prompt}"
        return self._responses.pop(0)


# ---------------------------------------------------------------------------
# 1. Architectural boundary: GUI-free and ML-free
# ---------------------------------------------------------------------------


def test_phase_b_modules_have_no_gui_cad_or_ml_imports():
    forbidden = {
        "PySide6",
        "PyQt5",
        "PyQt6",
        "vtk",
        "vtkmodules",
        "OCP",
        "torch",
        "tensorflow",
        "keras",
        "onnx",
        "transformers",
        "openai",
        "anthropic",
        "sklearn",
    }
    for rel in ("sketch_ingest/blueprint.py", "sketch_ingest/vlm_harness.py"):
        py_file = ROOT / rel
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{rel}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{rel}: {node.module}"


# ---------------------------------------------------------------------------
# 2. Preprocess enhancements: vertical rules, orientation, view segmentation
# ---------------------------------------------------------------------------


def test_vertical_ruled_notebook_lines_stripped_for_blue_and_gray_rules(tmp_path: Path):
    for mode in ("blue", "gray"):
        canvas = np.full((900, 1100, 3), 248, dtype=np.uint8)
        rule_color = (230, 195, 165) if mode == "blue" else (185, 185, 185)
        for x in range(40, 1080, 38):
            cv2.line(canvas, (x, 0), (x, 899), rule_color, 1)

        # Draw a thick dark rectangle + 4 corner holes across the vertical rules
        cv2.rectangle(canvas, (220, 200), (860, 660), (20, 20, 20), 6)
        for cx, cy in ((290, 270), (790, 270), (290, 590), (790, 590)):
            cv2.circle(canvas, (cx, cy), 26, (20, 20, 20), 5)

        assert detect_ruled_orientation_deg(canvas) == 90
        clean_gray, ink, is_lined = _normalize_illumination_and_binarize(canvas)
        assert is_lined is True
        # Vertical rule strip well outside the rectangle must be completely gone
        assert int(np.count_nonzero(ink[50:150, 40:180])) == 0
        # The drawing itself must remain intact in ink
        assert int(np.count_nonzero(ink[195:210, 240:840])) > 1000
        assert int(np.count_nonzero(clean_gray < 200)) > 1000

        p = tmp_path / f"vert_rules_{mode}.png"
        cv2.imwrite(str(p), canvas)
        pre = OpenCvPreprocessor().preprocess(RawSketchImage(p, 1100, 900))
        lines, circles, _, _ = OpenCvGeometryVectorizer().vectorize_full(pre, VectorizationConfig())
        assert len(lines) == 4, f"{mode}: expected 4 outer lines, got {len(lines)}"
        assert len(circles) == 4, f"{mode}: expected 4 corner holes, got {len(circles)}"


def test_clean_white_background_thin_rectangle_preserved(tmp_path: Path):
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (180, 140), (620, 460), (25, 25, 25), 2)
    assert detect_ruled_orientation_deg(img) == 0

    p = tmp_path / "thin_rect.png"
    cv2.imwrite(str(p), img)
    pre = OpenCvPreprocessor().preprocess(RawSketchImage(p, 800, 600))
    lines, _, _, _ = OpenCvGeometryVectorizer().vectorize_full(pre, VectorizationConfig())
    assert len(lines) == 4


def test_detect_ruled_orientation_and_rotate_image_cw():
    horiz = np.full((700, 900, 3), 250, dtype=np.uint8)
    for y in range(40, 680, 36):
        cv2.line(horiz, (0, y), (899, y), (225, 190, 155), 1)
    assert detect_ruled_orientation_deg(horiz) == 0

    rotated = rotate_image_cw(horiz, 90)
    assert rotated.shape[:2] == (900, 700)
    assert detect_ruled_orientation_deg(rotated) == 90

    restored = rotate_image_cw(rotated, 270)
    assert np.array_equal(restored, horiz)
    with pytest.raises(ValueError, match="multiple of 90"):
        rotate_image_cw(horiz, 45)


def test_segment_candidate_views_splits_two_and_three_view_sheets():
    # 2-view sheet: Top + Front
    two = np.zeros((700, 1000), dtype=np.uint8)
    cv2.rectangle(two, (80, 140), (420, 520), 255, 5)
    cv2.circle(two, (160, 220), 20, 255, 4)
    cv2.rectangle(two, (580, 180), (920, 480), 255, 5)
    boxes2 = segment_candidate_views(two)
    assert len(boxes2) == 2
    assert boxes2[0][0] < boxes2[1][0]

    # 3-view orthographic sheet: Top (top-left), Front (bottom-left), Right (bottom-right)
    three = np.zeros((900, 1100), dtype=np.uint8)
    cv2.rectangle(three, (90, 80), (480, 360), 255, 5)      # Top
    cv2.rectangle(three, (90, 510), (480, 790), 255, 5)     # Front
    cv2.rectangle(three, (650, 510), (960, 790), 255, 5)    # Right
    boxes3 = segment_candidate_views(three)
    assert len(boxes3) == 3
    # Top row first, then bottom row left-to-right
    assert boxes3[0][1] < boxes3[1][1]
    assert boxes3[1][0] < boxes3[2][0]


# ---------------------------------------------------------------------------
# 3. DrawingBlueprint serialization, reconciliation, verifier, and adapter
# ---------------------------------------------------------------------------


def test_drawing_blueprint_json_round_trip_single_and_multiview(tmp_path: Path):
    bp_single = DrawingBlueprint(
        name="Mounting Plate",
        drawing_mode="single_2_5d",
        default_unit=Unit.MM,
        ingest_engine="local_ai",
        part_thickness_mm=20.0,
        thickness_provenance="written",
        views=[
            BlueprintView(
                id="view_1",
                role="single_2_5d",
                profile=BlueprintProfile("rectangle", 80.0, 50.0, rect_vertices_mm(80.0, 50.0)),
                features=[
                    BlueprintFeature("h1", "hole", (10.0, 10.0), diameter_mm=10.0, group_id="corner_holes"),
                ],
                dimensions=[
                    BlueprintDimension("d1", "view_1", "width", 80.0, Unit.MM, ["profile"], "80 mm"),
                    BlueprintDimension("d2", "view_1", "height", 50.0, Unit.MM, ["profile"], "50 mm"),
                    BlueprintDimension("d3", "view_1", "diameter", 10.0, Unit.MM, ["h1"], "10mm DIA"),
                ],
                implied_symmetry=["bilateral_x", "bilateral_y"],
            )
        ],
        missing_dimensions=["Hole edge insets were not written."],
    )
    out = bp_single.save(tmp_path / "plate.blueprint.json")
    loaded = DrawingBlueprint.load(out)
    assert loaded.to_dict() == bp_single.to_dict()

    l_verts = [(0.0, 0.0), (60.0, 0.0), (60.0, 20.0), (20.0, 20.0), (20.0, 50.0), (0.0, 50.0)]
    bp_multi = DrawingBlueprint(
        name="L-Bracket",
        drawing_mode="multi_view",
        default_unit=Unit.INCH,
        ingest_engine="local_ai",
        views=[
            BlueprintView(
                id="view_1",
                role="front",
                profile=BlueprintProfile("l_shape", 60.0, 50.0, l_verts),
            ),
            BlueprintView(
                id="view_2",
                role="right",
                profile=BlueprintProfile("rectangle", 30.0, 50.0, rect_vertices_mm(30.0, 50.0)),
            ),
        ],
        conflicts=[BlueprintConflict("thin_wall", "warning", "Check corner wall", ["view_1"])],
    )
    parsed = DrawingBlueprint.from_json(bp_multi.to_json())
    assert parsed.to_dict() == bp_multi.to_dict()


def test_reconcile_multiview_propagates_and_flags_conflicts():
    bp = DrawingBlueprint(
        name="Block",
        drawing_mode="multi_view",
        views=[
            BlueprintView(
                id="top",
                role="top",
                profile=BlueprintProfile("rectangle", 80.0, 50.0, rect_vertices_mm(80.0, 50.0)),
                dimensions=[
                    BlueprintDimension("tw", "top", "width", 80.0, Unit.MM, ["profile"], "80 mm"),
                    BlueprintDimension("td", "top", "height", 50.0, Unit.MM, ["profile"], "50 mm"),
                ],
            ),
            BlueprintView(
                id="front",
                role="front",
                profile=BlueprintProfile("rectangle", 40.0, 20.0, rect_vertices_mm(40.0, 20.0)),
                features=[BlueprintFeature("hf", "hole", (20.0, 10.0), diameter_mm=8.0)],
                dimensions=[
                    BlueprintDimension("fh", "front", "height", 20.0, Unit.MM, ["profile"], "20 mm"),
                ],
            ),
            BlueprintView(
                id="right",
                role="right",
                profile=BlueprintProfile("rectangle", 25.0, 15.0, rect_vertices_mm(25.0, 15.0)),
            ),
        ],
    )
    rec = reconcile_multiview_dimensions(bp)
    by_id = {v.id: v for v in rec.views}
    # Top width (80) propagated to Front (and scaled Front's hole center X from 20 -> 40)
    assert by_id["front"].profile.width_mm == pytest.approx(80.0)
    assert by_id["front"].features[0].center_mm[0] == pytest.approx(40.0)
    assert any(d.provenance == "propagated" and d.kind == "width" and d.value_mm == pytest.approx(80.0) for d in by_id["front"].dimensions)
    # Top depth (50) and Front height (20) propagated to Right
    assert by_id["right"].profile.width_mm == pytest.approx(50.0)
    assert by_id["right"].profile.height_mm == pytest.approx(20.0)
    assert rec.part_thickness_mm == pytest.approx(20.0)
    assert rec.thickness_provenance == "propagated"
    assert not any(c.code == "cross_view_mismatch" for c in rec.conflicts)

    # Disagreement: Top says width=80, Front says width=95 -> cross_view_mismatch error
    by_id["front"].dimensions = [
        BlueprintDimension("fw_bad", "front", "width", 95.0, Unit.MM, ["profile"], "95 mm"),
    ]
    rec_bad = reconcile_multiview_dimensions(rec)
    mismatches = [c for c in rec_bad.conflicts if c.code == "cross_view_mismatch"]
    assert len(mismatches) == 1 and mismatches[0].severity == "error"
    for v in rec_bad.views:
        for d in v.dimensions:
            if d.id in ("tw", "fw_bad"):
                assert d.check_value and d.needs_review


def test_verify_blueprint_geometry_and_ingest_result_adapter():
    bp = DrawingBlueprint(
        name="Check Me",
        drawing_mode="single_2_5d",
        views=[
            BlueprintView(
                id="view_1",
                role="single_2_5d",
                profile=BlueprintProfile("rectangle", 80.0, 50.0, rect_vertices_mm(80.0, 50.0)),
                features=[
                    BlueprintFeature("h_out", "hole", (3.0, 25.0), diameter_mm=10.0),      # extends past left wall
                    BlueprintFeature("h_thin", "hole", (40.0, 6.0), diameter_mm=10.0),     # 1 mm margin -> thin_wall
                    BlueprintFeature("h_a", "hole", (60.0, 25.0), diameter_mm=12.0),       # overlaps h_b
                    BlueprintFeature("h_b", "hole", (68.0, 25.0), diameter_mm=12.0),
                    BlueprintFeature("s1", "slot", (30.0, 35.0), width_mm=18.0, height_mm=8.0),
                ],
                dimensions=[
                    BlueprintDimension("w", "view_1", "width", 80.0, Unit.MM, ["profile"], "80 mm"),
                    BlueprintDimension("h", "view_1", "height", 50.0, Unit.MM, ["profile"], "50 mm"),
                    BlueprintDimension("d_a", "view_1", "diameter", 12.0, Unit.MM, ["h_a"], "12 DIA"),
                ],
            )
        ],
    )
    findings = verify_blueprint_geometry(bp, drawn_aspect_ratios={"view_1": 0.7})
    codes = {f.code for f in findings}
    assert {"aspect_ratio_mismatch", "hole_wall_overlap", "thin_wall", "hole_overlap", "unwritten_dimension"} <= codes
    assert any("thickness" in m.lower() for m in bp.missing_dimensions)
    assert any("position" in m.lower() or "inset" in m.lower() for m in bp.missing_dimensions)

    # View -> IngestResult adapter
    res = blueprint_view_to_ingest_result(bp.views[0], part_thickness_mm=15.0)
    assert res.config.extrude_depth_mm == pytest.approx(15.0)
    assert len(res.circles) == 4
    assert len(res.arcs) == 2  # slot end caps
    assert len(res.lines) == 6  # 4 outer edges + 2 slot side edges
    assert {b.kind for b in res.bindings} == {"horizontal_distance", "vertical_distance", "diameter"}


# ---------------------------------------------------------------------------
# 4. 4-Stage VLM Harness + Non-AI Fallback
# ---------------------------------------------------------------------------


def _meas(value: float | None, unit: str = "mm", raw: str = "", conf: float = 0.95, anchor: str = "") -> dict[str, object]:
    return {"value": value, "unit": unit, "raw_text": raw, "confidence": conf, "anchor_label": anchor}


def test_vlm_harness_real_photos_2_5d_and_group_propagation():
    # IMG_5988 (rotated notebook rules -> auto_orient detects 90 deg)
    prep_5988 = prepare_harness_image(IMG_5988, auto_orient=True)
    assert prep_5988.overlay_bgr.shape == prep_5988.oriented_bgr.shape
    assert prep_5988.anchors

    mock_5988 = _MockVlmClient(
        [
            {
                "drawing_mode": "single_2_5d",
                "part_thickness": _meas(20.0, "mm", "20MM", 0.92),
                "views": [
                    {
                        "role": "single_2_5d",
                        "bbox_norm": [180, 180, 820, 620],
                        "profile_shape": "rectangle",
                        "width": _meas(80.0, "mm", "80 mm", 0.95),
                        "height": _meas(50.0, "mm", "50 mm", 0.93),
                        "implied_symmetry": ["bilateral_x", "bilateral_y"],
                        "features": [
                            {"id": "h1", "kind": "hole", "center_norm": [250, 260], "diameter": _meas(10.0, "mm", "10mm DIA", 0.94), "group_id": "corners"},
                            {"id": "h2", "kind": "hole", "center_norm": [750, 260], "diameter": _meas(None, "mm", "", 0.0), "group_id": "corners"},
                            {"id": "h3", "kind": "hole", "center_norm": [250, 540], "diameter": _meas(None, "mm", "", 0.0), "group_id": "corners"},
                            {"id": "h4", "kind": "hole", "center_norm": [750, 540], "diameter": _meas(None, "mm", "", 0.0), "group_id": "corners"},
                        ],
                    }
                ],
            }
        ]
    )
    harness = DrawingIngestHarness(vlm_client=mock_5988)
    bp = harness.ingest(IMG_5988, name="Plate 5988")
    assert mock_5988.calls[0]["n_images"] == 2  # clean + Set-of-Mark overlay
    assert bp.ingest_engine == "local_ai"
    assert bp.drawing_mode == "single_2_5d"
    assert bp.part_thickness_mm == pytest.approx(20.0)
    assert bp.thickness_provenance == "written"
    v = bp.views[0]
    assert v.profile.width_mm == pytest.approx(80.0)
    assert v.profile.height_mm == pytest.approx(50.0)
    assert len(v.features) == 4
    assert all(f.diameter_mm == pytest.approx(10.0) for f in v.features)
    assert sum(1 for d in v.dimensions if d.kind == "diameter" and d.provenance == "propagated") == 3
    assert bp.missing_dimensions  # hole edge insets explicitly reported

    # IMG_5991 Stage 1 check (overlay + label crops)
    prep_5991 = prepare_harness_image(IMG_5991, auto_orient=True)
    assert len(prep_5991.label_crops) >= 1
    assert prep_5991.overlay_bgr.shape == prep_5991.oriented_bgr.shape


def test_stage_2b_zoomed_crop_verification_corrects_low_confidence_read():
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (180, 150), (620, 420), (20, 20, 20), 4)
    cv2.putText(img, "80 mm", (340, 485), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)
    prep = prepare_harness_image(img, auto_orient=False)
    assert prep.label_crops
    lbl = next(iter(prep.label_crops))

    mock = _MockVlmClient(
        [
            {
                "drawing_mode": "single_2_5d",
                "part_thickness": _meas(None, "mm", "", 0.0),
                "views": [
                    {
                        "role": "single_2_5d",
                        "bbox_norm": [225, 250, 775, 700],
                        "profile_shape": "rectangle",
                        "width": _meas(60.0, "mm", "60 mm", 0.55, anchor=lbl),
                        "height": _meas(50.0, "mm", "50 mm", 0.94),
                        "features": [],
                    }
                ],
            },
            {"value": 80.0, "unit": "mm", "raw_text": "80 mm", "confidence": 0.94},
        ]
    )
    raw = extract_raw_with_vlm(prep, mock)
    verified = verify_low_confidence_crops(raw, prep, mock, confidence_threshold=0.80)
    assert len(mock.calls) == 2
    assert mock.calls[1]["n_images"] == 1  # single zoomed crop image
    bp = assemble_blueprint_from_vlm([(verified, prep)], name="Verified")
    assert bp.views[0].profile.width_mm == pytest.approx(80.0)
    w_dim = next(d for d in bp.views[0].dimensions if d.kind == "width")
    assert w_dim.confidence == pytest.approx(0.94)
    assert "crop" in w_dim.note.lower()


def test_multiview_single_page_and_multi_photo_harness_ingestion(tmp_path: Path):
    sheet = np.full((800, 1000, 3), 255, dtype=np.uint8)
    cv2.rectangle(sheet, (80, 100), (460, 360), (20, 20, 20), 4)
    cv2.rectangle(sheet, (80, 480), (460, 680), (20, 20, 20), 4)
    p_sheet = tmp_path / "sheet.png"
    cv2.imwrite(str(p_sheet), sheet)

    mock_single_page = _MockVlmClient(
        [
            {
                "drawing_mode": "multi_view",
                "part_thickness": _meas(None, "mm", "", 0.0),
                "views": [
                    {
                        "role": "top",
                        "bbox_norm": [80, 125, 460, 450],
                        "profile_shape": "rectangle",
                        "width": _meas(80.0, "mm", "80 mm", 0.95),
                        "height": _meas(50.0, "mm", "50 mm", 0.95),
                        "features": [],
                    },
                    {
                        "role": "front",
                        "bbox_norm": [80, 600, 460, 850],
                        "profile_shape": "rectangle",
                        "width": _meas(None, "mm", "", 0.0),
                        "height": _meas(20.0, "mm", "20 mm", 0.95),
                        "features": [],
                    },
                ],
            }
        ]
    )
    bp1 = DrawingIngestHarness(vlm_client=mock_single_page).ingest(p_sheet)
    assert bp1.drawing_mode == "multi_view"
    assert len(bp1.views) == 2
    assert bp1.views[1].profile.width_mm == pytest.approx(80.0)  # propagated from Top
    assert bp1.part_thickness_mm == pytest.approx(20.0)

    # Multi-photo input (one photo per view)
    p_top = tmp_path / "top.png"
    p_right = tmp_path / "right.png"
    cv2.imwrite(str(p_top), np.full((400, 600, 3), 255, dtype=np.uint8))
    cv2.imwrite(str(p_right), np.full((400, 600, 3), 255, dtype=np.uint8))
    mock_multi = _MockVlmClient(
        [
            {
                "drawing_mode": "single_2_5d",
                "part_thickness": _meas(None, "mm", "", 0.0),
                "views": [
                    {
                        "role": "top",
                        "bbox_norm": [100, 100, 900, 900],
                        "profile_shape": "rectangle",
                        "width": _meas(100.0, "mm", "100 mm", 0.96),
                        "height": _meas(60.0, "mm", "60 mm", 0.96),
                        "features": [],
                    }
                ],
            },
            {
                "drawing_mode": "single_2_5d",
                "part_thickness": _meas(None, "mm", "", 0.0),
                "views": [
                    {
                        "role": "right",
                        "bbox_norm": [100, 100, 900, 900],
                        "profile_shape": "rectangle",
                        "width": _meas(None, "mm", "", 0.0),
                        "height": _meas(25.0, "mm", "25 mm", 0.95),
                        "features": [],
                    }
                ],
            },
        ]
    )
    bp2 = DrawingIngestHarness(vlm_client=mock_multi).ingest([p_top, p_right], view_role_hints=["top", "right"])
    assert bp2.drawing_mode == "multi_view"
    assert bp2.views[1].profile.width_mm == pytest.approx(60.0)  # Top depth -> Right width
    assert bp2.part_thickness_mm == pytest.approx(25.0)


def test_harness_settings_routing_and_non_ai_fallback(tmp_path: Path):
    # Synthetic plate with holes for fast deterministic non-AI fallback check
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (180, 150), (580, 400), (20, 20, 20), 4)
    cv2.circle(img, (260, 275), 25, (20, 20, 20), 4)
    cv2.circle(img, (500, 275), 25, (20, 20, 20), 4)
    cv2.putText(img, "80 mm", (330, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 15, 15), 2, cv2.LINE_AA)
    cv2.putText(img, "50 mm", (605, 285), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 15, 15), 2, cv2.LINE_AA)
    p_plate = tmp_path / "plate.png"
    cv2.imwrite(str(p_plate), img)

    store = JsonFileSettingsStore(tmp_path / "settings.json")
    mgr = LocalAiSettingsManager(store)
    mgr.set_custom_data_dir(tmp_path / "empty_local_ai")

    harness = DrawingIngestHarness(settings_manager=mgr)

    # Default off -> non_ai_fallback
    bp_fb = harness.ingest(p_plate)
    assert bp_fb.ingest_engine == "non_ai_fallback"
    assert len(bp_fb.views) == 1
    assert len(bp_fb.views[0].features) == 2

    # Real IMG_5992 through non-AI fallback captures 80x50 and 4 holes
    bp_5992 = ingest_to_blueprint_non_ai([IMG_5992])
    assert bp_5992.ingest_engine == "non_ai_fallback"
    assert bp_5992.views[0].profile.width_mm == pytest.approx(80.0)
    assert bp_5992.views[0].profile.height_mm == pytest.approx(50.0)
    assert len(bp_5992.views[0].features) == 4

    # Enabled without downloaded bundle -> setup_required raises or warns + falls back
    mgr.enable_local_ai(warning_acknowledged=True)
    with pytest.raises(LocalAiSetupRequiredError):
        harness.ingest(p_plate)

    bp_warn = harness.ingest(p_plate, fallback_if_not_setup=True)
    assert bp_warn.ingest_engine == "non_ai_fallback"
    assert any("not downloaded" in w for w in bp_warn.warnings)

    # Injected VLM client runs local_ai path cleanly
    mock = _MockVlmClient(
        [
            {
                "drawing_mode": "single_2_5d",
                "part_thickness": _meas(12.0, "mm", "12 mm", 0.9),
                "views": [
                    {
                        "role": "single_2_5d",
                        "bbox_norm": [225, 250, 725, 666],
                        "profile_shape": "rectangle",
                        "width": _meas(80.0, "mm", "80 mm", 0.95),
                        "height": _meas(50.0, "mm", "50 mm", 0.95),
                        "features": [],
                    }
                ],
            }
        ]
    )
    bp_ai = DrawingIngestHarness(settings_manager=mgr, vlm_client=mock).ingest(p_plate)
    assert bp_ai.ingest_engine == "local_ai"
    assert bp_ai.part_thickness_mm == pytest.approx(12.0)

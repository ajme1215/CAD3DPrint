"""Unit tests for Phase C drawing versions (V1-V4) and 3D-print suggestions."""

from __future__ import annotations

import ast
import copy
import json
import math
from pathlib import Path

import pytest

from cad_core.units import Unit
from sketch_ingest import (
    BlueprintDimension,
    BlueprintFeature,
    BlueprintProfile,
    BlueprintView,
    DrawingBlueprint,
    FASTENER_CLEARANCE_TABLE,
    SUGGESTION_ORDER,
    VARIANT_IDS,
    VariantStudioBundle,
    analyze_design_suggestions,
    apply_design_suggestions,
    blueprint_view_to_ingest_result,
    compute_variant_metrics,
    generate_drawing_variants,
    match_fastener_clearance,
    rect_vertices_mm,
)


def _make_plate_blueprint() -> DrawingBlueprint:
    """80x50x20 mm plate with 4 asymmetric freehand Ø10 holes (one near left edge at x=6.2)."""
    feats = [
        BlueprintFeature(id="h_bl", kind="hole", center_mm=(6.2, 9.8), diameter_mm=10.0),
        BlueprintFeature(id="h_br", kind="hole", center_mm=(70.3, 10.4), diameter_mm=10.0),
        BlueprintFeature(id="h_tl", kind="hole", center_mm=(10.1, 40.2), diameter_mm=10.0),
        BlueprintFeature(id="h_tr", kind="hole", center_mm=(69.6, 39.7), diameter_mm=10.0),
    ]
    dims = [
        BlueprintDimension(id="d_w", view_id="v_top", kind="width", value=80.0, target_ids=["profile"], raw_text="80"),
        BlueprintDimension(id="d_h", view_id="v_top", kind="height", value=50.0, target_ids=["profile"], raw_text="50"),
        BlueprintDimension(id="d_h1", view_id="v_top", kind="diameter", value=10.0, target_ids=["h_bl"], raw_text="10 DIA"),
        BlueprintDimension(id="d_h2", view_id="v_top", kind="diameter", value=10.0, target_ids=["h_br"], raw_text="10"),
        BlueprintDimension(id="d_h3", view_id="v_top", kind="diameter", value=10.0, target_ids=["h_tl"], raw_text="10"),
        BlueprintDimension(id="d_h4", view_id="v_top", kind="diameter", value=10.0, target_ids=["h_tr"], raw_text="10"),
    ]
    view = BlueprintView(
        id="v_top",
        role="single_2_5d",
        profile=BlueprintProfile(
            shape="rectangle",
            width_mm=80.0,
            height_mm=50.0,
            vertices_mm=rect_vertices_mm(80.0, 50.0),
        ),
        features=feats,
        dimensions=dims,
    )
    return DrawingBlueprint(
        name="Mounting Plate",
        drawing_mode="single_2_5d",
        default_unit=Unit.MM,
        part_thickness_mm=20.0,
        thickness_provenance="written",
        views=[view],
    )


def _make_l_bracket_blueprint(*, clockwise: bool = False) -> DrawingBlueprint:
    """6-vertex non-convex L-bracket (80x60 outer, 40x30 upper-right cutout)."""
    verts = [
        (0.0, 0.0),
        (80.0, 0.0),
        (80.0, 30.0),
        (40.0, 30.0),
        (40.0, 60.0),
        (0.0, 60.0),
    ]
    if clockwise:
        verts = list(reversed(verts))
    view = BlueprintView(
        id="v_main",
        role="single_2_5d",
        profile=BlueprintProfile(
            shape="l_shape",
            width_mm=80.0,
            height_mm=60.0,
            vertices_mm=verts,
        ),
        features=[
            BlueprintFeature(id="h1", kind="hole", center_mm=(20.0, 15.0), diameter_mm=6.0),
        ],
    )
    return DrawingBlueprint(
        name="L-Bracket",
        drawing_mode="single_2_5d",
        default_unit=Unit.MM,
        part_thickness_mm=10.0,
        thickness_provenance="written",
        views=[view],
    )


def _make_multiview_blueprint() -> DrawingBlueprint:
    top = BlueprintView(
        id="v_top",
        role="top",
        profile=BlueprintProfile(
            shape="rectangle",
            width_mm=80.0,
            height_mm=50.0,
            vertices_mm=rect_vertices_mm(80.0, 50.0),
        ),
        features=[
            BlueprintFeature(id="t_h1", kind="hole", center_mm=(9.8, 10.2), diameter_mm=6.0),
            BlueprintFeature(id="t_h2", kind="hole", center_mm=(70.2, 9.9), diameter_mm=6.0),
            BlueprintFeature(id="t_h3", kind="hole", center_mm=(10.1, 40.1), diameter_mm=6.0),
            BlueprintFeature(id="t_h4", kind="hole", center_mm=(69.9, 39.8), diameter_mm=6.0),
        ],
        dimensions=[
            BlueprintDimension(id="tw", view_id="v_top", kind="width", value=80.0, target_ids=["profile"]),
            BlueprintDimension(id="td", view_id="v_top", kind="height", value=50.0, target_ids=["profile"]),
        ],
    )
    front = BlueprintView(
        id="v_front",
        role="front",
        profile=BlueprintProfile(
            shape="rectangle",
            width_mm=80.0,
            height_mm=20.0,
            vertices_mm=rect_vertices_mm(80.0, 20.0),
        ),
        dimensions=[
            BlueprintDimension(id="fw", view_id="v_front", kind="width", value=80.0, target_ids=["profile"]),
            BlueprintDimension(id="fh", view_id="v_front", kind="height", value=20.0, target_ids=["profile"]),
        ],
    )
    right = BlueprintView(
        id="v_right",
        role="right",
        profile=BlueprintProfile(
            shape="rectangle",
            width_mm=50.0,
            height_mm=20.0,
            vertices_mm=rect_vertices_mm(50.0, 20.0),
        ),
        dimensions=[
            BlueprintDimension(id="rd", view_id="v_right", kind="width", value=50.0, target_ids=["profile"]),
            BlueprintDimension(id="rh", view_id="v_right", kind="height", value=20.0, target_ids=["profile"]),
        ],
    )
    return DrawingBlueprint(
        name="Multi-View Block",
        drawing_mode="multi_view",
        default_unit=Unit.MM,
        part_thickness_mm=20.0,
        thickness_provenance="written",
        views=[top, front, right],
    )


def test_design_variants_has_zero_gui_cad_or_ai_imports() -> None:
    src = Path(__file__).resolve().parents[1] / "sketch_ingest" / "design_variants.py"
    tree = ast.parse(src.read_text(encoding="utf-8"), filename=str(src))
    banned_roots = {
        "PySide6",
        "PyQt5",
        "PyQt6",
        "vtk",
        "OCP",
        "cv2",
        "torch",
        "tensorflow",
        "keras",
        "onnx",
        "onnxruntime",
        "transformers",
        "openai",
        "anthropic",
        "langchain",
        "sklearn",
        "xgboost",
        "lightgbm",
        "jax",
        "diffusers",
        "llama_cpp",
    }
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(banned_roots), f"Disallowed imports found: {imported & banned_roots}"


def test_match_fastener_clearance_table_and_non_standard() -> None:
    assert len(FASTENER_CLEARANCE_TABLE) == 14
    for name in ("M3", "M4", "M5", "M6", "M8", "M10", "M12"):
        nominal, clearance = FASTENER_CLEARANCE_TABLE[name]
        assert match_fastener_clearance(nominal) == (name, nominal, clearance)
        assert clearance > nominal
    assert match_fastener_clearance(4.17) == ("#8", 4.17, 4.6)
    assert match_fastener_clearance(6.35) == ("1/4-20", 6.35, 6.9)
    assert match_fastener_clearance(7.3) is None
    assert match_fastener_clearance(0.0) is None
    assert match_fastener_clearance(-5.0) is None


def test_plate_variants_v1_through_v4_and_concentric_ingest_result() -> None:
    bp = _make_plate_blueprint()
    snapshot = copy.deepcopy(bp.to_dict())

    bundle = generate_drawing_variants(bp)
    assert isinstance(bundle, VariantStudioBundle)
    assert bp.to_dict() == snapshot  # source blueprint untouched
    assert [v.id for v in bundle.variants] == list(VARIANT_IDS)
    assert [s.id for s in bundle.suggestions] == list(SUGGESTION_ORDER)
    assert bundle.recommended_variant_id == "v4_polished"

    by_id = {v.id: v for v in bundle.variants}

    # V1: snapped centers, written diameters preserved
    v1_feats = {f.id: f for f in by_id["v1_literal"].blueprint.views[0].features}
    assert v1_feats["h_bl"].center_mm == pytest.approx((6.0, 10.0))
    assert v1_feats["h_br"].center_mm == pytest.approx((70.5, 10.5))
    assert all(f.diameter_mm == pytest.approx(10.0) for f in v1_feats.values())

    # V2: symmetric equalized insets + variant_adjusted edge_inset dims + symmetry roles
    v2_view = by_id["v2_symmetric"].blueprint.views[0]
    v2_feats = {f.id: f for f in v2_view.features}
    assert v2_feats["h_bl"].symmetry_role == "bottom_left"
    assert v2_feats["h_br"].symmetry_role == "bottom_right"
    assert v2_feats["h_tl"].symmetry_role == "top_left"
    assert v2_feats["h_tr"].symmetry_role == "top_right"
    ix = v2_feats["h_bl"].center_mm[0]
    iy = v2_feats["h_bl"].center_mm[1]
    assert v2_feats["h_br"].center_mm == pytest.approx((80.0 - ix, iy))
    assert v2_feats["h_tl"].center_mm == pytest.approx((ix, 50.0 - iy))
    assert v2_feats["h_tr"].center_mm == pytest.approx((80.0 - ix, 50.0 - iy))
    assert any(d.kind == "edge_inset_x" and d.provenance == "variant_adjusted" for d in v2_view.dimensions)
    assert any(d.kind == "edge_inset_y" and d.provenance == "variant_adjusted" for d in v2_view.dimensions)
    assert all(f.diameter_mm == pytest.approx(10.0) for f in v2_feats.values())

    # V3: M10 clearance (10.0 -> 10.6 mm) + safe FDM margin (>= 3.5 mm), symmetric, 0 errors
    v3 = by_id["v3_print_practical"]
    v3_view = v3.blueprint.views[0]
    v3_feats = {f.id: f for f in v3_view.features}
    assert all(f.diameter_mm == pytest.approx(10.6) for f in v3_feats.values())
    assert v3.metrics is not None
    assert v3.metrics.conflict_errors == 0
    assert v3.metrics.min_wall_margin_mm is not None
    assert v3.metrics.min_wall_margin_mm >= 3.5 - 1e-6
    ix3, iy3 = v3_feats["h_bl"].center_mm
    assert v3_feats["h_br"].center_mm == pytest.approx((80.0 - ix3, iy3))
    assert v3_feats["h_tl"].center_mm == pytest.approx((ix3, 50.0 - iy3))
    assert v3_feats["h_tr"].center_mm == pytest.approx((80.0 - ix3, 50.0 - iy3))

    # V4: concentric outer fillets -> rounded_rectangle + 4 trimmed lines + 4 tangent arcs + 4 hole circles
    v4 = by_id["v4_polished"]
    v4_view = v4.blueprint.views[0]
    assert v4_view.profile.shape == "rounded_rectangle"
    assert v4.metrics is not None
    assert v4.metrics.filleted_corners == 4
    assert v4.metrics.chamfered_corners == 0
    assert v4.metrics.conflict_errors == 0

    res = blueprint_view_to_ingest_result(v4_view, part_thickness_mm=v4.blueprint.part_thickness_mm)
    assert len(res.lines) == 4
    assert len(res.arcs) == 4
    assert len(res.circles) == 4
    r_expected = v4_view.profile.corner_radii_mm[0]
    for arc in res.arcs:
        rs = math.hypot(arc.start_mm[0] - arc.center_mm[0], arc.start_mm[1] - arc.center_mm[1])
        re = math.hypot(arc.end_mm[0] - arc.center_mm[0], arc.end_mm[1] - arc.center_mm[1])
        assert rs == pytest.approx(r_expected, abs=1e-4)
        assert re == pytest.approx(r_expected, abs=1e-4)
        assert arc.ccw is True
    # Every trimmed edge endpoint connects continuously to the adjacent arc
    for ln in res.lines:
        assert any(
            math.hypot(ln.start_mm[0] - arc.end_mm[0], ln.start_mm[1] - arc.end_mm[1]) < 1e-4 for arc in res.arcs
        )
        assert any(
            math.hypot(ln.end_mm[0] - arc.start_mm[0], ln.end_mm[1] - arc.start_mm[1]) < 1e-4 for arc in res.arcs
        )
    # Trimmed outer edges must NOT stay bound to full overall width/height (prevents inflation in SketchToCadBinder)
    assert all(b.kind not in ("horizontal_distance", "vertical_distance") for b in res.bindings)
    assert {b.kind for b in res.bindings} == {"diameter"}
    assert len(res.callouts) >= 6

    from sketch_ingest.pipeline import SketchToCadBinder

    sk = SketchToCadBinder().bind(res, mode="drive")
    xs = [pt.x for pt in sk.points.values()]
    ys = [pt.y for pt in sk.points.values()]
    assert (max(xs) - min(xs)) == pytest.approx(80.0, abs=0.1)
    assert (max(ys) - min(ys)) == pytest.approx(50.0, abs=0.1)


@pytest.mark.parametrize("clockwise", [False, True])
def test_l_bracket_reflex_and_outer_corner_treatments(clockwise: bool) -> None:
    bp = _make_l_bracket_blueprint(clockwise=clockwise)

    # 1. Internal stress-relief fillet only rounds the single concave reflex corner (40, 30)
    bp_int, _ = apply_design_suggestions(bp, ["dfm_internal_fillets"])
    prof_int = bp_int.views[0].profile
    filleted_verts = [
        prof_int.vertices_mm[i]
        for i in range(len(prof_int.vertices_mm))
        if prof_int.corner_radii_mm[i] > 1e-6 and prof_int.corner_styles[i] == "fillet"
    ]
    assert len(filleted_verts) == 1
    assert filleted_verts[0] == pytest.approx((40.0, 30.0))

    res_int = blueprint_view_to_ingest_result(bp_int.views[0])
    assert len(res_int.arcs) == 1
    # Concave corner on a CCW outer boundary turns clockwise when walking the loop
    assert res_int.arcs[0].ccw is False

    # 2. Outer fillets round the 5 convex corners and preserve the reflex fillet
    bp_both, _ = apply_design_suggestions(bp, ["dfm_internal_fillets", "aesthetic_outer_fillets"])
    metrics_both = compute_variant_metrics(bp_both)
    assert metrics_both.filleted_corners == 6
    assert metrics_both.chamfered_corners == 0

    # 3. Outer chamfers bevel the 5 convex corners while keeping the internal reflex fillet
    bp_ch, _ = apply_design_suggestions(bp, ["dfm_internal_fillets", "aesthetic_outer_chamfers"])
    metrics_ch = compute_variant_metrics(bp_ch)
    assert metrics_ch.filleted_corners == 1
    assert metrics_ch.chamfered_corners == 5
    res_ch = blueprint_view_to_ingest_result(bp_ch.views[0])
    assert len(res_ch.arcs) == 1
    # 6 trimmed polygon edges + 5 chamfer bevel lines = 11 lines
    assert len(res_ch.lines) == 11

    # 4. Mutual exclusivity: later outer treatment wins
    bp_win_ch, _ = apply_design_suggestions(bp, ["aesthetic_outer_fillets", "aesthetic_outer_chamfers"])
    m_win_ch = compute_variant_metrics(bp_win_ch)
    assert m_win_ch.chamfered_corners == 5
    assert m_win_ch.filleted_corners == 0

    bp_win_fil, _ = apply_design_suggestions(bp, ["aesthetic_outer_chamfers", "aesthetic_outer_fillets"])
    m_win_fil = compute_variant_metrics(bp_win_fil)
    assert m_win_fil.filleted_corners == 5
    assert m_win_fil.chamfered_corners == 0


def test_multiview_blueprint_preserves_reconciled_axes() -> None:
    bp = _make_multiview_blueprint()
    bundle = generate_drawing_variants(bp)
    for variant in bundle.variants:
        assert variant.metrics is not None
        assert not any(c.code == "cross_view_mismatch" and c.severity == "error" for c in variant.blueprint.conflicts)
        assert variant.metrics.conflict_errors == 0
        views = {v.role: v for v in variant.blueprint.views}
        assert views["top"].profile.width_mm == pytest.approx(views["front"].profile.width_mm)
        assert views["top"].profile.height_mm == pytest.approx(views["right"].profile.width_mm)
        assert views["front"].profile.height_mm == pytest.approx(views["right"].profile.height_mm)


def test_single_centered_hole_and_two_hole_pairs_symmetry() -> None:
    # Single centered hole
    bp_one = DrawingBlueprint(
        name="Single Hole",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile(
                    shape="rectangle",
                    width_mm=60.0,
                    height_mm=40.0,
                    vertices_mm=rect_vertices_mm(60.0, 40.0),
                ),
                features=[BlueprintFeature(id="c1", kind="hole", center_mm=(28.3, 21.7), diameter_mm=8.0)],
            )
        ],
    )
    bp_one_v2, _ = apply_design_suggestions(bp_one, ["enforce_symmetry"])
    assert bp_one_v2.views[0].features[0].center_mm == pytest.approx((30.0, 20.0))
    assert bp_one_v2.views[0].features[0].symmetry_role == "center"

    # Horizontal 2-hole pair
    bp_hp = DrawingBlueprint(
        name="H Pair",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile(
                    shape="rectangle",
                    width_mm=80.0,
                    height_mm=40.0,
                    vertices_mm=rect_vertices_mm(80.0, 40.0),
                ),
                features=[
                    BlueprintFeature(id="hl", kind="hole", center_mm=(11.2, 21.0), diameter_mm=5.0),
                    BlueprintFeature(id="hr", kind="hole", center_mm=(68.1, 19.2), diameter_mm=5.0),
                ],
            )
        ],
    )
    bp_hp_v2, _ = apply_design_suggestions(bp_hp, ["enforce_symmetry"])
    hl, hr = bp_hp_v2.views[0].features
    assert hl.center_mm[0] == pytest.approx(80.0 - hr.center_mm[0])
    assert hl.center_mm[1] == pytest.approx(20.0)
    assert hr.center_mm[1] == pytest.approx(20.0)
    assert {hl.symmetry_role, hr.symmetry_role} == {"left", "right"}

    # Vertical 2-hole pair
    bp_vp = DrawingBlueprint(
        name="V Pair",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile(
                    shape="rectangle",
                    width_mm=40.0,
                    height_mm=80.0,
                    vertices_mm=rect_vertices_mm(40.0, 80.0),
                ),
                features=[
                    BlueprintFeature(id="hb", kind="hole", center_mm=(21.0, 10.6), diameter_mm=5.0),
                    BlueprintFeature(id="ht", kind="hole", center_mm=(19.1, 69.0), diameter_mm=5.0),
                ],
            )
        ],
    )
    bp_vp_v2, _ = apply_design_suggestions(bp_vp, ["enforce_symmetry"])
    hb, ht = bp_vp_v2.views[0].features
    assert hb.center_mm[1] == pytest.approx(80.0 - ht.center_mm[1])
    assert hb.center_mm[0] == pytest.approx(20.0)
    assert ht.center_mm[0] == pytest.approx(20.0)
    assert {hb.symmetry_role, ht.symmetry_role} == {"bottom", "top"}


def test_thin_plate_triggers_min_thickness_suggestion() -> None:
    bp = _make_plate_blueprint()
    bp.part_thickness_mm = 1.6
    suggestions = {s.id: s for s in analyze_design_suggestions(bp)}
    assert suggestions["dfm_min_thickness"].applicable is True
    assert suggestions["dfm_min_thickness"].recommended is True

    bp_thick, _ = apply_design_suggestions(bp, ["dfm_min_thickness"])
    assert bp_thick.part_thickness_mm == pytest.approx(3.0)
    assert bp_thick.thickness_provenance == "variant_adjusted"


def test_composable_apply_and_bundle_json_roundtrip() -> None:
    bp = _make_plate_blueprint()
    bp_custom, _ = apply_design_suggestions(bp, ["snap_clean", "enforce_symmetry", "aesthetic_outer_chamfers"])
    feats = bp_custom.views[0].features
    assert all(f.diameter_mm == pytest.approx(10.0) for f in feats)
    metrics = compute_variant_metrics(bp_custom)
    assert metrics.chamfered_corners == 4
    assert metrics.filleted_corners == 0

    bundle = generate_drawing_variants(bp)
    encoded = json.dumps(bundle.to_dict())
    decoded = json.loads(encoded)
    assert decoded["recommended_variant_id"] == bundle.recommended_variant_id
    assert len(decoded["variants"]) == 4
    reloaded = DrawingBlueprint.from_dict(decoded["variants"][3]["blueprint"])
    assert reloaded.views[0].profile.corner_styles == ["fillet", "fillet", "fillet", "fillet"]


def test_phase_b_json_without_corner_styles_loads_cleanly() -> None:
    bp = _make_plate_blueprint()
    data = bp.to_dict()
    for view_data in data["views"]:  # type: ignore[union-attr]
        view_data["profile"].pop("corner_styles", None)  # type: ignore[index]
    raw_json = json.dumps(data)
    loaded = DrawingBlueprint.from_json(raw_json)
    assert loaded.views[0].profile.corner_styles == []
    res = blueprint_view_to_ingest_result(loaded.views[0])
    assert len(res.lines) == 4
    assert len(res.arcs) == 0
    assert len(res.circles) == 4


def test_cross_view_mismatch_preserved_across_variants() -> None:
    from sketch_ingest import reconcile_multiview_dimensions

    bp = _make_multiview_blueprint()
    bp.views[1].dimensions[0] = BlueprintDimension(
        id="fw_bad", view_id="v_front", kind="width", value=90.0, target_ids=["profile"], raw_text="90"
    )
    bp_rec = reconcile_multiview_dimensions(bp)
    assert any(c.code == "cross_view_mismatch" and c.severity == "error" for c in bp_rec.conflicts)

    bundle = generate_drawing_variants(bp_rec)
    for variant in bundle.variants:
        mismatches = [c for c in variant.blueprint.conflicts if c.code == "cross_view_mismatch"]
        assert len(mismatches) == 1
        assert mismatches[0].severity == "error"
        assert variant.metrics is not None and variant.metrics.conflict_errors >= 1
    assert bundle.recommended_variant_id == "v2_symmetric"


def test_fastener_clearance_idempotent_and_group_safe() -> None:
    # Idempotency for M3 (3.0->3.4), #6 (3.51->3.9), and 3/8-16 (9.53->10.1)
    bp = DrawingBlueprint(
        name="Fasteners",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile("rectangle", 100.0, 50.0, rect_vertices_mm(100.0, 50.0)),
                features=[
                    BlueprintFeature(id="h_m3", kind="hole", center_mm=(15.0, 25.0), diameter_mm=3.0),
                    BlueprintFeature(id="h_6", kind="hole", center_mm=(45.0, 25.0), diameter_mm=3.51),
                    BlueprintFeature(id="h_38", kind="hole", center_mm=(75.0, 25.0), diameter_mm=9.53),
                ],
                dimensions=[
                    BlueprintDimension(id="d_m3", view_id="v1", kind="diameter", value=3.0, target_ids=["h_m3"]),
                    BlueprintDimension(id="d_6", view_id="v1", kind="diameter", value=3.51, target_ids=["h_6"]),
                    BlueprintDimension(id="d_38", view_id="v1", kind="diameter", value=9.53, target_ids=["h_38"]),
                ],
            )
        ],
    )
    bp1, _ = apply_design_suggestions(bp, ["dfm_fastener_clearance"])
    d1 = [f.diameter_mm for f in bp1.views[0].features]
    assert d1 == pytest.approx([3.4, 3.9, 10.1])
    bp2, _ = apply_design_suggestions(bp1, ["dfm_fastener_clearance"])
    d2 = [f.diameter_mm for f in bp2.views[0].features]
    assert d2 == pytest.approx([3.4, 3.9, 10.1])

    # All-or-nothing group check: two close Ø10 holes in the same group do NOT break symmetry
    bp_close = DrawingBlueprint(
        name="Close Pair",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile("rectangle", 80.0, 50.0, rect_vertices_mm(80.0, 50.0)),
                features=[
                    BlueprintFeature(id="h1", kind="hole", center_mm=(20.0, 25.0), diameter_mm=10.0, group_id="pair"),
                    BlueprintFeature(id="h2", kind="hole", center_mm=(30.6, 25.0), diameter_mm=10.0, group_id="pair"),
                ],
            )
        ],
    )
    bp_c2, _ = apply_design_suggestions(bp_close, ["dfm_fastener_clearance"])
    assert [f.diameter_mm for f in bp_c2.views[0].features] == pytest.approx([10.0, 10.0])

    # Slot obstacle blocks expansion
    bp_slot = DrawingBlueprint(
        name="Slot Block",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile("rectangle", 80.0, 50.0, rect_vertices_mm(80.0, 50.0)),
                features=[
                    BlueprintFeature(id="h1", kind="hole", center_mm=(20.0, 25.0), diameter_mm=10.0),
                    BlueprintFeature(id="s1", kind="slot", center_mm=(31.0, 25.0), width_mm=12.0, height_mm=6.0),
                ],
            )
        ],
    )
    bp_s2, _ = apply_design_suggestions(bp_slot, ["dfm_fastener_clearance"])
    assert bp_s2.views[0].features[0].diameter_mm == pytest.approx(10.0)


def test_edge_margin_tight_strip_groups_and_overlap_guards() -> None:
    # 1. Tight 28x28 plate: must NOT shift holes outward (8.0 -> 7.5)
    bp_tight = DrawingBlueprint(
        name="Tight",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile("rectangle", 28.0, 28.0, rect_vertices_mm(28.0, 28.0)),
                features=[
                    BlueprintFeature(id="bl", kind="hole", center_mm=(8.0, 8.0), diameter_mm=10.0, group_id="c", symmetry_role="bottom_left"),
                    BlueprintFeature(id="br", kind="hole", center_mm=(20.0, 8.0), diameter_mm=10.0, group_id="c", symmetry_role="bottom_right"),
                    BlueprintFeature(id="tl", kind="hole", center_mm=(8.0, 20.0), diameter_mm=10.0, group_id="c", symmetry_role="top_left"),
                    BlueprintFeature(id="tr", kind="hole", center_mm=(20.0, 20.0), diameter_mm=10.0, group_id="c", symmetry_role="top_right"),
                ],
            )
        ],
    )
    bp_tight_out, _ = apply_design_suggestions(bp_tight, ["dfm_edge_margin"])
    for f in bp_tight_out.views[0].features:
        assert min(f.center_mm[0], 28.0 - f.center_mm[0]) >= 8.0 - 1e-6
        assert min(f.center_mm[1], 28.0 - f.center_mm[1]) >= 8.0 - 1e-6

    # 2. Thin 80x7 strip with centered Ø5 horizontal pair: must stay centered at y=3.5
    bp_strip = DrawingBlueprint(
        name="Strip",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile("rectangle", 80.0, 7.0, rect_vertices_mm(80.0, 7.0)),
                features=[
                    BlueprintFeature(id="hl", kind="hole", center_mm=(10.0, 3.5), diameter_mm=5.0, symmetry_role="left"),
                    BlueprintFeature(id="hr", kind="hole", center_mm=(70.0, 3.5), diameter_mm=5.0, symmetry_role="right"),
                ],
            )
        ],
    )
    bp_strip_out, _ = apply_design_suggestions(bp_strip, ["dfm_edge_margin"])
    assert all(f.center_mm[1] == pytest.approx(3.5) for f in bp_strip_out.views[0].features)

    # 3. Two distinct LR pairs stay grouped by group_id and duplicate 'left' roles are ignored
    bp_groups = DrawingBlueprint(
        name="Groups",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile("rectangle", 80.0, 60.0, rect_vertices_mm(80.0, 60.0)),
                features=[
                    BlueprintFeature(id="a1", kind="hole", center_mm=(6.0, 15.0), diameter_mm=5.0, group_id="g1", symmetry_role="left"),
                    BlueprintFeature(id="a2", kind="hole", center_mm=(74.0, 15.0), diameter_mm=5.0, group_id="g1", symmetry_role="right"),
                    BlueprintFeature(id="b1", kind="hole", center_mm=(6.0, 45.0), diameter_mm=5.0, group_id="g2", symmetry_role="left"),
                    BlueprintFeature(id="b2", kind="hole", center_mm=(74.0, 45.0), diameter_mm=5.0, group_id="g2", symmetry_role="right"),
                ],
            )
        ],
    )
    bp_g_out, _ = apply_design_suggestions(bp_groups, ["dfm_edge_margin"])
    by_id = {f.id: f for f in bp_g_out.views[0].features}
    assert by_id["a1"].center_mm[0] == pytest.approx(6.0)
    assert by_id["a2"].center_mm[0] == pytest.approx(74.0)
    assert by_id["b1"].center_mm[0] == pytest.approx(6.0)
    assert by_id["b2"].center_mm[0] == pytest.approx(74.0)

    # 4. Individual shift skips moving directly onto another hole
    bp_ind = DrawingBlueprint(
        name="Individual Overlap",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile("rectangle", 60.0, 50.0, rect_vertices_mm(60.0, 50.0)),
                features=[
                    BlueprintFeature(id="h1", kind="hole", center_mm=(6.0, 25.0), diameter_mm=10.0),
                    BlueprintFeature(id="h2", kind="hole", center_mm=(17.0, 25.0), diameter_mm=10.0),
                ],
            )
        ],
    )
    bp_i_out, _ = apply_design_suggestions(bp_ind, ["dfm_edge_margin"])
    assert not any(c.code == "hole_overlap" for c in bp_i_out.conflicts)


def test_enforce_symmetry_avoids_overlap_on_close_holes() -> None:
    bp = DrawingBlueprint(
        name="Wide Close Holes",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile("rectangle", 80.0, 32.0, rect_vertices_mm(80.0, 32.0)),
                features=[
                    BlueprintFeature(id="bl", kind="hole", center_mm=(12.0, 9.5), diameter_mm=12.0),
                    BlueprintFeature(id="br", kind="hole", center_mm=(68.0, 9.5), diameter_mm=12.0),
                    BlueprintFeature(id="tl", kind="hole", center_mm=(12.0, 22.5), diameter_mm=12.0),
                    BlueprintFeature(id="tr", kind="hole", center_mm=(68.0, 22.5), diameter_mm=12.0),
                ],
            )
        ],
    )
    out, _ = apply_design_suggestions(bp, ["enforce_symmetry"])
    assert not any(c.code == "hole_overlap" for c in out.conflicts)


def test_outer_fillet_and_chamfer_respect_corner_holes() -> None:
    bp = DrawingBlueprint(
        name="Big Override",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile("rectangle", 80.0, 60.0, rect_vertices_mm(80.0, 60.0)),
                features=[
                    BlueprintFeature(id="bl", kind="hole", center_mm=(10.0, 10.0), diameter_mm=10.0, group_id="c", symmetry_role="bottom_left"),
                    BlueprintFeature(id="br", kind="hole", center_mm=(70.0, 10.0), diameter_mm=10.0, group_id="c", symmetry_role="bottom_right"),
                    BlueprintFeature(id="tl", kind="hole", center_mm=(10.0, 50.0), diameter_mm=10.0, group_id="c", symmetry_role="top_left"),
                    BlueprintFeature(id="tr", kind="hole", center_mm=(70.0, 50.0), diameter_mm=10.0, group_id="c", symmetry_role="top_right"),
                ],
            )
        ],
    )
    bp_f, _ = apply_design_suggestions(bp, ["aesthetic_outer_fillets"], parameter_overrides={"outer_fillet_radius_mm": 22.5})
    r_used = bp_f.views[0].profile.corner_radii_mm[0]
    assert r_used <= 22.0
    # Verify bottom-left hole outer rim stays inside arc center (r_used, r_used)
    assert math.hypot(r_used - 10.0, r_used - 10.0) + 5.0 <= r_used + 1e-6

    bp_c, _ = apply_design_suggestions(bp, ["aesthetic_outer_chamfers"], parameter_overrides={"outer_chamfer_mm": 20.0})
    c_used = bp_c.views[0].profile.corner_radii_mm[0]
    assert c_used <= 20.0 - 1e-6
    assert (10.0 + 10.0 - c_used) / math.sqrt(2.0) >= 5.0 - 1e-6

    # Replacing rounded_rectangle with chamfers resets stale shape tag
    bp_repl, _ = apply_design_suggestions(bp_f, ["aesthetic_outer_chamfers"], parameter_overrides={"outer_chamfer_mm": 5.0})
    assert bp_repl.views[0].profile.shape == "rectangle"


def test_min_thickness_propagates_to_multiview_side_views() -> None:
    bp = _make_multiview_blueprint()
    bp.part_thickness_mm = 1.6
    bp.views[1].profile.height_mm = 1.6
    bp.views[1].profile.vertices_mm = rect_vertices_mm(80.0, 1.6)
    bp.views[1].dimensions[1].value = 1.6
    bp.views[2].profile.height_mm = 1.6
    bp.views[2].profile.vertices_mm = rect_vertices_mm(50.0, 1.6)
    bp.views[2].dimensions[1].value = 1.6

    out, _ = apply_design_suggestions(bp, ["dfm_min_thickness"])
    assert out.part_thickness_mm == pytest.approx(3.0)
    by_role = {v.role: v for v in out.views}
    assert by_role["front"].profile.height_mm == pytest.approx(3.0)
    assert by_role["right"].profile.height_mm == pytest.approx(3.0)
    assert by_role["front"].dimensions[1].value == pytest.approx(3.0)
    assert by_role["right"].dimensions[1].value == pytest.approx(3.0)


def test_corner_styles_normalization_and_empty_vertices_metrics() -> None:
    bp = DrawingBlueprint(
        name="Mixed Styles",
        views=[
            BlueprintView(
                id="v1",
                role="single_2_5d",
                profile=BlueprintProfile(
                    shape="rectangle",
                    width_mm=60.0,
                    height_mm=40.0,
                    vertices_mm=[],
                    corner_radii_mm=[5.0, 5.0, 5.0, 0.0],
                    corner_styles=["CHAMFER", "FILLET", "", "sharp"],
                ),
            )
        ],
    )
    metrics = compute_variant_metrics(bp)
    assert metrics.chamfered_corners == 1
    assert metrics.filleted_corners == 2

    res = blueprint_view_to_ingest_result(bp.views[0])
    assert len(res.arcs) == 2
    assert len(res.lines) == 5


def test_l_bracket_bindings_pick_longest_full_height_edge() -> None:
    bp = _make_l_bracket_blueprint(clockwise=False)
    bp.views[0].dimensions = [
        BlueprintDimension(id="dw", view_id="v_main", kind="width", value=80.0, target_ids=["profile"]),
        BlueprintDimension(id="dh", view_id="v_main", kind="height", value=60.0, target_ids=["profile"]),
    ]
    res = blueprint_view_to_ingest_result(bp.views[0])
    line_map = {ln.id: ln for ln in res.lines}
    h_bind = next(b for b in res.bindings if b.kind == "horizontal_distance")
    v_bind = next(b for b in res.bindings if b.kind == "vertical_distance")
    hl = line_map[h_bind.target_primitive_id]
    vl = line_map[v_bind.target_primitive_id]
    assert abs(hl.end_mm[0] - hl.start_mm[0]) == pytest.approx(80.0)
    assert abs(vl.end_mm[1] - vl.start_mm[1]) == pytest.approx(60.0)

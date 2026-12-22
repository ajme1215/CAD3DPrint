"""4-stage deterministic + local-VLM drawing ingest harness and non-AI fallback adapter.

Pipeline:
1. Stage 1 (``prepare_harness_image``): deterministic orientation normalization (90° vertical ruled
   notebook pages), illumination & ruled-line cleanup, multi-view segmentation, Set-of-Mark anchor
   overlay (``V#`` views, ``F#`` candidate holes/features, ``L#`` label crops), and 2x padded crops.
2. Stage 2 (``extract_raw_with_vlm`` + ``verify_low_confidence_crops``): schema-constrained local VLM
   extraction over ``127.0.0.1`` loopback plus zoomed-crop re-read on low-confidence digits.
3. Stage 3 (``assemble_blueprint_from_vlm``): converts normalized 0..1000 VLM coordinates into a
   millimeter ``DrawingBlueprint``, propagates group hole diameters, reconciles multi-view axes, and
   runs deterministic geometry verification.
4. Stage 4 (``ingest_to_blueprint_non_ai`` + ``DrawingIngestHarness``): wraps the legacy OpenCV +
   Tesseract pipeline as the rudimentary fallback and routes according to ``LocalAiSettingsManager``.

Zero Qt, VTK, OCP, or Python ML dependencies.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from cad_core.units import Length, Unit
from sketch_ingest.blueprint import (
    BlueprintConflict,
    BlueprintDimension,
    BlueprintFeature,
    BlueprintProfile,
    BlueprintView,
    DrawingBlueprint,
    rect_vertices_mm,
    reconcile_multiview_dimensions,
    verify_blueprint_geometry,
)
from sketch_ingest.contracts import VectorizationConfig
from sketch_ingest.local_ai import (
    LlamaServerConfig,
    LlamaServerManager,
    LocalAiSettingsManager,
    LocalVlmClient,
    detect_hardware_profile,
    get_installed_paths,
    recommend_model_tier,
)
from sketch_ingest.pipeline import SketchIngestPipeline
from sketch_ingest.preprocess import (
    _normalize_illumination_and_binarize,
    _separate_structural_and_text,
    detect_ruled_orientation_deg,
    rotate_image_cw,
    segment_candidate_views,
)


class LocalAiSetupRequiredError(RuntimeError):
    """Raised when Local AI is enabled in settings, not yet downloaded, and fallback is disabled."""


@dataclass(frozen=True, slots=True)
class AnchorItem:
    """Numbered visual anchor drawn onto the Set-of-Mark overlay image."""

    label: str  # "V1", "F1", "L1"
    kind: str  # "view" | "feature" | "label"
    bbox_px: tuple[int, int, int, int]
    center_norm: tuple[int, int]  # 0..1000 image-normalized (x, y)


@dataclass(slots=True)
class PreparedHarnessImage:
    """Stage 1 deterministic preprocessing output fed to the local VLM."""

    source_path: str
    oriented_bgr: np.ndarray
    clean_gray: np.ndarray
    binary_ink: np.ndarray
    structural_mask: np.ndarray
    overlay_bgr: np.ndarray
    rotation_applied_deg: int
    view_boxes_px: list[tuple[int, int, int, int]] = field(default_factory=list)
    anchors: list[AnchorItem] = field(default_factory=list)
    label_crops: dict[str, np.ndarray] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Stage 2 JSON Schemas & Prompts
# ---------------------------------------------------------------------------

_MEASUREMENT_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "value": {"type": ["number", "null"]},
        "unit": {"type": "string", "enum": ["mm", "in"]},
        "raw_text": {"type": "string"},
        "confidence": {"type": "number"},
        "anchor_label": {"type": "string"},
    },
    "required": ["value", "unit", "raw_text", "confidence", "anchor_label"],
}

DRAWING_EXTRACTION_JSON_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "drawing_mode": {"type": "string", "enum": ["single_2_5d", "multi_view"]},
        "part_thickness": _MEASUREMENT_SCHEMA,
        "views": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "role": {
                        "type": "string",
                        "enum": [
                            "single_2_5d",
                            "top",
                            "front",
                            "right",
                            "left",
                            "bottom",
                            "back",
                            "isometric",
                        ],
                    },
                    "bbox_norm": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "profile_shape": {
                        "type": "string",
                        "enum": [
                            "rectangle",
                            "l_shape",
                            "rounded_rectangle",
                            "circle",
                            "polygon",
                            "custom",
                        ],
                    },
                    "outline_points_norm": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    "width": _MEASUREMENT_SCHEMA,
                    "height": _MEASUREMENT_SCHEMA,
                    "implied_symmetry": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "features": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "kind": {
                                    "type": "string",
                                    "enum": [
                                        "hole",
                                        "slot",
                                        "rect_cutout",
                                        "circle_boss",
                                        "polygon_cutout",
                                    ],
                                },
                                "center_norm": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                                "diameter": _MEASUREMENT_SCHEMA,
                                "width": _MEASUREMENT_SCHEMA,
                                "height": _MEASUREMENT_SCHEMA,
                                "through": {"type": "boolean"},
                                "group_id": {"type": "string"},
                                "anchor_label": {"type": "string"},
                            },
                            "required": ["id", "kind", "center_norm", "diameter"],
                        },
                    },
                    "notes": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["role", "bbox_norm", "profile_shape", "width", "height", "features"],
            },
        },
        "warnings": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["drawing_mode", "part_thickness", "views"],
}

CROP_VERIFY_JSON_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "value": {"type": ["number", "null"]},
        "unit": {"type": "string", "enum": ["mm", "in"]},
        "raw_text": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["value", "unit", "raw_text", "confidence"],
}

DRAWING_SYSTEM_PROMPT = (
    "You are a precision mechanical-drafting reader for 3D-printed parts. "
    "You are given two images of the same human sketch: (1) the clean oriented photo, "
    "and (2) a Set-of-Mark overlay with a 0..1000 normalized coordinate grid and numbered "
    "anchors (V#=candidate views, F#=candidate holes/features, L#=handwritten label crops). "
    "Read every handwritten number, unit (mm or in), diameter (DIA/Ø), arrow leader, and "
    "2.5D thickness/extrusion note accurately. If a dimension is not written on the page, "
    "return value=null and confidence=0.0 rather than inventing it. "
    "If one label with arrows points to multiple identical holes, assign the same group_id "
    "to those holes. Respond strictly with JSON matching the provided schema."
)

CROP_VERIFY_SYSTEM_PROMPT = (
    "Read this zoomed handwritten mechanical drawing measurement carefully. "
    "Return strictly JSON with the numeric value, unit ('mm' or 'in'), exact raw_text, "
    "and confidence between 0.0 and 1.0. If unreadable, return value=null and confidence=0.0."
)


# ---------------------------------------------------------------------------
# Stage 1: Deterministic Prep & Set-of-Mark Anchor Overlay
# ---------------------------------------------------------------------------


def _norm_pt(x_px: float, y_px: float, w: int, h: int) -> tuple[int, int]:
    nx = int(round(1000.0 * x_px / max(w, 1)))
    ny = int(round(1000.0 * y_px / max(h, 1)))
    return (max(0, min(1000, nx)), max(0, min(1000, ny)))


def _detect_feature_anchor_boxes(structural_mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find compact interior hole/feature loops inside ``structural_mask`` as anchor candidates."""
    h, w = structural_mask.shape[:2]
    if np.count_nonzero(structural_mask) == 0:
        return []
    cnts, hier = cv2.findContours(structural_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None or not cnts:
        return []
    hr = hier[0]
    img_area = float(h * w)
    boxes: list[tuple[int, int, int, int]] = []
    for idx, cnt in enumerate(cnts):
        if hr[idx][3] == -1:
            continue
        area = float(cv2.contourArea(cnt))
        if area < max(120.0, 0.0002 * img_area) or area > 0.12 * img_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if min(bw, bh) < 12 or max(bw, bh) > 0.35 * max(h, w):
            continue
        aspect = float(bw) / max(float(bh), 1.0)
        if not (0.4 <= aspect <= 2.5):
            continue
        peri = float(cv2.arcLength(cnt, True))
        circ = 4.0 * math.pi * area / (peri * peri + 1e-6)
        if circ < 0.35:
            continue
        cx, cy = bx + 0.5 * bw, by + 0.5 * bh
        dup = False
        for ox, oy, ow, oh in boxes:
            if math.hypot(cx - (ox + 0.5 * ow), cy - (oy + 0.5 * oh)) < 0.5 * max(bw, bh, ow, oh):
                dup = True
                break
        if not dup:
            boxes.append((bx, by, bw, bh))
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes[:16]


def build_anchor_overlay_image(
    oriented_bgr: np.ndarray,
    anchors: Sequence[AnchorItem],
) -> np.ndarray:
    """Render a 10x10 normalized coordinate grid (0..1000) and numbered anchor boxes."""
    canvas = oriented_bgr.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    h, w = canvas.shape[:2]

    # Subtle 10x10 coordinate grid (100..900)
    grid_color = (200, 200, 200)
    label_color = (90, 90, 90)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.35, min(0.65, min(h, w) / 1800.0))
    for step in range(100, 1000, 100):
        gx = int(round(w * step / 1000.0))
        gy = int(round(h * step / 1000.0))
        cv2.line(canvas, (gx, 0), (gx, h - 1), grid_color, 1, cv2.LINE_AA)
        cv2.line(canvas, (0, gy), (w - 1, gy), grid_color, 1, cv2.LINE_AA)
        cv2.putText(canvas, str(step), (gx + 2, 16), font, font_scale, label_color, 1, cv2.LINE_AA)
        cv2.putText(canvas, str(step), (3, max(14, gy - 3)), font, font_scale, label_color, 1, cv2.LINE_AA)

    palette = {
        "view": (220, 110, 30),     # blue-orange BGR -> blue
        "feature": (0, 140, 255),   # orange
        "label": (40, 180, 40),     # green
    }
    for anc in anchors:
        x, y, bw, bh = anc.bbox_px
        color = palette.get(anc.kind, (180, 0, 180))
        thickness = 2 if anc.kind != "view" else 3
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, thickness)
        (tw, th), _ = cv2.getTextSize(anc.label, font, font_scale * 1.05, 1)
        tx = max(0, min(w - tw - 6, x))
        ty = max(th + 6, y)
        cv2.rectangle(canvas, (tx, ty - th - 5), (tx + tw + 6, ty + 2), color, -1)
        cv2.putText(canvas, anc.label, (tx + 3, ty - 2), font, font_scale * 1.05, (255, 255, 255), 1, cv2.LINE_AA)

    return canvas


def prepare_harness_image(
    image: Path | str | np.ndarray,
    *,
    auto_orient: bool = True,
    max_side_px: int = 1600,
) -> PreparedHarnessImage:
    """Run Stage 1 deterministic preprocessing, anchor discovery, label crops, and overlay rendering."""
    source_path = ""
    if isinstance(image, (str, Path)):
        source_path = str(image)
        bgr = cv2.imread(source_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read sketch image: {source_path}")
    else:
        arr = np.asarray(image)
        bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR) if arr.ndim == 2 else arr.copy()

    h0, w0 = bgr.shape[:2]
    max_dim = max(h0, w0)
    if max_side_px > 0 and max_dim > max_side_px:
        scale = float(max_side_px) / float(max_dim)
        bgr = cv2.resize(
            bgr,
            (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    rotation_deg = 0
    if auto_orient and detect_ruled_orientation_deg(bgr) == 90:
        bgr = rotate_image_cw(bgr, 90)
        rotation_deg = 90

    clean_gray, binary_ink, is_lined = _normalize_illumination_and_binarize(bgr)
    structural_mask, text_regions = _separate_structural_and_text(
        binary_ink,
        clean_gray,
        is_lined_paper=is_lined,
    )
    view_boxes = segment_candidate_views(binary_ink)
    h, w = bgr.shape[:2]

    anchors: list[AnchorItem] = []
    if len(view_boxes) > 1:
        for i, (vx, vy, vw, vh) in enumerate(view_boxes, start=1):
            anchors.append(
                AnchorItem(
                    label=f"V{i}",
                    kind="view",
                    bbox_px=(vx, vy, vw, vh),
                    center_norm=_norm_pt(vx + 0.5 * vw, vy + 0.5 * vh, w, h),
                )
            )

    for i, (fx, fy, fw, fh) in enumerate(_detect_feature_anchor_boxes(structural_mask), start=1):
        anchors.append(
            AnchorItem(
                label=f"F{i}",
                kind="feature",
                bbox_px=(fx, fy, fw, fh),
                center_norm=_norm_pt(fx + 0.5 * fw, fy + 0.5 * fh, w, h),
            )
        )

    label_crops: dict[str, np.ndarray] = {}
    for i, tr in enumerate(text_regions[:24], start=1):
        lx, ly, lw, lh = tr.bbox_px
        lbl = f"L{i}"
        anchors.append(
            AnchorItem(
                label=lbl,
                kind="label",
                bbox_px=(lx, ly, lw, lh),
                center_norm=_norm_pt(lx + 0.5 * lw, ly + 0.5 * lh, w, h),
            )
        )
        pad = max(14, int(round(0.25 * max(lw, lh))))
        x0 = max(0, lx - pad)
        y0 = max(0, ly - pad)
        x1 = min(w, lx + lw + pad)
        y1 = min(h, ly + lh + pad)
        crop = bgr[y0:y1, x0:x1]
        if crop.size > 0:
            label_crops[lbl] = cv2.resize(
                crop,
                (max(1, crop.shape[1] * 2), max(1, crop.shape[0] * 2)),
                interpolation=cv2.INTER_CUBIC,
            )

    overlay = build_anchor_overlay_image(bgr, anchors)
    return PreparedHarnessImage(
        source_path=source_path,
        oriented_bgr=bgr,
        clean_gray=clean_gray,
        binary_ink=binary_ink,
        structural_mask=structural_mask,
        overlay_bgr=overlay,
        rotation_applied_deg=rotation_deg,
        view_boxes_px=view_boxes,
        anchors=anchors,
        label_crops=label_crops,
    )


# ---------------------------------------------------------------------------
# Stage 2: VLM Extraction & Low-Confidence Crop Verification
# ---------------------------------------------------------------------------


def build_extraction_user_prompt(
    prepared: PreparedHarnessImage,
    *,
    view_role_hint: str | None = None,
) -> str:
    """Build the structured user prompt listing detected anchors and optional view-role hint."""
    h, w = prepared.oriented_bgr.shape[:2]
    lines = [
        f"Image aspect: {w}x{h} px (coordinates normalized 0..1000, origin top-left).",
        f"Detected candidate views: {len(prepared.view_boxes_px)}.",
    ]
    if view_role_hint:
        lines.append(f"Expected primary view role hint: '{view_role_hint}'.")
    if prepared.anchors:
        desc = ", ".join(f"{a.label}({a.kind}@{a.center_norm[0]},{a.center_norm[1]})" for a in prepared.anchors[:30])
        lines.append(f"Overlay anchors: {desc}")
    lines.append(
        "Extract drawing_mode, part_thickness (if a 2.5D thickness/depth note exists), and all views "
        "with profile_shape, width, height, outline_points_norm (if non-rectangular), implied_symmetry, "
        "and features (holes/slots/cutouts with diameter/width/height, center_norm, and shared group_id "
        "when one note labels multiple identical features)."
    )
    return "\n".join(lines)


def extract_raw_with_vlm(
    prepared: PreparedHarnessImage,
    client: LocalVlmClient,
    *,
    view_role_hint: str | None = None,
) -> dict[str, object]:
    """Run Stage 2 schema-constrained extraction sending both clean image and Set-of-Mark overlay."""
    prompt = build_extraction_user_prompt(prepared, view_role_hint=view_role_hint)
    return client.chat_json(
        DRAWING_SYSTEM_PROMPT,
        prompt,
        images=[prepared.oriented_bgr, prepared.overlay_bgr],
        json_schema=DRAWING_EXTRACTION_JSON_SCHEMA,
        temperature=0.0,
        max_tokens=2048,
    )


def _closest_label_anchor(
    prepared: PreparedHarnessImage,
    center_norm: tuple[float, float] | None,
) -> str | None:
    if center_norm is None:
        return None
    label_anchors = [a for a in prepared.anchors if a.kind == "label" and a.label in prepared.label_crops]
    if not label_anchors:
        return None
    cx, cy = center_norm
    best = min(label_anchors, key=lambda a: math.hypot(a.center_norm[0] - cx, a.center_norm[1] - cy))
    if math.hypot(best.center_norm[0] - cx, best.center_norm[1] - cy) <= 220.0:
        return best.label
    return None


def _maybe_verify_measurement(
    meas: dict[str, object] | None,
    prepared: PreparedHarnessImage,
    client: LocalVlmClient,
    *,
    confidence_threshold: float,
    fallback_center_norm: tuple[float, float] | None = None,
) -> None:
    if not isinstance(meas, dict):
        return
    val = meas.get("value")
    conf = float(meas.get("confidence", 0.0) or 0.0)
    if val is None or conf >= confidence_threshold:
        return
    anchor_lbl = str(meas.get("anchor_label", "") or "").strip()
    if anchor_lbl not in prepared.label_crops:
        guess = _closest_label_anchor(prepared, fallback_center_norm)
        if guess is None:
            return
        anchor_lbl = guess
    crop = prepared.label_crops[anchor_lbl]
    res = client.chat_json(
        CROP_VERIFY_SYSTEM_PROMPT,
        f"Verify measurement labeled {anchor_lbl} (initial read: {meas.get('raw_text', '')!r}, conf={conf:.2f}).",
        images=[crop],
        json_schema=CROP_VERIFY_JSON_SCHEMA,
        temperature=0.0,
        max_tokens=256,
    )
    new_val = res.get("value")
    new_conf = float(res.get("confidence", 0.0) or 0.0)
    if isinstance(new_val, (int, float)) and new_val > 0.0 and new_conf > conf:
        meas["value"] = float(new_val)
        meas["unit"] = str(res.get("unit", meas.get("unit", "mm")))
        meas["raw_text"] = str(res.get("raw_text", f"{new_val:g}"))
        meas["confidence"] = new_conf
        meas["anchor_label"] = anchor_lbl
        meas["verified_from_crop"] = True


def verify_low_confidence_crops(
    raw_payload: dict[str, object],
    prepared: PreparedHarnessImage,
    client: LocalVlmClient,
    *,
    confidence_threshold: float = 0.80,
) -> dict[str, object]:
    """Stage 2b: re-read low-confidence measurements on zoomed 2x label crops."""
    payload = copy.deepcopy(raw_payload)
    thick = payload.get("part_thickness")
    if isinstance(thick, dict):
        _maybe_verify_measurement(thick, prepared, client, confidence_threshold=confidence_threshold)

    for view in list(payload.get("views", [])):  # type: ignore[arg-type]
        if not isinstance(view, dict):
            continue
        bbox = view.get("bbox_norm", [0, 0, 1000, 1000])
        bx0, by0, bx1, by1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        width_anchor = (0.5 * (bx0 + bx1), by1)
        height_anchor = (bx1, 0.5 * (by0 + by1))
        _maybe_verify_measurement(
            view.get("width"),  # type: ignore[arg-type]
            prepared,
            client,
            confidence_threshold=confidence_threshold,
            fallback_center_norm=width_anchor,
        )
        _maybe_verify_measurement(
            view.get("height"),  # type: ignore[arg-type]
            prepared,
            client,
            confidence_threshold=confidence_threshold,
            fallback_center_norm=height_anchor,
        )
        for feat in list(view.get("features", [])):  # type: ignore[arg-type]
            if not isinstance(feat, dict):
                continue
            ctr = feat.get("center_norm")
            f_center = (float(ctr[0]), float(ctr[1])) if isinstance(ctr, list) and len(ctr) == 2 else None
            _maybe_verify_measurement(
                feat.get("diameter"),  # type: ignore[arg-type]
                prepared,
                client,
                confidence_threshold=confidence_threshold,
                fallback_center_norm=f_center,
            )
    return payload


# ---------------------------------------------------------------------------
# Stage 3: Blueprint Assembly, Group Propagation, Reconciliation & Verifier
# ---------------------------------------------------------------------------


def _meas_unit(meas: dict[str, object] | None, fallback: Unit) -> Unit:
    if not isinstance(meas, dict):
        return fallback
    raw = str(meas.get("unit", fallback.value)).strip().lower()
    if raw in ("in", "inch", "inches", '"'):
        return Unit.INCH
    return Unit.MM


def _meas_value_mm(meas: dict[str, object] | None, fallback_unit: Unit) -> float | None:
    if not isinstance(meas, dict):
        return None
    val = meas.get("value")
    if not isinstance(val, (int, float)) or float(val) <= 0.0:
        return None
    return Length.from_value(float(val), _meas_unit(meas, fallback_unit)).mm


def _bbox_norm_to_px(bbox_norm: Sequence[float], w_px: int, h_px: int) -> tuple[int, int, int, int]:
    x0 = max(0, min(w_px, int(round(float(bbox_norm[0]) * w_px / 1000.0))))
    y0 = max(0, min(h_px, int(round(float(bbox_norm[1]) * h_px / 1000.0))))
    x1 = max(x0 + 1, min(w_px, int(round(float(bbox_norm[2]) * w_px / 1000.0))))
    y1 = max(y0 + 1, min(h_px, int(round(float(bbox_norm[3]) * h_px / 1000.0))))
    return (x0, y0, x1 - x0, y1 - y0)


def _norm_to_view_mm(
    pt_norm: Sequence[float],
    bbox_norm: tuple[float, float, float, float],
    width_mm: float,
    height_mm: float,
) -> tuple[float, float]:
    bx0, by0, bx1, by1 = bbox_norm
    bw = max(bx1 - bx0, 1e-3)
    bh = max(by1 - by0, 1e-3)
    fx = (float(pt_norm[0]) - bx0) / bw
    fy = (float(pt_norm[1]) - by0) / bh
    return (fx * width_mm, (1.0 - fy) * height_mm)


def _anchor_bbox_px(prepared: PreparedHarnessImage, label: object) -> tuple[int, int, int, int]:
    key = str(label or "").strip()
    for anc in prepared.anchors:
        if anc.label == key:
            return anc.bbox_px
    return (0, 0, 0, 0)


def _make_dimension(
    dim_id: str,
    view_id: str,
    kind: str,
    meas: dict[str, object],
    target_ids: list[str],
    default_unit: Unit,
    prepared: PreparedHarnessImage,
    *,
    provenance: str = "written",
) -> BlueprintDimension:
    unit = _meas_unit(meas, default_unit)
    conf = float(meas.get("confidence", 0.0) or 0.0)
    note = "Verified on zoomed crop" if meas.get("verified_from_crop") else ""
    return BlueprintDimension(
        id=dim_id,
        view_id=view_id,
        kind=kind,
        value=float(meas["value"]),  # type: ignore[arg-type]
        unit=unit,
        target_ids=target_ids,
        raw_text=str(meas.get("raw_text", f"{meas['value']:g} {unit.value}")),
        provenance=provenance,
        confidence=conf,
        needs_review=conf < 0.75,
        bbox_px=_anchor_bbox_px(prepared, meas.get("anchor_label")),
        note=note,
    )


def assemble_blueprint_from_vlm(
    raw_payloads: Sequence[tuple[dict[str, object], PreparedHarnessImage]],
    *,
    name: str = "Imported Drawing",
    default_unit: Unit = Unit.MM,
) -> DrawingBlueprint:
    """Assemble a verified ``DrawingBlueprint`` from one or more ``(vlm_json, prepared_image)`` pairs."""
    views: list[BlueprintView] = []
    drawn_aspect_ratios: dict[str, float] = {}
    warnings: list[str] = []
    part_thickness_mm: float | None = None
    thickness_provenance = "inferred"
    drawing_mode = "single_2_5d"

    v_counter = 0
    for payload, prepared in raw_payloads:
        h_px, w_px = prepared.oriented_bgr.shape[:2]
        if str(payload.get("drawing_mode", "")) == "multi_view":
            drawing_mode = "multi_view"
        for w_msg in list(payload.get("warnings", [])):  # type: ignore[arg-type]
            if str(w_msg) not in warnings:
                warnings.append(str(w_msg))

        thick_raw = payload.get("part_thickness")
        thick_val_mm = _meas_value_mm(thick_raw if isinstance(thick_raw, dict) else None, default_unit)
        if thick_val_mm is not None and part_thickness_mm is None:
            part_thickness_mm = thick_val_mm
            thickness_provenance = "written"

        for raw_view in list(payload.get("views", [])):  # type: ignore[arg-type]
            if not isinstance(raw_view, dict):
                continue
            v_counter += 1
            view_id = f"view_{v_counter}"
            role = str(raw_view.get("role", "single_2_5d"))
            raw_bbox = raw_view.get("bbox_norm", [0, 0, 1000, 1000])
            bx0, by0, bx1, by1 = (
                float(raw_bbox[0]),
                float(raw_bbox[1]),
                float(raw_bbox[2]),
                float(raw_bbox[3]),
            )
            bw_px = max(1.0, (bx1 - bx0) * w_px / 1000.0)
            bh_px = max(1.0, (by1 - by0) * h_px / 1000.0)
            drawn_ar = bw_px / bh_px
            drawn_aspect_ratios[view_id] = drawn_ar

            w_meas = raw_view.get("width") if isinstance(raw_view.get("width"), dict) else None
            h_meas = raw_view.get("height") if isinstance(raw_view.get("height"), dict) else None
            w_mm = _meas_value_mm(w_meas, default_unit)
            h_mm = _meas_value_mm(h_meas, default_unit)

            if w_mm is None and h_mm is None:
                w_mm = 100.0
                h_mm = max(1.0, 100.0 / max(drawn_ar, 1e-3))
            elif w_mm is None and h_mm is not None:
                w_mm = max(1.0, h_mm * drawn_ar)
            elif h_mm is None and w_mm is not None:
                h_mm = max(1.0, w_mm / max(drawn_ar, 1e-3))
            assert w_mm is not None and h_mm is not None

            shape = str(raw_view.get("profile_shape", "rectangle"))
            outline_norm = raw_view.get("outline_points_norm")
            if isinstance(outline_norm, list) and len(outline_norm) >= 3:
                verts = [
                    _norm_to_view_mm(pt, (bx0, by0, bx1, by1), w_mm, h_mm)
                    for pt in outline_norm
                    if isinstance(pt, (list, tuple)) and len(pt) == 2
                ]
            else:
                verts = rect_vertices_mm(w_mm, h_mm)

            profile = BlueprintProfile(
                shape=shape,
                width_mm=float(w_mm),
                height_mm=float(h_mm),
                vertices_mm=verts,
                center_mm=(0.5 * w_mm, 0.5 * h_mm) if shape == "circle" else None,
                radius_mm=0.5 * min(w_mm, h_mm) if shape == "circle" else None,
            )

            features: list[BlueprintFeature] = []
            dimensions: list[BlueprintDimension] = []
            d_counter = 0

            if w_meas is not None and _meas_value_mm(w_meas, default_unit) is not None:
                d_counter += 1
                dimensions.append(
                    _make_dimension(
                        f"{view_id}_dim_{d_counter}",
                        view_id,
                        "width",
                        w_meas,
                        ["profile"],
                        default_unit,
                        prepared,
                    )
                )
            if h_meas is not None and _meas_value_mm(h_meas, default_unit) is not None:
                d_counter += 1
                dimensions.append(
                    _make_dimension(
                        f"{view_id}_dim_{d_counter}",
                        view_id,
                        "height",
                        h_meas,
                        ["profile"],
                        default_unit,
                        prepared,
                    )
                )

            group_dia_mm: dict[str, tuple[float, dict[str, object]]] = {}
            pending_features: list[tuple[BlueprintFeature, dict[str, object] | None]] = []
            for f_idx, raw_feat in enumerate(list(raw_view.get("features", [])), start=1):  # type: ignore[arg-type]
                if not isinstance(raw_feat, dict):
                    continue
                fid = str(raw_feat.get("id") or f"feat_{f_idx}")
                fkind = str(raw_feat.get("kind", "hole"))
                ctr_norm = raw_feat.get("center_norm", [0.5 * (bx0 + bx1), 0.5 * (by0 + by1)])
                cx_mm, cy_mm = _norm_to_view_mm(ctr_norm, (bx0, by0, bx1, by1), w_mm, h_mm)
                diam_meas = raw_feat.get("diameter") if isinstance(raw_feat.get("diameter"), dict) else None
                diam_mm = _meas_value_mm(diam_meas, default_unit)
                fw_mm = _meas_value_mm(raw_feat.get("width") if isinstance(raw_feat.get("width"), dict) else None, default_unit)
                fh_mm = _meas_value_mm(raw_feat.get("height") if isinstance(raw_feat.get("height"), dict) else None, default_unit)
                grp = str(raw_feat.get("group_id") or "").strip() or None
                if grp and diam_mm is not None and diam_meas is not None and grp not in group_dia_mm:
                    group_dia_mm[grp] = (diam_mm, diam_meas)
                feat = BlueprintFeature(
                    id=fid,
                    kind=fkind,
                    center_mm=(cx_mm, cy_mm),
                    diameter_mm=diam_mm,
                    width_mm=fw_mm,
                    height_mm=fh_mm,
                    through=bool(raw_feat.get("through", True)),
                    group_id=grp,
                )
                pending_features.append((feat, diam_meas))

            for feat, diam_meas in pending_features:
                if feat.diameter_mm is not None and diam_meas is not None:
                    d_counter += 1
                    dimensions.append(
                        _make_dimension(
                            f"{view_id}_dim_{d_counter}",
                            view_id,
                            "diameter",
                            diam_meas,
                            [feat.id],
                            default_unit,
                            prepared,
                            provenance="written",
                        )
                    )
                elif feat.group_id and feat.group_id in group_dia_mm:
                    prop_mm, src_meas = group_dia_mm[feat.group_id]
                    feat.diameter_mm = prop_mm
                    unit = _meas_unit(src_meas, default_unit)
                    d_counter += 1
                    dimensions.append(
                        BlueprintDimension(
                            id=f"{view_id}_dim_{d_counter}",
                            view_id=view_id,
                            kind="diameter",
                            value=Length.from_mm(prop_mm).to(unit),
                            unit=unit,
                            target_ids=[feat.id],
                            raw_text=str(src_meas.get("raw_text", f"{prop_mm:g} mm")),
                            provenance="propagated",
                            confidence=float(src_meas.get("confidence", 0.0) or 0.0),
                            note=f"Shared diameter propagated from group '{feat.group_id}'",
                        )
                    )
                features.append(feat)

            views.append(
                BlueprintView(
                    id=view_id,
                    role=role,
                    profile=profile,
                    features=features,
                    dimensions=dimensions,
                    source_image_path=prepared.source_path,
                    source_bbox_px=_bbox_norm_to_px((bx0, by0, bx1, by1), w_px, h_px),
                    rotation_applied_deg=prepared.rotation_applied_deg,
                    implied_symmetry=[str(s) for s in list(raw_view.get("implied_symmetry", []))],
                    notes=[str(n) for n in list(raw_view.get("notes", []))],
                )
            )

    if len(views) > 1:
        drawing_mode = "multi_view"

    bp = DrawingBlueprint(
        name=name,
        drawing_mode=drawing_mode,
        default_unit=default_unit,
        ingest_engine="local_ai",
        part_thickness_mm=part_thickness_mm,
        thickness_provenance=thickness_provenance,
        views=views,
        warnings=warnings,
    )
    if len(bp.views) > 1:
        bp = reconcile_multiview_dimensions(bp)
    bp.conflicts.extend(verify_blueprint_geometry(bp, drawn_aspect_ratios=drawn_aspect_ratios))
    return bp


# ---------------------------------------------------------------------------
# Stage 4: Rudimentary Non-AI Fallback Adapter & Harness Orchestrator
# ---------------------------------------------------------------------------


def ingest_to_blueprint_non_ai(
    image_paths: Sequence[str | Path],
    *,
    name: str | None = None,
    view_role_hints: Sequence[str] | None = None,
    config: VectorizationConfig | None = None,
) -> DrawingBlueprint:
    """Adapt the existing deterministic OpenCV + Tesseract pipeline into a ``DrawingBlueprint``."""
    cfg = config or VectorizationConfig()
    paths = [Path(p) for p in image_paths]
    pipe = SketchIngestPipeline()
    views: list[BlueprintView] = []
    warnings: list[str] = []
    drawn_aspects: dict[str, float] = {}
    part_thickness_mm: float | None = None
    thickness_provenance = "inferred"

    for idx, src in enumerate(paths, start=1):
        res = pipe.run(src, config=cfg)
        warnings.extend(res.warnings)
        view_id = f"view_{idx}"
        if view_role_hints and idx - 1 < len(view_role_hints):
            role = view_role_hints[idx - 1]
        elif len(paths) > 1:
            role = ("top", "front", "right", "left")[min(idx - 1, 3)]
        else:
            role = "single_2_5d"

        pts = [(p[0], p[1]) for ln in res.lines for p in (ln.start_mm, ln.end_mm)]
        if pts:
            x0 = min(p[0] for p in pts)
            y0 = min(p[1] for p in pts)
            x1 = max(p[0] for p in pts)
            y1 = max(p[1] for p in pts)
            raw_w = max(x1 - x0, 1e-3)
            raw_h = max(y1 - y0, 1e-3)
        elif res.circles:
            x0 = min(c.center_mm[0] - c.radius_mm for c in res.circles)
            y0 = min(c.center_mm[1] - c.radius_mm for c in res.circles)
            x1 = max(c.center_mm[0] + c.radius_mm for c in res.circles)
            y1 = max(c.center_mm[1] + c.radius_mm for c in res.circles)
            raw_w = max(x1 - x0, 1e-3)
            raw_h = max(y1 - y0, 1e-3)
        else:
            x0, y0 = 0.0, 0.0
            raw_w, raw_h = 0.0, 0.0

        drawn_ar = (raw_w / raw_h) if raw_h > 1e-6 else 1.0
        drawn_aspects[view_id] = drawn_ar

        callout_by_id = {c.id: c for c in res.callouts}
        bound_ids = {b.callout_id for b in res.bindings}

        # Extract linear width / height from authoritative bindings
        w_callout = next(
            (callout_by_id[b.callout_id] for b in res.bindings if b.kind == "horizontal_distance" and b.callout_id in callout_by_id),
            None,
        )
        h_callout = next(
            (callout_by_id[b.callout_id] for b in res.bindings if b.kind == "vertical_distance" and b.callout_id in callout_by_id),
            None,
        )
        w_mm = Length.from_value(w_callout.value, w_callout.unit).mm if (w_callout and not w_callout.check_value) else raw_w
        h_mm = Length.from_value(h_callout.value, h_callout.unit).mm if (h_callout and not h_callout.check_value) else raw_h

        sx = (w_mm / raw_w) if raw_w > 1e-6 else 1.0
        sy = (h_mm / raw_h) if raw_h > 1e-6 else 1.0

        # Capture unbound plain numeric note as a candidate 2.5D part thickness
        for c in res.callouts:
            if c.id not in bound_ids and c.prefix == "" and not c.check_value and part_thickness_mm is None:
                part_thickness_mm = Length.from_value(c.value, c.unit).mm
                thickness_provenance = "written"

        features: list[BlueprintFeature] = []
        dimensions: list[BlueprintDimension] = []
        circ_to_feat: dict[str, str] = {}
        r_scale = math.sqrt(max(sx * sy, 1e-6))

        for fi, cr in enumerate(res.circles, start=1):
            fid = f"hole_{fi}"
            circ_to_feat[cr.id] = fid
            dia_bind = next(
                (b for b in res.bindings if b.target_primitive_id == cr.id and b.kind == "diameter"),
                None,
            )
            dia_c = callout_by_id.get(dia_bind.callout_id) if dia_bind else None
            dia_mm = (
                Length.from_value(dia_c.value, dia_c.unit).mm
                if (dia_c is not None and not dia_c.check_value)
                else 2.0 * cr.radius_mm * r_scale
            )
            features.append(
                BlueprintFeature(
                    id=fid,
                    kind="hole",
                    center_mm=((cr.center_mm[0] - x0) * sx, (cr.center_mm[1] - y0) * sy),
                    diameter_mm=dia_mm,
                )
            )
            if dia_c is not None:
                dimensions.append(
                    BlueprintDimension(
                        id=dia_c.id,
                        view_id=view_id,
                        kind="diameter",
                        value=dia_c.value,
                        unit=dia_c.unit,
                        target_ids=[fid],
                        raw_text=dia_c.raw_text,
                        provenance="written" if dia_c.bbox_px[2] > 0 else "propagated",
                        confidence=dia_c.confidence,
                        needs_review=dia_c.needs_review,
                        check_value=dia_c.check_value,
                        suggested_value=dia_c.suggested_value,
                        bbox_px=dia_c.bbox_px,
                        note=dia_c.note,
                    )
                )

        if w_callout is not None:
            dimensions.append(
                BlueprintDimension(
                    id=w_callout.id,
                    view_id=view_id,
                    kind="width",
                    value=w_callout.value,
                    unit=w_callout.unit,
                    target_ids=["profile"],
                    raw_text=w_callout.raw_text,
                    provenance="written",
                    confidence=w_callout.confidence,
                    needs_review=w_callout.needs_review,
                    check_value=w_callout.check_value,
                    suggested_value=w_callout.suggested_value,
                    bbox_px=w_callout.bbox_px,
                    note=w_callout.note,
                )
            )
        if h_callout is not None:
            dimensions.append(
                BlueprintDimension(
                    id=h_callout.id,
                    view_id=view_id,
                    kind="height",
                    value=h_callout.value,
                    unit=h_callout.unit,
                    target_ids=["profile"],
                    raw_text=h_callout.raw_text,
                    provenance="written",
                    confidence=h_callout.confidence,
                    needs_review=h_callout.needs_review,
                    check_value=h_callout.check_value,
                    suggested_value=h_callout.suggested_value,
                    bbox_px=h_callout.bbox_px,
                    note=h_callout.note,
                )
            )

        views.append(
            BlueprintView(
                id=view_id,
                role=role,
                profile=BlueprintProfile(
                    shape="rectangle",
                    width_mm=w_mm,
                    height_mm=h_mm,
                    vertices_mm=rect_vertices_mm(w_mm, h_mm),
                ),
                features=features,
                dimensions=dimensions,
                source_image_path=str(src),
                source_bbox_px=(0, 0, res.image_width_px, res.image_height_px),
            )
        )

    bp_name = name or (paths[0].stem.replace("_", " ").title() if paths else "Untitled Drawing")
    bp = DrawingBlueprint(
        name=bp_name,
        drawing_mode="multi_view" if len(views) > 1 else "single_2_5d",
        default_unit=cfg.default_unit,
        ingest_engine="non_ai_fallback",
        part_thickness_mm=part_thickness_mm,
        thickness_provenance=thickness_provenance,
        views=views,
        warnings=warnings,
    )
    if len(bp.views) > 1:
        bp = reconcile_multiview_dimensions(bp)
    bp.conflicts.extend(verify_blueprint_geometry(bp, drawn_aspect_ratios=drawn_aspects))
    return bp


class DrawingIngestHarness:
    """High-level entry point routing between the managed local VLM harness and non-AI fallback."""

    def __init__(
        self,
        *,
        settings_manager: LocalAiSettingsManager | None = None,
        vlm_client: LocalVlmClient | None = None,
    ) -> None:
        self._settings = settings_manager or LocalAiSettingsManager()
        self._injected_client = vlm_client

    def _run_with_client(
        self,
        paths: list[Path],
        client: LocalVlmClient,
        *,
        name: str,
        view_role_hints: Sequence[str] | None,
        default_unit: Unit,
        auto_orient: bool = True,
    ) -> DrawingBlueprint:
        raw_payloads: list[tuple[dict[str, object], PreparedHarnessImage]] = []
        for idx, path in enumerate(paths):
            prepared = prepare_harness_image(path, auto_orient=auto_orient)
            hint = view_role_hints[idx] if (view_role_hints and idx < len(view_role_hints)) else None
            raw = extract_raw_with_vlm(prepared, client, view_role_hint=hint)
            raw = verify_low_confidence_crops(raw, prepared, client)
            raw_payloads.append((raw, prepared))
        return assemble_blueprint_from_vlm(raw_payloads, name=name, default_unit=default_unit)

    def ingest(
        self,
        images: str | Path | Sequence[str | Path],
        *,
        name: str | None = None,
        view_role_hints: Sequence[str] | None = None,
        force_mode: str | None = None,
        fallback_if_not_setup: bool = False,
        config: VectorizationConfig | None = None,
    ) -> DrawingBlueprint:
        """Ingest one photo (2.5D or multi-view sheet) or multiple view photos into a ``DrawingBlueprint``."""
        paths = [Path(images)] if isinstance(images, (str, Path)) else [Path(p) for p in images]
        if not paths:
            raise ValueError("At least one sketch image path is required.")
        cfg = config or VectorizationConfig()
        bp_name = name or paths[0].stem.replace("_", " ").title()

        if self._injected_client is not None and force_mode != "non_ai_fallback":
            return self._run_with_client(
                paths,
                self._injected_client,
                name=bp_name,
                view_role_hints=view_role_hints,
                default_unit=cfg.default_unit,
            )

        if force_mode is not None:
            mode, reason = force_mode, f"Forced mode: {force_mode}"
        else:
            mode, reason = self._settings.resolve_effective_ingest_mode()

        if mode == "non_ai_fallback":
            return ingest_to_blueprint_non_ai(paths, name=bp_name, view_role_hints=view_role_hints, config=cfg)

        if mode == "setup_required":
            if fallback_if_not_setup:
                bp = ingest_to_blueprint_non_ai(paths, name=bp_name, view_role_hints=view_role_hints, config=cfg)
                bp.warnings.append(reason)
                return bp
            raise LocalAiSetupRequiredError(reason)

        if mode != "local_ai":
            raise ValueError(f"Unsupported drawing ingest mode: {mode!r}")

        prefs = self._settings.load()
        tier_id = prefs.selected_tier_id
        engine_id: str | None = prefs.selected_engine_id or None
        hw = detect_hardware_profile()
        tier, rec_engine, _ = recommend_model_tier(hw)
        if not tier_id:
            tier_id = tier.id
        if engine_id is None:
            engine_id = rec_engine.id
        installed = get_installed_paths(tier_id, engine_id=engine_id, data_dir=self._settings.effective_data_dir())
        if installed is None:
            if fallback_if_not_setup:
                bp = ingest_to_blueprint_non_ai(paths, name=bp_name, view_role_hints=view_role_hints, config=cfg)
                bp.warnings.append(f"Local AI runtime/model files not found for {tier_id}; used fallback.")
                return bp
            raise LocalAiSetupRequiredError(f"Local AI runtime/model files not found for {tier_id}.")

        srv_bin, model_path, mmproj_path = installed
        server_cfg = LlamaServerConfig(
            server_binary=srv_bin,
            model_path=model_path,
            mmproj_path=mmproj_path,
            n_gpu_layers=-1 if hw.has_dedicated_gpu else 0,
            threads=max(1, hw.cpu_logical_cores // 2) if not hw.has_dedicated_gpu else None,
        )
        with LlamaServerManager(server_cfg) as mgr:
            client = LocalVlmClient(mgr.base_url)
            return self._run_with_client(
                paths,
                client,
                name=bp_name,
                view_role_hints=view_role_hints,
                default_unit=cfg.default_unit,
            )

"""4-stage deterministic + local-VLM drawing ingest harness and non-AI fallback adapter.

Pipeline:
1. Stage 1 (``prepare_harness_image``): deterministic orientation normalization (90° vertical ruled
   notebook pages), illumination & ruled-line cleanup, multi-view segmentation, Set-of-Mark anchor
   overlay (``V#`` views, ``F#`` candidate holes/features, ``L#`` label crops), and 2x padded crops.
2. Stage 2 (``extract_raw_with_vlm`` + ``verify_low_confidence_crops``): each view is read by
   ``sketch_reader`` (two short schema-constrained questions over ``127.0.0.1`` loopback, hole positions from the
   ink itself), plus a zoomed-crop re-read on low-confidence digits.
3. Stage 3 (``assemble_blueprint_from_vlm``): converts normalized 0..1000 VLM coordinates into a
   millimeter ``DrawingBlueprint``, propagates group hole diameters, reconciles multi-view axes, and
   runs deterministic geometry verification.
4. Stage 4 (``ingest_to_blueprint_non_ai`` + ``DrawingIngestHarness``): wraps the legacy OpenCV +
   Tesseract pipeline as the rudimentary fallback and routes according to ``LocalAiSettingsManager``.

Zero Qt, VTK, OCP, or Python ML dependencies.
"""

from __future__ import annotations

import copy
import logging
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from cad_core.units import Length, Unit
from sketch_ingest.bar_reader import Bar, find_bars, read_bar
from sketch_ingest.blueprint import (
    ESTIMATED_NOTE,
    STEPS_FROM_DRAWING_NOTE,
    SHORT_EDGE,
    BlueprintDimension,
    BlueprintFeature,
    BlueprintProfile,
    BlueprintSection,
    BlueprintView,
    DrawingBlueprint,
    mitered_board_vertices_mm,
    rect_vertices_mm,
    reconcile_multiview_dimensions,
    verify_blueprint_geometry,
)
from sketch_ingest.contracts import DimensionCallout, VectorizationConfig
from sketch_ingest.corner_reader import CornerTop, find_corner_top, read_corner_top
from sketch_ingest.image_files import read_image
from sketch_ingest.local_ai import (
    LlamaServerConfig,
    LlamaServerManager,
    LocalAiRuntimeError,
    LocalAiSettingsManager,
    LocalVlmClient,
    detect_hardware_profile,
    get_engine_entry,
    get_installed_paths,
    recommend_model_tier,
)
from sketch_ingest.panel_reader import (
    SEEN_AT_AN_ANGLE,
    Panel,
    find_panels,
    is_drawn_at_an_angle,
    read_drawing_at_an_angle,
    read_panels,
)
from sketch_ingest.pipeline import SketchIngestPipeline
from sketch_ingest.sketch_reader import (
    Steps,
    find_loops,
    find_outlines,
    fit_steps,
    read_view,
    says_thickness,
    shape_problem,
    trace_steps,
)
from sketch_ingest.solid_reader import read_solid
from sketch_ingest.preprocess import (
    _separate_structural_and_text,
    detect_ruled_orientation_deg,
    extract_sheet_ink,
    rotate_image_cw,
    segment_candidate_views,
)


# One model reply. Without a GPU, reading the two photo images alone takes over five minutes on a 4-core CPU
# (measured with Qwen3-VL 4B), so the CPU limit is generous; the user can cancel at any time.
REPLY_TIMEOUT_GPU_S = 600.0
REPLY_TIMEOUT_CPU_S = 3600.0
# Photos of one part that are shown together for the question what it is
MAX_NAMING_PHOTOS = 4
_LOG = logging.getLogger("cad3dprint.vlm_harness")


class LocalAiSetupRequiredError(RuntimeError):
    """Raised when Local AI is enabled in settings, not yet downloaded, and fallback is disabled."""


class IngestCancelledError(RuntimeError):
    """Raised by ``DrawingIngestHarness.ingest`` after ``request_cancel()``."""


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
    page_bgr: np.ndarray | None = None  # the whole photo, turned like ``oriented_bgr`` but not cut


# ---------------------------------------------------------------------------
# Stage 2 JSON Schemas & Prompts
# ---------------------------------------------------------------------------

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


def _drawing_region(
    view_boxes: Sequence[tuple[int, int, int, int]], ink: np.ndarray
) -> tuple[int, int, int, int]:
    """The part of the photo that holds the drawing and its labels, without empty paper or the table at the edge."""
    h, w = ink.shape[:2]
    kept = []
    for x, y, bw, bh in view_boxes:
        on_border = x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2
        if on_border and ((bw > 0.8 * w and bh < 0.1 * h) or (bh > 0.8 * h and bw < 0.1 * w)):
            continue
        kept.append((x, y, bw, bh))
    if not kept:
        return (0, 0, w, h)
    x0, y0 = min(b[0] for b in kept), min(b[1] for b in kept)
    x1, y1 = max(b[0] + b[2] for b in kept), max(b[1] + b[3] for b in kept)

    # Handwriting beside the drawing belongs to it: a label written a little away from the outline must stay in.
    # Letters are about as tall as wide; long thin marks are ruled lines or the edge of a shadow.
    reach = 0.2 * max(x1 - x0, y1 - y0)
    speck = 0.008 * max(w, h)
    near = []
    for x, y, bw, bh, _area in cv2.connectedComponentsWithStats(ink)[2][1:]:
        if min(bw, bh) < speck or max(bw, bh) > min(reach, 5 * min(bw, bh)) or x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            continue
        if x + bw > x0 - reach and x < x1 + reach and y + bh > y0 - reach and y < y1 + reach:
            near.append((x, y, x + bw, y + bh))
    pad = int(round(0.03 * max(w, h)))
    x0 = max(0, int(min([x0, *(b[0] for b in near)])) - pad)
    y0 = max(0, int(min([y0, *(b[1] for b in near)])) - pad)
    x1 = min(w, int(max([x1, *(b[2] for b in near)])) + pad)
    y1 = min(h, int(max([y1, *(b[3] for b in near)])) + pad)
    return (x0, y0, x1 - x0, y1 - y0)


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


def _fit_side(bgr: np.ndarray, max_side_px: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    if max_side_px <= 0 or max(h, w) <= max_side_px:
        return bgr
    scale = float(max_side_px) / float(max(h, w))
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)


def prepare_harness_image(
    image: Path | str | np.ndarray,
    *,
    auto_orient: bool = True,
    auto_crop: bool = True,
    max_side_px: int = 1600,
) -> PreparedHarnessImage:
    """Run Stage 1 deterministic preprocessing, anchor discovery, label crops, and overlay rendering."""
    source_path = ""
    if isinstance(image, (str, Path)):
        source_path = str(image)
        bgr = read_image(source_path)
        if bgr is None:
            raise ValueError(f"Failed to read sketch image: {source_path}")
    else:
        arr = np.asarray(image)
        bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR) if arr.ndim == 2 else arr.copy()

    full = bgr
    bgr = _fit_side(full, max_side_px)

    rotation_deg = 0
    if auto_orient and detect_ruled_orientation_deg(bgr) == 90:
        full = rotate_image_cw(full, 90)
        bgr = rotate_image_cw(bgr, 90)
        rotation_deg = 90
    page = bgr

    if auto_crop:
        # A small drawing on a big sheet: cut it out of the full-size photo, so handwriting keeps its detail
        h, w = bgr.shape[:2]
        _, ink, _ = extract_sheet_ink(bgr)
        rx, ry, rw, rh = _drawing_region(segment_candidate_views(ink), ink)
        if rw * rh < 0.8 * w * h:
            k = full.shape[1] / float(w)
            cut = full[int(ry * k) : int((ry + rh) * k), int(rx * k) : int((rx + rw) * k)]
            bgr = _fit_side(cut, max_side_px)

    clean_gray, binary_ink, is_lined = extract_sheet_ink(bgr)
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

    loops = [box for out in find_outlines(binary_ink) for box in find_loops(binary_ink, out.box, out)]
    for i, (fx, fy, fw, fh) in enumerate(loops[:24], start=1):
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
        page_bgr=page,
    )


# ---------------------------------------------------------------------------
# Stage 2: VLM Extraction & Low-Confidence Crop Verification
# ---------------------------------------------------------------------------


def _view_regions(prepared: PreparedHarnessImage) -> list[tuple[int, int, int, int]]:
    """One ``(x, y, w, h)`` region per drawn view, each with the labels around it, in reading order."""
    h, w = prepared.oriented_bgr.shape[:2]
    return _split_regions([out.box for out in find_outlines(prepared.binary_ink)], w, h)


def _split_regions(boxes: Sequence[tuple[int, int, int, int]], w: int, h: int) -> list[tuple[int, int, int, int]]:
    if len(boxes) < 2:
        return [(0, 0, w, h)]
    regions: list[tuple[int, int, int, int]] = []
    for box in boxes:
        x, y, bw, bh = box
        x0, y0, x1, y1 = 0.0, 0.0, float(w), float(h)
        for other in boxes:
            if other is box:
                continue
            ox, oy, ow, oh = other
            gap_x, gap_y = max(ox - (x + bw), x - (ox + ow)), max(oy - (y + bh), y - (oy + oh))
            # Split the space between two views in the middle, along the direction that separates them more
            if gap_x >= gap_y:
                if ox > x:
                    x1 = min(x1, 0.5 * (x + bw + ox))
                else:
                    x0 = max(x0, 0.5 * (ox + ow + x))
            elif oy > y:
                y1 = min(y1, 0.5 * (y + bh + oy))
            else:
                y0 = max(y0, 0.5 * (oy + oh + y))
        reach = 0.6 * max(bw, bh)
        x0, y0 = max(x0, x - reach), max(y0, y - reach)
        x1, y1 = min(x1, x + bw + reach), min(y1, y + bh + reach)
        regions.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][1] + 0.5 * boxes[i][3])
    rows: list[list[int]] = []
    for i in order:
        cy = boxes[i][1] + 0.5 * boxes[i][3]
        if rows and cy < boxes[rows[-1][0]][1] + boxes[rows[-1][0]][3]:
            rows[-1].append(i)
        else:
            rows.append([i])
    return [regions[i] for row in rows for i in sorted(row, key=lambda k: boxes[k][0])]


def _sheet_bars(prepared: PreparedHarnessImage) -> list[Bar]:
    """The long parts on the sheet, top to bottom; empty when the sheet shows anything else."""
    ink = prepared.binary_ink
    bars = find_bars(ink)
    longest = max((bar.length_px for bar in bars), default=0.0)
    bars = [bar for bar in bars if bar.length_px >= 0.4 * longest]  # a short one is a side of some other drawing
    if not any(len(bar.ticks) > 2 for bar in bars):
        return []
    for bar in bars:
        height = bar.height_px
        left, length = bar.corners[0][0], bar.corners[1][0] - bar.corners[0][0]
        for lx, _y, lw, lh in find_loops(ink, bar.box):
            at = (lx + 0.5 * lw - left) / length
            box = next((b - a for a, b in zip(bar.ticks, bar.ticks[1:]) if a <= at <= b), 0.0) * length
            if box < 1.5 * height:
                continue  # inside a notch box: a scribble, not a hole
            if 0.8 < lw / max(lh, 1) < 1.25 and 0.25 * height < lh < 0.8 * height:
                return []  # a plate with round holes: the hole reader handles it
    if any(max(out.box[2:]) > longest for out in find_outlines(ink) if not _on_a_bar(out.box, bars)):
        return []
    return sorted(bars, key=lambda b: b.box[1])


def _on_a_bar(box: tuple[int, int, int, int], bars: Sequence[Bar]) -> bool:
    cx, cy = box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]
    return any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in (bar.box for bar in bars))


def _bar_bands(ink: np.ndarray, bars: Sequence[Bar]) -> list[tuple[int, int]]:
    """``(top, bottom)`` rows of the picture for each bar with its labels, cut where the least pencil is."""
    rows = np.count_nonzero(ink, axis=1).astype(np.float64)
    reach = [0.2 * bar.length_px for bar in bars]
    cuts = [max(0, int(bars[0].box[1] - reach[0]))]
    for above, below in zip(bars, bars[1:]):
        a, b = above.box[1] + above.box[3], below.box[1]
        lo, hi = int(a + 0.2 * (b - a)), int(b - 0.2 * (b - a))
        if hi <= lo:
            cuts.append(int(0.5 * (a + b)))
            continue
        # The emptiest place, and of several the one closest to the middle
        quiet = np.convolve(rows, np.ones(5), mode="same")[lo:hi]
        cuts.append(lo + int(np.argmin(quiet + 0.01 * np.abs(np.arange(hi - lo) - 0.5 * (hi - lo)))))
    # Below the last bar another drawing can follow: end at the last empty row within reach
    end = bars[-1].box[1] + bars[-1].box[3]
    below = rows[int(end + 0.5 * reach[-1]) : int(end + reach[-1])]
    cuts.append(int(end + 0.5 * reach[-1]) + (len(below) - int(np.argmin(below[::-1])) if len(below) else 0))
    return list(zip(cuts, cuts[1:]))


def _read_bars(
    prepared: PreparedHarnessImage, client: LocalVlmClient, bars: Sequence[Bar], default_unit: Unit
) -> dict[str, object]:
    h = prepared.oriented_bgr.shape[0]
    others = [out for out in find_outlines(prepared.binary_ink) if not _on_a_bar(out.box, bars)]
    others += [bar for bar in find_bars(prepared.binary_ink) if not _on_a_bar(bar.box, bars)]  # type: ignore[misc]
    views: list[dict[str, object]] = []
    lengths: list[float] = []  # mm, of the bars read so far
    for bar, (y0, y1) in zip(bars, _bar_bands(prepared.binary_ink, bars)):
        here = Bar(tuple((x, y - y0) for x, y in bar.corners), bar.ticks, bar.scribbled)
        view = read_bar(
            prepared.oriented_bgr[y0:y1], here, client, default_unit=default_unit, lengths_nearby=lengths
        )
        width: dict[str, object] = view["width"]  # type: ignore[assignment]
        if width["value"] is not None and not width.get("estimated"):
            lengths.append(float(width["value"]) * (25.4 if width["unit"] == Unit.INCH.value else 1.0))  # type: ignore[arg-type]
        x_from, y_from, x_to, y_to = view["bbox_norm"]  # type: ignore[misc]
        k = (y1 - y0) / h
        view["bbox_norm"] = [x_from, 1000.0 * y0 / h + y_from * k, x_to, 1000.0 * y0 / h + y_to * k]
        if others:
            view["warnings"].append("There is more drawn on this sheet. Only the long notched parts were read.")  # type: ignore[attr-defined]
        views.append(view)
    return {
        "drawing_mode": "single_2_5d",
        "separate_parts": True,
        "part_thickness": {"value": None, "unit": "mm", "raw_text": "", "confidence": 0.0, "anchor_label": ""},
        "views": views,
        "warnings": [],
    }


def _read_corner_top(
    prepared: PreparedHarnessImage, client: LocalVlmClient, top: CornerTop, default_unit: Unit
) -> dict[str, object] | None:
    boards = read_corner_top(prepared.oriented_bgr, prepared.binary_ink, top, client, default_unit=default_unit)
    if not boards:
        return None
    return {
        "drawing_mode": "single_2_5d",
        "separate_parts": True,
        "part_thickness": {"value": None, "unit": "mm", "raw_text": "", "confidence": 0.0, "anchor_label": ""},
        "views": boards,
        "warnings": [],
    }


def _sheet_panels(prepared: PreparedHarnessImage) -> list[Panel]:
    """Frames and boards side by side; empty when the sheet shows round holes, which the hole reader handles."""
    panels = find_panels(prepared.binary_ink)
    for panel in panels:
        for i in panel.openings or range(len(panel.areas)):
            box = panel.areas[i]
            if any(0.8 < w / max(h, 1) < 1.25 and w >= 0.2 * min(box[2:]) for _x, _y, w, h in find_loops(prepared.binary_ink, box)):
                return []
    return panels


def _seen_at_an_angle(binary_ink: np.ndarray) -> bool:
    """``is_drawn_at_an_angle``, but a circle, which runs in every direction, is judged by the lines around it."""
    outlines = find_outlines(binary_ink)
    if not outlines or not outlines[0].is_round:
        return is_drawn_at_an_angle(binary_ink)
    around = (np.asarray(binary_ink) > 0).astype(np.uint8) * 255
    contour = outlines[0].contour.reshape(-1, 1, 2)
    cv2.drawContours(around, [contour], -1, 0, cv2.FILLED)
    cv2.drawContours(around, [contour], -1, 0, max(3, round(0.06 * max(outlines[0].box[2:]))))
    return is_drawn_at_an_angle(around)


def _lies_in(box: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
    """The rails of a frame look like long parts of their own, but they lie in the frame."""
    cx, cy = box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]
    x, y, w, h = outer
    return x <= cx <= x + w and y <= cy <= y + h


def _as_parts(views: list[dict[str, object]]) -> dict[str, object]:
    return {
        "drawing_mode": "single_2_5d",
        "separate_parts": True,
        "part_thickness": {"value": None, "unit": "mm", "raw_text": "", "confidence": 0.0, "anchor_label": ""},
        "views": views,
        "warnings": [],
    }


def _sheet_roles(count: int) -> list[str]:
    """Usual places of the views on a sheet: Top above Front, Right beside Front."""
    return ["top", "front", "right", "left"][:count] if count > 1 else ["single_2_5d"]


def _place_lone_sizes(views: Sequence[dict[str, object]], w: int, h: int) -> list[str]:
    """Views on one sheet share a scale, so it tells if the only size written on a view is its width or its height."""

    def drawn(view: dict[str, object], key: str) -> float:
        x0, y0, x1, y1 = (float(v) for v in view["bbox_norm"])  # type: ignore[attr-defined]
        return (x1 - x0) * w / 1000.0 if key == "width" else (y1 - y0) * h / 1000.0

    def written_mm(view: dict[str, object], key: str) -> float:
        meas: dict[str, object] = view[key]  # type: ignore[assignment]
        return float(meas.get("value") or 0.0) * (25.4 if meas.get("unit") == "in" else 1.0)  # type: ignore[arg-type]

    full = next((v for v in views if written_mm(v, "width") > 0.0 and written_mm(v, "height") > 0.0), None)
    if full is None:
        return []
    scale = math.sqrt(
        drawn(full, "width") / written_mm(full, "width") * drawn(full, "height") / written_mm(full, "height")
    )
    notes: list[str] = []
    for view in views:
        known = [key for key in ("width", "height") if written_mm(view, key) > 0.0]
        if len(known) != 1:
            continue
        key, other = known[0], "height" if known[0] == "width" else "width"
        size = written_mm(view, key)
        off_key, off_other = (abs(math.log(max(drawn(view, k), 1.0) / size / scale)) for k in (key, other))
        if off_key > off_other + math.log(1.5):
            view[key], view[other] = view[other], view[key]
            notes.append(f"{size:g} mm was taken as the {other} of the {view['role']} view, because it is drawn that size.")
    return notes


def extract_raw_with_vlm(
    prepared: PreparedHarnessImage,
    client: LocalVlmClient,
    *,
    view_role_hint: str | None = None,
    default_unit: Unit = Unit.MM,
    page_unit: str = "",
) -> dict[str, object]:
    """Run Stage 2: read every view of the sheet (see ``sketch_reader``) into one normalized payload."""
    h, w = prepared.oriented_bgr.shape[:2]
    top = find_corner_top(prepared.binary_ink)
    if top is not None:
        boards = _read_corner_top(prepared, client, top, default_unit)
        if boards is not None:
            return boards
    bars = _sheet_bars(prepared)
    panels = _sheet_panels(prepared)
    if bars and not all(any(_lies_in(bar.box, panel.box) for panel in panels) for bar in bars):
        return _read_bars(prepared, client, bars, default_unit)
    if panels:
        return _as_parts(read_panels(prepared.oriented_bgr, prepared.binary_ink, panels, client, default_unit=default_unit))
    if _seen_at_an_angle(prepared.binary_ink):
        return _as_parts(
            [read_drawing_at_an_angle(prepared.oriented_bgr, prepared.binary_ink, client, default_unit=default_unit)]
        )
    regions = _view_regions(prepared)
    roles = [view_role_hint] if (view_role_hint and len(regions) == 1) else _sheet_roles(len(regions))
    views: list[dict[str, object]] = []
    warnings: list[str] = []
    thickness: dict[str, object] | None = None
    for role, (rx, ry, rw, rh) in zip(roles, regions):
        view, thick, notes = read_view(
            prepared.oriented_bgr[ry : ry + rh, rx : rx + rw],
            prepared.binary_ink[ry : ry + rh, rx : rx + rw],
            client,
            role=role,
            default_unit=default_unit,
            page_unit=page_unit,
        )

        def to_sheet(pt: Sequence[float], region: tuple[int, int, int, int] = (rx, ry, rw, rh)) -> list[float]:
            return [(region[0] + float(pt[0]) * region[2] / 1000.0) * 1000.0 / w,
                    (region[1] + float(pt[1]) * region[3] / 1000.0) * 1000.0 / h]

        bx = view["bbox_norm"]
        view["bbox_norm"] = [*to_sheet(bx[:2]), *to_sheet(bx[2:])]  # type: ignore[index]
        for feat in view["features"]:  # type: ignore[attr-defined]
            feat["center_norm"] = to_sheet(feat["center_norm"])
        if "outline_points_norm" in view:
            view["outline_points_norm"] = [to_sheet(pt) for pt in view["outline_points_norm"]]  # type: ignore[attr-defined]
        views.append(view)
        if thickness is None and thick.get("value") is not None:
            thickness = thick
        prefix = f"{role.title()} view: " if len(regions) > 1 else ""
        warnings.extend(prefix + note for note in notes)
    if len(regions) > 1:
        warnings.extend(_place_lone_sizes(views, w, h))
        warnings.append("The views were taken as " + ", ".join(roles) + " from their places on the sheet.")
    return {
        "drawing_mode": "multi_view" if len(views) > 1 else "single_2_5d",
        "part_thickness": thickness or {"value": None, "unit": "mm", "raw_text": "", "confidence": 0.0, "anchor_label": ""},
        "views": views,
        "warnings": warnings,
    }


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
    if val is None or conf >= confidence_threshold or meas.get("estimated"):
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


def _unwritten(size_mm: float, unit: Unit) -> dict[str, object]:
    value = round(Length.from_mm(size_mm).to(unit), 4)
    return {
        "value": value, "unit": unit.value, "raw_text": f"{value:g} {unit.value}", "confidence": 0.0, "anchor_label": "",
        "estimated": True,
    }  # fmt: skip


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
    if meas.get("estimated"):
        note = f"{ESTIMATED_NOTE}{'circle' if kind == 'diameter' else 'proportions'}"
    elif meas.get("computed"):
        note = "Worked out from the other sizes" if kind != "width" else "Added up from the sizes along the part"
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
        check_value=bool(meas.get("check", False)),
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
    if len(raw_payloads) == 1 and raw_payloads[0][0].get("separate_parts"):
        payload, prepared = raw_payloads[0]
        sheet_views = list(payload.get("views", []))  # type: ignore[call-overload]
        if len(sheet_views) > 1:
            parts = [
                assemble_blueprint_from_vlm([({**payload, "views": [v]}, prepared)], name=f"{name} part {i}", default_unit=default_unit)
                for i, v in enumerate(sheet_views, start=1)
            ]
            parts[0].other_parts = parts[1:]
            return parts[0]

    views: list[BlueprintView] = []
    quantity = 1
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
            drawn_ar = float(raw_view.get("drawn_aspect") or bw_px / bh_px)  # the box of a board can stand upright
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

            # A size that is not written is shown as an estimate that asks for the real one, never silently
            w_meas = w_meas if _meas_value_mm(w_meas, default_unit) else _unwritten(w_mm, default_unit)
            if h_meas is None or not _meas_value_mm(h_meas, default_unit):
                h_meas = h_meas if raw_view.get("sections") else _unwritten(h_mm, default_unit)

            shape = str(raw_view.get("profile_shape", "rectangle"))
            outline_norm = raw_view.get("outline_points_norm")
            if isinstance(outline_norm, list) and len(outline_norm) >= 3:
                verts = [
                    _norm_to_view_mm(pt, (bx0, by0, bx1, by1), w_mm, h_mm)
                    for pt in outline_norm
                    if isinstance(pt, (list, tuple)) and len(pt) == 2
                ]
            elif shape == "mitered_board":
                verts = mitered_board_vertices_mm(w_mm, h_mm)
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
                        provenance="inferred" if w_meas.get("computed") or w_meas.get("estimated") else "written",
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
                        provenance="inferred" if h_meas.get("computed") or h_meas.get("estimated") else "written",
                    )
                )
            short_meas = raw_view.get("short_edge")
            if isinstance(short_meas, dict):
                d_counter += 1
                dimensions.append(
                    _make_dimension(
                        f"{view_id}_dim_{d_counter}",
                        view_id,
                        "length",
                        short_meas,
                        [SHORT_EDGE],
                        default_unit,
                        prepared,
                        provenance="inferred" if short_meas.get("computed") or short_meas.get("estimated") else "written",
                    )
                )

            for inner in list(raw_view.get("inner_sizes", [])):
                d_counter += 1
                size = inner["size"]
                dimensions.append(
                    _make_dimension(
                        f"{view_id}_dim_{d_counter}",
                        view_id,
                        "length",
                        size,
                        [str(inner["target"])],
                        default_unit,
                        prepared,
                        provenance="inferred" if size.get("computed") or size.get("estimated") else "written",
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
                            provenance="inferred" if diam_meas.get("estimated") else "written",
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

            sections = [
                BlueprintSection(float(s["start_mm"]), float(s["end_mm"]), bool(s["notched"]))
                for s in list(raw_view.get("sections", []))
            ]
            quantity = max(quantity, int(raw_view.get("quantity", 1)))
            warnings.extend(str(n) for n in raw_view.get("warnings", []) if str(n) not in warnings)
            if sections:
                bar_unit = _meas_unit(w_meas, default_unit) if w_meas is not None else default_unit
                if h_meas is None or h_meas.get("value") is None:
                    d_counter += 1
                    dimensions.append(
                        BlueprintDimension(
                            id=f"{view_id}_dim_{d_counter}",
                            view_id=view_id,
                            kind="height",
                            value=round(Length.from_mm(h_mm).to(bar_unit), 4),
                            unit=bar_unit,
                            target_ids=["profile"],
                            provenance="inferred",
                            needs_review=True,
                            note="Not written on the sketch: estimated from its proportions",
                        )
                    )
                for i, (section, raw) in enumerate(zip(sections, raw_view["sections"]), start=1):
                    d_counter += 1
                    source = str(raw["provenance"])
                    value = round(Length.from_mm(section.size_mm).to(bar_unit), 4)
                    dimensions.append(
                        BlueprintDimension(
                            id=f"{view_id}_dim_{d_counter}",
                            view_id=view_id,
                            kind="section",
                            value=value,
                            unit=bar_unit,
                            target_ids=[f"{'notch' if section.notched else 'plain'}, {i} from left"],
                            raw_text=f"{value:g} {bar_unit.value}",
                            provenance="written" if source == "written" else "inferred",
                            confidence={"inferred": 0.5, "assumed": 0.7}.get(source, 0.95),
                            needs_review=source in ("inferred", "assumed"),
                            check_value=not raw_view.get("sections_add_up", True),
                            note={
                                "computed": "Worked out from the other sizes",
                                "assumed": "Not written on the sketch: taken as wide as a similar box",
                                "inferred": "Estimated from the drawing",
                            }.get(source, ""),
                        )
                    )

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
                    sections=sections,
                    not_understood=str(raw_view.get("not_understood", "")),
                )
            )

    if any(v.is_long_part for v in views) and all(d.unit == Unit.INCH for v in views for d in v.dimensions):
        default_unit = Unit.INCH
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
        quantity=quantity,
    )
    if len(bp.views) > 1:
        bp = reconcile_multiview_dimensions(bp)
    bp.conflicts.extend(verify_blueprint_geometry(bp, drawn_aspect_ratios=drawn_aspect_ratios))
    return bp


# ---------------------------------------------------------------------------
# Stage 4: Rudimentary Non-AI Fallback Adapter & Harness Orchestrator
# ---------------------------------------------------------------------------


def _drawn_shape_problem(prepared: PreparedHarnessImage) -> str:
    """Why the reader without AI cannot know the drawn shape; it takes everything else for a flat part."""
    outlines = find_outlines(prepared.binary_ink)
    outline = outlines[0] if outlines else None
    if _seen_at_an_angle(prepared.binary_ink):
        return SEEN_AT_AN_ANGLE
    steps = trace_steps(prepared.binary_ink, outline) if outline is not None and not outline.is_rectangular else None
    problem = shape_problem(outline, steps.points if steps is not None else None)
    if not problem and len(outlines) > 1:
        problem = "It shows several views, which are only read with local AI."
    if not problem and outline is not None and outline.is_round:
        problem = "It shows a round part, which is only read with local AI."
    return problem


def _estimated_dimension(
    view: BlueprintView, kind: str, size_mm: float, target: str, unit: Unit
) -> BlueprintDimension:
    """A size nobody wrote: listed, so that the user can type the real one."""
    value = round(Length.from_mm(size_mm).to(unit), 4)
    return BlueprintDimension(
        id=f"{view.id}_{target}_{kind}",
        view_id=view.id,
        kind=kind,
        value=value,
        unit=unit,
        target_ids=[target],
        raw_text=f"{value:g} {unit.value}",
        provenance="inferred",
        needs_review=True,
        note=f"{ESTIMATED_NOTE}{'circle' if kind == 'diameter' else 'proportions'}",
    )


def _drawn_steps(
    prepared: PreparedHarnessImage, drawn_aspect: float
) -> tuple[Steps, tuple[int, int, int, int], list[tuple[float, float]]] | None:
    """An outline with steps, such as an L, its box and the circles' centers in the photo; ``None`` for a plain one."""
    outlines = find_outlines(prepared.binary_ink)
    if not outlines or outlines[0].is_rectangular or outlines[0].roundness > 0.88:
        return None
    _, _, w, h = outlines[0].box
    if abs(math.log((w / max(h, 1)) / max(drawn_aspect, 1e-6))) > math.log(1.08):
        return None  # not the shape the other steps found
    steps = trace_steps(prepared.binary_ink, outlines[0])
    if steps is None:
        return None
    loops = find_loops(prepared.binary_ink, outlines[0].box, outlines[0])
    return steps, outlines[0].box, [(bx + 0.5 * bw, by + 0.5 * bh) for bx, by, bw, bh in loops]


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
        prepared = prepare_harness_image(src, auto_orient=True)
        steps = _drawn_steps(prepared, drawn_ar)
        tilted_w, tilted_h = raw_w, raw_h
        if steps is not None:  # measure the upright shape, not the box around a crooked one
            raw_w, raw_h = raw_w * steps[0].box[2] / steps[1][2], raw_h * steps[0].box[3] / steps[1][3]
            drawn_aspects[view_id] = raw_w / raw_h

        def on_part(p: tuple[float, float]) -> tuple[float, float]:
            """Where a point of the photo lies on the part, as fractions of its width and height (y up)."""
            u, v = (p[0] - x0) / max(tilted_w, 1e-6), (p[1] - y0) / max(tilted_h, 1e-6)
            if steps is None:
                return u, v
            bx, by, bw, bh = steps[1]
            sx0, sy0, sw, sh = steps[0].box
            at = (bx + u * bw, by + (1.0 - v) * bh)
            # The lines of a crooked photo are straightened one by one, which shifts their box: the ink itself is exact
            near = min(steps[2], key=lambda c: math.dist(c, at), default=at)
            px, py = steps[0].place(near if math.dist(near, at) <= 0.06 * max(bw, bh) else at)
            return (px - sx0) / sw, 1.0 - (py - sy0) / sh

        line_by_id = {ln.id: ln for ln in res.lines}

        def overall(kind: str, axis: int, raw: float) -> DimensionCallout | None:
            """The callout of the whole side. On an outline with steps one side has several, the leg's width too."""
            for b in res.bindings:
                ln = line_by_id.get(b.target_primitive_id)
                if b.kind != kind or b.callout_id not in callout_by_id:
                    continue
                if not steps or ln is None or abs(ln.end_mm[axis] - ln.start_mm[axis]) >= 0.9 * raw:
                    return callout_by_id[b.callout_id]
            return None

        def callout_mm(c: DimensionCallout | None) -> float | None:
            return Length.from_value(c.value, c.unit).mm if (c is not None and not c.check_value) else None

        w_callout = overall("horizontal_distance", 0, raw_w)
        h_callout = overall("vertical_distance", 1, raw_h)
        # Written, but not tied to a line: it is the missing side if it has the length that side is drawn with
        plain = [c for c in res.callouts if c.prefix == "" and not c.check_value and c.id not in bound_ids]
        if w_callout is None and callout_mm(h_callout) is not None:
            drawn = raw_w * callout_mm(h_callout) / raw_h  # type: ignore[operator]
            w_callout = next((c for c in plain if abs(callout_mm(c) - drawn) <= 0.1 * drawn), None)  # type: ignore[operator]
        elif h_callout is None and callout_mm(w_callout) is not None:
            drawn = raw_h * callout_mm(w_callout) / raw_w  # type: ignore[operator]
            h_callout = next((c for c in plain if abs(callout_mm(c) - drawn) <= 0.1 * drawn), None)  # type: ignore[operator]
        bound_ids |= {c.id for c in (w_callout, h_callout) if c is not None}
        w_mm = callout_mm(w_callout) or raw_w
        h_mm = callout_mm(h_callout) or raw_h
        if steps and callout_mm(w_callout) is None and callout_mm(h_callout) is not None:
            w_mm = raw_w * h_mm / raw_h
        elif steps and callout_mm(h_callout) is None and callout_mm(w_callout) is not None:
            h_mm = raw_h * w_mm / raw_w

        verts: list[tuple[float, float]] = []
        if steps is not None:
            sx0, sy0, sw, sh = steps[0].box
            verts = [((px - sx0) / sw * w_mm, (1.0 - (py - sy0) / sh) * h_mm) for px, py in steps[0].points]
        if verts:
            free = [c for c in res.callouts if c.prefix == "" and not c.check_value and c is not w_callout and c is not h_callout]
            verts, fitted, all_written = fit_steps(verts, w_mm, h_mm, [callout_mm(c) for c in free])  # type: ignore[misc]
            bound_ids |= {free[i].id for i in fitted}  # the width of a leg is not the thickness
            if not all_written:
                warnings.append(STEPS_FROM_DRAWING_NOTE)

        sx = (w_mm / raw_w) if raw_w > 1e-6 else 1.0
        sy = (h_mm / raw_h) if raw_h > 1e-6 else 1.0

        # Capture unbound plain numeric note as a candidate 2.5D part thickness
        for c in res.callouts:
            if c.id not in bound_ids and c.prefix == "" and not c.check_value and part_thickness_mm is None:
                if not says_thickness(c.raw_text):
                    warnings.append(f"Also read '{c.raw_text}', which was not used. Check it against the sketch.")
                    continue  # it may be the distance of a hole: a leftover size is no proof of a thickness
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
                    center_mm=(on_part(cr.center_mm)[0] * w_mm, on_part(cr.center_mm)[1] * h_mm),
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
                    shape=("l_shape" if len(verts) == 6 else "polygon") if verts else "rectangle",
                    width_mm=w_mm,
                    height_mm=h_mm,
                    vertices_mm=verts or rect_vertices_mm(w_mm, h_mm),
                ),
                features=features,
                dimensions=dimensions,
                source_image_path=str(src),
                source_bbox_px=(0, 0, res.image_width_px, res.image_height_px),
                not_understood=_drawn_shape_problem(prepared),
            )
        )
        view = views[-1]
        for kind, callout, size_mm in (("width", w_callout, w_mm), ("height", h_callout, h_mm)):
            if callout is None and size_mm > 0.0:
                dimensions.append(_estimated_dimension(view, kind, size_mm, "profile", cfg.default_unit))
        measured = {fid for d in dimensions if d.kind == "diameter" for fid in d.target_ids}
        for feat in features:
            if feat.id not in measured and feat.diameter_mm:
                dimensions.append(_estimated_dimension(view, "diameter", feat.diameter_mm, feat.id, cfg.default_unit))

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
        self._cancel_event = threading.Event()
        self._active_server: LlamaServerManager | None = None

    def request_cancel(self) -> None:
        """Stop a running ``ingest`` from another thread; it then raises ``IngestCancelledError``.

        Stopping the local server is what ends a model reply that is still being generated.
        """
        self._cancel_event.set()
        server = self._active_server
        if server is not None:
            server.stop(timeout_s=2.0)

    def reset_cancel(self) -> None:
        """Forget an earlier ``request_cancel()``; call before queuing a new ``ingest``."""
        self._cancel_event.clear()

    def _check_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise IngestCancelledError("Analysis cancelled.")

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
        pictures = []
        for path in paths:
            self._check_cancelled()
            pictures.append(prepare_harness_image(path, auto_orient=auto_orient))
        self._check_cancelled()
        # First what it is, for the form that asks the owner about parts that are not flat, and the unit of the page: the
        # reading below takes everything for a flat part, and needs the unit for sizes that are written without one
        solid, notes = None, []
        try:
            # The whole page: the cut is made for flat outlines and can lose a view or a label that is drawn faintly
            solid = read_solid([p.oriented_bgr if p.page_bgr is None else p.page_bgr for p in pictures[:MAX_NAMING_PHOTOS]], client)
        except LocalAiRuntimeError:  # an answer that was cut off must not stop the flat reading
            self._check_cancelled()
            _LOG.warning("The question what the object is failed", exc_info=True)
            notes.append("The local AI did not say what the object is. If it is not flat, use Choose Shape.")
        page_unit = solid.unit if solid is not None and (solid.unit_written or solid.unit != "mm") else ""
        if page_unit:
            default_unit = Unit.INCH if page_unit == "in" else Unit.MM
        if solid is not None and page_unit and not solid.unit_written:
            words = {"in": "inches", "cm": "centimeters"}[page_unit]
            notes.append(f"No unit is written on the page. Sizes without a unit were taken as {words}: check them.")
        for idx, prepared in enumerate(pictures):
            self._check_cancelled()
            hint = view_role_hints[idx] if (view_role_hints and idx < len(view_role_hints)) else None
            raw = extract_raw_with_vlm(
                prepared, client, view_role_hint=hint, default_unit=default_unit, page_unit=page_unit
            )
            self._check_cancelled()
            raw = verify_low_confidence_crops(raw, prepared, client)
            raw_payloads.append((raw, prepared))
        blueprint = assemble_blueprint_from_vlm(raw_payloads, name=name, default_unit=default_unit)
        self._check_cancelled()
        blueprint.solid = solid
        blueprint.warnings.extend(notes)
        return blueprint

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
        """Ingest photo(s) into a ``DrawingBlueprint`` (see ``_ingest``); can be cancelled."""
        try:
            self._check_cancelled()
            return self._ingest(
                images,
                name=name,
                view_role_hints=view_role_hints,
                force_mode=force_mode,
                fallback_if_not_setup=fallback_if_not_setup,
                config=config,
            )
        except LocalAiRuntimeError as exc:
            if self._cancel_event.is_set():
                raise IngestCancelledError("Analysis cancelled.") from exc
            raise
        finally:
            self._active_server = None
            self._cancel_event.clear()

    def _ingest(
        self,
        images: str | Path | Sequence[str | Path],
        *,
        name: str | None,
        view_role_hints: Sequence[str] | None,
        force_mode: str | None,
        fallback_if_not_setup: bool,
        config: VectorizationConfig | None,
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
        # The engine decides, not the detection: a card the app does not recognize still works if the user picks Vulkan
        use_gpu = get_engine_entry(engine_id).backend == "vulkan"
        server_cfg = LlamaServerConfig(
            server_binary=srv_bin,
            model_path=model_path,
            mmproj_path=mmproj_path,
            n_gpu_layers=-1 if use_gpu else 0,
            threads=max(1, hw.cpu_logical_cores // 2) if not use_gpu else None,
        )
        manager = LlamaServerManager(server_cfg)
        self._active_server = manager
        self._check_cancelled()
        with manager as mgr:
            client = LocalVlmClient(
                mgr.base_url,
                timeout_s=REPLY_TIMEOUT_GPU_S if hw.has_dedicated_gpu else REPLY_TIMEOUT_CPU_S,
            )
            return self._run_with_client(
                paths,
                client,
                name=bp_name,
                view_role_hints=view_role_hints,
                default_unit=cfg.default_unit,
            )

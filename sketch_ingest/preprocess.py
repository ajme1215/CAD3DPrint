"""Deterministic OpenCV image preprocessing, perspective deskew, lined-paper cleanup, and separation."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from sketch_ingest.contracts import (
    PreprocessedSketch,
    RawSketchImage,
    TextRegion,
    VectorizationConfig,
)
from sketch_ingest.image_files import read_image
from sketch_ingest.pipeline import ImagePreprocessor

SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load_sketch_image(
    path: str | Path,
    *,
    dpi: float = 300.0,
    calibration_mm_per_px: float | None = None,
) -> RawSketchImage:
    """Load image metadata deterministically without AI/ML."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Sketch image not found: {src}")
    img = read_image(src)
    if img is None:
        raise ValueError(f"OpenCV failed to decode image: {src}")
    h, w = img.shape[:2]
    return RawSketchImage(
        source_path=src,
        width_px=int(w),
        height_px=int(h),
        dpi=float(dpi),
        calibration_mm_per_px=calibration_mm_per_px,
    )


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _detect_and_warp_page_quad(bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Detect an angled paper sheet against a desk background and warp to top-down view."""
    h, w = bgr.shape[:2]
    img_area = float(h * w)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.Canny(blurred, 40, 140)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    best_quad: np.ndarray | None = None
    best_area = 0.0

    for mask in (otsu, edges):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            area = float(cv2.contourArea(cnt))
            if area < 0.25 * img_area or area > 0.96 * img_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            pts = approx.reshape(4, 2).astype(np.float32)
            inset_count = int(
                np.sum((pts[:, 0] >= 4.0) & (pts[:, 0] <= w - 4.0) & (pts[:, 1] >= 4.0) & (pts[:, 1] <= h - 4.0))
            )
            if inset_count < 2:
                continue
            quad_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(quad_mask, [approx.reshape(-1, 2)], 255)
            ring_k = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
            inner_mask = cv2.erode(quad_mask, ring_k)
            outer_ring = cv2.subtract(cv2.dilate(quad_mask, ring_k), quad_mask)
            if np.count_nonzero(inner_mask) == 0 or np.count_nonzero(outer_ring) == 0:
                continue
            inner_mean = float(np.mean(gray[inner_mask > 0]))
            outer_mean = float(np.mean(gray[outer_ring > 0]))
            if inner_mean < 150.0 or (inner_mean - outer_mean) < 30.0:
                continue
            if area > best_area:
                best_area = area
                best_quad = pts

    if best_quad is None:
        return bgr, False

    rect = _order_quad_points(best_quad)
    tl, tr, br, bl = rect
    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_w = max(int(round(max(width_a, width_b))), 64)
    max_h = max(int(round(max(height_a, height_b))), 64)

    dst = np.array(
        [[0.0, 0.0], [max_w - 1.0, 0.0], [max_w - 1.0, max_h - 1.0], [0.0, max_h - 1.0]],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(bgr, mat, (max_w, max_h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))

    margin = 6
    if warped.shape[0] > 2 * margin + 32 and warped.shape[1] > 2 * margin + 32:
        warped = warped[margin:-margin, margin:-margin]
    return warped, True


def _distinct_axis_bins(
    mask: np.ndarray,
    *,
    axis: int,
    min_span: int,
    bin_step: int,
    min_aspect: float = 1.0,
) -> tuple[int, np.ndarray]:
    """Count distinct row (axis=0) or column (axis=1) positions of long thin line components.

    Returns ``(distinct_bins, filtered_long_lines_mask)``.
    """
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    long_mask = np.zeros_like(mask)
    bins: set[int] = set()
    step = max(1, int(bin_step))
    for lbl in range(1, n_cc):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        span = cw if axis == 0 else ch
        thick = ch if axis == 0 else cw
        if span < min_span:
            continue
        if (span / max(thick, 1)) < min_aspect:
            continue
        pos = (y + ch // 2) if axis == 0 else (x + cw // 2)
        bins.add(pos // step)
        long_mask[labels == lbl] = 255
    return len(bins), long_mask


def _strip_vertical_ruled_lines(
    ink: np.ndarray,
    clean_gray: np.ndarray,
    *,
    is_lined_paper: bool,
    has_tinted_rules: bool = False,
) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """Subtract thin periodic vertical ruled notebook lines without removing genuine part walls."""
    h, w = ink.shape[:2]
    v_span = max(120, int(h * 0.14))
    if v_span >= h:
        return ink, clean_gray, is_lined_paper, False
    v_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_span)))
    if np.count_nonzero(v_lines) == 0:
        return ink, clean_gray, is_lined_paper, False
    thick_h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    thin_v = cv2.bitwise_and(
        v_lines,
        cv2.bitwise_not(cv2.dilate(thick_h, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))),
    )
    distinct_cols, _ = _distinct_axis_bins(
        thin_v,
        axis=1,
        min_span=v_span,
        bin_step=max(12, w // 60),
    )
    should_strip = distinct_cols >= 3 or (has_tinted_rules and distinct_cols >= 2)
    if not should_strip:
        return ink, clean_gray, is_lined_paper, False
    ink = cv2.bitwise_and(ink, cv2.bitwise_not(thin_v))
    clean_gray[thin_v > 0] = 255
    return ink, clean_gray, True, True


def _normalize_illumination_and_binarize(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Normalize lighting, suppress colored/thin ruled notebook lines, and extract dark ink."""
    h, w = bgr.shape[:2]
    ksize = max(25, min(65, int(round(min(h, w) * 0.055)) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

    norm_bgr = np.empty_like(bgr)
    for ch in range(3):
        bg = cv2.morphologyEx(bgr[:, :, ch], cv2.MORPH_CLOSE, kernel)
        norm_bgr[:, :, ch] = cv2.divide(bgr[:, :, ch], np.maximum(bg, 1), scale=255)

    gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY)
    b_ch, g_ch, r_ch = cv2.split(norm_bgr)

    # Detect pale blue/cyan/colored notebook or graph ruled lines on medium-light pixels
    blue_excess = b_ch.astype(np.int16) - r_ch.astype(np.int16)
    max_ch = np.maximum(np.maximum(b_ch, g_ch), r_ch)
    min_ch = np.minimum(np.minimum(b_ch, g_ch), r_ch)
    chroma = max_ch.astype(np.int16) - min_ch.astype(np.int16)
    ruled_tint = ((blue_excess > 12) | (chroma > 22)) & (gray > 135)
    ruled_ratio = float(np.mean(ruled_tint))

    clean_gray = gray.copy()
    clean_gray[ruled_tint] = 255

    norm_blur = cv2.GaussianBlur(clean_gray, (3, 3), 0)
    otsu_t, _ = cv2.threshold(norm_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    block = max(21, (int(round(min(h, w) * 0.04)) | 1))
    adapt = cv2.adaptiveThreshold(
        norm_blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=block,
        C=14,
    )

    has_tinted_rules = ruled_ratio > 0.015
    is_lined_paper = has_tinted_rules
    if is_lined_paper:
        # Notebook photo: keep dark pen/pencil ink strictly below Otsu/160 ceiling
        dark_thr = min(int(otsu_t), 160)
        ink = (clean_gray < dark_thr).astype(np.uint8) * 255
    else:
        dark_gate = (clean_gray < 215).astype(np.uint8) * 255
        ink = cv2.bitwise_and(adapt, dark_gate)

    # Subtract purely thin horizontal ruled lines (only when periodic ruling exists, never a 2-edge box)
    h_span = max(80, int(w * 0.07))
    h_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_span, 1)))
    if np.count_nonzero(h_lines) > 0:
        thick_v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
        thin_h = cv2.bitwise_and(
            h_lines,
            cv2.bitwise_not(cv2.dilate(thick_v, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))),
        )
        distinct_rows, _ = _distinct_axis_bins(
            thin_h,
            axis=0,
            min_span=h_span,
            bin_step=max(12, h // 60),
        )
        if distinct_rows >= 3 or (has_tinted_rules and distinct_rows >= 2):
            ink = cv2.bitwise_and(ink, cv2.bitwise_not(thin_h))
            clean_gray[thin_h > 0] = 255
            if np.count_nonzero(thin_h) > 0.004 * h * w or distinct_rows >= 3:
                is_lined_paper = True

    ink, clean_gray, is_lined_paper, has_vertical_rules = _strip_vertical_ruled_lines(
        ink, clean_gray, is_lined_paper=is_lined_paper, has_tinted_rules=has_tinted_rules
    )

    # Remove tiny specks and residual tilted thin horizontal (and vertical) ruled-line dashes
    min_speck = 16 if min(h, w) > 800 else 12
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    cleaned = np.zeros_like(ink)
    for lbl in range(1, n_labels):
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_speck:
            continue
        if is_lined_paper and ch <= 6 and cw >= 18 and (cw / max(ch, 1)) >= 6.0:
            clean_gray[labels == lbl] = 255
            continue
        if has_vertical_rules and cw <= 6 and ch >= 18 and (ch / max(cw, 1)) >= 6.0:
            clean_gray[labels == lbl] = 255
            continue
        cleaned[labels == lbl] = 255

    return clean_gray, cleaned, is_lined_paper


def _paper_mask(bgr: np.ndarray) -> np.ndarray | None:
    """White where the sheet of paper is, or ``None`` when no much darker table shows around it."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = max(9, int(round(0.012 * max(h, w))) | 1)
    smooth = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)), (0, 0), 5)
    _, bright = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if not 0.2 * bright.size < np.count_nonzero(bright) < 0.97 * bright.size:
        return None
    if np.median(smooth[bright == 0]) > 0.5 * np.median(smooth[bright > 0]):
        return None  # a shadow on the paper, not a table
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    page = (labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8) * 255
    contours, _ = cv2.findContours(page, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(page, contours, -1, 255, cv2.FILLED)
    edge = max(9, int(round(0.025 * max(h, w))) | 1)  # the sheet's own edge and its shadow are not ink
    return cv2.erode(page, np.ones((edge, edge), np.uint8))


def extract_sheet_ink(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """``(clean gray, ink, is lined paper)`` of a photographed sheet, for the drawing studio.

    Notebook paper goes through the ruled-line removal. On plain paper that step would erase the long straight
    lines of the drawing itself, so plain paper gets a local threshold instead, which also keeps faint pencil.
    """
    h, w = bgr.shape[:2]
    page = _paper_mask(bgr)
    ksize = max(25, int(round(0.04 * min(h, w))) | 1)
    background = cv2.morphologyEx(bgr, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)))
    norm = cv2.divide(bgr, np.maximum(background, 1), scale=255)
    if page is not None:
        norm[page == 0] = 255
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    tint = cv2.subtract(cv2.max(cv2.max(norm[:, :, 0], norm[:, :, 1]), norm[:, :, 2]),
                        cv2.min(cv2.min(norm[:, :, 0], norm[:, :, 1]), norm[:, :, 2]))
    blue = cv2.subtract(norm[:, :, 0], norm[:, :, 2])
    tinted = np.count_nonzero(((blue > 12) | (tint > 22)) & (gray > 135))
    on_paper = h * w if page is None else max(1, np.count_nonzero(page))

    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    block = max(21, int(round(0.05 * min(h, w))) | 1)
    ink = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 14)

    # Gray ruling: many evenly spaced lines across nearly the whole sheet. In a tightly cropped photo the drawing's
    # own lines are that long as well, but not evenly spaced.
    reach = np.flatnonzero(page.any(axis=0)) if page is not None else np.arange(w)
    across = int(0.2 * max(len(reach), 1))
    runs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(across, 3)), np.uint8))
    rows = np.count_nonzero(runs, axis=1) > 0.6 * max(len(reach), 1)
    gaps = np.diff(np.flatnonzero(np.diff(rows.astype(np.int8)) == 1))
    even = np.abs(gaps - np.median(gaps)) <= 0.2 * np.median(gaps) if len(gaps) else gaps
    if tinted > 0.015 * on_paper or np.count_nonzero(even) >= max(5, 0.6 * len(gaps)):
        if page is not None:
            bgr = bgr.copy()
            bgr[page == 0] = np.median(bgr[page > 0], axis=0).astype(np.uint8)
        return _normalize_illumination_and_binarize(bgr)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    big_enough = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= max(6, 0.006 * max(h, w))
    big_enough[0] = False
    return gray, (big_enough[labels] * 255).astype(np.uint8), False


def detect_ruled_orientation_deg(bgr_or_gray: np.ndarray) -> int:
    """Detect whether periodic ruled notebook lines run vertically (returns ``90``) or horizontally (``0``)."""
    arr = np.asarray(bgr_or_gray)
    if arr.size == 0:
        return 0
    h0, w0 = arr.shape[:2]
    max_side = max(h0, w0)
    if max_side > 1000:
        scale = 1000.0 / float(max_side)
        work = cv2.resize(
            arr,
            (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = arr

    h, w = work.shape[:2]
    ksize = max(19, min(49, int(round(min(h, w) * 0.05)) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    if work.ndim == 3:
        norm_bgr = np.empty_like(work)
        for ch in range(3):
            bg = cv2.morphologyEx(work[:, :, ch], cv2.MORPH_CLOSE, kernel)
            norm_bgr[:, :, ch] = cv2.divide(work[:, :, ch], np.maximum(bg, 1), scale=255)
        gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY)
        b_ch, g_ch, r_ch = cv2.split(norm_bgr)
        blue_excess = b_ch.astype(np.int16) - r_ch.astype(np.int16)
        max_ch = np.maximum(np.maximum(b_ch, g_ch), r_ch)
        min_ch = np.minimum(np.minimum(b_ch, g_ch), r_ch)
        chroma = max_ch.astype(np.int16) - min_ch.astype(np.int16)
        tint = (((blue_excess > 12) | (chroma > 22)) & (gray > 110)).astype(np.uint8) * 255
    else:
        bg = cv2.morphologyEx(work, cv2.MORPH_CLOSE, kernel)
        gray = cv2.divide(work, np.maximum(bg, 1), scale=255)
        tint = np.zeros_like(gray)

    block = max(15, (int(round(min(h, w) * 0.035)) | 1))
    adapt = cv2.adaptiveThreshold(
        cv2.GaussianBlur(gray, (3, 3), 0),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=block,
        C=10,
    )
    cand = cv2.bitwise_or(adapt, tint)

    h_span = max(50, int(w * 0.14))
    v_span = max(50, int(h * 0.14))
    h_open = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_span, 1)))
    v_open = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_span)))

    thick_v = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    thick_h = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    thin_h = cv2.bitwise_and(h_open, cv2.bitwise_not(cv2.dilate(thick_v, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))))
    thin_v = cv2.bitwise_and(v_open, cv2.bitwise_not(cv2.dilate(thick_h, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))))

    h_rows, h_long = _distinct_axis_bins(
        thin_h,
        axis=0,
        min_span=int(w * 0.20),
        bin_step=max(10, h // 60),
        min_aspect=8.0,
    )
    v_cols, v_long = _distinct_axis_bins(
        thin_v,
        axis=1,
        min_span=int(h * 0.20),
        bin_step=max(10, w // 60),
        min_aspect=8.0,
    )
    h_score = float(np.count_nonzero(h_long))
    v_score = float(np.count_nonzero(v_long))
    if v_cols >= 3 and v_score >= 2.2 * max(h_score, 1.0):
        return 90
    if h_rows >= 3 and h_score >= 2.2 * max(v_score, 1.0):
        return 0
    return 0


def rotate_image_cw(img: np.ndarray, degrees_cw: int) -> np.ndarray:
    """Losslessly rotate an image clockwise by a multiple of 90 degrees."""
    deg = int(degrees_cw) % 360
    if deg == 0:
        return img.copy()
    if deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"degrees_cw must be a multiple of 90, got {degrees_cw!r}")


def _merge_overlapping_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        out: list[tuple[int, int, int, int]] = []
        used = [False] * len(merged)
        for i, (ax, ay, aw, ah) in enumerate(merged):
            if used[i]:
                continue
            x0, y0, x1, y1 = ax, ay, ax + aw, ay + ah
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                bx, by, bw, bh = merged[j]
                bx1, by1 = bx + bw, by + bh
                if x0 < bx1 and bx < x1 and y0 < by1 and by < y1:
                    x0, y0 = min(x0, bx), min(y0, by)
                    x1, y1 = max(x1, bx1), max(y1, by1)
                    used[j] = True
                    changed = True
            out.append((x0, y0, x1 - x0, y1 - y0))
        merged = out
    return merged


def segment_candidate_views(
    binary_ink: np.ndarray,
    *,
    min_area_frac: float = 0.015,
    max_views: int = 4,
) -> list[tuple[int, int, int, int]]:
    """Segment separate drawing views (e.g. Top / Front / Right) on a single sheet into ``(x, y, w, h)`` boxes."""
    ink = (np.asarray(binary_ink) > 0).astype(np.uint8) * 255
    if ink.size == 0:
        return []
    h, w = ink.shape[:2]

    # Drop tiny isolated specks so they don't bridge separate orthographic views
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    clean_ink = np.zeros_like(ink)
    for lbl in range(1, n_cc):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 12:
            continue
        if (x <= 1 or y <= 1 or x + cw >= w - 1 or y + ch >= h - 1) and min(cw, ch) <= 6:
            continue
        clean_ink[labels == lbl] = 255

    if np.count_nonzero(clean_ink) == 0:
        return [(0, 0, w, h)]

    k_size = max(15, int(round(0.03 * min(h, w)))) | 1
    dil = cv2.dilate(clean_ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size)))
    n_grp, _, g_stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)

    pad = max(12, int(round(0.015 * min(h, w))))
    min_bbox_area = float(min_area_frac) * float(h * w)
    boxes: list[tuple[int, int, int, int]] = []
    for lbl in range(1, n_grp):
        bx = int(g_stats[lbl, cv2.CC_STAT_LEFT])
        by = int(g_stats[lbl, cv2.CC_STAT_TOP])
        bw = int(g_stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(g_stats[lbl, cv2.CC_STAT_HEIGHT])
        if float(bw * bh) < min_bbox_area:
            continue
        if int(np.count_nonzero(clean_ink[by : by + bh, bx : bx + bw])) < 80:
            continue
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(w, bx + bw + pad)
        y1 = min(h, by + bh + pad)
        boxes.append((x0, y0, x1 - x0, y1 - y0))

    if not boxes:
        return [(0, 0, w, h)]

    merged = _merge_overlapping_boxes(boxes)
    merged.sort(key=lambda b: b[2] * b[3], reverse=True)
    kept = merged[: max(1, int(max_views))]

    # Sort top-to-bottom in horizontal bands, then left-to-right within each band
    kept.sort(key=lambda b: b[1] + 0.5 * b[3])
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in kept:
        cy = box[1] + 0.5 * box[3]
        placed = False
        for row in rows:
            ref_cy = sum(r[1] + 0.5 * r[3] for r in row) / len(row)
            ref_h = min(r[3] for r in row)
            if abs(cy - ref_cy) <= 0.5 * min(box[3], ref_h):
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    ordered: list[tuple[int, int, int, int]] = []
    for row in rows:
        row.sort(key=lambda b: b[0])
        ordered.extend(row)
    return ordered


def _prune_narrow_spikes(poly_pts: list[list[int]]) -> list[list[int]]:
    """Remove sharp inward arrow/text spikes (< 50 deg reflex vertex) without touching 90 deg L-cutouts."""
    pts = [list(p) for p in poly_pts]
    changed = True
    while changed and len(pts) > 4:
        changed = False
        n = len(pts)
        area_s = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
        sign = 1.0 if area_s >= 0 else -1.0
        for i in range(n):
            p0 = np.array(pts[(i - 1) % n], dtype=np.float64)
            p1 = np.array(pts[i], dtype=np.float64)
            p2 = np.array(pts[(i + 1) % n], dtype=np.float64)
            v1 = p0 - p1
            v2 = p2 - p1
            l1 = float(np.linalg.norm(v1))
            l2 = float(np.linalg.norm(v2))
            if l1 < 1e-6 or l2 < 1e-6:
                continue
            cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
            if cross * sign < 0:
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2) / (l1 * l2))))))
                if ang < 50.0:
                    pts.pop(i)
                    changed = True
                    break
    return pts


def _directional_bridge_close(mask: np.ndarray, length_px: int) -> np.ndarray:
    """Union of closings with a horizontal and a vertical line structuring element of length_px.

    An isotropic disc closing of radius r only bridges a *collinear* butt gap g between two stroke
    tips of thickness t when roughly g <= 2*sqrt(r*t), so thin, tapered pen-lift tips meeting
    end-to-end along a straight edge are never joined, regardless of disc size. A closing with a line
    element of length L bridges any gap shorter than L whose two sides both carry ink along that line,
    and adds nothing where ink is present on one side only. On an edge tilted by alpha from the axis,
    the strokes still overlap while g * tan(alpha) < t (t=4 px: a 10 px gap up to ~21 deg, a 30 px gap
    up to ~7.6 deg), which covers the near-H/V edges the vectorizer snaps anyway (8 deg default).

    Diagonal elements are deliberately not used: inside a 90 deg corner a diagonal line meets ink on
    both legs, so it would chamfer every inside corner by ~L*cos(45 deg) and pull the outer cavity
    polygon well inside the drawn frame (onto holes drawn near a corner). A horizontal or vertical line
    there meets ink on one leg only and leaves the corner untouched.
    """
    size = max(3, int(length_px) | 1)
    h_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (size, 1)))
    v_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, size)))
    return cv2.bitwise_or(h_closed, v_closed)


# Smallest bridged outer outline accepted, as a fraction of the (<= MAX_SIDE_PX) image area. A drawing that
# covers little of the photo still works; holes, letter loops and digit counters are rejected separately
# because the outline's bounding box must also span at least the frame-stroke length on both axes.
MIN_OUTER_CAVITY_FRAC = 0.01


def _extract_outer_cavity_for_hand_sketch(ink: np.ndarray) -> np.ndarray | None:
    """When pen-lift gaps exist, bridge large stroke components to extract clean enclosed outer mask."""
    h, w = ink.shape[:2]
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n_cc <= 1:
        return None

    min_stroke_span = max(60, int(0.08 * min(h, w)))
    border_only = np.zeros_like(ink)
    for l in range(1, n_cc):
        cw = int(stats[l, cv2.CC_STAT_WIDTH])
        ch = int(stats[l, cv2.CC_STAT_HEIGHT])
        area = int(stats[l, cv2.CC_STAT_AREA])
        if area < 20:
            continue
        aspect = max(cw, ch) / max(min(cw, ch), 1)
        if max(cw, ch) >= min_stroke_span or (max(cw, ch) >= 16 and aspect >= 2.8):
            border_only[labels == l] = 255

    if np.count_nonzero(border_only) == 0:
        return None

    # First check if a tiny 3x3 close already yields a large enclosed cavity (clean scan/synthetic sketch)
    small_closed = cv2.morphologyEx(border_only, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    cnts_s, hier_s = cv2.findContours(small_closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hier_s is not None:
        hs = hier_s[0]
        small_cavs = [
            (i, float(cv2.contourArea(c)))
            for i, c in enumerate(cnts_s)
            if hs[i][3] != -1 and float(cv2.contourArea(c)) >= 0.08 * h * w
        ]
        if small_cavs:
            # Already cleanly closed without needing big bridging!
            return None

    # Bridge pen-lift gaps with padded closing
    pad = 32
    k_bridge = max(13, min(31, int(round(min(h, w) * 0.025)) | 1))
    bp = cv2.copyMakeBorder(border_only, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    bridged_pad = cv2.morphologyEx(bp, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bridge, k_bridge)))

    def _large_cavities(mask_pad: np.ndarray) -> tuple[list[np.ndarray], list[tuple[int, float]]]:
        found, hier_b = cv2.findContours(mask_pad[pad:-pad, pad:-pad], cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        if hier_b is None or not found:
            return [], []
        hb = hier_b[0]
        cavities: list[tuple[int, float]] = []
        for i, c in enumerate(found):
            if hb[i][3] == -1:
                continue
            area = float(cv2.contourArea(c))
            _, _, cw, ch = cv2.boundingRect(c)
            # Frame-sized: large enough in area and spanning a frame stroke on both axes (not a hole/glyph)
            if area >= MIN_OUTER_CAVITY_FRAC * h * w and min(cw, ch) >= min_stroke_span:
                cavities.append((i, area))
        return list(found), cavities

    cnts, cavs = _large_cavities(bridged_pad)
    if not cavs:
        # Disc closing fills corner/concave pen-lift gaps but cannot join thin tapered stroke tips that
        # meet end-to-end along a straight edge (multi-stroke frame edges). Escalate with directional
        # line closings using the same k_bridge gap budget; images already bridged above are unaffected.
        bridged_pad = cv2.bitwise_or(bridged_pad, _directional_bridge_close(bp, k_bridge))
        cnts, cavs = _large_cavities(bridged_pad)
    if not cavs:
        return None
    cavs.sort(key=lambda x: x[1], reverse=True)
    main_cav = cnts[cavs[0][0]]
    peri = float(cv2.arcLength(main_cav, True))
    approx = cv2.approxPolyDP(main_cav, 0.02 * peri, True).reshape(-1, 2).tolist()
    if len(approx) >= 4:
        approx = _prune_narrow_spikes(approx)
        outer_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(outer_mask, [np.asarray(approx, dtype=np.int32)], 255)
    else:
        outer_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(outer_mask, [main_cav], -1, 255, thickness=cv2.FILLED)

    # Check if raw contour already preserves curves vs polygonal
    raw_area = float(cv2.contourArea(main_cav))
    poly_area = float(np.count_nonzero(outer_mask))
    if poly_area < 0.7 * raw_area:
        outer_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(outer_mask, [main_cav], -1, 255, thickness=cv2.FILLED)

    return outer_mask


def _group_text_regions(
    text_ink: np.ndarray,
    clean_gray: np.ndarray,
    *,
    is_lined_paper: bool,
) -> list[TextRegion]:
    """Group isolated text glyphs into horizontal and vertical TextRegions for OCR."""
    h, w = text_ink.shape[:2]
    text_regions: list[TextRegion] = []
    remaining_glyphs = text_ink.copy()

    # Drop long thin dimension shaft lines (e.g., |<--- ... --->| shafts) so they don't fuse separate callouts
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(remaining_glyphs, connectivity=8)
    filtered = np.zeros_like(remaining_glyphs)
    max_glyph_span = max(120, int(0.18 * max(h, w)))
    for l in range(1, n_cc):
        cw = int(stats[l, cv2.CC_STAT_WIDTH])
        ch = int(stats[l, cv2.CC_STAT_HEIGHT])
        area = int(stats[l, cv2.CC_STAT_AREA])
        aspect = max(cw, ch) / max(min(cw, ch), 1)
        if max(cw, ch) > max_glyph_span and aspect > 3.0:
            continue
        if area < 25:
            continue
        filtered[labels == l] = 255
    remaining_glyphs = filtered

    kx = max(16, min(34, int(round(w * 0.020))))
    ky = max(4, min(8, int(round(h * 0.005))))
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    h_dil = cv2.dilate(remaining_glyphs, h_kern, iterations=1)
    n_hc, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(h_dil, connectivity=8)

    consumed_mask = np.zeros_like(remaining_glyphs)
    region_idx = 0

    for lbl in range(1, n_hc):
        bx = int(h_stats[lbl, cv2.CC_STAT_LEFT])
        by = int(h_stats[lbl, cv2.CC_STAT_TOP])
        bw = int(h_stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(h_stats[lbl, cv2.CC_STAT_HEIGHT])
        cluster_ink = cv2.bitwise_and(
            remaining_glyphs[by : by + bh, bx : bx + bw],
            (h_labels[by : by + bh, bx : bx + bw] == lbl).astype(np.uint8) * 255,
        )
        ys, xs = np.nonzero(cluster_ink)
        if xs.size < 20:
            continue
        tx0 = bx + int(xs.min())
        ty0 = by + int(ys.min())
        tw = int(xs.max() - xs.min() + 1)
        th = int(ys.max() - ys.min() + 1)

        if th > max(tw * 1.45, int(0.05 * h)):
            continue
        if tw < 6 or th < 7 or tw > w * 0.50 or th > h * 0.25:
            continue

        pad = 12
        px0 = max(0, tx0 - pad)
        py0 = max(0, ty0 - pad)
        px1 = min(w, tx0 + tw + pad)
        py1 = min(h, ty0 + th + pad)
        if is_lined_paper:
            # Render clean black-on-white crop from ink mask + clean gray blend so nearby strokes don't bleed in
            crop = np.full((py1 - py0, px1 - px0), 255, dtype=np.uint8)
            sub_mask = remaining_glyphs[py0:py1, px0:px1] > 0
            crop[sub_mask] = np.minimum(clean_gray[py0:py1, px0:px1][sub_mask], 80)
        else:
            crop = clean_gray[py0:py1, px0:px1].copy()

        region_idx += 1
        text_regions.append(
            TextRegion(
                id=f"txt_{region_idx}",
                bbox_px=(px0, py0, px1 - px0, py1 - py0),
                orientation_hint="horizontal",
                crop_gray=crop,
            )
        )
        consumed_mask[ty0 : ty0 + th, tx0 : tx0 + tw] = 255

    # Vertical pass on remaining glyphs
    rem_vert = cv2.bitwise_and(remaining_glyphs, cv2.bitwise_not(consumed_mask))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, ky), max(22, kx // 2)))
    v_dil = cv2.dilate(rem_vert, v_kern, iterations=1)
    n_vc, v_labels, v_stats, _ = cv2.connectedComponentsWithStats(v_dil, connectivity=8)

    for lbl in range(1, n_vc):
        bx = int(v_stats[lbl, cv2.CC_STAT_LEFT])
        by = int(v_stats[lbl, cv2.CC_STAT_TOP])
        bw = int(v_stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(v_stats[lbl, cv2.CC_STAT_HEIGHT])
        cluster_ink = cv2.bitwise_and(
            rem_vert[by : by + bh, bx : bx + bw],
            (v_labels[by : by + bh, bx : bx + bw] == lbl).astype(np.uint8) * 255,
        )
        ys, xs = np.nonzero(cluster_ink)
        if xs.size < 20:
            continue
        tx0 = bx + int(xs.min())
        ty0 = by + int(ys.min())
        tw = int(xs.max() - xs.min() + 1)
        th = int(ys.max() - ys.min() + 1)
        if tw < 6 or th < 10 or th > h * 0.65:
            continue

        pad = 12
        px0 = max(0, tx0 - pad)
        py0 = max(0, ty0 - pad)
        px1 = min(w, tx0 + tw + pad)
        py1 = min(h, ty0 + th + pad)
        if is_lined_paper:
            crop = np.full((py1 - py0, px1 - px0), 255, dtype=np.uint8)
            sub_mask = rem_vert[py0:py1, px0:px1] > 0
            crop[sub_mask] = np.minimum(clean_gray[py0:py1, px0:px1][sub_mask], 80)
        else:
            crop = clean_gray[py0:py1, px0:px1].copy()

        region_idx += 1
        text_regions.append(
            TextRegion(
                id=f"txt_{region_idx}",
                bbox_px=(px0, py0, px1 - px0, py1 - py0),
                orientation_hint="vertical" if th > tw * 1.25 else "horizontal",
                crop_gray=crop,
            )
        )

    return text_regions


def _separate_structural_and_text(
    binary_ink: np.ndarray,
    clean_gray: np.ndarray,
    *,
    is_lined_paper: bool,
) -> tuple[np.ndarray, list[TextRegion]]:
    """Split connected components into structural geometry strokes vs. OCR text callout crops."""
    h, w = binary_ink.shape[:2]

    # Hand-drawn / pen-gap mode: extract clean outer cavity + isolated interior holes
    bridged_outer = _extract_outer_cavity_for_hand_sketch(binary_ink)
    if bridged_outer is not None:
        outer_area = float(np.count_nonzero(bridged_outer))
        # Build clean single closed outer wall stroke of thickness ~6 px
        wall_outer = cv2.dilate(bridged_outer, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        wall_inner = cv2.erode(bridged_outer, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        structural_mask = cv2.subtract(wall_outer, wall_inner)

        # Find isolated closed holes inside bridged_outer (even if an arrow touches the hole!)
        inner_zone = cv2.erode(bridged_outer, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        inside_ink = cv2.bitwise_and(binary_ink, inner_zone)
        inside_ink3 = cv2.morphologyEx(inside_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        icnts, ihier = cv2.findContours(inside_ink3, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        hole_mask = np.zeros_like(binary_ink)
        # Noise floor for holes: 0.025% of the image, but never more than 0.4% of the outline itself, so a
        # small drawing on a large photo (smaller holes in pixels) keeps its holes. For outlines covering
        # >= 6.25% of the image the image-relative floor applies unchanged.
        min_hole_area = max(120.0, min(0.00025 * h * w, 0.004 * outer_area))

        if ihier is not None:
            hr = ihier[0]
            for i, c in enumerate(icnts):
                if hr[i][3] == -1:
                    continue
                a = float(cv2.contourArea(c))
                if a < min_hole_area or a > 0.25 * outer_area:
                    continue
                p = float(cv2.arcLength(c, True))
                circ = 4.0 * math.pi * a / (p * p + 1e-6)
                bx, by, bw, bh = cv2.boundingRect(c)
                aspect = bw / max(bh, 1)
                fill = a / max(bw * bh, 1)
                if circ < 0.44 or not (0.45 <= aspect <= 2.1) or fill < 0.30:
                    continue

                # Reject cavities embedded inside multi-character horizontal text words (e.g. '0', 'O', 'D', 'A' in '10 MM DIA')
                pad_out = max(10, int(0.22 * max(bw, bh)))
                reach = max(24, int(0.80 * max(bw, bh)))
                has_text_nbr = False
                for x_a, x_b in [
                    (max(0, bx - pad_out - reach), max(0, bx - pad_out)),
                    (min(w, bx + bw + pad_out), min(w, bx + bw + pad_out + reach)),
                ]:
                    if x_b - x_a < 8:
                        continue
                    strip = inside_ink3[by : by + bh, x_a:x_b]
                    span_frac = float(np.sum(np.any(strip > 0, axis=1))) / max(bh, 1)
                    if span_frac >= 0.56:
                        has_text_nbr = True
                        break
                if not has_text_nbr:
                    y0 = max(0, by - bh // 2)
                    y1 = min(h, by + int(1.8 * bh))
                    reach_w = max(36, int(1.8 * max(bw, bh)))
                    for xa, xb in [
                        (max(0, bx - pad_out - reach_w), max(0, bx - pad_out)),
                        (min(w, bx + bw + pad_out), min(w, bx + bw + pad_out + reach_w)),
                    ]:
                        if xb - xa < 12:
                            continue
                        n_nb, _, nb_stats, _ = cv2.connectedComponentsWithStats(
                            inside_ink3[y0:y1, xa:xb], connectivity=8
                        )
                        tall_count = sum(
                            1
                            for nl in range(1, n_nb)
                            if int(nb_stats[nl, cv2.CC_STAT_HEIGHT]) >= 0.65 * bh
                            and int(nb_stats[nl, cv2.CC_STAT_WIDTH]) < 3.0 * bh
                            and int(nb_stats[nl, cv2.CC_STAT_AREA]) >= 25
                        )
                        if tall_count >= 2:
                            has_text_nbr = True
                            break
                if has_text_nbr:
                    continue

                # Paint a crisp closed loop into structural_mask & record in hole_mask for OCR exclusion
                cv2.drawContours(structural_mask, [c], -1, 255, thickness=4)
                cv2.drawContours(hole_mask, [c], -1, 255, thickness=10)

        # Exclude outer wall + pseudo-3D narrow side flange strips + holes from text OCR mask
        outer_band = cv2.subtract(
            cv2.dilate(bridged_outer, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))),
            cv2.erode(bridged_outer, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))),
        )
        text_ink = cv2.bitwise_and(binary_ink, cv2.bitwise_not(cv2.bitwise_or(outer_band, hole_mask)))
        text_regions = _group_text_regions(text_ink, clean_gray, is_lined_paper=is_lined_paper)
        return structural_mask, text_regions

    # Standard connected-component separation (clean synthetic & digital sketches)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_ink, connectivity=8)
    if n_labels <= 1:
        return binary_ink.copy(), []

    comp_bboxes: list[tuple[int, int, int, int, int, int]] = []
    for lbl in range(1, n_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        comp_bboxes.append((lbl, x, y, cw, ch, area))

    main_lbl, mx, my, mw, mh, _ = max(comp_bboxes, key=lambda c: math.hypot(c[3], c[4]) * 10.0 + c[5])

    structural_labels: set[int] = {main_lbl}
    candidate_glyph_mask = np.zeros_like(binary_ink)
    cand_inside: list[tuple[int, int, int, int, int]] = []

    for lbl, x, y, cw, ch, area in comp_bboxes:
        if lbl == main_lbl:
            continue
        diag = math.hypot(cw, ch)
        inside_main = (x >= mx) and (y >= my) and (x + cw <= mx + mw) and (y + ch <= my + mh)

        if not inside_main:
            # Small external glyphs (e.g. '0', '8', '5', 'm') always belong to OCR text
            if diag > 0.25 * math.hypot(w, h) or cw > 95 or ch > 95:
                sub = (labels[y : y + ch, x : x + cw] == lbl).astype(np.uint8) * 255
                cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                ext_has_cav = False
                if hier is not None:
                    min_ext_cav = max(400.0, 0.10 * cw * ch)
                    for idx_c, h_entry in enumerate(hier[0]):
                        if h_entry[3] != -1 and cv2.contourArea(cnts[idx_c]) >= min_ext_cav:
                            ext_has_cav = True
                            break
                ext_bulky = False
                if not ext_has_cav and cnts:
                    ext_cnt = max(cnts, key=cv2.contourArea)
                    ext_area = float(cv2.contourArea(ext_cnt))
                    ext_peri = float(cv2.arcLength(ext_cnt, True))
                    ext_bulky = (ext_area / max(ext_peri, 1e-6)) >= 4.5 and (area / max(cw * ch, 1)) >= 0.35
                if ext_has_cav or ext_bulky:
                    structural_labels.add(lbl)
                    continue
            candidate_glyph_mask[labels == lbl] = 255
            continue

        aspect = cw / max(ch, 1)
        has_hole = False
        if cw >= 14 and ch >= 14:
            sub = (labels[y : y + ch, x : x + cw] == lbl).astype(np.uint8) * 255
            cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier is not None:
                for idx_c, h_entry in enumerate(hier[0]):
                    if h_entry[3] != -1 and cv2.contourArea(cnts[idx_c]) >= 25.0:
                        has_hole = True
                        break
            if not has_hole and min(cw, ch) >= 24 and 0.52 <= aspect <= 1.95:
                k_close = max(11, min(19, int(round(0.28 * min(cw, ch))) | 1))
                sub_pad = cv2.copyMakeBorder(sub, k_close, k_close, k_close, k_close, cv2.BORDER_CONSTANT, value=0)
                sub_closed = cv2.morphologyEx(
                    sub_pad, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
                )
                cc_c, hh_c = cv2.findContours(sub_closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                if hh_c is not None:
                    min_cav = max(100.0, 0.18 * cw * ch)
                    for idx_c, h_entry in enumerate(hh_c[0]):
                        if h_entry[3] != -1 and cv2.contourArea(cc_c[idx_c]) >= min_cav:
                            has_hole = True
                            break

        if has_hole and (max(cw, ch) > 95 or (0.52 <= aspect <= 1.95 and min(cw, ch) >= 24)):
            nearby_aligned = sum(
                1
                for o_lbl, ox, oy, ocw, och, _ in comp_bboxes
                if o_lbl != lbl
                and o_lbl != main_lbl
                and (ox >= mx and oy >= my and ox + ocw <= mx + mw and oy + och <= my + mh)
                and abs((oy + och * 0.5) - (y + ch * 0.5)) < max(ch, och) * 0.55
                and abs((ox + ocw * 0.5) - (x + cw * 0.5)) < max(cw, ch) * 2.5
                and och < 65
            )
            if max(cw, ch) > 95 or nearby_aligned == 0:
                structural_labels.add(lbl)
                continue

        if min(cw, ch) >= 6 and max(cw, ch) <= 120:
            cand_inside.append((lbl, x, y, cw, ch))
        candidate_glyph_mask[labels == lbl] = 255

    # Coalesce multi-stroke broken interior hole components (e.g. C + reversed-C) into structural_mask
    if len(cand_inside) >= 2:
        inside_rem = np.zeros_like(binary_ink)
        for clbl, _, _, _, _ in cand_inside:
            inside_rem[labels == clbl] = 255
        grp_dil = cv2.dilate(inside_rem, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
        n_grp, grp_labels, grp_stats, _ = cv2.connectedComponentsWithStats(grp_dil, connectivity=8)
        for gl in range(1, n_grp):
            gx = int(grp_stats[gl, cv2.CC_STAT_LEFT])
            gy = int(grp_stats[gl, cv2.CC_STAT_TOP])
            gw = int(grp_stats[gl, cv2.CC_STAT_WIDTH])
            gh = int(grp_stats[gl, cv2.CC_STAT_HEIGHT])
            sub_lbls = labels[gy : gy + gh, gx : gx + gw]
            sub_grp = grp_labels[gy : gy + gh, gx : gx + gw] == gl
            members = sorted({int(v) for v in np.unique(sub_lbls[sub_grp]) if v != 0 and v not in structural_labels})
            if len(members) < 2:
                continue
            member_set = set(members)
            m_boxes = [b for b in cand_inside if b[0] in member_set]
            if len(m_boxes) < 2:
                continue
            bx0 = min(b[1] for b in m_boxes)
            by0 = min(b[2] for b in m_boxes)
            bx1 = max(b[1] + b[3] for b in m_boxes)
            by1 = max(b[2] + b[4] for b in m_boxes)
            bw, bh = bx1 - bx0, by1 - by0
            if min(bw, bh) < 24 or max(bw, bh) > 140 or not (0.52 <= (bw / max(bh, 1)) <= 1.95):
                continue

            nearby_text = sum(
                1
                for o_lbl, ox, oy, ocw, och, _ in comp_bboxes
                if o_lbl not in member_set
                and o_lbl != main_lbl
                and (ox >= mx and oy >= my and ox + ocw <= mx + mw and oy + och <= my + mh)
                and abs((oy + och * 0.5) - (by0 + bh * 0.5)) < max(bh, och) * 0.55
                and abs((ox + ocw * 0.5) - (bx0 + bw * 0.5)) < max(bw, bh) * 2.5
                and och < 65
            )
            if nearby_text > 0:
                continue

            k_c = max(13, min(29, int(round(0.48 * min(bw, bh))) | 1))
            roi = np.isin(labels[by0:by1, bx0:bx1], list(member_set)).astype(np.uint8) * 255
            roi_pad = cv2.copyMakeBorder(roi, k_c, k_c, k_c, k_c, cv2.BORDER_CONSTANT, value=0)
            roi_closed = cv2.morphologyEx(
                roi_pad, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_c, k_c))
            )
            rc, rh = cv2.findContours(roi_closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            coalesced_ok = False
            if rh is not None:
                min_cav_c = max(120.0, 0.20 * bw * bh)
                for ri, r_ent in enumerate(rh[0]):
                    if r_ent[3] != -1:
                        ca = float(cv2.contourArea(rc[ri]))
                        cp = float(cv2.arcLength(rc[ri], True))
                        circ_c = 4.0 * math.pi * ca / (cp * cp + 1e-6)
                        if ca >= min_cav_c and circ_c >= 0.48:
                            coalesced_ok = True
                            break
            if coalesced_ok:
                for ml in member_set:
                    structural_labels.add(ml)
                    candidate_glyph_mask[labels == ml] = 0

    structural_mask = np.zeros_like(binary_ink)
    for lbl in structural_labels:
        structural_mask[labels == lbl] = 255

    text_regions = _group_text_regions(candidate_glyph_mask, clean_gray, is_lined_paper=is_lined_paper)
    return structural_mask, text_regions


class OpenCvPreprocessor(ImagePreprocessor):
    """Deterministic OpenCV preprocessing stage for paper sketch photos & scans."""

    MAX_SIDE_PX: int = 1800

    def preprocess(
        self,
        image: RawSketchImage,
        config: VectorizationConfig | None = None,
    ) -> PreprocessedSketch:
        cfg = config or VectorizationConfig()
        bgr = read_image(image.source_path)
        if bgr is None:
            raise ValueError(f"Failed to read sketch image: {image.source_path}")

        orig_h, orig_w = bgr.shape[:2]
        scale_factor = 1.0
        max_dim = max(orig_h, orig_w)
        if max_dim > self.MAX_SIDE_PX:
            scale_factor = self.MAX_SIDE_PX / float(max_dim)
            bgr = cv2.resize(
                bgr,
                (int(round(orig_w * scale_factor)), int(round(orig_h * scale_factor))),
                interpolation=cv2.INTER_AREA,
            )

        perspective_corrected = False
        if cfg.enable_deskew:
            bgr, perspective_corrected = _detect_and_warp_page_quad(bgr)

        norm_gray, binary_ink, is_lined_paper = _normalize_illumination_and_binarize(bgr)
        structural_mask, text_regions = _separate_structural_and_text(
            binary_ink,
            norm_gray,
            is_lined_paper=is_lined_paper,
        )

        h, w = norm_gray.shape[:2]
        return PreprocessedSketch(
            source_image=image,
            width_px=int(w),
            height_px=int(h),
            scale_factor=scale_factor,
            perspective_corrected=perspective_corrected,
            normalized_gray=norm_gray,
            binary_ink=binary_ink,
            structural_mask=structural_mask,
            text_regions=text_regions,
        )

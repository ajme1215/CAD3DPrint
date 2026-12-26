"""Deterministic paper-sketch label reading: text blobs, crop preprocessing and batched Tesseract runs.

Zero AI / ML: OpenCV morphology + the local Tesseract binary only.

Pipeline (``read_label_blobs``):

1. ``build_text_ink`` -- the binary ink with the sketch geometry taken out: outline / hole strokes are removed by
   geodesic reconstruction from the preprocessor's structural mask (only ink *connected* to a drawn edge goes, so a
   label written close to an edge keeps its glyphs), and long straight strokes (dimension shafts, extension lines,
   pseudo-3D flange lines) by oriented morphological openings.
2. ``find_label_blobs`` -- glyphs grouped into one blob per written label (word-sized dilation scaled from the
   median glyph height).
3. ``crop_variants`` -- per blob: pad, deskew (projection-profile search), scale (small hand-print is upscaled
   3-4x, very large print is reduced to a size Tesseract reads well) and binarize three ways (clean ink mask, Otsu,
   adaptive).
4. ``TesseractBatchRunner`` -- every crop of every blob goes to **one** Tesseract launch per configuration (a list
   file of PNGs, TSV output with ``page_num`` per crop); the configurations run in parallel. A photo costs ~8
   process launches instead of ~80 (process creation is slow on machines with real-time antivirus scanning).
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from sketch_ingest.image_files import write_png

# Characters a dimension label is made of (the whitelist of the restricted configurations).
DIMENSION_WHITELIST = "0123456789.,mMcinDIARx"

# (name, Tesseract arguments). Dictionaries are switched off everywhere: labels are not words.
TESSERACT_CONFIGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("psm7_wl", ("--psm", "7", "-c", f"tessedit_char_whitelist={DIMENSION_WHITELIST}")),
    ("psm8_wl", ("--psm", "8", "-c", f"tessedit_char_whitelist={DIMENSION_WHITELIST}")),
    ("psm6_wl", ("--psm", "6", "-c", f"tessedit_char_whitelist={DIMENSION_WHITELIST}")),
    ("psm7_open", ("--psm", "7")),
)
# The number of a label read apart from its unit (``split_label_crops``): a wavy "mm" spoils the read of the digits
# beside it, so each part is read alone with only the characters it can hold.
NUMBER_CONFIGS: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
    (f"num_psm{m}", ("--psm", str(m), "-c", "tessedit_char_whitelist=0123456789.")) for m in (7, 8)
)
UNIT_CONFIGS: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
    (f"unit_psm{m}", ("--psm", str(m), "-c", "tessedit_char_whitelist=mMcinDIA")) for m in (7, 8)
)
MAX_NUMBER_GLYPHS = 4  # the number / unit split is tried after each of the first glyphs
_NO_DICT = ("-c", "load_system_dawg=0", "-c", "load_freq_dawg=0")

TARGET_TEXT_HEIGHT_PX = 56.0  # glyph height the crops are scaled to (Tesseract reads ~30-60 px caps best)
MAX_UPSCALE = 4.0
MIN_SCALE = 0.35


@dataclass(slots=True)
class LabelBlob:
    """One written label: its ink (geometry removed) and the matching gray-level crop."""

    id: str
    bbox_px: tuple[int, int, int, int]  # (x, y, w, h) in the preprocessed image
    ink: np.ndarray  # uint8, 255 = ink of this label only, same size as bbox
    gray: np.ndarray  # normalized gray crop of the bbox
    glyph_h: float  # median glyph height (px)
    n_glyphs: int  # connected components in the label
    shapes: list["GlyphShape"] = field(default_factory=list)  # per glyph, left to right


@dataclass(slots=True)
class OcrRead:
    """One Tesseract read of one crop variant."""

    text: str
    confidence: float  # 0..1, character-weighted mean of the word confidences
    variant: str
    config: str


@dataclass(slots=True)
class BlobReads:
    """All reads of one blob."""

    blob: LabelBlob
    reads: list[OcrRead] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------------------------
# Text ink
# ---------------------------------------------------------------------------------------------------------------


def estimate_stroke_px(ink: np.ndarray) -> float:
    """Typical pen stroke width (px): twice the median distance-transform value on the stroke ridges (local
    maxima), so large filled areas (a dark desk edge) hardly count. Hairlines (ruled paper lines left in the
    ink, <= 2 px wide) are ignored when there are real pen strokes too."""
    if ink is None or not np.any(ink):
        return 3.0
    dist = cv2.distanceTransform((ink > 0).astype(np.uint8), cv2.DIST_L2, 3)
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (dist > 0)
    vals = dist[ridge]
    if vals.size == 0:
        return 3.0
    pen = vals[vals >= 1.5]
    if pen.size >= 0.2 * vals.size:
        vals = pen
    return float(max(2.0, min(30.0, 2.0 * float(np.median(vals)))))


def _ellipse(d: int) -> np.ndarray:
    d = max(1, int(d)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def geometry_ink(ink: np.ndarray, structural: np.ndarray, stroke: float) -> np.ndarray:
    """Ink belonging to the drawn geometry: geodesic reconstruction of the ink from the structural mask, limited
    to a band of ~2 stroke widths around it (a label merely *near* an edge is not taken)."""
    if structural is None or not np.any(structural):
        return np.zeros_like(ink)
    seed = cv2.bitwise_and(ink, cv2.dilate(structural, _ellipse(5)))
    reach = int(round(2.0 * stroke)) + 3
    allowed = cv2.bitwise_and(ink, cv2.dilate(structural, _ellipse(2 * reach + 1)))
    k3 = _ellipse(3)
    cur = seed
    for _ in range(reach + 2):
        nxt = cv2.bitwise_and(cv2.dilate(cur, k3), allowed)
        if np.array_equal(nxt, cur):
            break
        cur = nxt
    return cv2.bitwise_or(cur, seed)


def _rotate_keep(img: np.ndarray, angle_deg: float, *, border: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Rotate about the center into an enlarged canvas; returns (rotated, inverse affine matrix)."""
    h, w = img.shape[:2]
    c = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(c, angle_deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(math.ceil(h * sin + w * cos)), int(math.ceil(h * cos + w * sin))
    m[0, 2] += nw / 2.0 - c[0]
    m[1, 2] += nh / 2.0 - c[1]
    rot = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=border)
    inv = cv2.invertAffineTransform(m)
    return rot, inv


def long_line_mask(ink: np.ndarray, min_len: int, *, step_deg: float = 3.0, work_scale: float = 0.5) -> np.ndarray:
    """Ink pixels of straight strokes at least ``min_len`` px long, in any direction (dimension shafts,
    extension lines, arrow shafts, pseudo-3D edges). A 1-px probe of that length is opened at every
    ``step_deg``; hand-drawn lines wobble, so the probe only has to fit inside the stroke. Runs at
    ``work_scale`` (half resolution) for speed: strokes stay connected there."""
    h, w = ink.shape[:2]
    small = cv2.resize(ink, None, fx=work_scale, fy=work_scale, interpolation=cv2.INTER_AREA)
    small = (small > 63).astype(np.uint8) * 255
    sh, sw = small.shape[:2]
    probe = max(9, int(round(min_len * work_scale)))
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (probe, 1))
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, probe))
    acc = cv2.morphologyEx(small, cv2.MORPH_OPEN, k_h) | cv2.morphologyEx(small, cv2.MORPH_OPEN, k_v)
    a = step_deg
    while a < 90.0 - 1e-6:
        for ang in (a, -a):
            rot, inv = _rotate_keep(small, ang)
            opened = cv2.morphologyEx(rot, cv2.MORPH_OPEN, k_h)
            if np.any(opened):
                acc |= cv2.warpAffine(opened, inv, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        a += step_deg
    if not np.any(acc):
        return np.zeros_like(ink)
    full = cv2.resize(acc, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.bitwise_and(cv2.dilate(full, _ellipse(3)), ink)


@dataclass(slots=True)
class TextInk:
    """Text-only ink of a sketch and the parts that were taken out of it."""

    ink: np.ndarray  # labels only
    removed: np.ndarray  # geometry + long straight strokes (whitened in the gray crops too)
    stroke_px: float
    glyph_h: float  # median glyph height (px)


def _glyph_heights(ink: np.ndarray, stroke: float) -> list[int]:
    h, w = ink.shape[:2]
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    lo, hi = 2.5 * stroke, 0.15 * max(h, w)
    return [int(stats[i, cv2.CC_STAT_HEIGHT]) for i in range(1, n) if lo <= stats[i, cv2.CC_STAT_HEIGHT] <= hi
            and stats[i, cv2.CC_STAT_WIDTH] <= 4 * stats[i, cv2.CC_STAT_HEIGHT]]


def build_text_ink(binary_ink: np.ndarray, structural_mask: np.ndarray | None) -> TextInk:
    """Binary ink minus the drawn geometry and minus long straight strokes."""
    ink = (np.asarray(binary_ink) > 0).astype(np.uint8) * 255
    stroke = estimate_stroke_px(ink)
    struct = (np.asarray(structural_mask) > 0).astype(np.uint8) * 255 if structural_mask is not None else None
    geom = geometry_ink(ink, struct, stroke) if struct is not None else np.zeros_like(ink)
    rest = cv2.bitwise_and(ink, cv2.bitwise_not(geom))
    heights = _glyph_heights(rest, stroke)
    gh75 = float(np.percentile(heights, 75)) if heights else 8.0 * stroke
    # Longer than any straight stroke of a glyph ("1", "I", the stem of "D" are ~1 glyph height)
    min_len = int(round(max(40.0, 1.6 * gh75, 10.0 * stroke)))
    lines = long_line_mask(rest, min_len)
    removed = cv2.bitwise_or(geom, lines)
    text = cv2.bitwise_and(ink, cv2.bitwise_not(removed))
    # heal glyphs cut by a removed thin line (a ruled line through an "8"): give back removed line pixels that
    # bridge a short gap of glyph ink straight across the line
    k = max(5, int(round(stroke)) + 2)
    bridged = cv2.morphologyEx(text, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    bridged |= cv2.morphologyEx(text, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    text |= cv2.bitwise_and(bridged, cv2.bitwise_and(lines, cv2.bitwise_not(geom)))
    heights = _glyph_heights(text, stroke)
    glyph_h = float(np.median(heights)) if heights else 6.0 * stroke
    return TextInk(ink=text, removed=removed, stroke_px=stroke, glyph_h=glyph_h)


# ---------------------------------------------------------------------------------------------------------------
# Blobs
# ---------------------------------------------------------------------------------------------------------------


def _component_is_line(pts_xy: np.ndarray, stroke: float, glyph_h: float) -> bool:
    """A long thin stroke (any direction): long side >= 2 glyph heights, short side about a stroke."""
    if pts_xy.shape[0] < 5:
        return False
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts_xy.astype(np.float32))
    long_s, short_s = max(rw, rh), min(rw, rh)
    return long_s >= 2.0 * glyph_h and short_s <= max(2.2 * stroke, 0.3 * glyph_h)


def find_label_blobs(text: TextInk, gray: np.ndarray) -> list[LabelBlob]:
    """Group text glyphs into one blob per written label line.

    Components that cannot be glyphs are dropped first: specks, anything touching the image border (desk,
    page edge), ruled-line dashes, long thin strokes in any direction, and shapes far larger than the glyphs.
    Glyphs are then joined along the writing direction (horizontal gap < ~0.9 glyph height) but only barely
    across lines, so a two-line label ("10MM" over "DIA") gives two blobs that the parser joins again."""
    ink = text.ink
    h, w = ink.shape[:2]
    stroke, gh = text.stroke_px, text.glyph_h
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    min_area = max(12.0, 0.8 * stroke * stroke)
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        x, y, cw, ch, area = (int(v) for v in stats[i, :5])
        if area < min_area:
            continue
        if x <= 1 or y <= 1 or x + cw >= w - 1 or y + ch >= h - 1:
            continue  # page border / desk
        if ch <= 1.8 * stroke and cw >= 4 * ch:
            continue  # ruled-line dash
        if max(cw, ch) > 5.0 * gh:
            continue  # far bigger than any glyph (frame, scribble)
        if max(cw, ch) >= 2.0 * gh:
            ys, xs = np.nonzero(labels[y : y + ch, x : x + cw] == i)
            if _component_is_line(np.column_stack([xs, ys]), stroke, gh):
                continue
        keep[i] = True
    if not np.any(keep):
        return []
    kept = np.where(keep[labels], 255, 0).astype(np.uint8)

    kx = max(5, int(round(0.9 * gh)))
    ky = max(3, int(round(0.15 * gh)))
    grp = cv2.dilate(kept, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
    ng, glabels, gstats, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)

    blobs: list[LabelBlob] = []
    gray_arr = np.asarray(gray)

    def _add_blob(mask: np.ndarray, ox: int, oy: int) -> None:
        nb, _, bstats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        tall = [int(bstats[j, cv2.CC_STAT_HEIGHT]) for j in range(1, nb) if bstats[j, cv2.CC_STAT_HEIGHT] >= 2.0 * stroke]
        n_glyphs = len(tall)
        ys, xs = np.nonzero(mask)
        if xs.size == 0 or n_glyphs == 0:
            return
        blob_gh = float(np.median(tall))
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        tw, th = x1 - x0, y1 - y0
        if th < max(8, 2.0 * stroke) or tw < max(6, 1.5 * stroke):
            return
        if tw > 0.6 * w or th > 0.4 * h:
            return
        pad = int(round(max(6.0, 0.35 * blob_gh)))
        bx0, by0 = max(0, ox + x0 - pad), max(0, oy + y0 - pad)
        bx1, by1 = min(w, ox + x1 + pad), min(h, oy + y1 + pad)
        blob_ink = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
        blob_ink[(oy + y0) - by0 : (oy + y1) - by0, (ox + x0) - bx0 : (ox + x1) - bx0] = mask[y0:y1, x0:x1]
        blobs.append(
            LabelBlob(
                id="",
                bbox_px=(bx0, by0, bx1 - bx0, by1 - by0),
                ink=blob_ink,
                gray=gray_arr[by0:by1, bx0:bx1].copy(),
                glyph_h=blob_gh,
                n_glyphs=n_glyphs,
            )
        )

    for g in range(1, ng):
        gx, gy, gw, gh_box = (int(v) for v in gstats[g, :4])
        sub = cv2.bitwise_and(
            kept[gy : gy + gh_box, gx : gx + gw],
            np.where(glabels[gy : gy + gh_box, gx : gx + gw] == g, 255, 0).astype(np.uint8),
        )
        nb, blab, bstats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        tall = [int(bstats[j, cv2.CC_STAT_HEIGHT]) for j in range(1, nb) if bstats[j, cv2.CC_STAT_HEIGHT] >= 2.0 * stroke]
        blob_gh = float(np.median(tall)) if tall else 0.0
        # flat dashes beside the glyphs (leftover bits of a sketch line) are not characters
        for j in range(1, nb):
            bw_j, bh_j = int(bstats[j, cv2.CC_STAT_WIDTH]), int(bstats[j, cv2.CC_STAT_HEIGHT])
            if blob_gh > 0 and bh_j < 0.35 * blob_gh and bw_j > 2.2 * bh_j:
                sub[blab == j] = 0
        for part in split_writing_lines(sub, blob_gh, stroke):
            _add_blob(part, gx, gy)
    blobs.sort(key=lambda b: (b.bbox_px[1], b.bbox_px[0]))
    for i, b in enumerate(blobs, start=1):
        b.id = f"lbl_{i}"
    return blobs


def split_writing_lines(mask: np.ndarray, glyph_h: float, stroke: float) -> list[np.ndarray]:
    """Split a glyph group into writing lines: a robust (Theil-Sen) line through the glyph centers keeps the
    glyphs on the main writing line; glyphs well off it (an arrow above the text, a second text line such as
    "DIA" under "10MM") go to a second group, split again recursively. A group of < 3 glyphs is kept whole."""
    nb, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    glyphs = [j for j in range(1, nb) if stats[j, cv2.CC_STAT_HEIGHT] >= 2.0 * stroke]
    if len(glyphs) < 3 or glyph_h <= 0:
        return [mask]
    pts = [(float(cents[j][0]), float(cents[j][1])) for j in glyphs]
    slopes = [
        (pts[b][1] - pts[a][1]) / (pts[b][0] - pts[a][0])
        for a in range(len(pts))
        for b in range(a + 1, len(pts))
        if abs(pts[b][0] - pts[a][0]) >= 0.5 * glyph_h
    ]
    slope = float(np.median(slopes)) if slopes else 0.0
    slope = max(-0.7, min(0.7, slope))  # writing lines slant at most ~35 deg
    icpt = float(np.median([y - slope * x for x, y in pts]))
    off = {j for j, (x, y) in zip(glyphs, pts) if abs(y - (slope * x + icpt)) > 0.75 * glyph_h}
    if not off or len(off) == len(glyphs):
        return [mask]
    main = mask.copy()
    rest = np.zeros_like(mask)
    for j in off:
        main[lab == j] = 0
        rest[lab == j] = 255
    # small bits (dots, accents) go with the main line
    return [main, *split_writing_lines(rest, glyph_h, stroke)]


class GlyphShape(NamedTuple):
    loops: int  # enclosed loops (holes) of the glyph
    thinness: float  # short / long side of its minimum-area rectangle (~0.1-0.35 for a "1")
    stacked: bool  # two loops one after the other along the glyph's long axis (an 8, not a slashed 0)
    loop_fills: bool = False  # a single loop as big as the glyph (a 0); the loop of a 6 / 9 leaves room for the tail


def _loops_stacked(hole_cnts: list[np.ndarray], axis: np.ndarray) -> bool:
    """True when two holes follow each other along ``axis`` (an 8: the loops overlap by at most a quarter of the
    smaller one); the two halves of a slashed zero overlap along the long axis almost completely."""
    spans = []
    for c in hole_cnts:
        proj = c.reshape(-1, 2).astype(np.float64) @ axis
        spans.append((float(proj.min()), float(proj.max())))
    (a0, a1), (b0, b1) = spans
    overlap = max(0.0, min(a1, b1) - max(a0, b0))
    return overlap <= 0.25 * max(1.0, min(a1 - a0, b1 - b0))


LOOP_FILL_LONG, LOOP_FILL_SHORT = 0.7, 0.6  # shares of the glyph's longer / shorter side that the loop of a 0 covers


def _loop_fills(hole: np.ndarray, w: int, h: int) -> bool:
    """True when the only loop of a ``w`` x ``h`` glyph fills it (a 0, also one whose ends overlap a little). The loop
    of a 6 or 9 covers about half of it in the direction of the tail, however the glyph is turned."""
    _, _, lw, lh = cv2.boundingRect(hole)
    along, across = (lh / h, lw / w) if h >= w else (lw / w, lh / h)
    return along >= LOOP_FILL_LONG and across >= LOOP_FILL_SHORT


def _label_glyphs(ink: np.ndarray, stroke: float) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """(label image, component stats, components at least 2 strokes tall from left to right) of a label's ink."""
    nb, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    glyphs = sorted(
        (j for j in range(1, nb) if stats[j, cv2.CC_STAT_HEIGHT] >= 2.0 * stroke),
        key=lambda j: stats[j, cv2.CC_STAT_LEFT] + 0.5 * stats[j, cv2.CC_STAT_WIDTH],
    )
    return lab, stats, glyphs


def glyph_shapes(ink: np.ndarray, stroke: float) -> list[GlyphShape]:
    """The shape of each glyph of a label, left to right. Glyphs are components >= 2 strokes tall; loops smaller
    than about a stroke width (pen texture) are not counted. Rotation independent."""
    lab, stats, glyphs = _label_glyphs(ink, stroke)
    min_hole = max(6.0, (0.8 * stroke) ** 2)
    shapes: list[GlyphShape] = []
    for j in glyphs:
        x, y, w, h = (int(v) for v in stats[j, :4])
        comp = np.where(lab[y : y + h, x : x + w] == j, 255, 0).astype(np.uint8)
        comp = cv2.copyMakeBorder(comp, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        holes = []
        if hier is not None:
            holes = [cnts[k] for k, hh in enumerate(hier[0]) if hh[3] != -1 and cv2.contourArea(cnts[k]) >= min_hole]
        ys, xs = np.nonzero(comp)
        pts = np.column_stack([xs, ys]).astype(np.float64)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts.astype(np.float32))
        # long axis of the glyph (principal component of its ink)
        cov = np.cov((pts - pts.mean(axis=0)).T)
        evals, evecs = np.linalg.eigh(cov)
        axis = evecs[:, int(np.argmax(evals))]
        stacked = len(holes) == 2 and _loops_stacked(holes, axis)
        fills = len(holes) == 1 and _loop_fills(holes[0], w, h)
        shapes.append(GlyphShape(len(holes), float(min(rw, rh) / max(rw, rh, 1e-6)), stacked, fills))
    return shapes


_LOOP_DIGIT_READS = set("0OoQDU6Gb9gqB3")  # what Tesseract reads for a hand-written 8
_ZERO_MISREADS = set("69Gbgq")  # ... and for a hand-written 0 whose ends overlap a little
_BAR_DIGIT_READS = set(r"47/\(){}[]|!lIjJtTf")  # ... and for a hand-written 1 (often with a hook)
THIN_GLYPH = 0.4


def fix_digit_shapes(text: str, shapes: Sequence[GlyphShape]) -> str:
    """OpenCV check of Tesseract's digits in the leading number of a read, matched to the glyphs left to right:
    a glyph with two loops stacked along its long axis is an 8 ("60" -> "80"; a slashed 0 also has two loops,
    but side by side), a glyph that is all one loop is a 0 ("56" -> "50": the loop of a 6 or 9 leaves room for the
    tail), and a thin glyph without loops in a number of 2+ characters is a 1 ("40" -> "10"). Only
    a run that starts with a digit or a bar-like mark ("|", "/", "(") is checked (never a "DIA" / "R" prefix),
    and nothing changes when the run has more characters than the label has glyphs."""
    m = re.match(r"\s*([0-9/\\(){}\[\]|!][0-9OoQDUSsBZzGbgqTlI|!jJtf/\\(){}\[\]]*)", text)
    if not m or len(m.group(1)) > len(shapes):
        return text
    run = list(m.group(1))
    for i, ch in enumerate(run):
        shape = shapes[i]
        if shape.loops == 2 and shape.stacked and ch in _LOOP_DIGIT_READS:
            run[i] = "8"
        elif shape.loop_fills and ch in _ZERO_MISREADS:
            run[i] = "0"
        elif len(run) > 1 and shape.loops == 0 and shape.thinness <= THIN_GLYPH and ch in _BAR_DIGIT_READS:
            # (not a lone stroke: a single "|" / "/" is a tick or arrow shaft far more often than a "1")
            run[i] = "1"
    fixed = "".join(run)
    if fixed == m.group(1):
        return text
    return text[: m.start(1)] + fixed + text[m.end(1) :]


_UNIT_ONLY_RE = re.compile(r"(?P<unit>mm|cm|in)?(?P<dia>di?a)?", re.IGNORECASE)
MIN_UNIT_CONF = 0.10  # a unit read less surely than this does not show where the number ends


def _clean_unit(text: str) -> str:
    """"mm", "mm DIA", "DIA" ... when the text is nothing but a unit and / or DIA, else ""."""
    m = _UNIT_ONLY_RE.fullmatch(text.replace(" ", ""))
    if m is None or not m.group(0):
        return ""
    return " ".join(w for w in ((m.group("unit") or "").lower(), "DIA" if m.group("dia") else "") if w)


def join_split_reads(
    by_split: dict[int, tuple[list[tuple[str, float]], list[tuple[str, float]]]], shapes: Sequence[GlyphShape]
) -> list[tuple[str, float]]:
    """Whole-label reads from the numbers and units of one label that were read apart.

    ``by_split``: glyphs in the number -> (number reads, unit reads), each a (text, confidence) list. The number ends
    where the rest reads as a clean unit: the split with the fullest one ("mm DIA" before "DIA"), then the surest. The
    number must have one digit per glyph; when most reads there say otherwise, or a glyph has more loops than any
    digit, the split says nothing. Digits are never made up. A joined read is as sure as its weaker part."""
    best: tuple[int, float, int, str] | None = None
    for k, (_, units) in by_split.items():
        for text, conf in units:
            unit = _clean_unit(text)
            if unit and conf >= MIN_UNIT_CONF:
                cand = (len(unit.split()), conf, k, unit)
                best = cand if best is None or cand > best else best
    if best is None:
        return []
    _, unit_conf, k, unit = best
    if any(s.loops > 2 for s in shapes[:k]):
        return []
    numbers = [(t.replace(" ", "").strip("."), c) for t, c in by_split[k][0]]
    numbers = [(t, c) for t, c in numbers if t.isdigit()]
    fitting = [(t, c) for t, c in numbers if len(t) == k]
    if 2 * len(fitting) <= len(numbers):
        return []
    return [(f"{fix_digit_shapes(t, shapes[:k])} {unit}", min(c, unit_conf)) for t, c in fitting]

# ---------------------------------------------------------------------------------------------------------------
# Orientation
# ---------------------------------------------------------------------------------------------------------------

MAX_SLANT_DEG = 35.0


def baseline_angle(ink: np.ndarray, glyph_h: float) -> float | None:
    """Slant of the writing line from the glyph bottoms (Theil-Sen: median of pairwise slopes), in the
    ``cv2.getRotationMatrix2D`` sense (rotating the crop by it levels the text). ``None`` with < 2 glyphs."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    pts = [
        (stats[i, cv2.CC_STAT_LEFT] + 0.5 * stats[i, cv2.CC_STAT_WIDTH], float(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]))
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_HEIGHT] >= 0.5 * glyph_h
    ]
    slopes = [
        (pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0])
        for i in range(len(pts))
        for j in range(i + 1, len(pts))
        if abs(pts[j][0] - pts[i][0]) >= 0.5 * glyph_h
    ]
    if not slopes:
        return None
    return math.degrees(math.atan(float(np.median(slopes))))


def principal_angle(ink: np.ndarray) -> float | None:
    """Direction of the ink's principal axis (deg, same sense as ``baseline_angle``) when clearly elongated."""
    ys, xs = np.nonzero(ink)
    if xs.size < 20:
        return None
    cov = np.cov(np.vstack([xs, ys]).astype(np.float64))
    evals, evecs = np.linalg.eigh(cov)
    if evals[0] <= 0 or evals[1] / evals[0] < 3.0:
        return None
    vx, vy = evecs[0, 1], evecs[1, 1]
    if vx < 0:
        vx, vy = -vx, -vy
    return math.degrees(math.atan2(vy, vx))


def orientation_candidates(blob: LabelBlob) -> list[tuple[int, float]]:
    """(rotation_k90, slant angle) pairs to read the blob at: level first, then the baseline and principal-axis
    slants when they differ by >= 4 deg. A tall blob of stacked glyphs is vertical text: read turned both ways."""
    _, _, w, h = blob.bbox_px
    k = 3 if (h > 1.6 * w and blob.n_glyphs >= 2) else 0
    base = _orient(blob.ink, k, 0.0, 0)
    cands: list[tuple[int, float]] = [(k, 0.0)]
    for a in (baseline_angle(base, blob.glyph_h), principal_angle(base)):
        if a is None or abs(a) > MAX_SLANT_DEG:
            continue
        if all(abs(a - c[1]) >= 4.0 for c in cands):
            cands.append((k, round(a, 1)))
    if k == 3:
        cands.append((1, 0.0))
    return cands


# ---------------------------------------------------------------------------------------------------------------
# Crop variants
# ---------------------------------------------------------------------------------------------------------------


def _orient(img: np.ndarray, rotation_k90: int, angle_deg: float, border: int) -> np.ndarray:
    if rotation_k90 == 1:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif rotation_k90 == 3:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if abs(angle_deg) > 1e-6:
        h, w = img.shape[:2]
        c = (w / 2.0, h / 2.0)
        m = cv2.getRotationMatrix2D(c, angle_deg, 1.0)
        cos, sin = abs(m[0, 0]), abs(m[0, 1])
        nw, nh = int(math.ceil(h * sin + w * cos)), int(math.ceil(h * cos + w * sin))
        m[0, 2] += nw / 2.0 - c[0]
        m[1, 2] += nh / 2.0 - c[1]
        img = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=border)
    return img


def crop_scale(glyph_h: float) -> float:
    """Scale factor for a crop: small hand-print is upscaled (up to 4x), very large print reduced."""
    return float(min(MAX_UPSCALE, max(MIN_SCALE, TARGET_TEXT_HEIGHT_PX / max(glyph_h, 1.0))))


def crop_variants(blob: LabelBlob, stroke_px: float, rotation_k90: int = 0, angle_deg: float = 0.0) -> list[tuple[str, np.ndarray]]:
    """Black-on-white crops of one blob, oriented and scaled: ``mask`` (the clean label ink, thickened when
    thin), ``otsu`` and ``adaptive`` (gray-level binarizations limited to the label's own ink neighborhood, so
    crossing sketch lines and neighboring labels stay out)."""
    ink = _orient(blob.ink, rotation_k90, angle_deg, 0)
    ink = (ink > 127).astype(np.uint8) * 255
    near = cv2.dilate(blob.ink, _ellipse(int(round(1.2 * stroke_px)) + 3))
    gray = blob.gray.copy()
    gray[near == 0] = 255
    gray = _orient(gray, rotation_k90, angle_deg, 255)

    scale = crop_scale(blob.glyph_h)
    interp = cv2.INTER_CUBIC if scale >= 1.0 else cv2.INTER_AREA
    pad = 24
    out: list[tuple[str, np.ndarray]] = []

    m = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    m = (m > 127).astype(np.uint8) * 255
    if stroke_px * scale < 4.0:
        m = cv2.dilate(m, _ellipse(3))
    out.append(("mask", cv2.copyMakeBorder(255 - m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)))

    g = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interp)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out.append(("otsu", cv2.copyMakeBorder(otsu, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)))

    block = max(15, int(round(1.2 * blob.glyph_h * scale)) | 1)
    adapt = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 10)
    out.append(("adaptive", cv2.copyMakeBorder(adapt, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)))
    return out


def _part_of_label(blob: LabelBlob, mask: np.ndarray, n_glyphs: int) -> LabelBlob:
    """The label cut down to the ink of ``mask`` (some of its glyphs)."""
    ys, xs = np.nonzero(mask)
    pad = int(round(max(6.0, 0.15 * blob.glyph_h)))
    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x1, y1 = int(xs.max()) + 1 + pad, int(ys.max()) + 1 + pad
    ink = mask[y0:y1, x0:x1]
    bx, by = blob.bbox_px[:2]
    return LabelBlob(
        blob.id, (bx + x0, by + y0, ink.shape[1], ink.shape[0]), ink, blob.gray[y0:y1, x0:x1], blob.glyph_h, n_glyphs
    )


def split_label_crops(blob: LabelBlob, stroke_px: float) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """(glyphs in the number, number crop, unit crop) for every place where the number of a level or
    slanted label may end. Text turned by 90 deg and labels of one glyph are not split."""
    lab, _, glyphs = _label_glyphs(blob.ink, stroke_px)
    out: list[tuple[int, np.ndarray, np.ndarray]] = []
    angles = [ang for k90, ang in orientation_candidates(blob) if k90 == 0]
    for k in range(1, min(MAX_NUMBER_GLYPHS, len(glyphs) - 1) + 1):
        parts = [
            _part_of_label(blob, np.where(np.isin(lab, js), 255, 0).astype(np.uint8), len(js))
            for js in (glyphs[:k], glyphs[k:])
        ]
        for ang in angles:
            crops = [crop_variants(p, stroke_px, 0, ang) for p in parts]
            out += [(k, num, unit) for (_, num), (_, unit) in zip(*crops)]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Batched Tesseract
# ---------------------------------------------------------------------------------------------------------------


def parse_tsv_pages(tsv: str) -> dict[int, tuple[str, float]]:
    """Tesseract TSV (several pages) -> {page_num: (text, confidence 0..1)}; words of a page are joined with
    spaces and the confidence is the character-weighted mean of the word confidences."""
    words: dict[int, list[tuple[str, float]]] = {}
    for line in tsv.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) < 12 or cols[0] != "5":
            continue
        txt = cols[11].strip()
        if not txt:
            continue
        try:
            page = int(cols[1])
            conf = float(cols[10])
        except ValueError:
            continue
        if conf < 0:
            continue
        words.setdefault(page, []).append((txt, conf / 100.0))
    out: dict[int, tuple[str, float]] = {}
    for page, ws in words.items():
        text = " ".join(t for t, _ in ws)
        n = sum(len(t) for t, _ in ws)
        conf = sum(len(t) * c for t, c in ws) / max(n, 1)
        out[page] = (text, float(conf))
    return out


class TesseractBatchRunner:
    """Runs many crops through Tesseract with one process launch per configuration (in parallel)."""

    def __init__(self, executable: str, tessdata_dir: str | None = None, *, timeout_s: float = 180.0) -> None:
        self.executable = executable
        self.tessdata_dir = tessdata_dir
        self.timeout_s = timeout_s

    def _cmd(self, list_file: str, args: tuple[str, ...]) -> list[str]:
        # it runs in the folder of the crops, so a path from here must be a full one
        program = os.path.abspath(self.executable) if os.path.dirname(self.executable) else self.executable
        cmd = [program, list_file, "stdout"]
        if self.tessdata_dir:
            cmd += ["--tessdata-dir", os.path.abspath(self.tessdata_dir)]
        cmd += ["-l", "eng", *args, *_NO_DICT, "tsv"]
        return cmd

    def run(
        self,
        images: Sequence[np.ndarray],
        configs: Sequence[tuple[str, tuple[str, ...]]] = TESSERACT_CONFIGS,
    ) -> dict[str, list[tuple[str, float]]]:
        """{config name: [(text, confidence) per image, in order]}; unread images give ``("", 0.0)``."""
        results: dict[str, list[tuple[str, float]]] = {name: [("", 0.0)] * len(images) for name, _ in configs}
        if not images:
            return results
        with tempfile.TemporaryDirectory(prefix="cad3d_ocr_") as tmp:
            paths = []
            for i, img in enumerate(images):
                paths.append(f"crop_{i:04d}.png")
                write_png(os.path.join(tmp, paths[-1]), img)
            # short names, and the folder as the working folder: Tesseract on Windows cannot open a folder like José
            list_file = "crops.txt"
            Path(tmp, list_file).write_text("\n".join(paths) + "\n", encoding="utf-8")
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            # one thread per launch: the configs already run side by side, and Tesseract's own threads busy-wait for
            # each other when the processor is shared (the same crops took 11 s instead of 0.1 s on a busy computer)
            env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
            procs = []
            try:
                for name, args in configs:
                    proc = subprocess.Popen(
                        self._cmd(list_file, args),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        creationflags=flags,
                        env=env,
                        cwd=tmp,
                    )
                    procs.append((name, proc))
                # the configs run in parallel, so they share one deadline (not timeout_s each, one after another)
                deadline = time.monotonic() + self.timeout_s
                for name, proc in procs:
                    try:
                        out, _ = proc.communicate(timeout=max(0.0, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        continue  # killed in the finally below
                    pages = parse_tsv_pages(out.decode("utf-8", errors="replace"))
                    results[name] = [pages.get(i + 1, ("", 0.0)) for i in range(len(images))]
            finally:
                # never leave a tesseract.exe behind (a later launch failed, or the deadline passed)
                for _, proc in procs:
                    if proc.poll() is None:
                        proc.kill()
                        proc.communicate()
        return results


def read_label_blobs(
    binary_ink: np.ndarray,
    structural_mask: np.ndarray | None,
    gray: np.ndarray,
    runner: TesseractBatchRunner,
) -> list[BlobReads]:
    """Find the label blobs of a sketch and read every crop variant (orientation x binarization) of each with
    every Tesseract configuration, all in one batch. Then the number and the unit of each label are read apart
    (``split_label_crops``) and joined (``join_split_reads``)."""
    text = build_text_ink(binary_ink, structural_mask)
    blobs = find_label_blobs(text, gray)
    images: list[np.ndarray] = []
    owners: list[tuple[int, str]] = []
    for bi, blob in enumerate(blobs):
        for k, ang in orientation_candidates(blob):
            for vname, img in crop_variants(blob, text.stroke_px, k, ang):
                images.append(img)
                owners.append((bi, f"r{k}a{ang:g}/{vname}"))
    results = runner.run(images)
    out = [BlobReads(blob=b) for b in blobs]
    for b in blobs:
        b.shapes = glyph_shapes(b.ink, text.stroke_px)
    for cname, reads in results.items():
        for (bi, vname), (txt, conf) in zip(owners, reads):
            if txt:
                txt = fix_digit_shapes(txt, blobs[bi].shapes)
                out[bi].reads.append(OcrRead(text=txt, confidence=conf, variant=vname, config=cname))

    splits = [(bi, *crop) for bi, blob in enumerate(blobs) for crop in split_label_crops(blob, text.stroke_px)]
    numbers = runner.run([num for _, _, num, _ in splits], NUMBER_CONFIGS)
    units = runner.run([unit for _, _, _, unit in splits], UNIT_CONFIGS)
    for bi, blob in enumerate(blobs):
        by_split: dict[int, tuple[list[tuple[str, float]], list[tuple[str, float]]]] = {}
        for i, (owner, k, *_) in enumerate(splits):
            if owner == bi:
                num_reads, unit_reads = by_split.setdefault(k, ([], []))
                num_reads += [reads[i] for reads in numbers.values()]
                unit_reads += [reads[i] for reads in units.values()]
        for txt, conf in join_split_reads(by_split, blob.shapes):
            out[bi].reads.append(OcrRead(text=txt, confidence=conf, variant="split", config="number+unit"))
    return out

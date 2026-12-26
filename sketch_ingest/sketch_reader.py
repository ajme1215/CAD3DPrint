"""Reads one hand-drawn view by combining a local vision model with deterministic shape detection.

Tuned on real photos with Qwen3-VL 4B and 8B (2026-12-22). What those runs showed, and how it is used here:

* The model copies handwriting well when it gets one tight crop and a short question, and badly when it has to
  fill one large form from the whole page. So it is asked two small questions: what is written, where are the holes.
* It writes the copied text before the number (property order in the schema), and the number is then checked
  against that text by ``parse_dimension_text``.
* Its coordinates are only roughly right, while closed loops in the ink are exact. So the model decides *what* is a
  hole (a "0" in "80" is a loop as well) and the ink decides *where* it is.

GUI-free: OpenCV, NumPy and the standard library only. The model client is passed in.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from cad_core.units import Unit
from sketch_ingest.blueprint import STEPS_FROM_DRAWING_NOTE
from sketch_ingest.ocr_dimensions import parse_dimension_text
from sketch_ingest.size_text import OTHER_UNIT, UNIT_MM, numbers_in

Box = tuple[int, int, int, int]  # x, y, w, h in pixels

# Longest side of the picture sent to the model. Larger costs minutes on a CPU and did not read better.
MODEL_IMAGE_SIDE_PX = 1024

READER_SYSTEM_PROMPT = (
    "You read hand-drawn mechanical sketches. Copy the handwriting exactly as written. "
    "Never invent a measurement that is not written."
)

LABELS_PROMPT = (
    "List every handwritten measurement on this sketch, one entry per label, even if several say the same. "
    "handwriting = the characters on the paper, such as 35 mm. "
    "overall_width = the horizontal size of the front face; overall_height = its vertical size; "
    "part_thickness = how thick the plate is, usually written with an arrow at the thin slanted side edge; "
    "hole_diameter = DIA or Ø, pointing at a hole; other = anything else. "
    "Leave out sizes that are not written."
)

LABELS_JSON_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "maxItems": 24,
            "items": {
                "type": "object",
                "properties": {
                    "handwriting": {"type": "string"},
                    "value": {"type": "number"},
                    "unit": {"type": "string", "enum": ["mm", "cm", "in", "none"]},
                    "measures": {
                        "type": "string",
                        "enum": ["overall_width", "overall_height", "part_thickness", "hole_diameter", "other"],
                    },
                },
                "required": ["handwriting", "value", "unit", "measures"],
            },
        },
    },
    "required": ["labels"],
}

HOLES_PROMPT = (
    'Locate the outline of the front face of the drawn part (label "plate outline") and every small hand-drawn '
    'circle on it (label "hole"). Digits such as the 0 in 10 or 80 are not holes. '
    "Report bbox_2d coordinates in JSON format."
)

HOLE_SIZES_PROMPT = " For each hole, size = the handwritten diameter whose arrow points at it."


def holes_json_schema(*, with_sizes: bool = False) -> dict[str, object]:
    """Schema of the "where are the holes" question; ``with_sizes`` when several diameters are written."""
    props: dict[str, object] = {
        "bbox_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
        "label": {"type": "string", "enum": ["plate outline", "hole"]},
    }
    if with_sizes:
        props["size"] = {"type": "string"}
    return {
        "type": "object",
        "properties": {
            "objects": {
                "type": "array",
                "maxItems": 32,
                "items": {"type": "object", "properties": props, "required": list(props)},
            },
        },
        "required": ["objects"],
    }


class VisionClient(Protocol):
    """The part of ``LocalVlmClient`` the reader needs."""

    def chat_json(self, system_prompt: str, user_prompt: str, **kwargs: object) -> dict[str, object]: ...


@dataclass(frozen=True, slots=True)
class Outline:
    """Front-face outline found in the ink."""

    box: Box
    polygon: tuple[tuple[int, int], ...]
    fill: float  # enclosed area / bounding-box area
    roundness: float  # 1.0 for a circle
    contour: np.ndarray  # OpenCV contour in image pixels
    corners: tuple[tuple[int, int], ...]  # top-left, top-right, bottom-right, bottom-left

    @property
    def is_rectangular(self) -> bool:
        """True for a rectangle, also one that is slanted by hand or by the camera angle."""
        if self.fill >= 0.90:
            return True
        x, y, w, h = self.box
        ideal = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
        near = all(abs(c[0] - i[0]) <= 0.12 * w and abs(c[1] - i[1]) <= 0.12 * h for c, i in zip(self.corners, ideal))
        quad_area = float(cv2.contourArea(np.array(self.corners, dtype=np.int32)))
        return near and self.fill * w * h >= 0.88 * quad_area

    @property
    def is_round(self) -> bool:
        return self.roundness > 0.88 and 0.85 <= self.box[2] / max(self.box[3], 1) <= 1.18 and self.fill < 0.87

    def contains(self, point: tuple[float, float]) -> bool:
        # Ink that touches the outline (an arrow, a hole near the edge) dents the contour, the corners stay put
        shape = np.array(self.corners, dtype=np.int32) if self.is_rectangular else self.contour
        return cv2.pointPolygonTest(shape, (float(point[0]), float(point[1])), False) > 0

    def straighten(self, point: tuple[float, float]) -> tuple[float, float]:
        """Move a point as if the slanted outline were its upright bounding box."""
        x, y, w, h = self.box
        upright = np.array([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(np.array(self.corners, dtype=np.float32), upright)
        moved = cv2.perspectiveTransform(np.array([[point]], dtype=np.float32), matrix)[0][0]
        return float(moved[0]), float(moved[1])


# ---------------------------------------------------------------------------
# Shapes in the ink
# ---------------------------------------------------------------------------


def _close(ink: np.ndarray, size: int) -> np.ndarray:
    if size <= 1:
        return ink
    return cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))


def _box_gap(a: Box, b: Box) -> float:
    dx = max(0, max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3]))
    return math.hypot(dx, dy)


def find_outlines(binary_ink: np.ndarray, *, max_outlines: int = 4) -> list[Outline]:
    """Largest closed areas in the ink, biggest first; pen gaps are bridged a little more until one closes.

    A thin area right beside a bigger one is the side of a slab drawn in 3D, not a view of its own.
    """
    ink = (np.asarray(binary_ink) > 0).astype(np.uint8) * 255
    h, w = ink.shape[:2]
    side = max(h, w)
    for frac in (0.0, 0.004, 0.008, 0.014, 0.022, 0.032, 0.045):
        size = int(round(frac * side)) | 1
        padded = cv2.copyMakeBorder(ink, size, size, size, size, cv2.BORDER_CONSTANT, value=0)
        contours, tree = cv2.findContours(_close(padded, size), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        found: list[Outline] = []
        for i, contour in enumerate(contours):
            if tree[0][i][3] == -1:
                continue
            area = float(cv2.contourArea(contour))
            x, y, bw, bh = cv2.boundingRect(contour)
            if area < 0.025 * h * w or min(bw, bh) < 0.06 * side:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            poly = cv2.approxPolyDP(contour, 0.02 * perimeter, True).reshape(-1, 2) - size
            points = contour.reshape(-1, 2) - size
            diag_sum, diag_diff = points[:, 0] + points[:, 1], points[:, 0] - points[:, 1]
            corner_ids = (diag_sum.argmin(), diag_diff.argmax(), diag_sum.argmax(), diag_diff.argmin())
            hull = cv2.convexHull(contour)
            hull_len = float(cv2.arcLength(hull, True))
            found.append(
                Outline(
                    box=(x - size, y - size, bw, bh),
                    polygon=tuple((int(px), int(py)) for px, py in poly),
                    fill=area / float(bw * bh),
                    roundness=4.0 * math.pi * float(cv2.contourArea(hull)) / max(hull_len * hull_len, 1e-6),
                    contour=(contour - size).astype(np.int32),
                    corners=tuple((int(points[k][0]), int(points[k][1])) for k in corner_ids),
                )
            )
        found.sort(key=lambda o: o.box[2] * o.box[3], reverse=True)
        if not found or found[0].box[2] * found[0].box[3] < 0.06 * h * w:
            continue
        kept: list[Outline] = []
        for out in found:
            if any(_box_gap(out.box, k.box) < 0.03 * side for k in kept):
                continue
            kept.append(out)
        return kept[:max_outlines]
    return []


def _merge_touching(boxes: list[Box], gap: int) -> list[Box]:
    """Join loop fragments (a ruled line through a hole splits it) as long as the result stays roundish."""
    boxes = sorted(set(boxes), key=lambda b: b[2] * b[3], reverse=True)
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if _box_gap(a, b) > gap:
                    continue
                x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                joined = (x0, y0, x1 - x0, y1 - y0)
                if 0.5 <= joined[2] / max(joined[3], 1) <= 2.0 and max(joined[2:]) <= 1.8 * max(*a[2:], *b[2:]):
                    boxes[i] = joined
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return boxes


def find_loops(binary_ink: np.ndarray, outline_box: Box, outline: Outline | None = None) -> list[Box]:
    """Small closed loops inside ``outline_box``: holes, but also the zeros of labels written on the part."""
    ink = (np.asarray(binary_ink) > 0).astype(np.uint8) * 255
    ox, oy, ow, oh = outline_box
    span = max(ow, oh)
    boxes: list[Box] = []
    for frac in (0.0, 0.006, 0.012):
        contours, tree = cv2.findContours(_close(ink, int(round(frac * span)) | 1), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        level: list[Box] = []
        for i, contour in enumerate(contours):
            if tree[0][i][3] == -1:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            cx, cy = x + 0.5 * bw, y + 0.5 * bh
            if not (ox < cx < ox + ow and oy < cy < oy + oh):
                continue
            if max(bw, bh) > 0.45 * min(ow, oh) or max(bw, bh) < 0.012 * span:
                continue
            level.append((x, y, bw, bh))
        for box in _merge_touching(level, gap=max(3, int(round(0.008 * span)))):
            cx, cy = box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]
            if any(math.dist((cx, cy), _center(k)) < 0.6 * max(*k[2:], *box[2:]) for k in boxes):
                continue  # already found with less closing, which gives the truer size
            if max(box[2:]) >= 0.02 * span and 0.45 <= box[2] / max(box[3], 1) <= 2.2:
                boxes.append(box)
    if outline is not None:
        boxes = [b for b in boxes if outline.contains(_center(b))]
    return boxes


def _center(box: Box) -> tuple[float, float]:
    return (box[0] + 0.5 * box[2], box[1] + 0.5 * box[3])


def match_holes(model_boxes: Sequence[Box], loops: Sequence[Box], outline_box: Box) -> list[tuple[Box, bool, int]]:
    """Place the holes the model reported on real loops: ``(box, is_exact, model box index or -1)``.

    Repeated reports of one hole are dropped. Holes in a drawing are usually mirrored about the middle, so a loop of
    the same size at the mirrored position of a found hole is taken as a hole the model missed.
    """
    ox, oy, ow, oh = outline_box
    span = max(ow, oh)
    wanted: list[tuple[int, Box]] = []
    for i, box in enumerate(model_boxes):
        cx, cy = _center(box)
        margin = 0.12 * span
        if not (ox - margin <= cx <= ox + ow + margin and oy - margin <= cy <= oy + oh + margin):
            continue
        if any(math.dist((cx, cy), _center(other)) < 0.05 * span for _, other in wanted):
            continue
        wanted.append((i, box))

    pairs = sorted(
        (math.dist(_center(box), _center(loop)), i, k)
        for i, box in wanted
        for k, loop in enumerate(loops)
    )
    loop_of: dict[int, int] = {}
    for dist, i, k in pairs:
        if dist <= 0.16 * span and i not in loop_of and k not in loop_of.values():
            loop_of[i] = k

    result: list[tuple[Box, bool, int]] = [(loops[k], True, i) for i, k in loop_of.items()]
    used = set(loop_of.values())
    for box, _exact, i in list(result):
        cx, cy = _center(box)
        size = max(box[2:])
        for mx, my in ((2 * ox + ow - cx, cy), (cx, 2 * oy + oh - cy), (2 * ox + ow - cx, 2 * oy + oh - cy)):
            near = [
                (math.dist((mx, my), _center(loop)), k)
                for k, loop in enumerate(loops)
                if k not in used and 0.6 <= max(loop[2:]) / size <= 1.67
            ]
            if near and min(near)[0] <= 0.07 * span:
                used.add(min(near)[1])
                result.append((loops[min(near)[1]], True, i))
    # A hole the ink shows no loop for: keep the model's place, unless it is a repeat of a matched hole or off the part
    for i, box in wanted:
        cx, cy = _center(box)
        inside = ox + 0.02 * span < cx < ox + ow - 0.02 * span and oy + 0.02 * span < cy < oy + oh - 0.02 * span
        if inside and i not in loop_of and not any(math.dist(_center(box), _center(b)) < 0.16 * span for b, _, _ in result):
            result.append((box, False, i))
    result.sort(key=lambda r: (_center(r[0])[1] > oy + 0.5 * oh, _center(r[0])[0]))
    return result


# ---------------------------------------------------------------------------
# What the labels say
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Label:
    text: str
    value: float
    unit: str  # "mm" | "in"
    measures: str
    confidence: float

    @property
    def mm(self) -> float:
        return self.value * (25.4 if self.unit == "in" else 1.0)

    def as_measurement(self) -> dict[str, object]:
        return {
            "value": self.value,
            "unit": self.unit,
            "raw_text": self.text,
            "confidence": self.confidence,
            "anchor_label": "",
        }


_OWN_WORDS_RE = re.compile(r"(overall_width|overall_height|part_thickness|hole_diameter)\s*[=:]")


# Words that make a size the thickness, whatever else it fits
_THICK_RE = re.compile(r"thk|thick|\bt\s*=", re.IGNORECASE)


def says_thickness(text: str) -> bool:
    return _THICK_RE.search(text) is not None


def _missing() -> dict[str, object]:
    return {"value": None, "unit": "mm", "raw_text": "", "confidence": 0.0, "anchor_label": ""}


def parse_labels(raw_labels: object, default_unit: Unit, page_unit: str = "") -> list[_Label]:
    """Clean the model's label list: drop sizes that are not written, trust the copied text over the number.

    A label without a unit is in the unit the model gives for it, else in ``page_unit`` ("mm", "cm", "in"), else in ``default_unit``.
    """
    page_unit = page_unit or ("in" if default_unit == Unit.INCH else "mm")
    labels: list[_Label] = []
    for raw in raw_labels if isinstance(raw_labels, list) else []:
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("handwriting", "")).strip()
        if _OWN_WORDS_RE.search(text):
            continue  # not handwriting: without a size on the sheet the model fills in the words and examples it was given
        value = raw.get("value")
        value = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0
        written = [u for _, u in numbers_in(text)]
        if OTHER_UNIT in written:
            continue  # feet, meters, an angle: not a size this part can take
        said_unit, measures = str(raw.get("unit", "none")), str(raw.get("measures", "other"))
        unit = said_unit if said_unit in UNIT_MM else page_unit
        parsed = parse_dimension_text(text, default_unit) if any(ch.isdigit() for ch in text) else None
        confidence = 0.95
        if parsed is not None and parsed.value > 0.0:
            read_mm = value * UNIT_MM[unit]
            if any(written):
                value, unit = parsed.value, "in" if parsed.unit == Unit.INCH else "mm"
            else:  # only a number on the paper
                value = parsed.value
                if unit != page_unit:
                    confidence = 0.6
            if abs(read_mm - value * UNIT_MM[unit]) > 0.02 * max(value * UNIT_MM[unit], 1e-6):
                confidence = 0.6
            if parsed.prefix == "radius" and measures in ("hole_diameter", "overall_width", "overall_height"):
                value, confidence = 2.0 * value, 0.6
        elif value > 0.0:
            confidence = 0.7  # a number without readable text behind it
            text = f"{value:g} {unit}"
        else:
            continue
        if unit == "cm":
            value, unit = 10.0 * value, "mm"
        labels.append(_Label(text, value, unit, measures, confidence))
    return labels


def choose_overall_size(
    labels: Sequence[_Label],
    drawn_aspect: float | None,
) -> tuple[_Label | None, _Label | None, list[str]]:
    """Pick the width and height that fit the drawn proportions; returns ``(width, height, notes)``."""
    widths = [lb for lb in labels if lb.measures == "overall_width"]
    heights = [lb for lb in labels if lb.measures == "overall_height"]
    notes: list[str] = []
    if not widths or not heights:
        pick = lambda group: max(group, key=lambda lb: lb.mm) if group else None  # noqa: E731
        return pick(widths), pick(heights), notes
    if drawn_aspect is None:
        return max(widths, key=lambda lb: lb.mm), max(heights, key=lambda lb: lb.mm), notes

    def error(w: _Label, h: _Label) -> float:
        return abs(math.log((w.mm / h.mm) / drawn_aspect))

    best = min(((w, h) for w in widths for h in heights), key=lambda p: (round(error(*p), 2), -p[0].mm))
    swapped = min(((h, w) for w in widths for h in heights), key=lambda p: error(*p))
    if error(*best) > math.log(1.45) and error(*swapped) < math.log(1.25):
        best = swapped
        notes.append("Width and height were swapped to match the drawn proportions. Please check them.")
        for lb in best:
            lb.confidence = min(lb.confidence, 0.7)
    return best[0], best[1], notes


def _most_common(labels: Sequence[_Label]) -> _Label | None:
    if not labels:
        return None
    top = Counter(round(lb.mm, 3) for lb in labels).most_common(1)[0][0]
    return next(lb for lb in labels if round(lb.mm, 3) == top)


# ---------------------------------------------------------------------------
# One view
# ---------------------------------------------------------------------------


def model_image(bgr: np.ndarray) -> np.ndarray:
    scale = MODEL_IMAGE_SIDE_PX / float(max(bgr.shape[:2]))
    size = (max(1, round(bgr.shape[1] * scale)), max(1, round(bgr.shape[0] * scale)))
    return cv2.resize(bgr, size, interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)


def _snap_polygon(polygon: Sequence[Sequence[float]], tol_deg: float = 12.0) -> list[tuple[float, float]]:
    """Make nearly horizontal / vertical edges exactly so (both ends move to the edge's middle)."""
    pts = [[float(x), float(y)] for x, y in polygon]
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        angle = abs(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))) % 180.0
        if min(angle, 180.0 - angle) <= tol_deg:
            a[1] = b[1] = 0.5 * (a[1] + b[1])
        elif abs(angle - 90.0) <= tol_deg:
            a[0] = b[0] = 0.5 * (a[0] + b[0])
    return [(x, y) for x, y in pts]


def _is_stepped(points: Sequence[tuple[float, float]]) -> bool:
    """True if every edge is level or upright and no edge has collapsed: an L, a U, a step."""
    n = len(points)
    if n < 6 or n % 2:
        return False
    flat = [abs(points[i][1] - points[(i + 1) % n][1]) < 1e-6 for i in range(n)]
    upright = [abs(points[i][0] - points[(i + 1) % n][0]) < 1e-6 for i in range(n)]
    return all(a != b for a, b in zip(flat, upright)) and all(flat[i] != flat[(i + 1) % n] for i in range(n))


def _side_bows(outline: Outline) -> tuple[float, float, float, float]:
    """How far the middle of the top, right, bottom and left side lies inward (+) or outward (-), per side length."""
    pts = outline.contour.reshape(-1, 2).astype(float)
    along = [a + (b - a) * np.linspace(0.0, 1.0, max(2, int(math.dist(a, b))), endpoint=False)[:, None]
             for a, b in zip(pts, np.roll(pts, -1, axis=0))]
    dense = np.concatenate(along)
    bows: list[float] = []
    for i in range(4):
        a, b = (np.array(outline.corners[k % 4], dtype=float) for k in (i, i + 1))
        length = max(float(np.hypot(*(b - a))), 1.0)
        ux, uy = (b - a) / length
        t, inward = (dense - a) @ (ux, uy) / length, (dense - a) @ (-uy, ux)
        middle = inward[(np.abs(t - 0.5) < 0.15) & (np.abs(inward) < 0.45 * length)]
        bows.append(float(np.median(middle)) / length if len(middle) else 0.0)
    return bows[0], bows[1], bows[2], bows[3]


def shape_problem(outline: Outline | None, steps: Sequence[tuple[float, float]] | None) -> str:
    """Why the drawn shape is not known; empty for the outline of a flat part that could be followed.

    ``steps`` are the corners from ``trace_steps``. A cylinder, a pin or a rim has a closed outline as well: its two
    ends are ellipses, so two opposite sides bend the same way, which the sides of a flat part do not.
    """
    if outline is None:
        return "The outline of the part is not closed in the photo."
    if outline.is_round:
        return ""
    if steps is None and not outline.is_rectangular:
        return "The outline of the part could not be followed."
    if steps is not None and _is_stepped(steps):
        return ""
    top, right, bottom, left = _side_bows(outline)
    if any(a * b < 0.0 and min(abs(a), abs(b)) >= 0.05 for a, b in ((top, bottom), (right, left))):
        return "It looks like a round part seen at an angle, not like the front of a flat part."
    curved = "The outline has a curved side, which cannot be read yet."
    if steps is None:
        return curved if min(top, right, bottom, left) <= -0.10 else ""
    edges = np.roll(np.array(steps, dtype=float), -1, axis=0) - np.array(steps, dtype=float)
    heading = np.degrees(np.arctan2(edges[:, 1], edges[:, 0]))
    turns = (heading - np.roll(heading, 1) + 180.0) % 360.0 - 180.0
    gentle = [8.0 < abs(t) < 40.0 for t in turns]  # a curve is followed in short edges that turn a little each
    return curved if any(gentle[i] and gentle[i - 1] and turns[i] * turns[i - 1] > 0.0 for i in range(len(turns))) else ""


@dataclass(frozen=True, slots=True)
class Steps:
    """An outline with steps, turned upright: a photo is seldom straight, and a tilt would move holes and corners."""

    points: tuple[tuple[float, float], ...]
    box: tuple[float, float, float, float]  # x, y, w, h of the upright outline
    turn: np.ndarray  # 2 x 3 matrix from the photo to the upright outline

    def place(self, point: tuple[float, float]) -> tuple[float, float]:
        x, y = self.turn @ (float(point[0]), float(point[1]), 1.0)
        return float(x), float(y)


def _tilt_deg(points: np.ndarray) -> float:
    """How far a shape with mostly square corners is turned; 0 for any other shape."""
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    total = np.sum(lengths * np.exp(4j * np.arctan2(edges[:, 1], edges[:, 0])))
    tilt = math.degrees(float(np.angle(total))) / 4.0
    return tilt if abs(total) >= 0.8 * lengths.sum() and abs(tilt) <= 15.0 else 0.0


def trace_steps(binary_ink: np.ndarray, outline: Outline) -> Steps | None:
    """Corners in pixels of an outline that is not a plain rectangle; ``None`` if it cannot be followed.

    A pointer line that crosses the outline cuts a slit into the area inside: slits are filled before the corners
    are taken. Thin legs, as on an angle bracket seen from the side, need a finer look than a compact shape.
    """
    x, y, w, h = outline.box
    pad = max(8, round(0.03 * max(w, h)))
    area = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    shift = np.array([pad - x, pad - y])
    cv2.drawContours(area, [(outline.contour.reshape(-1, 1, 2) + shift).astype(np.int32)], -1, 255, cv2.FILLED)
    # A hole whose pointer touches it is cut out of the area together with the pointer
    for bx, by, bw, bh in find_loops(binary_ink, outline.box):
        middle, half = (round(bx + 0.5 * bw + shift[0]), round(by + 0.5 * bh + shift[1])), (round(0.5 * bw), round(0.5 * bh))
        cv2.ellipse(area, middle, half, 0, 0, 360, 255, cv2.FILLED)
    slit = max(7, round(0.02 * max(w, h))) | 1
    area = cv2.morphologyEx(area, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (slit, slit)))
    contours, _ = cv2.findContours(area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    perimeter = float(cv2.arcLength(contour, True))
    leg = 2.0 * float(cv2.contourArea(contour)) / max(perimeter, 1e-6)
    raw = cv2.approxPolyDP(contour, min(0.02 * perimeter, 0.4 * leg), True).reshape(-1, 2) - shift
    turn = cv2.getRotationMatrix2D((x + 0.5 * w, y + 0.5 * h), _tilt_deg(raw.astype(float)), 1.0)
    pts = _snap_polygon(cv2.transform(raw[None].astype(np.float64), turn)[0].tolist())
    # Corners in the middle of a straight edge say nothing
    pts = [
        p for i, p in enumerate(pts)
        if abs((p[0] - pts[i - 1][0]) * (pts[(i + 1) % len(pts)][1] - p[1])
               - (p[1] - pts[i - 1][1]) * (pts[(i + 1) % len(pts)][0] - p[0])) > 1.0
    ]
    if not 5 <= len(pts) <= 16 or not (_is_stepped(pts) or 0.35 <= outline.fill < 0.87):
        return None
    # Straightened edges lie a little inside the drawn box: stretch them back, so the overall size stays exact
    whole = cv2.transform(outline.contour.reshape(1, -1, 2).astype(np.float64), turn)[0]
    (x, y), (w, h) = whole.min(axis=0).tolist(), np.ptp(whole, axis=0).tolist()
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    if x1 - x0 < 0.5 * w or y1 - y0 < 0.5 * h:
        return None
    return Steps(tuple((x + (px - x0) * w / (x1 - x0), y + (py - y0) * h / (y1 - y0)) for px, py in pts), (x, y, w, h), turn)


def fit_steps(
    points: Sequence[tuple[float, float]],
    width_mm: float,
    height_mm: float,
    sizes_mm: Sequence[float],
) -> tuple[list[tuple[float, float]], set[int], bool]:
    """Give the steps of an outline their written sizes: ``(points, indexes of the sizes used, every step written)``.

    A written size belongs to a step if it says, within what a hand is off, how far the step is from a side.
    """
    pts = [[float(px), float(py)] for px, py in points]
    used: set[int] = set()
    complete = True
    for axis, full_mm in ((0, width_mm), (1, height_mm)):
        lo, hi = min(p[axis] for p in pts), max(p[axis] for p in pts)
        per_mm = (hi - lo) / max(full_mm, 1e-6)
        for level in sorted({p[axis] for p in pts} - {lo, hi}):
            fits = [
                (abs(drawn - size), i, lo + size * per_mm if from_lo else hi - size * per_mm)
                for i, size in enumerate(sizes_mm)
                for from_lo, drawn in ((True, (level - lo) / per_mm), (False, (hi - level) / per_mm))
                if 0.0 < size < 0.97 * full_mm and abs(drawn - size) <= max(0.08 * size, 0.012 * max(width_mm, height_mm))
            ]
            if not fits:
                complete = False
                continue
            _, _, place = min(fits)
            used.update(i for _, i, at in fits if abs(at - place) < 1e-6)
            for p in pts:
                if p[axis] == level:
                    p[axis] = place
    return [(px, py) for px, py in pts], used, complete


def read_view(
    bgr: np.ndarray,
    binary_ink: np.ndarray,
    client: VisionClient,
    *,
    role: str = "single_2_5d",
    default_unit: Unit = Unit.MM,
    page_unit: str = "",
) -> tuple[dict[str, object], dict[str, object], list[str]]:
    """Read one view. Returns ``(view, thickness measurement, notes)`` with the view normalized to 0..1000."""
    h_px, w_px = bgr.shape[:2]
    image = model_image(bgr)
    notes: list[str] = []

    said = client.chat_json(
        READER_SYSTEM_PROMPT, LABELS_PROMPT, images=[image], json_schema=LABELS_JSON_SCHEMA, max_tokens=1600
    )
    labels = parse_labels(said.get("labels"), default_unit, page_unit)
    hole_labels = [lb for lb in labels if lb.measures == "hole_diameter"]
    several_sizes = len({round(lb.mm, 3) for lb in hole_labels}) > 1

    seen = client.chat_json(
        READER_SYSTEM_PROMPT,
        HOLES_PROMPT + (HOLE_SIZES_PROMPT if several_sizes else ""),
        images=[image],
        json_schema=holes_json_schema(with_sizes=several_sizes),
        max_tokens=1600,
    )
    model_outline: Box | None = None
    model_holes: list[Box] = []
    hole_sizes: list[str] = []
    for obj in seen.get("objects") or []:  # type: ignore[union-attr]
        x0, y0, x1, y1 = (min(max(float(v), 0.0), 1000.0) for v in obj["bbox_2d"])
        box = (
            round(min(x0, x1) * w_px / 1000.0),
            round(min(y0, y1) * h_px / 1000.0),
            round(abs(x1 - x0) * w_px / 1000.0),
            round(abs(y1 - y0) * h_px / 1000.0),
        )
        if obj["label"] == "hole":
            model_holes.append(box)
            hole_sizes.append(str(obj.get("size", "")))
        elif model_outline is None and min(box[2:]) > 0:
            model_outline = box

    outlines = find_outlines(binary_ink)
    outline = outlines[0] if outlines else None
    if outline is not None:
        box = outline.box
    else:
        box = model_outline or (0, 0, w_px, h_px)
    aspect = box[2] / max(box[3], 1)
    round_part = outline is not None and outline.is_round
    stepped: Steps | None = None
    if outline is not None and not outline.is_rectangular and not round_part:
        stepped = trace_steps(binary_ink, outline)
    frame: Sequence[float] = stepped.box if stepped is not None else box  # what the overall sizes measure
    aspect = frame[2] / max(frame[3], 1)

    width, height, size_notes = choose_overall_size(labels, aspect if outline is not None else None)
    notes += size_notes
    steps = list(stepped.points) if stepped is not None else []
    step_labels: list[_Label] = []
    all_written = False
    if steps and (width or height):
        w_mm = width.mm if width else height.mm * aspect  # type: ignore[union-attr]
        h_mm = height.mm if height else w_mm / max(aspect, 1e-6)
        free = [
            lb for lb in labels
            if lb is not width and lb is not height and lb.measures != "hole_diameter" and not says_thickness(lb.text)
        ]
        steps, fitted, all_written = fit_steps(steps, w_mm, h_mm, [lb.mm for lb in free])
        step_labels = [free[i] for i in sorted(fitted)]
    # The model likes to call the width of a leg the thickness. Asking for the thickness beats a wrong one.
    thickness = _most_common(
        [lb for lb in labels if lb.measures == "part_thickness" and not any(lb is s for s in step_labels)]
    )
    if thickness is None:
        for text in dict.fromkeys(lb.text for lb in step_labels if lb.measures == "part_thickness"):
            notes.append(f"'{text}' fits a step of the outline, so it was not taken as the thickness of the part.")
    used = {id(lb) for lb in (width, height, *step_labels) if lb is not None} | {id(lb) for lb in hole_labels}
    known = {round(lb.mm, 3) for lb in (width, height, thickness) if lb is not None}
    for lb in labels:
        if id(lb) not in used and round(lb.mm, 3) not in known:
            known.add(round(lb.mm, 3))
            notes.append(f"Also read '{lb.text}', which was not used. Check it against the sketch.")

    # Millimeters per pixel, for holes without a written size
    scales = [lb.mm / px for lb, px in ((width, frame[2]), (height, frame[3])) if lb is not None and px > 0]
    mm_per_px = sum(scales) / len(scales) if scales else 100.0 / max(frame[2], 1)

    placed = match_holes(model_holes, find_loops(binary_ink, box, outline), box)
    if stepped is not None:
        # The box of an L is partly empty: a hole that is only the model's estimate must lie on the part itself
        shape = np.array(steps, dtype=np.float32)
        placed = [
            p for p in placed
            if p[1] or cv2.pointPolygonTest(shape, stepped.place(_center(p[0])), True) > 0.5 * max(p[0][2:])
        ]
    if any(not exact for _, exact, _ in placed):
        notes.append("Some hole positions are the AI's estimate, because the circle is not closed in the photo.")
    common = _most_common(hole_labels)
    drawn_mm = [max(b[2:]) * mm_per_px for b, _, _ in placed]
    typical_mm = float(np.median(drawn_mm)) if drawn_mm else 0.0
    if placed and common is None:
        notes.append("No hole size is written on the sketch. It was estimated from the drawn circles: check it.")

    features: list[dict[str, object]] = []
    for n, ((hole, _exact, source), size_mm) in enumerate(zip(placed, drawn_mm), start=1):
        cx, cy = _center(hole)
        if outline is not None and outline.is_rectangular:
            cx, cy = outline.straighten((cx, cy))
        elif stepped is not None:
            cx, cy = stepped.place((cx, cy))
        label = common
        if several_sizes and 0 <= source < len(hole_sizes):
            named = parse_dimension_text(hole_sizes[source], default_unit)
            if named is not None:
                label = next((lb for lb in hole_labels if abs(lb.value - named.value) < 1e-6), common)
        if label is not None:
            diameter = label.as_measurement()
        else:
            similar = typical_mm > 0.0 and abs(size_mm - typical_mm) <= 0.35 * typical_mm
            guess = max(0.5, round(2.0 * (typical_mm if similar else size_mm)) / 2.0)
            diameter = {**_missing(), "value": guess, "raw_text": "", "confidence": 0.5, "estimated": True}
        features.append(
            {
                "id": f"hole_{n}",
                "kind": "hole",
                "center_norm": [1000.0 * cx / w_px, 1000.0 * cy / h_px],
                "diameter": diameter,
                "through": True,
                "group_id": "",
            }
        )

    x, y, bw, bh = frame
    view: dict[str, object] = {
        "role": role,
        "bbox_norm": [1000.0 * x / w_px, 1000.0 * y / h_px, 1000.0 * (x + bw) / w_px, 1000.0 * (y + bh) / h_px],
        "profile_shape": "rectangle",
        "width": width.as_measurement() if width else _missing(),
        "height": height.as_measurement() if height else _missing(),
        "features": features,
        "implied_symmetry": [],
        "notes": [],
        "not_understood": shape_problem(outline, stepped.points if stepped is not None else None),
    }
    if outline is not None and not outline.is_rectangular:
        if round_part:
            view["profile_shape"] = "circle"
            if (width is None) != (height is None):  # a circle has one size
                view["width"], view["height"] = ((width or height).as_measurement() for _ in range(2))  # type: ignore[union-attr]
        elif steps:
            view["profile_shape"] = "l_shape" if len(steps) == 6 else "polygon"
            view["outline_points_norm"] = [[1000.0 * px / w_px, 1000.0 * py / h_px] for px, py in steps]
            if not all_written:
                notes.append(STEPS_FROM_DRAWING_NOTE)
    return view, thickness.as_measurement() if thickness else _missing(), notes

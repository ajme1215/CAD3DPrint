"""Asks the local vision model what a sketch shows, and which sizes are written on it.

Two short questions, tried on made-up sheets with Qwen3-VL 8B (2026-12-23). What those runs showed:

* The model names a shape well when every answer is a short code that the question explains. With whole sentences as
  the possible answers it picks nearly at random. Finer codes than the form needs help it ("disc" and "plate").
* A round part drawn as a side view with circles beside it was taken for a bent strip until the question said what those
  views look like. On rough sheets, mostly without words, that brought the right names from 72 to 88 of 93. Half of a cut
  bushing alone still looks like a strip or an L to it.
* It copies a label well and then puts a number next to it that may come from another label ("Diameter" = 7.75). So the
  number has to be in the copied text, otherwise the label is dropped.

The answers are only a proposal: the owner confirms them in the form. GUI-free; the model client is passed in.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from sketch_ingest.sketch_reader import READER_SYSTEM_PROMPT, VisionClient, model_image
from sketch_ingest.size_text import OTHER_UNIT, numbers_in, unit_name
from sketch_ingest.solid_parts import (
    BENT_BRACKET,
    BOX,
    CONE,
    CYLINDER,
    FLAT_PART,
    OTHER,
    PYRAMID,
    RIM_OR_HEAD,
    ReadSize,
    SolidReading,
)

# code the model answers with -> (kind of part, what the question says about it)
_CODES: dict[str, tuple[str, str]] = {
    "plate": (FLAT_PART, "a flat plate, thin compared with its width and height, with or without holes"),
    "flat_l": (FLAT_PART, "a plate cut in an L or another shape with steps, only one flat view is drawn, both arms are wide"),
    "disc": (FLAT_PART, "a flat round plate or washer, only its front with circles is drawn"),
    "block": (BOX, "a box with six flat faces that is too thick for a plate"),
    "cylinder": (CYLINDER, "a solid round part, the same diameter from end to end"),
    "tube": (
        CYLINDER,
        "a round part with a hole along its middle, the same outer diameter from end to end, such as a bushing or a sleeve",
    ),
    "rimmed_tube": (
        RIM_OR_HEAD,
        "a tube with a second, wider outer diameter at one end. Views: from the end, circles inside each other; from the "
        "side, a long rectangle with a narrow taller rectangle at one end, like a T on its side",
    ),
    "headed_pin": (RIM_OR_HEAD, "a pin, bolt or screw with a wider round or hexagonal head"),
    "bent_strip": (
        BENT_BRACKET,
        "a flat strip bent into two legs, drawn in 3D or in several views: one view is a thin L, the others are "
        "rectangles, no circles inside each other",
    ),
    "bent_rod": (OTHER, "a round or hexagonal rod with a bend, such as a hex key"),
    "cone": (CONE, "a round base and a point"),
    "pyramid": (PYRAMID, "a base with corners and a point"),
    "other": (OTHER, "anything else, or several different objects"),
}

WHAT_IS_IT_PROMPT = (
    "What single object does this sketch show? It may be one picture at an angle, or several views (top, front, side) "
    "of the same object. Circles inside each other mean a round part seen from its end.\n"
    "words = the words written on the page that are not sizes, empty if there are none.\n"
    "kind = the one that fits best:\n"
    + "".join(f"{code}: {says};\n" for code, (_, says) in _CODES.items())
    + "unit = the unit the page is in, none if it does not say."
)

WHAT_IS_IT_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "words": {"type": "string"},
        "kind": {"type": "string", "enum": list(_CODES)},
        "unit": {"type": "string", "enum": ["mm", "cm", "in", "none"]},
    },
    "required": ["words", "kind", "unit"],
}

_ROUND = (
    "a round part with the same outer diameter from end to end",
    {
        "outer_diameter": "across the round end, the widest size",
        "length": "from one end to the other, along the axis",
        "hole_diameter": "across the hole, smaller than outer_diameter",
        "hole_depth": "how deep the hole goes in, only if it is written",
    },
)
# kind -> (what the question calls it, what a size can measure)
_SIZES: dict[str, tuple[str, dict[str, str]]] = {
    CYLINDER: _ROUND,
    # The same words as for a plain round part where they mean the same, so the sizes stay when the owner corrects the kind
    RIM_OR_HEAD: (
        "a round part with a wider rim or head at one end",
        {
            "rim_diameter": "across the rim or head, the widest size",
            "rim_thickness": "how thick the rim or head is along the axis, a small size",
            "outer_diameter": "across the long narrower part, smaller than rim_diameter",
            "length": "along the axis, the long size",
            "hole_diameter": "across the hole in the middle, the smallest diameter, only if there is a hole",
            "hole_depth": "how deep the hole goes in, only if it is written",
        },
    ),
    BOX: (
        "a box with six flat faces",
        {
            "width": "from left to right along the front",
            "depth": "from the front to the back, along the slanted edge",
            "height": "from the bottom to the top",
            "hole_diameter": "across a hole",
            "hole_depth": "how deep a hole goes in, only if it is written",
            "hole_position": "from an edge to the middle of a hole",
        },
    ),
    BENT_BRACKET: (
        "a flat strip bent into two legs",
        {
            "standing_leg": "how tall the upright leg is",
            "lying_leg": "how long the leg that lies flat is",
            "strip_width": "how wide the strip is, the same for both legs",
            "thickness": "how thick the strip is, a small size",
            "hole_diameter": "across a hole",
            "hole_position": "from an edge to the middle of a hole",
            "bend_radius": "the radius of the bend",
        },
    ),
    CONE: (
        "a cone: a round base and a point",
        {
            "base_diameter": "across the round base",
            "height": "straight up from the middle of the base to the point",
            "slant": "along the slanted side, from the edge of the base to the point",
        },
    ),
    PYRAMID: (
        "a pyramid: a base with corners and a point",
        {
            "base_side": "along an edge of the base",
            "height": "straight up from the middle of the base to the point",
            "corner_edge": "along a slanted edge, from a corner of the base to the point",
            "face_slant": "up the middle of a slanted face, from the middle of a base edge to the point",
        },
    ),
}


def sizes_prompt(kind: str) -> str:
    what, measures = _SIZES[kind]
    return (
        f"This sketch shows {what}. List every handwritten size on it, one entry per label, even if several say the same. "
        "handwriting = the characters on the paper, such as 35 mm. measures = what the size belongs to:\n"
        + "".join(f"{key}: {says};\n" for key, says in measures.items())
        + "other: anything else.\nLeave out sizes that are not written."
    )


def sizes_schema(kind: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {
            "sizes": {
                "type": "array",
                "maxItems": 24,
                "items": {
                    "type": "object",
                    "properties": {
                        "handwriting": {"type": "string"},
                        "value": {"type": "number"},
                        "unit": {"type": "string", "enum": ["mm", "cm", "in", "none"]},
                        "measures": {"type": "string", "enum": [*_SIZES[kind][1], "other"]},
                    },
                    "required": ["handwriting", "value", "unit", "measures"],
                },
            },
        },
        "required": ["sizes"],
    }


_PAGE_UNIT_RE = re.compile(r"(?<![a-z])(?P<u>mm|millimet\w*|cm|centimet\w*|inch(?:es)?)(?![a-z])", re.IGNORECASE)
_RADIUS_RE = re.compile(r"(?<![a-z])r(?:ad(?:ius)?)?\.?\s*=?\s*[\d.,]|radius", re.IGNORECASE)
_THREAD_RE = re.compile(r"thread|tapped|\btap\b", re.IGNORECASE)
_THREAD_SIZE_RE = re.compile(r"(?<![a-z])M\s?\d|\d\s*/\s*\d+\s*-\s*\d{2}(?!\d|\s*/)", re.IGNORECASE)  # "M6", "1/4-20"


def read_label(raw: object) -> ReadSize | None:
    """One size from the model's list; ``None`` if its number is not in the text it copied."""
    if not isinstance(raw, dict):
        return None
    text = str(raw.get("handwriting", "")).strip()
    value, measures = raw.get("value"), str(raw.get("measures", "other"))
    numbers = numbers_in(text)
    if not numbers or not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    if any(unit == OTHER_UNIT or not math.isfinite(number) for number, unit in numbers):
        return None  # feet, meters, an angle: not a size this part can take
    doubtful = ""
    match = next((n for n in numbers if abs(n[0] - value) <= 0.005 * max(n[0], 1e-6)), None)
    if match is None:
        if len(numbers) != 1:
            return None
        match, doubtful = numbers[0], f"The AI also said {value:g}. Check it."
    size, unit = match
    if size <= 0.0:
        return None
    if measures.endswith("diameter") and _RADIUS_RE.search(text):
        size, doubtful = 2.0 * size, "Read as a radius, so doubled. Check it."
    if _THREAD_SIZE_RE.search(text) or _THREAD_RE.search(text):
        doubtful = "This looks like a thread. Only a plain hole can be built."
    return ReadSize(text, size, unit, measures, doubtful)


def _page_unit(sizes: Sequence[ReadSize], words: str, said: str) -> tuple[str, bool, bool]:
    """``(unit of a bare number, is it written on the page, are there several units)``.

    A unit named in the words ("all in mm") is meant for the whole page. What the model said counts only when nothing
    is written.
    """
    named = {unit_name(m.group("u")) for m in _PAGE_UNIT_RE.finditer(words)}
    if len(named) == 1:
        return named.pop(), True, False
    used = Counter(s.unit for s in sizes if s.unit)
    for s in sizes:
        in_words = _PAGE_UNIT_RE.search(s.text)
        if not s.unit and in_words:
            used[unit_name(in_words.group("u"))] += 1
    if used or named:
        return (used.most_common(1)[0][0] if used else sorted(named)[0]), True, len({*used, *named}) > 1
    return said if said in ("mm", "cm", "in") else "mm", False, False


def read_solid(images: Sequence[np.ndarray], client: VisionClient) -> SolidReading | None:
    """What the sheet shows, from all its photos; ``None`` if the model gives no usable answer."""
    pictures = [model_image(img) for img in images]
    said = client.chat_json(
        READER_SYSTEM_PROMPT, WHAT_IS_IT_PROMPT, images=pictures, json_schema=WHAT_IS_IT_SCHEMA, max_tokens=400
    )
    code = said.get("kind")
    if code not in _CODES:
        return None
    kind, words = _CODES[code][0], str(said.get("words", "")).strip()  # type: ignore[index]
    if kind != FLAT_PART and _THREAD_RE.search(words):
        kind = OTHER  # a hole with a real thread is not a plain hole
    sizes: list[ReadSize] = []
    unusable: list[tuple[str, str]] = []
    if kind in _SIZES:
        listed = client.chat_json(
            READER_SYSTEM_PROMPT, sizes_prompt(kind), images=pictures, json_schema=sizes_schema(kind), max_tokens=1600
        ).get("sizes")
        for raw in listed if isinstance(listed, list) else []:
            size = read_label(raw)
            if size is not None:
                sizes.append(size)
            elif isinstance(raw, dict) and any(c.isdigit() for c in str(raw.get("handwriting", ""))):
                unusable.append((str(raw["handwriting"]).strip(), str(raw.get("measures", "other"))))
        if any(_THREAD_RE.search(text) for text in [*(s.text for s in sizes), *(text for text, _ in unusable)]):
            kind = OTHER
    unit, written, several = _page_unit(sizes, words, str(said.get("unit", "")))
    if several:
        note = "The page has more than one unit, and none is written here. Check it."
        sizes = [s if s.unit else replace(s, doubtful=s.doubtful or note) for s in sizes]
    return SolidReading(kind, words, unit, written, sizes, unusable)

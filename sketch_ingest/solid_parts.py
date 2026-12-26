"""What a part is that is not flat: its kind, the sizes it needs, and whether they fit together.

The local AI names the object and copies the sizes (``solid_reader``), the owner confirms them in a form, and
``solid_builder`` builds the part. Nothing here has a default: a size nobody gave stays ``None`` and is asked for.

GUI-free and kernel-free. All sizes are in millimeters.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from sketch_ingest.size_text import UNIT_MM, limit_text, short_size

FLAT_PART = "flat_part"
BOX = "box"
CYLINDER = "cylinder"
BENT_BRACKET = "bent_bracket"
CONE = "cone"
PYRAMID = "pyramid"
RIM_OR_HEAD = "rim_or_head"
OTHER = "other"

# kind -> (name in the list, name in a sentence)
KIND_NAMES: dict[str, tuple[str, str]] = {
    FLAT_PART: ("Flat part", "a flat part"),
    BOX: ("Box", "a box"),
    CYLINDER: ("Cylinder, bushing or tube", "a cylinder or a bushing"),
    BENT_BRACKET: ("Bent bracket", "a bent bracket"),
    CONE: ("Cone", "a cone"),
    PYRAMID: ("Pyramid", "a pyramid"),
    RIM_OR_HEAD: ("Cylinder with a rim or a head", "a cylinder with a rim or a head"),
    OTHER: ("Something else", "something else"),
}

# Kinds that ``solid_builder`` can build
BUILDABLE_KINDS: frozenset[str] = frozenset({BOX, CYLINDER, BENT_BRACKET, CONE, PYRAMID, RIM_OR_HEAD})

NO_HOLE, THROUGH, BLIND = "none", "through", "blind"
BLIND_FROM_RIM = "blind_from_rim"  # only on a part with a rim, whose two ends are not the same
ROUND_RIM, HEX_FLATS, HEX_CORNERS = "round", "hex_flats", "hex_corners"
WITH_RIM, WITHOUT_RIM = "with_rim", "without_rim"
MAX_SIZE_MM = 2000.0
MIN_SIZE_MM = 0.05  # far below what can be printed; smaller ones do not build reliably
_TOL_MM = 0.01  # the thinnest wall that counts as one
_FLATS_OF_CORNERS = math.cos(math.pi / 6.0)


@dataclass(frozen=True, slots=True)
class SizeBox:
    """One size the form asks for."""

    key: str
    label: str
    zero_ok: bool = False
    hint: str = "Type the size"  # shown while the box is empty


@dataclass(frozen=True, slots=True)
class ChoiceBox:
    """One question with fixed answers. It starts unanswered unless it has a default, and the answer decides which sizes are needed."""

    key: str
    label: str
    options: tuple[tuple[str, str], ...]  # (value, text)
    default: str = ""  # only where the answer changes no size of the part, just what the next box asks for


_TO_THE_MIDDLE = "Type the size, to the middle of the hole"
_HOLE = ChoiceBox("hole", "Hole", ((NO_HOLE, "No hole"), (THROUGH, "All the way through"), (BLIND, "To a depth")))
FROM_CORNER, FROM_END = "corner", "end"
_MEASURED = ((FROM_CORNER, "From the outside corner"), (FROM_END, "From the end of the leg (follows its length)"))
MAX_LEG_HOLES = 4
_HOLE_COUNT = tuple((str(n), str(n) if n else "None") for n in range(MAX_LEG_HOLES + 1))
_CHOICES: dict[str, tuple[ChoiceBox, ...]] = {
    BOX: (ChoiceBox("hole", "Hole in the top", _HOLE.options),),
    CYLINDER: (ChoiceBox("hole", "Hole along the middle", _HOLE.options),),
    # Sketches often leave open which way a hexagon is measured and whether a length includes the rim
    RIM_OR_HEAD: (
        ChoiceBox(
            "rim_shape", "Rim or head",
            (
                (ROUND_RIM, "Round"),
                (HEX_FLATS, "Hexagon, size from flat side to flat side"),
                (HEX_CORNERS, "Hexagon, size from corner to corner"),
            ),
        ),
        ChoiceBox(
            "length_is", "The length is measured",
            ((WITH_RIM, "Over everything, with the rim or head"), (WITHOUT_RIM, "Without the rim or head")),
        ),
        ChoiceBox(
            "hole", "Hole along the middle",
            (
                (NO_HOLE, "No hole"),
                (THROUGH, "All the way through"),
                (BLIND_FROM_RIM, "To a depth, from the rim or head"),
                (BLIND, "To a depth, from the other end"),
            ),
        ),
    ),
    BENT_BRACKET: (
        ChoiceBox("lying_holes", "Holes in the lying leg", _HOLE_COUNT),
        ChoiceBox("standing_holes", "Holes in the standing leg", _HOLE_COUNT),
    ),
    # A size on a slanted line can be any of these, and each gives another height. The answer is the key of the size.
    CONE: (
        ChoiceBox(
            "slope", "Which line has the size",
            (("height", "A: straight height, middle of the base to the tip"), ("slant", "B: up the slanted side")),
        ),
    ),
    PYRAMID: (
        ChoiceBox(
            "slope", "Which line has the size",
            (
                ("height", "A: straight height, middle of the base to the tip"),
                ("corner_edge", "B: along a corner edge, corner to tip"),
                ("face_front", "C: up the middle of the front face"),
                ("face_side", "D: up the middle of a side face"),
            ),
        ),
    ),
}
_SLOPE_SIZES = {
    "height": SizeBox("height", "A: straight height"),
    "slant": SizeBox("slant", "B: slanted side"),
    "corner_edge": SizeBox("corner_edge", "B: corner edge"),
    "face_front": SizeBox("face_front", "C: middle of the front face"),
    "face_side": SizeBox("face_side", "D: middle of a side face"),
}
_HOLE_DIAMETER = SizeBox("hole_diameter", "Hole diameter")
_HOLE_DEPTH = SizeBox("hole_depth", "Hole depth")
_SIZES: dict[str, tuple[SizeBox, ...]] = {
    BOX: (
        SizeBox("width", "Width (left to right)"),
        SizeBox("depth", "Depth (front to back)"),
        SizeBox("height", "Height"),
    ),
    CYLINDER: (SizeBox("outer_diameter", "Outer diameter"), SizeBox("length", "Length")),
    RIM_OR_HEAD: (
        SizeBox("outer_diameter", "Diameter beside the rim or head"),
        SizeBox("rim_diameter", "Rim or head, size across"),
        SizeBox("rim_thickness", "Rim or head, thickness"),
        SizeBox("length", "Length"),
    ),
    BENT_BRACKET: (
        SizeBox("lying_leg", "Lying leg, outside length"),
        SizeBox("standing_leg", "Standing leg, outside height"),
        SizeBox("strip_width", "Strip width"),
        SizeBox("thickness", "Material thickness"),
        SizeBox("bend_radius", "Inside bend radius (0 = sharp)", zero_ok=True),
    ),
    CONE: (SizeBox("base_diameter", "Base diameter"),),
    PYRAMID: (SizeBox("base_width", "Base width (left to right)"), SizeBox("base_depth", "Base depth (front to back)")),
}
LEGS = ("lying", "standing")
_LEG_HOLE_DIAMETER = {leg: SizeBox(f"{leg}_hole_diameter", f"{leg.capitalize()} leg, hole diameter") for leg in LEGS}
# What the AI calls "hole_diameter" on a bracket may be the size of the holes in either leg. On a pyramid it cannot say
# which side of the base or which face a size belongs to.
_ALSO_FILLS = {(BENT_BRACKET, box.key): "hole_diameter" for box in _LEG_HOLE_DIAMETER.values()} | {
    (PYRAMID, "base_width"): "base_side",
    (PYRAMID, "base_depth"): "base_side",
    (PYRAMID, "face_front"): "face_slant",
    (PYRAMID, "face_side"): "face_slant",
}
# What the AI took a size for, in words
_SLOPE_WORDS = {
    "height": "the straight height",
    "slant": "the slanted side",
    "corner_edge": "a corner edge",
    "face_slant": "the middle of a face",
}
_HOLE_PLACE = (
    SizeBox("hole_from_left", "Hole, from the left side", hint=_TO_THE_MIDDLE),
    SizeBox("hole_from_front", "Hole, from the front", hint=_TO_THE_MIDDLE),
)


@dataclass(frozen=True, slots=True)
class ReadSize:
    """A size as the local AI copied it from the sheet."""

    text: str
    value: float
    unit: str  # "mm" | "cm" | "in" | "" when no unit is written next to it
    measures: str  # key of a ``SizeBox``, or "other"
    doubtful: str = ""  # why it should be checked

    def mm(self, page_unit: str) -> float:
        return self.value * UNIT_MM.get(self.unit or page_unit, 1.0)


@dataclass(slots=True)
class SolidReading:
    """What the local AI said about a sheet: a proposal for the form, never a part."""

    kind: str
    words: str = ""  # the words on the page
    unit: str = "mm"
    unit_written: bool = True  # False: no unit is on the page, so a bare number may be anything
    sizes: list[ReadSize] = field(default_factory=list)
    unusable: list[tuple[str, str]] = field(default_factory=list)  # (text, measures) of labels that are no size

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "words": self.words,
            "unit": self.unit,
            "unit_written": self.unit_written,
            "sizes": [
                {"text": s.text, "value": s.value, "unit": s.unit, "measures": s.measures, "doubtful": s.doubtful}
                for s in self.sizes
            ],
            "unusable": [list(pair) for pair in self.unusable],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SolidReading:
        kind = str(data.get("kind", OTHER))
        return cls(
            kind=kind if kind in KIND_NAMES else OTHER,
            words=str(data.get("words", "")),
            unit=str(data.get("unit", "mm")),
            unit_written=bool(data.get("unit_written", True)),
            sizes=[
                ReadSize(str(s["text"]), float(s["value"]), str(s["unit"]), str(s["measures"]), str(s.get("doubtful", "")))
                for s in data.get("sizes", [])  # type: ignore[union-attr]
            ],
            unusable=[(str(text), str(measures)) for text, measures in data.get("unusable", [])],  # type: ignore[union-attr]
        )


@dataclass(slots=True)
class SolidPart:
    """What the owner confirmed in the form."""

    kind: str = ""
    sizes: dict[str, float | None] = field(default_factory=dict)
    choices: dict[str, str] = field(default_factory=dict)
    unit: str = "mm"  # the unit the part is shown in
    bare: dict[str, float] = field(default_factory=dict)  # sizes copied from a page without a unit: the plain number

    def size(self, key: str) -> float | None:
        return self.sizes.get(key)


def size_boxes(part: SolidPart) -> list[SizeBox]:
    """The sizes this part needs, with the choices made so far."""
    boxes = list(_SIZES.get(part.kind, ()))
    hole = part.choices.get("hole")
    if hole in (THROUGH, BLIND, BLIND_FROM_RIM):
        boxes.append(_HOLE_DIAMETER)
        if hole != THROUGH:
            boxes.append(_HOLE_DEPTH)
        if part.kind == BOX:
            boxes.extend(_HOLE_PLACE)
    if part.kind in (CONE, PYRAMID) and part.choices.get("slope") in dict(_CHOICES[part.kind][0].options):
        boxes.append(_SLOPE_SIZES[part.choices["slope"]])
    if part.kind == BENT_BRACKET:
        for leg in LEGS:
            count = leg_hole_count(part, leg)
            if count:
                boxes.append(_LEG_HOLE_DIAMETER[leg])
            for n in range(1, count + 1):
                which = f"{leg.capitalize()} leg, hole {n}" if count > 1 else f"{leg.capitalize()} leg, hole"
                if hole_from_end(part, leg, n):
                    boxes.append(SizeBox(f"{leg}_{n}_from_end", f"{which} from the end", hint=_TO_THE_MIDDLE))
                else:
                    boxes.append(SizeBox(f"{leg}_{n}_from_corner", f"{which} from outside corner", hint=_TO_THE_MIDDLE))
                boxes.append(SizeBox(f"{leg}_{n}_from_side", f"{which} from strip side", hint=_TO_THE_MIDDLE))
    return boxes


def is_hole_place(key: str) -> bool:
    """Is this box the place of a hole, not a size of the part or of the hole?"""
    return key.endswith(("_from_corner", "_from_end", "_from_side")) or key in ("hole_from_left", "hole_from_front")


def hole_from_end(part: SolidPart, leg: str, n: int) -> bool:
    """Is hole ``n`` of a leg measured from the end of the leg, so that it follows when the length is changed?"""
    return part.choices.get(f"{leg}_{n}_measured") == FROM_END


def measured_choice(part: SolidPart, key: str) -> ChoiceBox | None:
    """The question that belongs right above the box ``key``: from where this hole is measured."""
    if part.kind != BENT_BRACKET or not key.endswith(("_from_corner", "_from_end")):
        return None
    leg, n = key.split("_")[:2]
    which = f"{leg.capitalize()} leg, hole {n}" if leg_hole_count(part, leg) > 1 else f"{leg.capitalize()} leg, hole"
    return ChoiceBox(f"{leg}_{n}_measured", f"{which} is measured", _MEASURED, FROM_CORNER)


def leg_hole_count(part: SolidPart, leg: str) -> int:
    chosen = part.choices.get(f"{leg}_holes", "")
    return int(chosen) if chosen in dict(_HOLE_COUNT) else 0


def _reach(part: SolidPart) -> float | None:
    """How far the lower end of the measured line is from the middle of the base; ``None`` while sizes are missing."""
    slope = part.choices.get("slope")
    if slope == "height":
        return 0.0
    if part.kind == CONE:
        across = part.size("base_diameter")
        return None if across is None or slope != "slant" else 0.5 * across
    width, depth = part.size("base_width"), part.size("base_depth")
    if slope == "corner_edge" and width is not None and depth is not None:
        return 0.5 * math.hypot(width, depth)
    toward = {"face_front": depth, "face_side": width}.get(slope or "")
    return None if toward is None else 0.5 * toward


def pointed_height(part: SolidPart) -> float | None:
    """The straight height of a cone or a pyramid with its tip over the middle of the base. ``None``: not known yet, or
    the slanted size is too short to reach a tip."""
    slope = part.choices.get("slope", "")
    if part.kind not in (CONE, PYRAMID) or not slope:
        return None
    length, reach = part.size(slope), _reach(part)
    if length is None or reach is None or length <= reach:
        return None
    height = math.sqrt(length**2 - reach**2)
    return height if height > _TOL_MM else None


def rim_across_flats(part: SolidPart) -> float | None:
    """The narrowest size across the rim or head: a hexagon is narrower between its flat sides than between corners."""
    across = part.size("rim_diameter")
    return across * _FLATS_OF_CORNERS if across is not None and part.choices.get("rim_shape") == HEX_CORNERS else across


def whole_length(part: SolidPart) -> float | None:
    """The length of a part with a rim or a head over everything. ``None``: not known yet."""
    length, thickness = part.size("length"), part.size("rim_thickness")
    measured = part.choices.get("length_is")
    if length is None or (measured == WITHOUT_RIM and thickness is None):
        return None
    return {WITH_RIM: length, WITHOUT_RIM: length + (thickness or 0.0)}.get(measured or "")


def choice_boxes(part: SolidPart) -> list[ChoiceBox]:
    return list(_CHOICES.get(part.kind, ()))


def _every_box(kind: str) -> dict[str, SizeBox]:
    """The sizes a kind can need, whatever is chosen."""
    if kind not in _SIZES:
        return {}
    boxes = [*_SIZES[kind], *((_HOLE_DIAMETER, _HOLE_DEPTH) if kind in (BOX, CYLINDER, RIM_OR_HEAD) else ())]
    if kind == BENT_BRACKET:
        boxes += _LEG_HOLE_DIAMETER.values()
    if kind in (CONE, PYRAMID):
        boxes += [_SLOPE_SIZES[slope] for slope, _ in _CHOICES[kind][0].options]
    return {box.key: box for box in boxes}


def cannot_build_reason(kind: str) -> str:
    """Why this kind cannot be built; empty if it can."""
    if not kind:
        return "Choose what the sketch shows."
    if kind == FLAT_PART or kind in BUILDABLE_KINDS:
        return ""
    if kind == OTHER:
        return "Only the shapes in this list can be built. A bent rod or real threads cannot be built yet."
    return f"{KIND_NAMES[kind][1].capitalize()} cannot be built yet."


def missing_sizes_of(part: SolidPart) -> list[str]:
    """Labels of the questions and boxes that are still open."""
    open_choices = [c.label for c in choice_boxes(part) if part.choices.get(c.key) not in dict(c.options)]
    return open_choices + [box.label for box in size_boxes(part) if part.size(box.key) is None]


def fit_problems(part: SolidPart) -> list[str]:
    """Why the given sizes cannot belong to one part. Sizes that are missing are not judged."""
    given = {box.key: part.size(box.key) for box in size_boxes(part)}
    wrong = []
    for box in size_boxes(part):
        mm = given[box.key]
        if mm is not None and (mm < 0.0 or (mm == 0.0 and not box.zero_ok)):
            wrong.append(f"{box.label} must be more than 0.")
        elif mm is not None and mm > MAX_SIZE_MM:
            wrong.append(f"{box.label} is more than 2 meters. Check the units.")
        elif mm is not None and 0.0 < mm < MIN_SIZE_MM:
            wrong.append(f"{box.label} is too small to be built. Check the units.")
    if wrong:
        return wrong

    def too_big(small: str, large: str) -> bool:
        a, b = given.get(small), given.get(large)
        return a is not None and b is not None and a >= b - _TOL_MM

    if part.kind == BENT_BRACKET:
        return _bracket_problems(part, given)
    if part.kind == RIM_OR_HEAD:
        return _rim_problems(part, given)
    if part.kind in (CONE, PYRAMID):
        slope = part.choices.get("slope", "")
        reach = _reach(part)
        if given.get(slope) is not None and reach is not None and pointed_height(part) is None:
            wrong.append(
                f"This is too short to reach a tip over the middle of the base: {_SLOPE_SIZES[slope].label} must be more "
                f"than {limit_text(reach, part.unit)}. Is the size on another line?"
            )
        return wrong
    length, across = ("height", "width") if part.kind == BOX else ("length", "outer_diameter")
    if part.kind == CYLINDER and too_big("hole_diameter", across):
        wrong.append("The hole is as wide as the part or wider.")
    if too_big("hole_depth", length):
        wrong.append(f"The hole is as deep as the part or deeper. If it goes through, choose \"{dict(_HOLE.options)[THROUGH]}\".")
    boxes = {box.key: box for box in size_boxes(part)}
    if part.kind == BOX and given.get("hole_diameter") is not None:
        radius = 0.5 * given["hole_diameter"]  # type: ignore[operator]
        for place, side, name in (("hole_from_left", "width", "left or right side"), ("hole_from_front", "depth", "front or back")):
            at, full = given.get(place), given.get(side)
            if at is not None and full is not None and not radius + _TOL_MM < at < full - radius - _TOL_MM:
                wrong.append(
                    f"The hole runs into the {name}: {boxes[place].label} must be more than {limit_text(radius, part.unit)} "
                    f"and less than {limit_text(full - radius, part.unit, most=True)}."
                    if full > 2.0 * radius + 2.0 * _TOL_MM else f"The hole runs into the {name}: it is too wide for this box."
                )
    return wrong


def _rim_problems(part: SolidPart, given: dict[str, float | None]) -> list[str]:
    wrong = []
    body, rim, thickness = given["outer_diameter"], rim_across_flats(part), given["rim_thickness"]
    hole, whole = given.get("hole_diameter"), whole_length(part)
    if body is not None and rim is not None and rim <= body + _TOL_MM:
        if part.choices.get("rim_shape") == HEX_CORNERS and part.size("rim_diameter") > body:  # type: ignore[operator]
            wrong.append(f"The head is only {short_size(rim, part.unit)} from flat side to flat side, not wider than the part.")
        else:
            wrong.append("The rim or head must be wider than the rest of the part.")
    if whole is not None and thickness is not None and thickness >= whole - _TOL_MM:
        wrong.append("The rim or head is as thick as the whole part is long, or thicker.")
    if body is not None and hole is not None and hole >= body - _TOL_MM:
        wrong.append("The hole is as wide as the part or wider.")
    depth = given.get("hole_depth")
    if depth is not None and whole is not None and depth >= whole - _TOL_MM:
        wrong.append(f"The hole is as deep as the part or deeper. If it goes through, choose \"{dict(_HOLE.options)[THROUGH]}\".")
    return wrong


def _bracket_problems(part: SolidPart, given: dict[str, float | None]) -> list[str]:
    wrong = []
    thick, radius, width = given["thickness"], given["bend_radius"], given["strip_width"]
    for leg in LEGS:
        name, length = f"{leg} leg", given[f"{leg}_leg"]
        bend = (thick or 0.0) + (radius or 0.0)  # the leg is flat from here on
        if thick is not None and length is not None and bend >= length - _TOL_MM:
            wrong.append(f"The {name} is too short: it needs a straight piece after the thickness and the bend.")
            continue
        across = given.get(f"{leg}_hole_diameter")
        if across is None:
            continue
        half, size = 0.5 * across, short_size(across, part.unit)
        if width is not None and across >= width - 2.0 * _TOL_MM:
            wrong.append(f"The hole in the {name} ({size}) runs over the side of the strip: the strip is {short_size(width, part.unit)} wide.")
            continue
        if length is not None and across >= length - bend - 2.0 * _TOL_MM:
            wrong.append(f"The hole in the {name} ({size}) is too wide for the flat part of the leg.")
            continue
        places: list[tuple[float | None, float | None]] = []
        for n in range(1, leg_hole_count(part, leg) + 1):
            which = f"Hole {n} in the {name}" if leg_hole_count(part, leg) > 1 else f"The hole in the {name}"
            from_end = hole_from_end(part, leg, n)
            typed, aside = given[f"{leg}_{n}_from_{'end' if from_end else 'corner'}"], given[f"{leg}_{n}_from_side"]
            least, most = (half, None if length is None else length - bend - half) if from_end else (
                bend + half, None if length is None else length - half
            )
            too_low, too_high = ("runs over the end of the leg", "runs into the bend") if from_end else (
                "runs into the bend", "runs over the end of the leg"
            )
            start = "the end" if from_end else "the corner"
            if typed is not None and typed <= least + _TOL_MM:
                wrong.append(f"{which} {too_low}: it must be more than {limit_text(least, part.unit)} from {start}.")
            if typed is not None and most is not None and typed >= most - _TOL_MM:
                wrong.append(f"{which} {too_high}: it must be less than {limit_text(most, part.unit, most=True)} from {start}.")
            if aside is not None and aside <= half + _TOL_MM:
                wrong.append(f"{which} runs over the side of the strip: it must be more than {limit_text(half, part.unit)} from the side.")
            if aside is not None and width is not None and aside >= width - half - _TOL_MM:
                wrong.append(
                    f"{which} runs over the side of the strip: it must be less than "
                    f"{limit_text(width - half, part.unit, most=True)} from the side."
                )
            along = typed if not from_end or typed is None else None if length is None else length - typed
            for m, other in enumerate(places, start=1):
                if None not in (along, aside, *other) and math.dist((along, aside), other) <= across + _TOL_MM:  # type: ignore[arg-type]
                    wrong.append(f"Holes {m} and {n} in the {name} run into each other.")
            places.append((along, aside))
    return wrong


def reasons_not_to_build_solid(part: SolidPart, not_read: Mapping[str, str] | None = None) -> list[str]:
    """Empty if the part may be built. ``not_read``: box key -> text in the box that is no size."""
    reason = cannot_build_reason(part.kind)
    if reason:
        return [reason]
    not_read = not_read or {}
    wrong = {box.label: not_read[box.key] for box in size_boxes(part) if not_read.get(box.key) and part.size(box.key) is None}
    missing = [label for label in missing_sizes_of(part) if label not in wrong]
    return (
        [f"{label}: '{text}' is not a size in mm, cm or inches." for label, text in wrong.items()]
        + ([f"Still empty: {', '.join(missing)}."] if missing else [])
        + fit_problems(part)
    )


@dataclass(frozen=True, slots=True)
class Prefill:
    """What the form starts with, and what it says next to each box."""

    part: SolidPart
    notes: dict[str, str]  # box key -> what was read there
    doubtful: frozenset[str]  # box keys to check
    bare: dict[str, float]  # box key -> the plain number, where no unit is on the page


def prefill(reading: SolidReading, kind: str | None = None) -> Prefill:
    """Put the sizes that were read into the boxes of ``kind`` (the AI's own kind if not given).

    Two different sizes read for one box are a contradiction: the box stays empty and names both. One label read for
    two boxes is kept but marked, because it often belongs to only one of them.
    """
    part = SolidPart(kind or reading.kind)
    notes: dict[str, str] = {}
    doubtful: set[str] = set()
    bare: dict[str, float] = {}
    boxes = _every_box(part.kind)
    names = {_ALSO_FILLS.get((part.kind, key), key): box.label for key, box in reversed(boxes.items())}
    sides = _two_base_sides(reading) if part.kind == PYRAMID else []
    for key in boxes:
        measure = _ALSO_FILLS.get((part.kind, key), key)
        found = [s for s in reading.sizes if s.measures == measure]
        if measure == "base_side" and found:
            if len(sides) == 2:
                found = [sides[key == "base_depth"]]
            elif key == "base_depth" and not sides:
                notes[key] = f"Only one side of the base was read: '{found[0].text}'"
                continue
        if not found:
            useless = [text for text, measures in reading.unusable if measures == measure]
            if useless:
                notes[key] = f"Read: '{useless[0]}', which is not a size in mm, cm or inches. Type it."
                doubtful.add(key)
            continue
        first = found[0]
        texts = list(dict.fromkeys(s.text for s in found))
        if any(abs(s.mm(reading.unit) - first.mm(reading.unit)) > 0.01 for s in found):
            notes[key] = "Read: " + " and ".join(f"'{t}'" for t in texts) + ". Type the right one."
            doubtful.add(key)
            continue
        part.sizes[key] = first.mm(reading.unit)
        notes[key] = f"Read: '{first.text}'"
        also = [
            names[s.measures] for s in reading.sizes
            if s.measures != measure and s.measures in names and (s.text, s.value) == (first.text, first.value)
        ]
        if first.doubtful:
            notes[key] += f". {first.doubtful}"
            doubtful.add(key)
        elif measure == "base_side" and len(sides) == 2:
            notes[key] += ". Check which side is which."
            doubtful.add(key)
        elif also:
            notes[key] += f", also for {', '.join(dict.fromkeys(also))}. Check it."
            doubtful.add(key)
        if not first.unit and not reading.unit_written:
            bare[key] = first.value
        inside = _behind_a_sign(first.text) if measure in _DIAMETERS else ""
        if inside and first.text.lstrip().startswith("9") and "/" in inside:
            notes[key] = f"{notes[key].rstrip('.')}. A Ø can look like a 9. If the sketch says Ø {inside}, type {inside}."
            doubtful.add(key)
    _mark_sizes_that_cannot_fit(part, reading, notes, doubtful, bare)
    return Prefill(part, notes, frozenset(doubtful), bare)


# (small, large, share): the small size has to be less than this share of the large one
_MUST_FIT: dict[str, tuple[tuple[str, str, float], ...]] = {
    CYLINDER: (("hole_diameter", "outer_diameter", 1.0), ("hole_depth", "length", 1.0)),
    RIM_OR_HEAD: (
        ("hole_diameter", "outer_diameter", 1.0),
        ("hole_diameter", "rim_diameter", 1.0),
        ("outer_diameter", "rim_diameter", 1.0),
        ("hole_depth", "length", 1.0),
    ),
    BOX: (("hole_diameter", "width", 1.0), ("hole_diameter", "depth", 1.0), ("hole_depth", "height", 1.0)),
    BENT_BRACKET: (
        *((f"{leg}_hole_diameter", "strip_width", 1.0) for leg in LEGS),
        *((f"{leg}_hole_diameter", f"{leg}_leg", 1.0) for leg in LEGS),
        *(("thickness", f"{leg}_leg", 1.0) for leg in LEGS),
        # Possible, but far more often a wrong reading. The strip width is often missing on a sketch
        *((f"{leg}_hole_diameter", f"{leg}_leg", 0.5) for leg in LEGS),
    ),
}
_DIAMETERS = ("hole_diameter", "outer_diameter", "base_diameter", "rim_diameter")
_SIGN_AS_DIGIT_RE = re.compile(r"\s*[9068]\s*(\d.*)")


def _behind_a_sign(text: str) -> str:
    """The rest of a label if its first digit may be a diameter sign (Ø) that was read as a digit, else empty."""
    found = _SIGN_AS_DIGIT_RE.fullmatch(text)
    return found[1].strip() if found else ""


def _mark_sizes_that_cannot_fit(
    part: SolidPart, reading: SolidReading, notes: dict[str, str], doubtful: set[str], bare: dict[str, float]
) -> None:
    """Mark both boxes when one size is too big for the other. Nothing is corrected: either label can be the wrong one.

    A hole that cannot fit is not filled in at all: its box stays empty and says what was read and why it was not used.
    If the small size was in doubt already, that explains it and the other box is left alone.
    """
    boxes = _every_box(part.kind)
    marked: set[str] = set()
    rejected: list[str] = []
    for small, large, share in _MUST_FIT.get(part.kind, ()):
        a, b, name = part.sizes.get(small), part.sizes.get(large), boxes[large].label
        if part.kind == RIM_OR_HEAD and small == "hole_depth" and b is not None:
            thickness = part.sizes.get("rim_thickness")  # the length may be the one without the rim
            b, name = None if thickness is None else b + thickness, "the length and the rim or head together"
        if a is None or b is None or a < share * b - _TOL_MM or small in marked:
            continue
        marked.add(small)
        measure = _ALSO_FILLS.get((part.kind, small), small)
        text = next(s.text for s in reading.sizes if s.measures == measure)
        inside = _behind_a_sign(text) if measure in _DIAMETERS else ""
        if measure in ("hole_diameter", "hole_depth"):
            large_text = f"{name} ({short_size(b, 'in' if reading.unit == 'in' else 'mm')})"
            why = f"is not smaller than {large_text}" if share == 1.0 else f"is more than half of {large_text}"
            notes[small] = f"Read: '{text}'. Not used, because it cannot fit: it {why}."
            if inside:
                notes[small] += (
                    f" The {text.strip()[0]} may be a Ø or the circle of the hole drawn next to the number. "
                    f"If the sketch says {inside} or Ø {inside}, type {inside}."
                )
            rejected.append(small)
            if share == 1.0 and small not in doubtful:
                notes[large] = f"{notes[large].rstrip('.')}. Smaller than the hole that was read ('{text}'). Check it."
                doubtful.add(large)
            doubtful.add(small)
            continue
        both = share == 1.0 and small not in doubtful
        big = "Too big for" if share == 1.0 else "Very big next to"
        notes[small] = f"{notes[small].rstrip('.')}. {big} {boxes[large].label}. Check {'both' if both else 'it'}."
        if inside and "A Ø can" not in notes[small]:
            notes[small] += f" A Ø can look like a {text.strip()[0]}. If the sketch says Ø {inside}, type {inside}."
        doubtful.add(small)
        if both:
            notes[large] = f"{notes[large].rstrip('.')}. Smaller than {boxes[small].label}. Check both."
            doubtful.add(large)
    thickness, length = part.sizes.get("rim_thickness"), part.sizes.get("length")
    if part.kind == RIM_OR_HEAD and None not in (thickness, length) and thickness >= length - _TOL_MM:  # type: ignore[operator]
        notes["rim_thickness"] = f"{notes['rim_thickness'].rstrip('.')}. Only possible if the length is without the rim or head."
        doubtful.add("rim_thickness")
    if part.kind == RIM_OR_HEAD and reading.kind == CYLINDER and "outer_diameter" in part.sizes:
        # For a plain cylinder the AI was asked for the widest size
        notes["outer_diameter"] = f"{notes['outer_diameter'].rstrip('.')}. This may be the rim or head. Check it."
        doubtful.add("outer_diameter")
    for key in rejected:
        del part.sizes[key]
        bare.pop(key, None)


def _two_base_sides(reading: SolidReading) -> list[ReadSize]:
    """The different sizes read for the sides of the base; empty if all of them are the same."""
    different: list[ReadSize] = []
    for s in reading.sizes:
        if s.measures == "base_side" and all(abs(s.mm(reading.unit) - d.mm(reading.unit)) > 0.01 for d in different):
            different.append(s)
    return different if len(different) > 1 else []


def place_note(reading: SolidReading) -> str:
    """What to say about the place of a hole, which the sketch often leaves out."""
    used = {s.text for s in reading.sizes if s.measures != "hole_position"}
    places = list(dict.fromkeys(s.text for s in reading.sizes if s.measures == "hole_position" and s.text not in used))
    if not places:
        return "The sketch does not say where the holes go. Type the places, or use the button."
    return (
        "The sketch may give places for holes (" + ", ".join(f"'{t}'" for t in places) + "), but not clearly for which. "
        "Type the places, or use the button."
    )


def slope_hint(reading: SolidReading, kind: str) -> str:
    """What the AI took the slanted sizes for. Only a hint: it often mixes up a corner edge and the middle of a face."""
    slopes = {_ALSO_FILLS.get((kind, key), key) for key, _ in _CHOICES[kind][0].options}
    read = list(dict.fromkeys((s.text, s.measures) for s in reading.sizes if s.measures in slopes))
    if not read:
        return "No height or slope was found on the sketch"
    return "The AI took " + " and ".join(f"'{text}' for {_SLOPE_WORDS[key]}" for text, key in read) + ". Check the sketch."


def sizes_not_shown(reading: SolidReading, part: SolidPart) -> list[str]:
    """Labels that were read on the page and belong to no box that is asked for now."""
    asked = {_ALSO_FILLS.get((part.kind, box.key), box.key) for box in size_boxes(part)}
    shown = {s.text for s in reading.sizes if s.measures in asked}
    shown |= {text for text, measures in reading.unusable if measures in asked}
    return [t for t in dict.fromkeys([*(s.text for s in reading.sizes), *(text for text, _ in reading.unusable)]) if t not in shown]

"""What a part is that is not flat: its kind, the sizes it needs, and whether they fit together.

The local AI names the object and copies the sizes (``solid_reader``), the owner confirms them in a form, and
``solid_builder`` builds the part. Nothing here has a default: a size nobody gave stays ``None`` and is asked for.

GUI-free and kernel-free. All sizes are in millimeters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sketch_ingest.size_text import UNIT_MM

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
BUILDABLE_KINDS: frozenset[str] = frozenset({BOX, CYLINDER})

NO_HOLE, THROUGH, BLIND = "none", "through", "blind"
MAX_SIZE_MM = 2000.0
_TOL_MM = 0.01  # the thinnest wall that counts as one


@dataclass(frozen=True, slots=True)
class SizeBox:
    """One size the form asks for."""

    key: str
    label: str
    zero_ok: bool = False


@dataclass(frozen=True, slots=True)
class ChoiceBox:
    """One question with fixed answers. It starts unanswered, and the answer decides which sizes are needed."""

    key: str
    label: str
    options: tuple[tuple[str, str], ...]  # (value, text)


_HOLE = ChoiceBox("hole", "Hole", ((NO_HOLE, "No hole"), (THROUGH, "All the way through"), (BLIND, "To a depth")))
_CHOICES: dict[str, tuple[ChoiceBox, ...]] = {
    BOX: (ChoiceBox("hole", "Hole in the top", _HOLE.options),),
    CYLINDER: (ChoiceBox("hole", "Hole along the middle", _HOLE.options),),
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
}
_HOLE_PLACE = (
    SizeBox("hole_from_left", "Left side to the middle of the hole"),
    SizeBox("hole_from_front", "Front to the middle of the hole"),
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
        )


@dataclass(slots=True)
class SolidPart:
    """What the owner confirmed in the form."""

    kind: str = ""
    sizes: dict[str, float | None] = field(default_factory=dict)
    choices: dict[str, str] = field(default_factory=dict)
    unit: str = "mm"  # the unit the part is shown in

    def size(self, key: str) -> float | None:
        return self.sizes.get(key)


def size_boxes(part: SolidPart) -> list[SizeBox]:
    """The sizes this part needs, with the choices made so far."""
    boxes = list(_SIZES.get(part.kind, ()))
    hole = part.choices.get("hole")
    if hole in (THROUGH, BLIND):
        boxes.append(_HOLE_DIAMETER)
        if hole == BLIND:
            boxes.append(_HOLE_DEPTH)
        if part.kind == BOX:
            boxes.extend(_HOLE_PLACE)
    return boxes


def choice_boxes(part: SolidPart) -> list[ChoiceBox]:
    return list(_CHOICES.get(part.kind, ()))


def _every_box(kind: str) -> dict[str, SizeBox]:
    """The sizes a kind can need, whatever is chosen."""
    if kind not in _SIZES:
        return {}
    boxes = [*_SIZES[kind], *((_HOLE_DIAMETER, _HOLE_DEPTH) if kind in (BOX, CYLINDER) else ())]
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
    if wrong:
        return wrong

    def too_big(small: str, large: str) -> bool:
        a, b = given.get(small), given.get(large)
        return a is not None and b is not None and a >= b - _TOL_MM

    length, across = ("height", "width") if part.kind == BOX else ("length", "outer_diameter")
    if part.kind == CYLINDER and too_big("hole_diameter", across):
        wrong.append("The hole is as wide as the part or wider.")
    if too_big("hole_depth", length):
        wrong.append(f"The hole is as deep as the part or deeper. If it goes through, choose \"{dict(_HOLE.options)[THROUGH]}\".")
    if part.kind == BOX and given.get("hole_diameter") is not None:
        radius = 0.5 * given["hole_diameter"]  # type: ignore[operator]
        for place, side, name in (("hole_from_left", "width", "left or right side"), ("hole_from_front", "depth", "front or back")):
            at, full = given.get(place), given.get(side)
            if at is not None and full is not None and not radius + _TOL_MM < at < full - radius - _TOL_MM:
                wrong.append(f"The hole runs into the {name}.")
    return wrong


def reasons_not_to_build_solid(part: SolidPart) -> list[str]:
    """Empty if the part may be built."""
    reason = cannot_build_reason(part.kind)
    if reason:
        return [reason]
    missing = missing_sizes_of(part)
    return ([f"Still empty: {', '.join(missing)}."] if missing else []) + fit_problems(part)


@dataclass(frozen=True, slots=True)
class Prefill:
    """What the form starts with, and what it says next to each box."""

    part: SolidPart
    notes: dict[str, str]  # box key -> what was read there
    doubtful: frozenset[str]  # box keys to check
    bare: frozenset[str]  # box keys whose number has no unit on the page


def prefill(reading: SolidReading, kind: str | None = None) -> Prefill:
    """Put the sizes that were read into the boxes of ``kind`` (the AI's own kind if not given).

    Two different sizes read for one box are a contradiction: the box stays empty and names both. One label read for
    two boxes is kept but marked, because it often belongs to only one of them.
    """
    part = SolidPart(kind or reading.kind)
    notes: dict[str, str] = {}
    doubtful: set[str] = set()
    bare: set[str] = set()
    boxes = _every_box(part.kind)
    for key in boxes:
        found = [s for s in reading.sizes if s.measures == key]
        if not found:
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
            boxes[s.measures].label for s in reading.sizes
            if s.measures != key and s.measures in boxes and s.text == first.text
        ]
        if first.doubtful:
            notes[key] += f". {first.doubtful}"
            doubtful.add(key)
        elif also:
            notes[key] += f", also for {', '.join(dict.fromkeys(also))}. Check it."
            doubtful.add(key)
        if not first.unit and not reading.unit_written:
            bare.add(key)
    return Prefill(part, notes, frozenset(doubtful), frozenset(bare))


def sizes_not_shown(reading: SolidReading, part: SolidPart) -> list[str]:
    """Labels that were read on the page and belong to no box that is asked for now."""
    asked = {box.key for box in size_boxes(part)}
    return list(dict.fromkeys(s.text for s in reading.sizes if s.measures not in asked))

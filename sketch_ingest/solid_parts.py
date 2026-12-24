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
BUILDABLE_KINDS: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class SizeBox:
    """One size the form asks for."""

    key: str
    label: str
    zero_ok: bool = False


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

    def size(self, key: str) -> float | None:
        return self.sizes.get(key)


def size_boxes(part: SolidPart) -> list[SizeBox]:
    """The sizes this part needs, with the choices made so far."""
    return []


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
    """Labels of the boxes that are still empty."""
    return [box.label for box in size_boxes(part) if part.size(box.key) is None]


def fit_problems(part: SolidPart) -> list[str]:
    """Why the given sizes cannot belong to one part. Sizes that are missing are not judged."""
    return [
        f"{box.label} must be more than 0."
        for box in size_boxes(part)
        if part.size(box.key) is not None and (part.size(box.key) < 0.0 or (part.size(box.key) == 0.0 and not box.zero_ok))  # type: ignore[operator]
    ]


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
    unused: tuple[str, ...]  # labels read on the page that no box shows


def prefill(reading: SolidReading, kind: str | None = None) -> Prefill:
    """Put the sizes that were read into the boxes of ``kind`` (the AI's own kind if not given).

    Two different sizes read for one box are a contradiction: the box stays empty and names both. One label read for
    two boxes is kept but marked, because it often belongs to only one of them.
    """
    part = SolidPart(kind or reading.kind)
    notes: dict[str, str] = {}
    doubtful: set[str] = set()
    bare: set[str] = set()
    shown: set[int] = set()
    boxes = {box.key: box for box in size_boxes(part)}
    for key in boxes:
        found = [(i, s) for i, s in enumerate(reading.sizes) if s.measures == key]
        if not found:
            continue
        shown.update(i for i, _ in found)
        first = found[0][1]
        texts = list(dict.fromkeys(s.text for _, s in found))
        if any(abs(s.mm(reading.unit) - first.mm(reading.unit)) > 0.01 for _, s in found):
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
    unused = tuple(dict.fromkeys(s.text for i, s in enumerate(reading.sizes) if i not in shown))
    return Prefill(part, notes, frozenset(doubtful), frozenset(bare), unused)

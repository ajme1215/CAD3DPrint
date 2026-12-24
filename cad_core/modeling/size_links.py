"""Names of sizes and the formulas that lengths follow, as they are kept in a part (``docs/NAMED_SIZES_PLAN.md``).

The features keep plain lengths, so a part builds the same without this module. ``SizeLinks`` holds the names (``wall`` = 3 mm) and
the links (the distance of ``ext_1`` follows ``wall * 2``) beside them. Every link remembers the length that was last written: if
the feature has another one now, somebody typed a number there, and the number wins. ``cad_core.modeling.sizes`` does the work.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from cad_core.modeling.formulas import Formula, FormulaError, check_name, parse_formula

#: Lengths closer than this are the same: rounding on the way from mm to inches and back is not typing
SAME_MM = 1e-6


@dataclass(frozen=True, slots=True, order=True)
class SizeRef:
    """Which length: ``key`` is a field of the feature (``"distance"``) or a dimension of the sketch (``"dim:c12"``)."""

    feature_id: str
    key: str


@dataclass(frozen=True, slots=True)
class SizeLink:
    """A length that follows ``formula``; ``mm`` was written last (as the owner sees it, without the direction)."""

    formula: Formula
    mm: float


@dataclass(slots=True)
class SizeLinks:
    """The names and links of a part. ``dropped``: links that ended because a number was typed, shown so they can be made again."""

    names: dict[str, Formula] = field(default_factory=dict)
    links: dict[SizeRef, SizeLink] = field(default_factory=dict)
    dropped: dict[SizeRef, Formula] = field(default_factory=dict)
    #: What a file had that cannot be used; not saved
    problems: list[str] = field(default_factory=list, compare=False)

    def __bool__(self) -> bool:
        return bool(self.names or self.links or self.dropped)

    def copy(self) -> SizeLinks:
        return SizeLinks(dict(self.names), dict(self.links), dict(self.dropped))

    def forget_feature(self, feature_id: str) -> None:
        """The feature is gone. Its id may be used again, for something else."""
        for kept in (self.links, self.dropped):
            for ref in [r for r in kept if r.feature_id == feature_id]:
                del kept[ref]

    def to_dict(self) -> dict[str, Any]:
        def place(ref: SizeRef) -> dict[str, str]:
            return {"feature": ref.feature_id, "size": ref.key}

        return {
            "names": [{"name": name, "formula": f.text} for name, f in self.names.items()],
            "links": [place(ref) | {"formula": link.formula.text, "mm": link.mm} for ref, link in self.links.items()],
            "dropped": [place(ref) | {"formula": f.text} for ref, f in self.dropped.items()],
        }

    @classmethod
    def from_dict(cls, data: Any) -> SizeLinks:
        """Read what can be read. A part must open even if its names were damaged: whatever is wrong goes to ``problems``."""
        out = cls()

        def entries(key: str) -> list[dict[str, Any]]:
            found = data.get(key, []) if isinstance(data, dict) else None
            if not isinstance(found, list):
                out.problems.append(f"The {key} of the sizes could not be read.")
                return []
            return [e if isinstance(e, dict) else {} for e in found]

        def formula_of(entry: dict[str, Any]) -> Formula:
            return parse_formula(str(entry.get("formula", "")), "mm")

        def ref_of(entry: dict[str, Any]) -> SizeRef:
            return SizeRef(str(entry.get("feature", "")), str(entry.get("size", "")))

        for entry in entries("names"):
            try:
                out.names[check_name(str(entry.get("name", "")), out.names)] = formula_of(entry)
            except FormulaError as exc:
                out.problems.append(f"The name {entry.get('name', '')!r} was left out: {exc}.")
        for entry in entries("links"):
            try:
                mm = float(entry.get("mm", math.nan))
                if not math.isfinite(mm):
                    raise FormulaError("its size is missing")
                out.links[ref_of(entry)] = SizeLink(formula_of(entry), mm)
            except (FormulaError, TypeError, ValueError) as exc:
                out.problems.append(f"A formula was left out: {exc}.")
        for entry in entries("dropped"):
            try:
                out.dropped[ref_of(entry)] = formula_of(entry)
            except FormulaError:
                pass  # only a reminder of an old formula
        return out

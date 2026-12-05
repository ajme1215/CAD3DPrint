"""Strict deterministic unit tracking for CAD3DPrint.

All internal geometry coordinates and B-Rep kernel operations are stored and
executed strictly in millimeters (mm). Conversions to/from inches use the exact
international inch definition (1 inch == 25.4 mm).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

MM_PER_INCH: float = 25.4


class Unit(str, Enum):
    """Supported linear units."""

    MM = "mm"
    INCH = "in"

    @property
    def label(self) -> str:
        return "Millimeters (mm)" if self == Unit.MM else "Inches (in)"

    @property
    def suffix(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class Length:
    """Immutable linear quantity stored canonically in millimeters."""

    mm: float

    def __post_init__(self) -> None:
        val = float(self.mm)
        if not math.isfinite(val):
            raise ValueError(f"Length must be finite, got {self.mm!r}")
        object.__setattr__(self, "mm", val)

    @classmethod
    def from_mm(cls, value: float) -> Length:
        return cls(mm=float(value))

    @classmethod
    def from_inch(cls, value: float) -> Length:
        return cls(mm=float(value) * MM_PER_INCH)

    @classmethod
    def from_value(cls, value: float, unit: Unit | str = Unit.MM) -> Length:
        u = Unit(unit)
        return cls.from_mm(value) if u == Unit.MM else cls.from_inch(value)

    @classmethod
    def parse(cls, text: str, default_unit: Unit = Unit.MM) -> Length:
        """Parse strings like '12.5', '12.5 mm', '0.5 in', '0.5\"'."""
        cleaned = text.strip().lower()
        match = re.fullmatch(
            r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(mm|millimeters?|in|inch|inches|\")?",
            cleaned,
        )
        if not match:
            raise ValueError(f"Cannot parse length string: {text!r}")
        num = float(match.group(1))
        unit_tok = match.group(2)
        if unit_tok is None:
            unit = default_unit
        elif unit_tok.startswith("mm") or unit_tok.startswith("milli"):
            unit = Unit.MM
        else:
            unit = Unit.INCH
        return cls.from_value(num, unit)

    @property
    def inch(self) -> float:
        return self.mm / MM_PER_INCH

    def to(self, unit: Unit | str) -> float:
        u = Unit(unit)
        return self.mm if u == Unit.MM else self.inch

    def format(self, unit: Unit | str = Unit.MM, decimals: int = 3) -> str:
        u = Unit(unit)
        return f"{self.to(u):.{decimals}f} {u.value}"

    def to_dict(self) -> dict[str, Any]:
        return {"mm": self.mm}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | float | int) -> Length:
        if isinstance(data, (int, float)):
            return cls.from_mm(float(data))
        if "mm" in data:
            return cls.from_mm(float(data["mm"]))
        if "in" in data:
            return cls.from_inch(float(data["in"]))
        if "value" in data and "unit" in data:
            return cls.from_value(float(data["value"]), Unit(data["unit"]))
        raise ValueError(f"Invalid Length payload: {data!r}")

    def __add__(self, other: Length) -> Length:
        if not isinstance(other, Length):
            return NotImplemented
        return Length(self.mm + other.mm)

    def __sub__(self, other: Length) -> Length:
        if not isinstance(other, Length):
            return NotImplemented
        return Length(self.mm - other.mm)

    def __neg__(self) -> Length:
        return Length(-self.mm)

    def __mul__(self, scalar: float) -> Length:
        if not isinstance(scalar, (int, float)):
            return NotImplemented
        return Length(self.mm * float(scalar))

    def __rmul__(self, scalar: float) -> Length:
        return self.__mul__(scalar)

    def __truediv__(self, other: float | Length) -> Length | float:
        if isinstance(other, Length):
            return self.mm / other.mm
        if isinstance(other, (int, float)):
            return Length(self.mm / float(other))
        return NotImplemented

    def __lt__(self, other: Length) -> bool:
        return self.mm < other.mm

    def __le__(self, other: Length) -> bool:
        return self.mm <= other.mm

    def __gt__(self, other: Length) -> bool:
        return self.mm > other.mm

    def __ge__(self, other: Length) -> bool:
        return self.mm >= other.mm


@dataclass(frozen=True, slots=True)
class Angle:
    """Immutable angular quantity stored canonically in degrees."""

    degrees: float

    def __post_init__(self) -> None:
        val = float(self.degrees)
        if not math.isfinite(val):
            raise ValueError(f"Angle must be finite, got {self.degrees!r}")
        object.__setattr__(self, "degrees", val)

    @classmethod
    def from_degrees(cls, deg: float) -> Angle:
        return cls(degrees=float(deg))

    @classmethod
    def from_radians(cls, rad: float) -> Angle:
        return cls(degrees=math.degrees(float(rad)))

    @property
    def radians(self) -> float:
        return math.radians(self.degrees)

    def format(self, decimals: int = 2) -> str:
        return f"{self.degrees:.{decimals}f} deg"

    def to_dict(self) -> dict[str, Any]:
        return {"degrees": self.degrees}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | float | int) -> Angle:
        if isinstance(data, (int, float)):
            return cls.from_degrees(float(data))
        if "degrees" in data:
            return cls.from_degrees(float(data["degrees"]))
        if "radians" in data:
            return cls.from_radians(float(data["radians"]))
        raise ValueError(f"Invalid Angle payload: {data!r}")


@dataclass(slots=True)
class DocumentUnits:
    """Tracks a document's active display unit while keeping mm internally."""

    display_unit: Unit = Unit.MM

    def to_display(self, length: Length | float) -> float:
        l = length if isinstance(length, Length) else Length.from_mm(length)
        return l.to(self.display_unit)

    def from_display(self, value: float) -> Length:
        return Length.from_value(value, self.display_unit)

    def format_length(self, length: Length | float, decimals: int = 3) -> str:
        l = length if isinstance(length, Length) else Length.from_mm(length)
        return l.format(self.display_unit, decimals=decimals)

    def area_scale(self) -> float:
        return 1.0 if self.display_unit == Unit.MM else 1.0 / (MM_PER_INCH ** 2)

    def volume_scale(self) -> float:
        return 1.0 if self.display_unit == Unit.MM else 1.0 / (MM_PER_INCH ** 3)

    def area_suffix(self) -> str:
        return "mm^2" if self.display_unit == Unit.MM else "in^2"

    def volume_suffix(self) -> str:
        return "mm^3" if self.display_unit == Unit.MM else "in^3"

    def to_dict(self) -> dict[str, Any]:
        return {"display_unit": self.display_unit.value}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentUnits:
        return cls(display_unit=Unit(data.get("display_unit", "mm")))

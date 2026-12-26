"""A box for a length that is asked for: it starts empty, in the unit of the drawing."""

from __future__ import annotations

from typing import Callable

from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox, QWidget

from cad_core.units import Unit
from sketch_ingest.size_text import typed_size_mm
from sketch_ingest.studio_render import _fmt_len


class LengthBox(QDoubleSpinBox):
    """Size box that always holds mm but shows and reads the drawing's unit, fractions of an inch included."""

    def __init__(self, missing_text: Callable[[Unit], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._unit = Unit.MM
        self._missing_text = missing_text
        self.lineEdit().setPlaceholderText("Type the size, for example 5")
        self.setDecimals(4)
        self.setRange(0.0, 2000.0)
        # Only a finished number counts, not every digit while typing "20"
        self.setKeyboardTracking(False)
        self.set_unit(Unit.MM)

    def set_unit(self, unit: Unit) -> None:
        self._unit = unit
        self.setSingleStep(25.4 / 16.0 if unit == Unit.INCH else 1.0)
        self.setSpecialValueText(self._missing_text(unit))
        self.setValue(self.value())  # show it in the new unit

    def setValue(self, value: float) -> None:  # noqa: N802 (Qt name)
        super().setValue(value)
        self._empty_if_missing()

    def _empty_if_missing(self) -> None:
        """While the box is in use, the sentence about the missing size makes room: digits typed into it were lost."""
        if self.hasFocus() and self.value() == self.minimum():
            self.lineEdit().clear()

    def focusInEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().focusInEvent(event)
        self._empty_if_missing()

    def focusOutEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().focusOutEvent(event)
        if self.value() == self.minimum():
            self.setValue(self.value())  # left empty: say again what will happen

    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt name)
        return _fmt_len(value, self._unit)

    def valueFromText(self, text: str) -> float:  # noqa: N802
        value = typed_size_mm(text, self._unit.value)
        return self.value() if value is None else value

    def validate(self, text: str, pos: int) -> object:
        value = typed_size_mm(text, self._unit.value)
        ok = value is not None and self.minimum() <= value <= self.maximum()
        return (QValidator.State.Acceptable if ok else QValidator.State.Intermediate, text, pos)

"""The Printing panel: what may go wrong when the part is printed, one row for each place, and the limits of the printer."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

from PySide6.QtCore import QSettings, QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from cad_core.units import MM_PER_INCH, Unit
from print_export.print_checks import Limits, Problem, problem_text
from sketch_ingest.size_text import short_size
from ui_desktop.length_box import LengthBox

ASK = "Not checked yet. Click Check for Printing."
CHANGED = "The part was changed or is being changed. Click Check for Printing to check it again."
ABOUT = (
    "The part is checked standing as it is drawn: up is Z. If you lay it on another side in the slicer, the overhangs change.\n"
    "Not checked: tapered holes, slots and gaps, how well it sticks to the plate, strength."
)
_SETTINGS = "print_checks/"
_GREY, _AMBER = "#9AA5B1", "#FFB74D"
_SMALLEST_MM = 0.1
#: The largest value of each limit. A size typed in the wrong unit is no wall limit, and one would take a lot of memory
_LARGEST = {"bed_x_mm": 2000.0, "bed_y_mm": 2000.0, "bed_z_mm": 2000.0, "wall_mm": 5.0, "overhang_deg": 89.0, "hole_mm": 10.0}


def load_limits(settings: QSettings) -> Limits:
    """The limits used last on this computer; a common one for each that is missing or damaged."""
    values = {}
    for f in dataclasses.fields(Limits):
        try:
            value = float(settings.value(_SETTINGS + f.name))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and _SMALLEST_MM <= value <= _LARGEST[f.name]:
            values[f.name] = value
    return Limits(**values)


def save_limits(settings: QSettings, limits: Limits) -> None:
    for name, value in dataclasses.asdict(limits).items():
        settings.setValue(_SETTINGS + name, value)


class PrintCheckPanel(QWidget):
    """Shows problems and asks for a check; the window does it and marks the places on the part."""

    check_requested = Signal()
    limits_changed = Signal()
    row_selected = Signal(int)  # -1: none

    def __init__(self, limits: Limits, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._unit = Unit.MM
        self._problems: list[Problem] = []
        box = QVBoxLayout(self)
        box.setContentsMargins(6, 6, 6, 6)
        self.btn_check = QPushButton("Check for Printing", self)
        self.btn_check.clicked.connect(self.check_requested)
        box.addWidget(self.btn_check)
        self.lbl_result = QLabel(ASK, self)
        self.lbl_result.setWordWrap(True)
        box.addWidget(self.lbl_result)
        self.list = QListWidget(self)
        self.list.setWordWrap(True)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.currentRowChanged.connect(self.row_selected)
        box.addWidget(self.list, 1)
        self.lbl_about = QLabel(ABOUT, self)
        self.lbl_about.setWordWrap(True)
        self.lbl_about.setStyleSheet(f"color:{_GREY};")
        box.addWidget(self.lbl_about)

        group = QGroupBox("Your printer", self)
        form = QFormLayout(group)
        self.box_bed = [self._length_box(group, name) for name in ("bed_x_mm", "bed_y_mm", "bed_z_mm")]
        for name, widget in zip(("Width (X):", "Depth (Y):", "Height (Z):"), self.box_bed):
            form.addRow(name, widget)
        self.box_wall = self._length_box(group, "wall_mm")
        form.addRow("Thinnest wall:", self.box_wall)
        self.box_hole = self._length_box(group, "hole_mm")
        form.addRow("Smallest hole:", self.box_hole)
        self.box_angle = QSpinBox(group)
        self.box_angle.setRange(1, 89)
        self.box_angle.setSuffix("°")
        self.box_angle.setKeyboardTracking(False)
        self.box_angle.setToolTip("How far a face may lean out from upright before it counts as steep")
        form.addRow("Steepest overhang:", self.box_angle)
        self.btn_common = QPushButton("Use Common Limits", group)
        self.btn_common.clicked.connect(self._use_common)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.btn_common)
        form.addRow(row)
        box.addWidget(group)
        self._small_steps()
        self._set_limits(limits)
        for widget in self._boxes():
            widget.valueChanged.connect(self.limits_changed)

    @staticmethod
    def _length_box(parent: QWidget, limit: str) -> LengthBox:
        box = LengthBox(lambda _unit: "", parent)
        box.setRange(_SMALLEST_MM, _LARGEST[limit])
        return box

    def _boxes(self) -> tuple[QDoubleSpinBox | QSpinBox, ...]:
        return (*self.box_bed, self.box_wall, self.box_angle, self.box_hole)  # in the order of ``Limits``

    def limits(self) -> Limits:
        return Limits(*(float(b.value()) for b in self._boxes()))

    def _set_limits(self, limits: Limits) -> None:
        for widget, value in zip(self._boxes(), dataclasses.astuple(limits)):
            with QSignalBlocker(widget):
                widget.setValue(int(value) if widget is self.box_angle else value)

    def _use_common(self) -> None:
        self._set_limits(Limits())
        self.limits_changed.emit()

    def set_unit(self, unit: Unit) -> None:
        """Write everything anew in ``unit``; the result stays."""
        self._unit = unit
        for widget in (*self.box_bed, self.box_wall, self.box_hole):
            with QSignalBlocker(widget):
                widget.set_unit(unit)
        self._small_steps()
        self._write_rows(self.list.currentRow())

    def _small_steps(self) -> None:
        for widget in (self.box_wall, self.box_hole):
            widget.setSingleStep(0.1 if self._unit == Unit.MM else 0.005 * MM_PER_INCH)

    def rows(self) -> list[str]:
        return [self.list.item(i).text() for i in range(self.list.count())]

    @property
    def is_fresh(self) -> bool:
        """Nothing was checked yet, so there is nothing to forget."""
        return self.lbl_result.text() == ASK

    @property
    def has_result(self) -> bool:
        return self._has_result

    _has_result = False

    def show_result(self, problems: Sequence[Problem], *, not_checked: Sequence[str] = ()) -> None:
        """``not_checked``: sentences about what the result leaves out."""
        self._has_result = True
        self._problems = list(problems)
        n = sum(not p.is_note for p in problems)
        text = "Nothing found by these 4 checks: size, steep overhangs, thin walls, small holes."
        if n:
            text = f"{n} place{'' if n == 1 else 's'} to look at. Click a row to light it up."
        self._say("\n".join([text, *not_checked]), warn=bool(n or not_checked))
        self._write_rows()

    def show_failure(self, text: str) -> None:
        """The check could not be done. That is not the same as nothing found."""
        self.forget(text)

    def forget(self, text: str = CHANGED) -> None:
        self._has_result = False
        self._problems = []
        self._say(text, warn=text not in (ASK, CHANGED))
        self._write_rows()

    def _say(self, text: str, *, warn: bool) -> None:
        self.lbl_result.setText(text)
        self.lbl_result.setStyleSheet(f"color:{_AMBER};" if warn else "")

    def _write_rows(self, selected: int = -1) -> None:
        with QSignalBlocker(self.list):
            self.list.clear()
            self.list.addItems([problem_text(p, lambda mm: short_size(mm, self._unit.value)) for p in self._problems])
            self.list.setCurrentRow(selected)

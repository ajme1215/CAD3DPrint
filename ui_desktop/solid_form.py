"""The form that asks what a sketch shows and which sizes the part has, before a solid part is built.

It starts with what the local AI read, if anything. The owner can pick another shape and correct every size. Build stays
off until every box is filled and the sizes fit together (``sketch_ingest.solid_parts`` decides that).
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from sketch_ingest.size_text import size_text, typed_size_mm
from sketch_ingest.solid_parts import (
    BOX,
    FLAT_PART,
    KIND_NAMES,
    Prefill,
    SizeBox,
    SolidPart,
    SolidReading,
    cannot_build_reason,
    choice_boxes,
    prefill,
    reasons_not_to_build_solid,
    size_boxes,
    sizes_not_shown,
)

BUILD, FLAT, CANCEL = "build", "flat", "cancel"

_GREY, _AMBER, _RED = "#9FB0C4", "#E8B04B", "#F06464"


def _side_across(key: str) -> str:
    """For the place of a hole between two sides: the box that says how far they are apart. Empty for other boxes."""
    if key.endswith("_from_side"):
        return "strip_width"
    return {"hole_from_left": "width", "hole_from_front": "depth"}.get(key, "")


class SizeEdit(QLineEdit):
    """A box for one size. Empty or unreadable text is no size: ``mm`` is then ``None``."""

    changed = Signal()

    def __init__(self, unit: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.unit = unit
        self.mm: float | None = None
        self.is_bare = False  # the number has no unit on the page: it keeps its digits when the units are changed
        self.textEdited.connect(self._on_typed)

    def set_mm(self, mm: float | None, *, bare: bool = False) -> None:
        self.mm, self.is_bare = mm, bare
        self.setText("" if mm is None else size_text(mm, self.unit))

    def set_unit(self, unit: str) -> None:
        if unit == self.unit:
            return
        if self.is_bare and self.mm is not None:
            self.mm *= 25.4 if unit == "in" else 1.0 / 25.4
        self.unit = unit
        if self.mm is not None:
            self.setText(size_text(self.mm, unit))

    def _on_typed(self, text: str) -> None:
        self.mm, self.is_bare = typed_size_mm(text, self.unit), False
        self.changed.emit()


class SolidPartDialog(QDialog):
    """"This looks like a bushing": confirm the shape, fill the sizes, build. ``outcome`` says how it was left."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        reading: SolidReading | None = None,
        part: SolidPart | None = None,
        photo: QPixmap | None = None,
        refused_as_flat: bool = False,
    ) -> None:
        """``part``: what was filled in before, when the form is opened again. ``refused_as_flat``: the flat reader
        could not make a flat part of the sketch, so that answer of the AI is not repeated."""
        super().__init__(parent)
        self.setWindowTitle("What Is This Part?")
        self.outcome = CANCEL
        self.reading = reading
        self._fill: Prefill | None = None
        self._edits: dict[str, SizeEdit] = {}
        self._choices: dict[str, QComboBox] = {}
        self._values: dict[str, tuple[float | None, bool]] = {}  # every size so far, also of boxes not shown right now

        root = QHBoxLayout(self)
        if photo is not None and not photo.isNull():
            picture = QLabel(self)
            picture.setPixmap(
                photo.scaled(560, 560, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
            picture.setAlignment(Qt.AlignmentFlag.AlignTop)
            root.addWidget(picture)
        side = QVBoxLayout()
        root.addLayout(side, 1)

        self.lbl_title = QLabel(self)
        self.lbl_title.setStyleSheet("font-size:13pt; font-weight:600;")
        self.lbl_title.setWordWrap(True)
        side.addWidget(self.lbl_title)
        self.lbl_read = QLabel(self)
        self.lbl_read.setWordWrap(True)
        self.lbl_read.setStyleSheet(f"color:{_GREY};")
        side.addWidget(self.lbl_read)

        top = QFormLayout()
        self.cmb_kind = QComboBox(self)
        self.cmb_kind.addItem("Choose...", "")
        for kind, (name, _) in KIND_NAMES.items():
            self.cmb_kind.addItem(name, kind)
        top.addRow("Shape:", self.cmb_kind)
        self.cmb_unit = QComboBox(self)
        self.cmb_unit.addItem("mm", "mm")
        self.cmb_unit.addItem("inches", "in")
        top.addRow("Units:", self.cmb_unit)
        side.addLayout(top)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._body = QWidget(scroll)
        self._form = QFormLayout(self._body)
        scroll.setWidget(self._body)
        side.addWidget(scroll, 1)

        self.lbl_problem = QLabel(self)
        self.lbl_problem.setWordWrap(True)
        side.addWidget(self.lbl_problem)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.btn_build = QPushButton(self)
        self.btn_build.setStyleSheet("QPushButton:enabled { background:#23754C; font-weight:600; }")
        self.btn_build.clicked.connect(self._on_build)
        self.btn_cancel = QPushButton("Cancel", self)
        self.btn_cancel.clicked.connect(self.reject)
        for btn in (self.btn_build, self.btn_cancel):
            btn.setAutoDefault(False)  # Enter in a size box must not press a button
            buttons.addWidget(btn)
        side.addLayout(buttons)
        with_photo = photo is not None and not photo.isNull()
        self.setMinimumWidth(1100 if with_photo else 540)
        self.resize(1160 if with_photo else 600, 720)

        guess = "" if reading is None or (refused_as_flat and reading.kind == FLAT_PART) else reading.kind
        if refused_as_flat and reading is not None and reading.kind == FLAT_PART:
            self.lbl_title.setText("This could not be read as a flat part. What is it?")
        elif guess in KIND_NAMES:
            self.lbl_title.setText(f"This looks like {KIND_NAMES[guess][1]}. Is that right?")
        else:
            self.lbl_title.setText("What does the sketch show?")
        if reading is not None:
            self.cmb_unit.setCurrentIndex(self.cmb_unit.findData("in" if reading.unit == "in" else "mm"))
        kind = guess
        if part is not None:
            kind = part.kind
            self._values = {key: (mm, False) for key, mm in part.sizes.items()}
        self.cmb_kind.setCurrentIndex(max(0, self.cmb_kind.findData(kind)))
        self.cmb_kind.currentIndexChanged.connect(self._on_kind)
        self.cmb_unit.currentIndexChanged.connect(self._on_unit)
        self._show_kind(refill=part is None, choices=part.choices if part is not None else {})

    # -- what is filled in --------------------------------------------------------------------------------

    @property
    def unit(self) -> str:
        return str(self.cmb_unit.currentData())

    @property
    def part(self) -> SolidPart:
        """The part as it stands in the form."""
        return SolidPart(
            kind=str(self.cmb_kind.currentData()),
            sizes={key: edit.mm for key, edit in self._edits.items()},
            choices={key: str(combo.currentData()) for key, combo in self._choices.items()},
            unit=self.unit,
        )

    def edit(self, key: str) -> SizeEdit:
        return self._edits[key]

    def choice(self, key: str) -> QComboBox:
        return self._choices[key]

    # -- building the form --------------------------------------------------------------------------------

    def _on_kind(self) -> None:
        self._show_kind(refill=True, choices={})

    def _on_unit(self) -> None:
        for edit in self._edits.values():
            edit.set_unit(self.unit)
        self._refresh()

    def _on_choice(self) -> None:
        """Another answer needs other boxes; what was typed so far stays."""
        self._keep_values()
        self._lay_out(self.part)

    def _keep_values(self) -> None:
        self._values.update({key: (edit.mm, edit.is_bare) for key, edit in self._edits.items()})

    def _show_kind(self, *, refill: bool, choices: dict[str, str]) -> None:
        """Show the boxes of the chosen shape; ``refill`` them with what was read."""
        kind = str(self.cmb_kind.currentData())
        self._fill = prefill(self.reading, kind) if self.reading is not None else None
        if refill:
            self._values = {}
            if self._fill is not None:
                self._values = {key: (mm, key in self._fill.bare) for key, mm in self._fill.part.sizes.items()}
        self._lay_out(SolidPart(kind, choices=dict(choices)))

    def _lay_out(self, part: SolidPart) -> None:
        self._edits, self._choices = {}, {}
        while self._form.rowCount():
            row = self._form.takeRow(0)
            for item in (row.labelItem, row.fieldItem):
                if item is not None and item.widget() is not None:
                    item.widget().hide()
                    item.widget().deleteLater()  # not at once: the question that was just answered may be one of them
        chosen = SolidPart(part.kind, choices=part.choices)
        extra = [box for box in size_boxes(chosen) if box not in size_boxes(SolidPart(part.kind))]
        for box in size_boxes(SolidPart(part.kind)):
            self._add_size(box)
        for question in choice_boxes(part):
            combo = QComboBox(self._body)
            combo.addItem("Choose...", "")
            for value, text in question.options:
                combo.addItem(text, value)
            combo.setCurrentIndex(max(0, combo.findData(part.choices.get(question.key, ""))))
            combo.currentIndexChanged.connect(self._on_choice)
            self._choices[question.key] = combo
            self._form.addRow(f"{question.label}:", combo)
        for box in extra:
            self._add_size(box)
        places = {key: _side_across(key) for key in self._edits if _side_across(key)}
        if places:
            what = "the Hole" if part.kind == BOX else "All Holes"
            where = "in the Middle" if part.kind == BOX else "in the Middle of the Strip"
            middle = QPushButton(f"Put {what} {where}", self._body)
            middle.setAutoDefault(False)
            middle.clicked.connect(lambda: self._center_holes(places))
            self._form.addRow("", middle)
        self._refresh()

    def _add_size(self, box: SizeBox) -> None:
        mm, bare = self._values.get(box.key, (None, False))
        edit = SizeEdit(self.unit, self._body)
        edit.setPlaceholderText(box.hint)
        edit.set_mm(mm, bare=bare)
        edit.changed.connect(self._refresh)
        self._edits[box.key] = edit
        self._form.addRow(f"{box.label}:", self._with_note(edit, box.key))

    def _center_holes(self, places: dict[str, str]) -> None:
        for place, side in places.items():
            full = self._edits[side].mm
            if full is not None:
                self._edits[place].set_mm(0.5 * full)
        self._refresh()

    def _with_note(self, edit: SizeEdit, key: str) -> QWidget:
        """The box, and under it what was read there."""
        cell = QWidget(self._body)
        lines = QVBoxLayout(cell)
        lines.setContentsMargins(0, 0, 0, 4)
        lines.setSpacing(1)
        lines.addWidget(edit)
        text = self._fill.notes.get(key, "") if self._fill is not None else ""
        if self.reading is not None and not text:
            text = "Not found on the sketch"
        note = QLabel(text, cell)
        note.setWordWrap(True)
        note.setStyleSheet(f"color:{_AMBER if self._fill is not None and key in self._fill.doubtful else _GREY}; font-size:8.5pt;")
        note.setVisible(bool(text))
        lines.addWidget(note)
        return cell

    def _show_what_was_read(self) -> None:
        text = []
        if self.reading is not None:
            if self.reading.words:
                text.append(f"On the page: \"{self.reading.words}\".")
            unused = sizes_not_shown(self.reading, self.part)
            if unused:
                text.append("Also read, not used below: " + ", ".join(f"'{t}'" for t in unused) + ".")
            if self.reading.sizes and not self.reading.unit_written:
                text.append("No unit was found on the page. Check Units.")
        self.lbl_read.setText(" ".join(text))
        self.lbl_read.setVisible(bool(text))

    def _refresh(self) -> None:
        self._show_what_was_read()
        part = self.part
        reasons = reasons_not_to_build_solid(part)
        self.lbl_problem.setText(" ".join(reasons))
        self.lbl_problem.setStyleSheet(f"color:{_RED if cannot_build_reason(part.kind) and part.kind else _AMBER};")
        self.lbl_problem.setVisible(bool(reasons))
        flat = part.kind == FLAT_PART
        self.btn_build.setText("Go On to the Drawing Studio" if flat else "Build This Part")
        self.btn_build.setEnabled(not reasons)

    def _on_build(self) -> None:
        if reasons_not_to_build_solid(self.part):
            return
        self.outcome = FLAT if self.part.kind == FLAT_PART else BUILD
        self.accept()


# The studio asks with this; the tests answer for the owner instead
SolidFormFn = Callable[[SolidReading | None, SolidPart | None], tuple[str, SolidPart]]

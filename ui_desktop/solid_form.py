"""The form that asks what a sketch shows and which sizes the part has, before a solid part is built.

It starts with what the local AI read, if anything. The owner can pick another shape and correct every size. Build stays
off until every box is filled and the sizes fit together (``sketch_ingest.solid_parts`` decides that).
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen, QPixmap, QWheelEvent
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

from sketch_ingest.size_text import UNIT_MM, short_size, size_text, typed_size_mm
from sketch_ingest.solid_parts import (
    BOX,
    CONE,
    FLAT_PART,
    KIND_NAMES,
    PYRAMID,
    RIM_OR_HEAD,
    ChoiceBox,
    Prefill,
    SizeBox,
    SolidPart,
    SolidReading,
    cannot_build_reason,
    choice_boxes,
    is_hole_place,
    measured_choice,
    place_note,
    pointed_height,
    prefill,
    reasons_not_to_build_solid,
    size_boxes,
    sizes_not_shown,
    slope_hint,
    whole_length,
)

BUILD, FLAT, CANCEL = "build", "flat", "cancel"

_GREY, _AMBER, _RED = "#9FB0C4", "#E8B04B", "#F06464"


def _side_across(key: str) -> str:
    """For the place of a hole between two sides: the box that says how far they are apart. Empty for other boxes."""
    if key.endswith("_from_side"):
        return "strip_width"
    return {"hole_from_left": "width", "hole_from_front": "depth"}.get(key, "")


class SlopePicture(QWidget):
    """A line drawing of a cone or a pyramid with the lines a size can belong to, lettered like the answers."""

    # answer -> (letter, lower end, color); the tip is the upper end. Places are in a drawing of 300 x 190.
    _TIP = (150.0, 14.0)
    _LINES = {
        PYRAMID: {
            "height": ("A", (150.0, 138.0), "#5FB2FF"),
            "corner_edge": ("B", (40.0, 168.0), "#F2A541"),
            "face_front": ("C", (122.5, 168.0), "#6FD08C"),
            "face_side": ("D", (232.5, 138.0), "#E58AD6"),
        },
        CONE: {"height": ("A", (150.0, 146.0), "#5FB2FF"), "slant": ("B", (240.0, 146.0), "#F2A541")},
    }

    def __init__(self, kind: str, which: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind, self.which = kind, which
        self.setFixedSize(300, 190)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt name)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        tip = QPointF(*self._TIP)
        thin, hidden = QPen(QColor(_GREY), 1.2), QPen(QColor("#5B6B7D"), 1.0, Qt.PenStyle.DashLine)
        if self.kind == PYRAMID:
            front_left, front_right, back_right, back_left = (QPointF(*p) for p in ((40, 168), (205, 168), (260, 108), (95, 108)))
            painter.setPen(hidden)
            for a, b in ((front_left, back_left), (back_left, back_right), (back_left, tip)):
                painter.drawLine(a, b)
            painter.setPen(thin)
            for a, b in ((front_left, front_right), (front_right, back_right), (front_left, tip), (front_right, tip), (back_right, tip)):
                painter.drawLine(a, b)
            painter.drawText(QPointF(105, 184), "width")
            painter.drawText(QPointF(240, 146), "depth")
        else:
            painter.setPen(thin)
            painter.drawEllipse(QPointF(150, 146), 90, 24)
            painter.drawLine(QPointF(60, 146), tip)
            painter.drawText(QPointF(105, 186), "base diameter")
        for answer, (letter, end, color) in self._LINES[self.kind].items():
            chosen = answer == self.which
            painter.setPen(QPen(QColor(color if chosen or not self.which else "#5B6B7D"), 4.0 if chosen else 1.8))
            low = QPointF(*end)
            painter.drawLine(low, tip)
            painter.setPen(QColor(color))
            painter.drawText(low + (tip - low) * 0.34 + QPointF(5, 4), letter)
        painter.end()


class _Question(QComboBox):
    """A list that the mouse wheel does not change: the wheel scrolls the form under the pointer."""

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 (Qt name)
        event.ignore()


class SizeEdit(QLineEdit):
    """A box for one size. Empty or unreadable text is no size: ``mm`` is then ``None``.

    ``bare`` is the plain number of a size that has no unit on the page. It keeps its digits when the units are changed.
    ``metric_mm`` is what one of them is with the units on mm (10 if the page is taken to be in cm).
    """

    changed = Signal()

    def __init__(self, unit: str, parent: QWidget | None = None, *, metric_mm: float = 1.0) -> None:
        super().__init__(parent)
        self.unit = unit
        self.metric_mm = metric_mm
        self.mm: float | None = None
        self.bare: float | None = None
        self.textEdited.connect(self._on_typed)

    def set_mm(self, mm: float | None, *, bare: float | None = None) -> None:
        self.mm, self.bare = mm, bare
        if bare is not None:
            self.mm = bare * (UNIT_MM["in"] if self.unit == "in" else self.metric_mm)
        self.setText("" if self.mm is None else size_text(self.mm, self.unit))

    def set_unit(self, unit: str) -> None:
        if unit == self.unit:
            return
        self.unit = unit
        if self.mm is not None:
            self.set_mm(self.mm, bare=self.bare)
        elif self.text():
            self._on_typed(self.text())

    def _on_typed(self, text: str) -> None:
        self.mm, self.bare = typed_size_mm(text, self.unit), None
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
        unit: str = "mm",
    ) -> None:
        """``part``: what was filled in before, when the form is opened again. ``refused_as_flat``: the flat reader
        could not make a flat part of the sketch, so that answer of the AI is not repeated. ``unit``: what to start with
        if neither ``part`` nor ``reading`` has a unit."""
        super().__init__(parent)
        self.setWindowTitle("What Is This Part?")
        self.outcome = CANCEL
        self.reading = reading
        self._fill: Prefill | None = None
        self._edits: dict[str, SizeEdit] = {}
        self._choices: dict[str, QComboBox] = {}
        # Every size of this shape so far, also of boxes not shown right now: (mm, plain number if the page has no unit)
        self._values: dict[str, tuple[float | None, float | None]] = {}
        self._kind = ""
        self._kept: dict[str, tuple[dict[str, tuple[float | None, float | None]], dict[str, str]]] = {}  # other shapes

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
        self.cmb_kind = _Question(self)
        self.cmb_kind.addItem("Choose...", "")
        for kind, (name, _) in KIND_NAMES.items():
            self.cmb_kind.addItem(name, kind)
        top.addRow("Shape:", self.cmb_kind)
        self.cmb_unit = _Question(self)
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

        self.lbl_height = QLabel(self)
        self.lbl_height.setWordWrap(True)
        self.lbl_height.setStyleSheet("font-size:12pt; font-weight:600;")
        side.addWidget(self.lbl_height)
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
        start = part.unit if part is not None else reading.unit if reading is not None else unit
        self.cmb_unit.setCurrentIndex(self.cmb_unit.findData("in" if start == "in" else "mm"))
        kind = guess if part is None else part.kind
        self.cmb_kind.setCurrentIndex(max(0, self.cmb_kind.findData(kind)))
        self.cmb_kind.currentIndexChanged.connect(self._on_kind)
        self.cmb_unit.currentIndexChanged.connect(self._on_unit)
        self._show_kind(part)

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
            bare={key: edit.bare for key, edit in self._edits.items() if edit.bare is not None},
        )

    def edit(self, key: str) -> SizeEdit:
        return self._edits[key]

    def choice(self, key: str) -> QComboBox:
        return self._choices[key]

    # -- building the form --------------------------------------------------------------------------------

    def _on_kind(self) -> None:
        self._keep_values()
        self._kept[self._kind] = (self._values, {key: str(combo.currentData()) for key, combo in self._choices.items()})
        self._show_kind()

    def _on_unit(self) -> None:
        for edit in self._edits.values():
            edit.set_unit(self.unit)
        self._refresh()

    def _on_choice(self) -> None:
        """Another answer needs other boxes; what was typed so far stays."""
        self._keep_values()
        self._lay_out(self.part)

    def _keep_values(self) -> None:
        self._values.update({key: (edit.mm, edit.bare) for key, edit in self._edits.items()})

    def _show_kind(self, part: SolidPart | None = None) -> None:
        """Show the boxes of the chosen shape, with what was read, and over that ``part`` or what was filled in before."""
        kind = self._kind = str(self.cmb_kind.currentData())
        self._fill = prefill(self.reading, kind) if self.reading is not None else None
        self._values, choices = self._kept.get(kind, ({}, {}))
        if kind not in self._kept and self._fill is not None:
            self._values = {key: (mm, self._fill.bare.get(key)) for key, mm in self._fill.part.sizes.items()}
        if part is not None:
            self._values.update({key: (mm, part.bare.get(key)) for key, mm in part.sizes.items()})
            choices = part.choices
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
        if part.kind == PYRAMID:
            square = QPushButton("The Base Is Square", self._body)
            square.setAutoDefault(False)
            square.clicked.connect(self._make_square)
            self._form.addRow("", square)
        if part.kind in (CONE, PYRAMID):
            self._form.addRow("", SlopePicture(part.kind, part.choices.get("slope", ""), self._body))
        for question in choice_boxes(part):
            self._add_choice(question, part)
            if question.key == "slope" and self.reading is not None:
                hint = QLabel(slope_hint(self.reading, part.kind), self._body)
                hint.setWordWrap(True)
                hint.setStyleSheet(f"color:{_AMBER}; font-size:8.5pt;")
                self._form.addRow("", hint)
        places = {box.key: _side_across(box.key) for box in extra if _side_across(box.key)}
        if places:
            # First what the empty boxes below are about, and the quick way to fill some of them
            if self.reading is not None:
                self.lbl_places = QLabel(place_note(self.reading), self._body)
                self.lbl_places.setWordWrap(True)
                self.lbl_places.setStyleSheet(f"color:{_AMBER};")
                self._form.addRow(self.lbl_places)
            what = "the Hole" if part.kind == BOX else "All Holes"
            where = "in the Middle" if part.kind == BOX else "in the Middle of the Strip"
            middle = QPushButton(f"Put {what} {where}", self._body)
            middle.setAutoDefault(False)
            middle.clicked.connect(lambda: self._center_holes(places))
            self._form.addRow("", middle)
        for box in extra:
            question = measured_choice(chosen, box.key)
            if question is not None:
                self._add_choice(question, part)
            self._add_size(box)
        self._refresh()

    def _add_choice(self, question: ChoiceBox, part: SolidPart) -> None:
        combo = _Question(self._body)
        if not question.default:
            combo.addItem("Choose...", "")
        for value, text in question.options:
            combo.addItem(text, value)
        combo.setCurrentIndex(max(0, combo.findData(part.choices.get(question.key, question.default))))
        combo.currentIndexChanged.connect(self._on_choice)
        self._choices[question.key] = combo
        self._form.addRow(f"{question.label}:", combo)

    def _add_size(self, box: SizeBox) -> None:
        mm, bare = self._values.get(box.key, (None, None))
        in_cm = self.reading is not None and self.reading.unit == "cm"
        edit = SizeEdit(self.unit, self._body, metric_mm=UNIT_MM["cm"] if in_cm else 1.0)
        edit.setPlaceholderText(box.hint)
        edit.set_mm(mm, bare=bare)
        edit.changed.connect(self._refresh)
        self._edits[box.key] = edit
        self._form.addRow(f"{box.label}:", self._with_note(edit, box.key))

    def _make_square(self) -> None:
        """Both sides of the base the same, from the one that is filled in."""
        width, depth = self._edits["base_width"], self._edits["base_depth"]
        source, other = (width, depth) if width.mm is not None else (depth, width)
        if source.mm is not None:
            other.set_mm(source.mm, bare=source.bare)
        self._refresh()

    def _center_holes(self, places: dict[str, str]) -> None:
        for place, side in places.items():
            across = self._edits[side]
            if across.mm is not None:
                self._edits[place].set_mm(0.5 * across.mm, bare=None if across.bare is None else 0.5 * across.bare)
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
            text = "Not on the sketch" if is_hole_place(key) else "Not found on the sketch"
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
        height = pointed_height(part)
        self.lbl_height.setVisible(part.kind in (CONE, PYRAMID, RIM_OR_HEAD))
        self.lbl_height.setText(
            "Height: not known yet" if height is None
            else f"Height: {short_size(height, part.unit)}, straight up from the base to the tip"
        )
        if part.kind == RIM_OR_HEAD:
            whole = whole_length(part)
            self.lbl_height.setText(
                "Whole length: " + ("not known yet" if whole is None else f"{short_size(whole, part.unit)}, with the rim or head")
            )
        reasons = reasons_not_to_build_solid(part, {key: edit.text().strip() for key, edit in self._edits.items()})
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

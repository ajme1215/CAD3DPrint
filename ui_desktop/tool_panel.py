"""Panel of the stage 2 tools (Measure and the ones that follow): presentation only.

It shows the fields of a ``ToolSession`` (``cad_core/modeling/tool_edit.py``) and reports what the user changed; the
main window (``ui_desktop/tool_mode.py``) applies it and rebuilds the preview. A number the user did not touch is never
sent back, so its rounded text cannot change the feature.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from cad_core.modeling.feature_edit import PreviewResult
from cad_core.modeling.measure import Measurement
from cad_core.modeling.text_ops import MAX_CHARACTERS
from cad_core.modeling.thread_ops import THREADS
from cad_core.modeling.tool_edit import AXIS_KINDS, PLANE_FIELDS, ToolSession
from cad_core.modeling.tool_features import MAX_COPIES, MIN_COPIES
from cad_core.units import DocumentUnits, Length, Unit
from ui_desktop.solid_panel import PREVIEW_DEBOUNCE_MS

SLOW_PREVIEW_MS = 500

KEYS_HINT = "Enter = OK, Esc = Cancel"
#: Label of the pick list per tool
PICK_LABELS = {"measure": "Picked:", "shell": "Open faces:"}


class ToolPanel(QWidget):
    """Right-dock panel shown while a tool feature is created or edited (OK / Cancel)."""

    preview_requested = Signal()  # debounced: some field changed
    ok_requested = Signal()
    cancel_requested = Signal()
    remove_pick_requested = Signal(int)  # row of the pick list
    clear_picks_requested = Signal()
    center_requested = Signal()  # a text: to the middle of its face

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind = ""
        self._units = DocumentUnits()
        self._loading = False
        self._touched: set[str] = set()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        self.title_label = QLabel("", self)
        layout.addWidget(self.title_label)
        self.note_label = QLabel("", self)
        self.note_label.setWordWrap(True)
        self.note_label.setStyleSheet("color:#9AA5B1; font-style:italic;")
        layout.addWidget(self.note_label)

        host = QWidget(self)
        self.form = QFormLayout(host)
        self.form.setContentsMargins(0, 4, 0, 4)
        # The rows of all tools together are taller than a screen: only they scroll, OK and Cancel stay in sight
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(host)
        layout.addWidget(scroll, 1)
        self._rows: dict[str, QWidget] = {}
        self._build_rows()

        self.error_label = QLabel("", self)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color:#EF5350; font-weight:600;")
        layout.addWidget(self.error_label)
        self.warning_label = QLabel("", self)
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet("color:#FFB74D;")
        layout.addWidget(self.warning_label)
        self.hint_label = QLabel(KEYS_HINT, self)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color:#E8D58A;")
        layout.addWidget(self.hint_label)
        buttons = QHBoxLayout()
        self.btn_ok = QPushButton("OK", self)
        self.btn_ok.clicked.connect(self.ok_requested.emit)
        self.btn_cancel = QPushButton("Cancel", self)
        self.btn_cancel.clicked.connect(self.cancel_requested.emit)
        buttons.addWidget(self.btn_ok)
        buttons.addWidget(self.btn_cancel)
        layout.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(PREVIEW_DEBOUNCE_MS)
        self._timer.timeout.connect(self.preview_requested.emit)

    # -- rows -------------------------------------------------------------------------------------------------------

    def _build_rows(self) -> None:
        self.edit_text = QLineEdit(self)
        self.edit_text.setMaxLength(MAX_CHARACTERS)
        self.edit_text.setPlaceholderText("For example M3")
        self.edit_text.setToolTip("One line. The font comes with the program")
        self.edit_text.textChanged.connect(lambda *_: self._touch("text"))
        self._add_row("text", "Text:", self.edit_text)
        self.cmb_cut = QComboBox(self)
        self.cmb_cut.addItem("Raised", False)
        self.cmb_cut.addItem("Cut into the part", True)
        self.cmb_cut.currentIndexChanged.connect(self._on_cut_chosen)
        self._add_row("cut", "Letters:", self.cmb_cut)

        self.source_list = QListWidget(self)
        self.source_list.setMaximumHeight(130)
        self.source_list.setToolTip("Tick the features to copy, or Whole body")
        self.source_list.itemChanged.connect(self._on_source_ticked)
        self._add_row("sources", "Copy:", self.source_list)

        self.cmb_plane = QComboBox(self)
        self.cmb_plane.setToolTip("An origin plane, or click a flat face of the model")
        self.cmb_plane.currentIndexChanged.connect(lambda *_: self._touch("plane"))
        self._add_row("plane", "Mirror plane:", self.cmb_plane)

        self.cmb_axis = QComboBox(self)
        self.cmb_axis.setToolTip("X, Y or Z, or click an edge of the model")
        self.cmb_axis.currentIndexChanged.connect(lambda *_: self._touch("axis"))
        self._add_row("axis", "Direction:", self.cmb_axis)
        self.chk_reverse = QCheckBox("The other way", self)
        self.chk_reverse.toggled.connect(lambda *_: self._touch("reverse"))
        self._add_row("reverse", "", self.chk_reverse)
        self.spin_count = QSpinBox(self)
        self.spin_count.setRange(MIN_COPIES, MAX_COPIES)
        self.spin_count.setToolTip("How many there are in the end, the original included")
        self.spin_count.valueChanged.connect(lambda *_: self._touch("count"))
        self._add_row("count", "Count:", self.spin_count)
        self.spins: dict[str, QDoubleSpinBox] = {}
        self._angles: dict[str, QDoubleSpinBox] = {}
        for axis in "XYZ":
            self._add_length(f"d{axis.lower()}", f"Move {axis}:", f"Along {axis}; a negative number goes the other way")
        for axis in "XYZ":
            self._add_angle(
                f"r{axis.lower()}", f"Turn {axis}:",
                "Against the clock when the arrow of that axis points at you; a negative number turns the other way. "
                "First about X, then Y, then Z",
            )
        self.cmb_about = QComboBox(self)
        self.cmb_about.addItem("The middle of the part", "middle")
        self.cmb_about.addItem("The origin (0, 0, 0)", "origin")
        self.cmb_about.setToolTip("The point that stays where it is when the part turns")
        self.cmb_about.currentIndexChanged.connect(lambda *_: self._touch("about"))
        self._add_row("about", "Turns around:", self.cmb_about)
        self._add_length("spacing", "Spacing:", "From one to the next")
        self._add_length("thickness", "Wall thickness:", "Measured to the inside: the outside stays as it is")
        self._add_length("offset", "Offset:", "Away from the face or plane; a negative number goes the other way")
        self._add_length("height", "Letter height:", "Of a capital letter")
        self._add_length("depth", "Stands out:", "How far the letters stand out of the face, or go into it")
        where = "The middle of the text on its face, counted like in a sketch on that face"
        self._add_length("x", "Position X:", where)
        self._add_length("y", "Position Y:", where)
        self.btn_center = QPushButton("Middle of the Face", self)
        self.btn_center.clicked.connect(self.center_requested.emit)
        self._add_row("center", "", self.btn_center)
        self.cmb_size = QComboBox(self)
        self.cmb_size.addItems(list(THREADS))
        self.cmb_size.setToolTip("Chosen for you from the width of the rod or hole. Metric, coarse")
        self.cmb_size.currentIndexChanged.connect(lambda *_: self._touch("size"))
        self._add_row("size", "Size:", self.cmb_size)
        self._add_length(
            "gap", "Gap:",
            "Room between a printed screw and a printed nut, on every side of the thread; each gives half. "
            "Too tight: type more. Loose: type less",
        )
        self.chk_metal = QCheckBox("The other part is metal", self)
        self.chk_metal.setToolTip("Tick it for a bought screw or nut: it cannot give its half of the gap, so this part gives all of it")
        self.chk_metal.toggled.connect(lambda *_: self._touch("metal"))
        self._add_row("metal", "", self.chk_metal)
        self.chk_whole = QCheckBox("Along the whole face", self)
        self.chk_whole.toggled.connect(self._on_whole_ticked)
        self._add_row("whole", "", self.chk_whole)
        self._add_length("length", "Length:", "From the open end")
        self.chk_other_end = QCheckBox("Start at the other end", self)
        self.chk_other_end.toggled.connect(lambda *_: self._touch("other_end"))
        self._add_row("other_end", "", self.chk_other_end)
        self.spin_turn = self._add_angle("turn", "Turned by:", "Turns the text about its middle, against the clock")
        self.spin_angle = QDoubleSpinBox(self)
        self.spin_angle.setDecimals(2)
        self.spin_angle.setRange(0.01, 360.0)
        self.spin_angle.setSuffix(" deg")
        self.spin_angle.setToolTip("360: evenly all round. Less: from the first to the last.")
        self.spin_angle.valueChanged.connect(lambda *_: self._touch("angle"))
        self._add_row("angle", "Angle:", self.spin_angle)

        self.result_label = QLabel("", self)
        self.result_label.setWordWrap(True)
        self.result_label.setStyleSheet("font-size:14px; font-weight:600;")
        self._add_row("result", "Result:", self.result_label)

        picks = QWidget(self)
        box = QVBoxLayout(picks)
        box.setContentsMargins(0, 0, 0, 0)
        self.pick_list = QListWidget(picks)
        self.pick_list.setMinimumHeight(70)
        box.addWidget(self.pick_list)
        row = QHBoxLayout()
        self.btn_remove_pick = QPushButton("Remove", picks)
        self.btn_remove_pick.clicked.connect(self._on_remove_pick)
        self.btn_clear_picks = QPushButton("Clear", picks)
        self.btn_clear_picks.clicked.connect(self.clear_picks_requested.emit)
        row.addWidget(self.btn_remove_pick)
        row.addWidget(self.btn_clear_picks)
        box.addLayout(row)
        self._add_row("picks", "Picked:", picks)

    def _add_length(self, key: str, label: str, tip: str) -> None:
        spin = QDoubleSpinBox(self)
        spin.setDecimals(3)
        spin.setToolTip(tip)
        spin.valueChanged.connect(lambda *_: self._touch(key))
        self.spins[key] = spin
        self._add_row(key, label, spin)

    def _add_angle(self, key: str, label: str, tip: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox(self)
        spin.setDecimals(2)
        spin.setRange(-360.0, 360.0)
        spin.setSingleStep(15.0)
        spin.setSuffix(" deg")
        spin.setToolTip(tip)
        spin.valueChanged.connect(lambda *_: self._touch(key))
        self._angles[key] = spin
        self._add_row(key, label, spin)
        return spin

    def _load_length(self, key: str, value: Length, *, lowest_mm: float = 0.01) -> None:
        units, spin = self._units, self.spins[key]
        inch = units.display_unit == Unit.INCH
        spin.setSuffix(f" {units.display_unit.value}")
        # the smallest value must show as non-zero with 3 decimals (0.001 in, 0.01 mm)
        spin.setRange(max(0.001, units.to_display(lowest_mm)) if lowest_mm > 0 else units.to_display(lowest_mm),
                      units.to_display(100000.0))
        spin.setSingleStep(0.05 if inch else 1.0)
        spin.setValue(units.to_display(value))

    def _add_row(self, key: str, label: str, widget: QWidget) -> None:
        self._rows[key] = widget
        self.form.addRow(label, widget)

    def _show_rows(self, *keys: str) -> None:
        for key, widget in self._rows.items():
            self.form.setRowVisible(widget, key in keys)

    def row_visible(self, key: str) -> bool:
        return self.form.isRowVisible(self._rows[key])

    def _on_remove_pick(self) -> None:
        if self.pick_list.currentRow() >= 0:
            self.remove_pick_requested.emit(self.pick_list.currentRow())

    # -- loading ----------------------------------------------------------------------------------------------------

    def load(self, session: ToolSession, units: DocumentUnits, *, title: str, note: str = "") -> None:
        """Show the session's feature (no change signals while loading)."""
        self.kind = session.kind
        self._units = units
        self._loading = True
        try:
            self._touched.clear()
            self.title_label.setText(f"<b>{title}</b>")
            self.note_label.setText(note)
            self.note_label.setVisible(bool(note))
            self.set_hint("")
            getattr(self, f"_load_{self.kind}")(session)
            self.show_picks(session)
        finally:
            self._loading = False

    def _load_mirror(self, session: ToolSession) -> None:
        self._show_rows("sources", "plane")
        self._load_sources(session)
        self.show_plane(session)

    def _load_measure(self, session: ToolSession) -> None:
        self._show_rows("picks", "result")
        self.show_measurement(None)

    def _load_linear_pattern(self, session: ToolSession) -> None:
        f = session.feature
        self._show_rows("sources", "axis", "reverse", "count", "spacing")
        self._load_sources(session)
        self.show_axis(session)
        self.chk_reverse.setChecked(f.reverse)
        self.spin_count.setValue(f.count)
        self._load_length("spacing", f.spacing)

    def _load_circular_pattern(self, session: ToolSession) -> None:
        f = session.feature
        self._show_rows("sources", "axis", "reverse", "count", "angle")
        self._load_sources(session)
        self.show_axis(session)
        self.chk_reverse.setChecked(f.reverse)
        self.spin_count.setValue(f.count)
        self.spin_angle.setValue(f.angle.degrees)

    def _load_shell(self, session: ToolSession) -> None:
        self._show_rows("picks", "thickness")
        self._load_length("thickness", session.feature.thickness)

    def _load_plane(self, session: ToolSession) -> None:
        self._show_rows("plane", "offset")
        self.show_plane(session)
        self._load_length("offset", session.feature.offset, lowest_mm=-100000.0)

    def _load_text(self, session: ToolSession) -> None:
        f = session.feature
        self._show_rows("text", "cut", "height", "depth", "x", "y", "center", "turn")
        self.edit_text.setText(f.text)
        self.cmb_cut.setCurrentIndex(self.cmb_cut.findData(f.cut))
        self._label_depth()
        self._load_length("height", f.height)
        self._load_length("depth", f.depth)
        self.spin_turn.setValue(f.angle.degrees)
        self.show_place(session)

    def show_place(self, session: ToolSession) -> None:
        """Where the text is now (after a click on the face). There is no place before the first click."""
        was, self._loading = self._loading, True
        try:
            f = session.feature
            for key, value in (("x", f.x), ("y", f.y)):
                self._load_length(key, value, lowest_mm=-100000.0)
                self.spins[key].setEnabled(f.face is not None)
            self.btn_center.setEnabled(f.face is not None)
        finally:
            self._loading = was

    def _load_thread(self, session: ToolSession) -> None:
        f = session.feature
        self._show_rows("size", "gap", "metal", "whole", "length", "other_end")
        self.show_size(session)
        self._load_length("gap", f.gap, lowest_mm=0.0)
        self.spins["gap"].setSingleStep(self._units.to_display(0.05))
        self._load_length("length", f.length)
        self.chk_metal.setChecked(f.metal)
        self.chk_other_end.setChecked(f.other_end)
        self.chk_whole.setChecked(f.whole)
        self._on_whole_ticked()

    def _load_move(self, session: ToolSession) -> None:
        f = session.feature
        self._show_rows("dx", "dy", "dz", "rx", "ry", "rz", "about")
        for key in ("dx", "dy", "dz"):
            self._load_length(key, getattr(f, key), lowest_mm=-100000.0)
        for key in ("rx", "ry", "rz"):
            self._angles[key].setValue(getattr(f, key).degrees)
        self.cmb_about.setCurrentIndex(self.cmb_about.findData(f.about))

    def show_size(self, session: ToolSession) -> None:
        """The size (after a click on a rod or hole, which chooses one)."""
        was, self._loading = self._loading, True
        try:
            self.cmb_size.setCurrentText(session.feature.size)
        finally:
            self._loading = was

    def _on_whole_ticked(self, *_: Any) -> None:
        for widget in (self.spins["length"], self.chk_other_end):
            widget.setEnabled(not self.chk_whole.isChecked())
        self._touch("whole")

    def _label_depth(self) -> None:
        self.form.labelForField(self.spins["depth"]).setText("Depth:" if self.cmb_cut.currentData() else "Stands out:")

    def _on_cut_chosen(self, *_: Any) -> None:
        self._label_depth()
        self._touch("cut")

    def show_axis(self, session: ToolSession) -> None:
        """The axis list with the session's axis selected (after a click on an edge)."""
        was, self._loading = self._loading, True
        try:
            choices = session.pattern_axis_choices()
            label = "Direction:" if self.kind == "linear_pattern" else "Axis:"
            self.form.labelForField(self.cmb_axis).setText(label)
            self.cmb_axis.clear()
            for text, value in choices:
                self.cmb_axis.addItem(text, value)
            self.cmb_axis.setCurrentIndex(self.cmb_axis.findData(session.feature.axis))
        finally:
            self._loading = was

    def _load_sources(self, session: ToolSession) -> None:
        self.source_list.clear()
        choices = session.source_choices()
        for fid, name, on in [("", "Whole body", not any(c[2] for c in choices)), *choices]:
            item = QListWidgetItem(name, self.source_list)
            item.setData(Qt.ItemDataRole.UserRole, fid)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def _source_items(self) -> list[QListWidgetItem]:
        return [self.source_list.item(i) for i in range(self.source_list.count())]

    def sources(self) -> list[str]:
        """Ids of the ticked features ([] = the whole body)."""
        return [
            it.data(Qt.ItemDataRole.UserRole)
            for it in self._source_items()[1:]
            if it.checkState() == Qt.CheckState.Checked
        ]

    def _on_source_ticked(self, item: QListWidgetItem) -> None:
        """Whole body and single features exclude each other; one of them is always ticked."""
        if self._loading:
            return
        self._loading = True
        try:
            body, *features = self._source_items()
            if item is body and body.checkState() == Qt.CheckState.Checked:
                for it in features:
                    it.setCheckState(Qt.CheckState.Unchecked)
            body.setCheckState(Qt.CheckState.Unchecked if self.sources() else Qt.CheckState.Checked)
        finally:
            self._loading = False
        self._touch("sources")

    def show_plane(self, session: ToolSession) -> None:
        """The plane list with the session's plane selected (after a click on a face)."""
        was, self._loading = self._loading, True
        try:
            self._planes = session.plane_choices()
            self.cmb_plane.clear()
            self.cmb_plane.addItems([name for name, _ in self._planes])
            self.cmb_plane.setCurrentIndex([ref for _, ref in self._planes].index(session.plane_ref))
            label = "Mirror plane:" if self.kind == "mirror" else "From:"
            self.form.labelForField(self.cmb_plane).setText(label)
        finally:
            self._loading = was

    def refresh_picks(self, session: ToolSession) -> None:
        """Show what the last click on the model chose."""
        self.show_picks(session)
        if self.kind in PLANE_FIELDS:
            self._touched.discard("plane")  # the click is newer than the list
            self.show_plane(session)
        elif self.kind in AXIS_KINDS:
            self._touched.discard("axis")
            self.show_axis(session)
        elif self.kind == "text":
            self._touched -= {"x", "y"}
            self.show_place(session)
        elif self.kind == "thread":
            self._touched.discard("size")
            self.show_size(session)

    def show_picks(self, session: ToolSession) -> None:
        """The pick list (after a click)."""
        if self.kind not in PICK_LABELS:
            return
        self.form.labelForField(self._rows["picks"]).setText(PICK_LABELS[self.kind])
        labels = session.pick_labels()
        self.pick_list.clear()
        self.pick_list.addItems(labels)
        if labels:
            self.pick_list.setCurrentRow(len(labels) - 1)
        self.btn_remove_pick.setEnabled(bool(labels))
        self.btn_clear_picks.setEnabled(bool(labels))

    def show_measurement(self, result: Measurement | None) -> None:
        rows = result.rows if result is not None else ()
        self.result_label.setText("\n".join(f"{r.label}: {r.format(self._units)}" for r in rows) or "-")

    # -- values and results -----------------------------------------------------------------------------------------

    def values(self) -> dict[str, Any]:
        """The fields the user changed since the panel was loaded (for ``ToolSession.set_fields``)."""
        out: dict[str, Any] = {}
        if "sources" in self._touched:
            out["sources"] = self.sources()
        if "plane" in self._touched:
            out[PLANE_FIELDS[self.kind]] = self._planes[self.cmb_plane.currentIndex()][1]
        if "axis" in self._touched:
            out["axis"] = self.cmb_axis.currentData()
        if "reverse" in self._touched:
            out["reverse"] = self.chk_reverse.isChecked()
        if "count" in self._touched:
            out["count"] = self.spin_count.value()
        if "angle" in self._touched:
            out["angle"] = self.spin_angle.value()
        if "text" in self._touched:
            out["text"] = self.edit_text.text()
        if "cut" in self._touched:
            out["cut"] = bool(self.cmb_cut.currentData())
        if "size" in self._touched:
            out["size"] = self.cmb_size.currentText()
        if "whole" in self._touched:
            out["whole"] = self.chk_whole.isChecked()
        if "metal" in self._touched:
            out["metal"] = self.chk_metal.isChecked()
        if "other_end" in self._touched:
            out["other_end"] = self.chk_other_end.isChecked()
        if "about" in self._touched:
            out["about"] = self.cmb_about.currentData()
        for key, spin in self._angles.items():
            if key in self._touched:
                out["angle" if key == "turn" else key] = spin.value()
        for key, spin in self.spins.items():
            if key in self._touched:
                out[key] = Length.from_value(spin.value(), self._units.display_unit).mm
        return out

    def set_hint(self, text: str) -> None:
        """A next step (something still has to be picked), not an error."""
        self.error_label.setText("")
        self.warning_label.setText("")
        self.hint_label.setText(f"{text}\n{KEYS_HINT}" if text else KEYS_HINT)
        self.btn_ok.setEnabled(not text)

    def set_result(self, result: PreviewResult) -> None:
        self.hint_label.setText(KEYS_HINT)
        self.error_label.setText(result.message)
        self.warning_label.setText("Warning: " + "\n".join(result.warnings) if result.warnings else "")
        self.btn_ok.setEnabled(result.ok)

    def focus_value(self) -> None:
        """The tool's main number (or the text) takes the focus, selected."""
        spin = {"linear_pattern": self.spin_count, "circular_pattern": self.spin_count,
                "shell": self.spins["thickness"], "plane": self.spins["offset"], "text": self.edit_text, "thread": self.spins["gap"],
                "move": self.spins["dx"]}.get(self.kind)
        if spin is not None:
            spin.setFocus(Qt.FocusReason.OtherFocusReason)
            spin.selectAll()

    def flush_edits(self) -> None:
        """Read text still being typed in the number fields (Enter = OK reads the typed value)."""
        for spin in (self.spin_count, self.spin_angle, *self._angles.values(), *self.spins.values()):
            spin.interpretText()

    @property
    def preview_pending(self) -> bool:
        return self._timer.isActive()

    def stop_pending(self) -> None:
        self._timer.stop()

    def _touch(self, key: str) -> None:
        if not self._loading:
            self._touched.add(key)
            # a long thread or text takes a second or more: wait until the typing or clicking has stopped
            self._timer.start(SLOW_PREVIEW_MS if self.kind in ("thread", "text") else PREVIEW_DEBOUNCE_MS)

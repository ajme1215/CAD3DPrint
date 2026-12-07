"""Extrude / Revolve feature panel (Phase 3B): presentation only.

The panel shows the candidate feature's fields and reports changes; the GUI-free ``SolidFeatureSession``
(``cad_core/modeling/feature_edit.py``) owned by the main window rebuilds the preview. Every change starts a short
debounce timer; when it fires the panel emits ``preview_requested`` and the window calls ``values()``.

Spin boxes round (3 decimals, display units; 2 for degrees), so the panel remembers the exact value each spin box
stands for: a spin box the user has not changed sends that exact value, never its rounded text (OK without a
change must not alter the feature).
"""

from __future__ import annotations

from typing import Any, Sequence

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cad_core.modeling.feature_edit import AxisChoice, PreviewResult
from cad_core.modeling.features import (
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    OperationType,
    RevolveFeature,
)
from cad_core.units import DocumentUnits, Length, Unit

PREVIEW_DEBOUNCE_MS = 120

EXTENT_LABELS = ((ExtrudeExtent.BLIND, "Blind"), (ExtrudeExtent.THROUGH_ALL, "Through All"), (ExtrudeExtent.UP_TO_FACE, "Up to Face"))
DIRECTION_LABELS = ((ExtrudeDirection.NORMAL, "Normal"), (ExtrudeDirection.REVERSE, "Reverse"), (ExtrudeDirection.SYMMETRIC, "Symmetric"))
OPERATION_LABELS = ((OperationType.ADD, "Add"), (OperationType.CUT, "Cut"), (OperationType.NEW_BODY, "New body"))


class SolidFeaturePanel(QWidget):
    """Right-dock panel shown while an Extrude / Revolve is created or edited (OK / Cancel)."""

    preview_requested = Signal()  # debounced: some field changed
    ok_requested = Signal()
    cancel_requested = Signal()
    pick_face_requested = Signal()  # "Up to face: [Pick face]"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind = "extrude"
        self._units = DocumentUnits()
        self._loading = False
        self._axis_choices: list[AxisChoice] = []
        # exact value behind each spin box / the axis combo, and what the widget showed when it was recorded
        self._exact: dict[str, Any] = {}
        self._shown: dict[str, Any] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        self.title_label = QLabel("<b>Extrude</b>", self)
        layout.addWidget(self.title_label)
        self.sketch_label = QLabel("", self)
        self.sketch_label.setStyleSheet("color:#9AA5B1;")
        layout.addWidget(self.sketch_label)
        self.note_label = QLabel("", self)  # e.g. "Suppressed: kept suppressed on OK"
        self.note_label.setWordWrap(True)
        self.note_label.setStyleSheet("color:#9AA5B1; font-style:italic;")
        layout.addWidget(self.note_label)

        form_host = QWidget(self)
        self.form = QFormLayout(form_host)
        self.form.setContentsMargins(0, 4, 0, 4)
        layout.addWidget(form_host)

        # Extrude rows
        self.cmb_extent = QComboBox(self)
        for ext, text in EXTENT_LABELS:
            self.cmb_extent.addItem(text, ext.value)
        self.form.addRow("Extent:", self.cmb_extent)
        self.spin_distance = QDoubleSpinBox(self)
        self.spin_distance.setDecimals(3)
        self.spin_distance.setKeyboardTracking(True)
        self.spin_distance.setToolTip("Type a distance, or drag the arrow in the view")
        self.form.addRow("Distance:", self.spin_distance)
        self.spin_draft = QDoubleSpinBox(self)
        self.spin_draft.setDecimals(2)
        self.spin_draft.setRange(-60.0, 60.0)
        self.spin_draft.setSuffix(" deg")
        self.spin_draft.setToolTip("Taper of the side walls: + narrows away from the sketch, - widens")
        self.form.addRow("Draft:", self.spin_draft)
        face_row = QWidget(self)
        fr = QHBoxLayout(face_row)
        fr.setContentsMargins(0, 0, 0, 0)
        self.face_label = QLabel("(no face picked)", face_row)
        self.face_label.setWordWrap(True)
        self.btn_pick_face = QPushButton("Pick Face", face_row)
        self.btn_pick_face.setToolTip("Click a planar face in the view; the extrude goes up to its plane")
        self.btn_pick_face.clicked.connect(self.pick_face_requested.emit)
        fr.addWidget(self.face_label, 1)
        fr.addWidget(self.btn_pick_face)
        self.face_row = face_row
        self.form.addRow("Up to face:", face_row)

        # Revolve rows
        self.cmb_axis = QComboBox(self)
        self.cmb_axis.setToolTip("The axis to revolve around: the sketch X / Y axis or a line of the sketch")
        self.form.addRow("Axis:", self.cmb_axis)
        self.spin_angle = QDoubleSpinBox(self)
        self.spin_angle.setDecimals(2)
        self.spin_angle.setRange(0.01, 360.0)
        self.spin_angle.setSuffix(" deg")
        self.form.addRow("Angle:", self.spin_angle)

        # Shared rows
        self.cmb_direction = QComboBox(self)
        for d, text in DIRECTION_LABELS:
            self.cmb_direction.addItem(text, d.value)
        self.form.addRow("Direction:", self.cmb_direction)
        self.cmb_operation = QComboBox(self)
        for op, text in OPERATION_LABELS:
            self.cmb_operation.addItem(text, op.value)
        self.form.addRow("Operation:", self.cmb_operation)

        self.error_label = QLabel("", self)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color:#EF5350; font-weight:600;")
        layout.addWidget(self.error_label)
        self.warning_label = QLabel("", self)
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet("color:#FFB74D;")
        layout.addWidget(self.warning_label)
        self.hint_label = QLabel("Enter = OK, Esc = Cancel", self)
        self.hint_label.setStyleSheet("color:#E8D58A;")
        self.hint_label.setWordWrap(True)
        layout.addWidget(self.hint_label)
        layout.addStretch(1)

        row = QHBoxLayout()
        self.btn_ok = QPushButton("OK", self)
        self.btn_ok.clicked.connect(self.ok_requested.emit)
        self.btn_cancel = QPushButton("Cancel", self)
        self.btn_cancel.clicked.connect(self.cancel_requested.emit)
        row.addWidget(self.btn_ok)
        row.addWidget(self.btn_cancel)
        layout.addLayout(row)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(PREVIEW_DEBOUNCE_MS)
        self._timer.timeout.connect(self.preview_requested.emit)
        for cmb in (self.cmb_extent, self.cmb_axis, self.cmb_direction, self.cmb_operation):
            cmb.currentIndexChanged.connect(self._changed)
        for spin in (self.spin_distance, self.spin_draft, self.spin_angle):
            spin.valueChanged.connect(self._changed)

    # -- loading ----------------------------------------------------------------------------------------------------

    def load(
        self,
        feature: ExtrudeFeature | RevolveFeature,
        units: DocumentUnits,
        *,
        title: str,
        sketch_name: str = "",
        axis_choices: Sequence[AxisChoice] = (),
        axis_index: int = -1,
        face_label: str = "",
        axis_label: str = "",
        note: str = "",
    ) -> None:
        """Show ``feature``'s fields (no change signals while loading)."""
        self.kind = "extrude" if isinstance(feature, ExtrudeFeature) else "revolve"
        self._units = units
        self._loading = True
        try:
            self.title_label.setText(f"<b>{title}</b>")
            self.sketch_label.setText(f"Sketch: {sketch_name}" if sketch_name else "")
            self.note_label.setText(note)
            self.note_label.setVisible(bool(note))
            self._exact.clear()
            self._shown.clear()
            u = units.display_unit
            self.spin_distance.setSuffix(f" {u.value}")
            # the smallest value must show as non-zero with 3 decimals (0.001 in, 0.01 mm)
            min_disp = 0.001 if u == Unit.INCH else units.to_display(Length.from_mm(0.01))
            self.spin_distance.setRange(min_disp, units.to_display(Length.from_mm(100000.0)))
            self.spin_distance.setSingleStep(1.0 if u == Unit.MM else 0.05)
            self._set_combo(self.cmb_direction, feature.direction.value)
            self._set_combo(self.cmb_operation, feature.operation.value)
            if isinstance(feature, ExtrudeFeature):
                self._set_combo(self.cmb_extent, feature.extent.value)
                self.spin_distance.setValue(units.to_display(feature.distance))
                self._remember("distance", feature.distance.mm, self.spin_distance.value())
                self.spin_draft.setValue(feature.draft.degrees)
                self._remember("draft", feature.draft.degrees, self.spin_draft.value())
                self.face_label.setText(face_label or "(no face picked)")
            else:
                self._axis_choices = list(axis_choices)
                self.cmb_axis.clear()
                for c in self._axis_choices:
                    self.cmb_axis.addItem(c.label)
                if axis_index < 0 and self._axis_choices:
                    # an axis that is not offered as such (a reversed sketch axis, a deleted line): keep it as is
                    self.cmb_axis.addItem(f"(current: {axis_label})" if axis_label else "(current axis)")
                    axis_index = self.cmb_axis.count() - 1
                self.cmb_axis.setCurrentIndex(axis_index)
                self._remember(
                    "axis",
                    {"axis_ref": feature.axis_ref, "axis_origin_2d": feature.axis_origin_2d, "axis_dir_2d": feature.axis_dir_2d},
                    self.cmb_axis.currentIndex(),
                )
                self.spin_angle.setValue(feature.angle.degrees)
                self._remember("angle", feature.angle.degrees, self.spin_angle.value())
            self.error_label.setText("")
            self.warning_label.setText("")
            self._update_rows()
        finally:
            self._loading = False

    @staticmethod
    def _set_combo(cmb: QComboBox, data: str) -> None:
        idx = cmb.findData(data)
        if idx >= 0:
            cmb.setCurrentIndex(idx)

    def _remember(self, key: str, exact: Any, shown: Any) -> None:
        self._exact[key] = exact
        self._shown[key] = shown

    def _value(self, key: str, shown: Any, typed: Any) -> Any:
        """The exact remembered value while the widget still shows it, else what the user set."""
        if key in self._exact and self._shown.get(key) == shown:
            return self._exact[key]
        return typed

    @staticmethod
    def _enable_item(cmb: QComboBox, data: str, enabled: bool, tip: str = "") -> None:
        idx = cmb.findData(data)
        item = cmb.model().item(idx) if idx >= 0 and hasattr(cmb.model(), "item") else None
        if item is not None:
            item.setEnabled(enabled)
            item.setToolTip("" if enabled else tip)

    def _update_rows(self) -> None:
        extrude = self.kind == "extrude"
        extent = self.cmb_extent.currentData()
        op = self.cmb_operation.currentData()
        # Through All goes through an existing body: never with New body (in either order)
        through = extrude and extent == ExtrudeExtent.THROUGH_ALL.value
        self._enable_item(self.cmb_operation, OperationType.NEW_BODY.value, not through, "Through All needs an existing body")
        self._enable_item(
            self.cmb_extent, ExtrudeExtent.THROUGH_ALL.value, op != OperationType.NEW_BODY.value,
            "Through All needs an existing body: choose Add or Cut",
        )
        # Up to a face: the side is the face's (automatic)
        up_to = extrude and extent == ExtrudeExtent.UP_TO_FACE.value
        self.cmb_direction.setEnabled(not up_to)
        self.cmb_direction.setToolTip("Up to Face: the side is automatic (the face's side)" if up_to else "")
        for w in (self.cmb_extent, self.spin_distance, self.spin_draft, self.face_row):
            self.form.setRowVisible(w, extrude)
        for w in (self.cmb_axis, self.spin_angle):
            self.form.setRowVisible(w, not extrude)
        self.spin_distance.setEnabled(extent == ExtrudeExtent.BLIND.value)
        self.form.setRowVisible(self.face_row, extrude and extent == ExtrudeExtent.UP_TO_FACE.value)

    # -- values -----------------------------------------------------------------------------------------------------

    def values(self) -> dict[str, Any]:
        """The fields for ``SolidFeatureSession.update`` (mm / degrees / enum values / an AxisChoice)."""
        out: dict[str, Any] = {
            "direction": self.cmb_direction.currentData(),
            "operation": self.cmb_operation.currentData(),
        }
        if self.kind == "extrude":
            out["extent"] = self.cmb_extent.currentData()
            out["distance"] = self._value("distance", self.spin_distance.value(), self.distance_mm())
            out["draft"] = self._value("draft", self.spin_draft.value(), float(self.spin_draft.value()))
        else:
            out["angle"] = self._value("angle", self.spin_angle.value(), float(self.spin_angle.value()))
            idx = self.cmb_axis.currentIndex()
            if "axis" in self._exact and self._shown.get("axis") == idx:
                out.update(self._exact["axis"])  # the stored axis, exactly (also a stale or reversed one)
            elif 0 <= idx < len(self._axis_choices):
                out["axis"] = self._axis_choices[idx]
        return out

    def distance_mm(self) -> float:
        return Length.from_value(self.spin_distance.value(), self._units.display_unit).mm

    def set_distance_mm(self, mm: float) -> None:
        """Show a distance set from outside (the arrow drag) without a change signal."""
        self._loading = True
        try:
            self.spin_distance.setValue(self._units.to_display(Length.from_mm(mm)))
            self._remember("distance", float(mm), self.spin_distance.value())
        finally:
            self._loading = False

    def set_direction(self, direction: ExtrudeDirection | str) -> None:
        """Show a direction set from outside (arrow drag, automatic side) without a change signal."""
        self._loading = True
        try:
            self._set_combo(self.cmb_direction, ExtrudeDirection(direction).value)
        finally:
            self._loading = False

    def set_face_label(self, text: str) -> None:
        self.face_label.setText(text or "(no face picked)")

    def set_picking_face(self, picking: bool) -> None:
        self.btn_pick_face.setText("Picking... (Esc stops)" if picking else "Pick Face")
        self.btn_pick_face.setEnabled(not picking)

    def set_result(self, result: PreviewResult) -> None:
        """Show the preview's outcome: red error text (OK disabled while the feature itself fails), amber warning."""
        self.error_label.setText(result.message)
        warnings = result.warnings
        self.warning_label.setText("Warning: " + "\n".join(warnings) if warnings else "")
        self.btn_ok.setEnabled(result.ok)

    def focus_value(self) -> None:
        """Typed value: the distance (extrude) or angle (revolve) field takes the focus, its text selected."""
        spin = self.spin_distance if self.kind == "extrude" else self.spin_angle
        spin.setFocus(Qt.FocusReason.OtherFocusReason)
        spin.selectAll()

    def flush_edits(self) -> None:
        """Commit text still being typed in the spin boxes (Enter = OK reads the typed value)."""
        for spin in (self.spin_distance, self.spin_draft, self.spin_angle):
            spin.interpretText()

    def request_preview_now(self) -> None:
        """Skip the debounce: emit ``preview_requested`` at once."""
        self._timer.stop()
        self.preview_requested.emit()

    @property
    def preview_pending(self) -> bool:
        return self._timer.isActive()

    def stop_pending(self) -> None:
        self._timer.stop()

    def schedule_preview(self) -> None:
        self._timer.start()

    def _changed(self, *_: object) -> None:
        if self._loading:
            return
        self._update_rows()
        self._timer.start()


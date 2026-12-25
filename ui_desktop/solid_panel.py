"""Extrude / Revolve / Hole / Fillet / Chamfer feature panel (Phase 3B): presentation only.

The panel shows the candidate feature's fields and reports changes; the GUI-free ``SolidFeatureSession``
(``cad_core/modeling/feature_edit.py``) owned by the main window rebuilds the preview. Every change starts a short
debounce timer; when it fires the panel emits ``preview_requested`` and the window calls ``values()``.

Spin boxes round (3 decimals, display units; 2 for degrees), so the panel remembers the exact value each spin box
stands for: a spin box the user has not changed sends that exact value, never its rounded text (OK without a
change must not alter the feature).

Phase 3B run 2 adds rows per kind: the hole wizard (type, size / fit presets with a "Custom" note, the dimensions
the type and extent use, drill point, direction, the hole positions with Pick Face / Remove Last / Clear) and the
fillet radius / chamfer distance with the picked-edge list (Remove / Clear). Rows a kind does not use are hidden.
Presets, positions and edges are applied by the window on the session (signals below); the panel only shows them.
"""

from __future__ import annotations

from typing import Any, Sequence

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cad_core.modeling.feature_edit import AxisChoice, PreviewResult
from cad_core.modeling.features import (
    ChamferFeature,
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    FilletFeature,
    HoleFeature,
    HoleType,
    OperationType,
    RevolveFeature,
)
from cad_core.modeling.hole_standards import FITS, SIZES, US_SIZES, fits_of
from cad_core.units import DocumentUnits, Length, Unit
from ui_desktop.theme import main_button
from ui_desktop.window_layout import scrolling
from ui_desktop.window_layout import Message

PREVIEW_DEBOUNCE_MS = 120

EXTENT_LABELS = (
    (ExtrudeExtent.BLIND, "Blind"),
    (ExtrudeExtent.THROUGH_ALL, "Through All"),
    (ExtrudeExtent.UP_TO_FACE, "Up to Face"),
    (ExtrudeExtent.TO_POINT, "To a Point"),
)
DIRECTION_LABELS = ((ExtrudeDirection.NORMAL, "Normal"), (ExtrudeDirection.REVERSE, "Reverse"), (ExtrudeDirection.SYMMETRIC, "Symmetric"))
OPERATION_LABELS = ((OperationType.ADD, "Add"), (OperationType.CUT, "Cut"), (OperationType.NEW_BODY, "New body"))
# Phase 3B run 2
HOLE_TYPE_LABELS = ((HoleType.SIMPLE, "Simple"), (HoleType.COUNTERBORE, "Counterbore"), (HoleType.COUNTERSINK, "Countersink"))
HOLE_EXTENT_LABELS = ((ExtrudeExtent.BLIND, "Blind"), (ExtrudeExtent.THROUGH_ALL, "Through All"))
HOLE_DIRECTION_LABELS = ((ExtrudeDirection.NORMAL, "Normal"), (ExtrudeDirection.REVERSE, "Reverse"))
EDGE_HINT = "Click edges to add / remove them; click a face to add all its edges"
#: The preset the other combo takes when a custom hole gets a size or a fit
DEFAULT_SIZE = "M3"
DEFAULT_FIT = "normal"
RUN2_KINDS = ("hole", "fillet", "chamfer")


class SolidFeaturePanel(QWidget):
    """Right-dock panel shown while an Extrude / Revolve is created or edited (OK / Cancel)."""

    preview_requested = Signal()  # debounced: some field changed
    ok_requested = Signal()
    cancel_requested = Signal()
    pick_face_requested = Signal()  # "Up to face: [Pick face]" / hole positions "[Pick Face]"
    # Phase 3B run 2 (applied on the session by the window, which then reloads the fields)
    preset_requested = Signal(str, str)  # hole size, fit (chosen again = re-apply the preset)
    hole_type_changed = Signal(str)  # HoleType value
    remove_last_position_requested = Signal()
    clear_positions_requested = Signal()
    remove_edge_requested = Signal(int)  # row of the edge list
    clear_edges_requested = Signal()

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
        self.sketch_label.setStyleSheet("color:#A3AEBD;")
        layout.addWidget(self.sketch_label)
        self.note_label = QLabel("", self)  # e.g. "Suppressed: kept suppressed on OK"
        self.note_label.setWordWrap(True)
        self.note_label.setStyleSheet("color:#A3AEBD; font-style:italic;")
        layout.addWidget(self.note_label)

        form_host = QWidget(self)
        self.form = QFormLayout(form_host)
        self.form.setContentsMargins(0, 4, 0, 4)
        layout.addWidget(scrolling(form_host), 1)  # OK and Cancel stay in sight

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

        # Hole rows (Phase 3B run 2)
        self.cmb_hole_type = QComboBox(self)
        for ht, text in HOLE_TYPE_LABELS:
            self.cmb_hole_type.addItem(text, ht.value)
        self.form.addRow("Type:", self.cmb_hole_type)
        self.cmb_size = QComboBox(self)
        for size in SIZES + US_SIZES:
            self.cmb_size.addItem(size, size)
        self.cmb_size.setToolTip("Screw size, metric or US: fills in the dimensions (choose it again to re-apply)")
        self.form.addRow("Size:", self.cmb_size)
        self.cmb_fit = QComboBox(self)
        for key, text in FITS.items():
            self.cmb_fit.addItem(text, key)
        self.cmb_fit.setToolTip("Clearance hole, tap drill or heat-set insert: fills in the dimensions")
        self.form.addRow("Fit:", self.cmb_fit)
        self.custom_label = QLabel("", self)
        self.custom_label.setWordWrap(True)
        self.custom_label.setStyleSheet("color:#A3AEBD; font-style:italic;")
        self.form.addRow("", self.custom_label)
        self.hole_spins: dict[str, QDoubleSpinBox] = {}
        for key, label in (("diameter", "Diameter:"),):
            self.hole_spins[key] = self._length_spin()
            self.form.addRow(label, self.hole_spins[key])
        self.cmb_hole_extent = QComboBox(self)
        for ext, text in HOLE_EXTENT_LABELS:
            self.cmb_hole_extent.addItem(text, ext.value)
        self.form.addRow("Extent:", self.cmb_hole_extent)
        for key, label in (
            ("depth", "Depth:"), ("cbore_diameter", "Counterbore dia.:"), ("cbore_depth", "Counterbore depth:"),
            ("csk_diameter", "Countersink dia.:"),
        ):
            self.hole_spins[key] = self._length_spin()
            self.form.addRow(label, self.hole_spins[key])
        self.spin_csk_angle = QDoubleSpinBox(self)
        self.spin_csk_angle.setDecimals(2)
        self.spin_csk_angle.setRange(1.0, 179.0)
        self.spin_csk_angle.setSuffix(" deg")
        self.spin_csk_angle.setToolTip("Included angle of the countersink cone (90 deg for metric flat heads)")
        self.form.addRow("Countersink angle:", self.spin_csk_angle)
        self.chk_drill_point = QCheckBox("118 deg drill point at the bottom", self)
        self.form.addRow("Drill point:", self.chk_drill_point)
        self.cmb_hole_direction = QComboBox(self)
        for d, text in HOLE_DIRECTION_LABELS:
            self.cmb_hole_direction.addItem(text, d.value)
        self.cmb_hole_direction.setToolTip("Reverse goes against the sketch normal (into the body for a face sketch)")
        self.form.addRow("Direction:", self.cmb_hole_direction)
        pos_row = QWidget(self)
        pv = QVBoxLayout(pos_row)
        pv.setContentsMargins(0, 0, 0, 0)
        self.positions_label = QLabel("", pos_row)
        self.positions_label.setWordWrap(True)
        pv.addWidget(self.positions_label)
        pb = QHBoxLayout()
        self.btn_hole_pick_face = QPushButton("Pick Face", pos_row)
        self.btn_hole_pick_face.setToolTip("Click a planar face in the view, then click where each hole goes")
        self.btn_hole_pick_face.clicked.connect(self.pick_face_requested.emit)
        self.btn_remove_last = QPushButton("Remove Last", pos_row)
        self.btn_remove_last.clicked.connect(self.remove_last_position_requested.emit)
        self.btn_clear_positions = QPushButton("Clear", pos_row)
        self.btn_clear_positions.clicked.connect(self.clear_positions_requested.emit)
        for b in (self.btn_hole_pick_face, self.btn_remove_last, self.btn_clear_positions):
            pb.addWidget(b)
        pv.addLayout(pb)
        self.positions_row = pos_row
        self.form.addRow("Positions:", pos_row)

        # Fillet / chamfer rows (Phase 3B run 2)
        self.spin_radius = self._length_spin()
        self.form.addRow("Radius:", self.spin_radius)
        self.spin_edge_distance = self._length_spin()
        self.spin_edge_distance.setToolTip("Equal distance on both faces")
        self.form.addRow("Distance:", self.spin_edge_distance)
        edges_row = QWidget(self)
        ev = QVBoxLayout(edges_row)
        ev.setContentsMargins(0, 0, 0, 0)
        self.edge_list = QListWidget(edges_row)
        self.edge_list.setMinimumHeight(90)
        ev.addWidget(self.edge_list)
        eb = QHBoxLayout()
        self.btn_remove_edge = QPushButton("Remove", edges_row)
        self.btn_remove_edge.setToolTip("Remove the edge selected in the list")
        self.btn_remove_edge.clicked.connect(self._on_remove_edge)
        self.btn_clear_edges = QPushButton("Clear", edges_row)
        self.btn_clear_edges.clicked.connect(self.clear_edges_requested.emit)
        eb.addWidget(self.btn_remove_edge)
        eb.addWidget(self.btn_clear_edges)
        ev.addLayout(eb)
        self.edge_hint_label = QLabel(EDGE_HINT, edges_row)
        self.edge_hint_label.setWordWrap(True)
        self.edge_hint_label.setStyleSheet("color:#A3AEBD;")
        ev.addWidget(self.edge_hint_label)
        self.edges_row = edges_row
        self.form.addRow("Edges:", edges_row)

        self.error_label = Message(self)
        self.error_label.setStyleSheet("color:#F0706A; font-weight:600;")
        layout.addWidget(self.error_label)
        self.warning_label = Message(self)
        self.warning_label.setStyleSheet("color:#F2B457;")
        layout.addWidget(self.warning_label)
        self.hint_label = QLabel("Enter = OK, Esc = Cancel", self)
        self.hint_label.setStyleSheet("color:#A3AEBD;")
        self.hint_label.setWordWrap(True)
        layout.addWidget(self.hint_label)

        row = QHBoxLayout()
        self.btn_ok = main_button(QPushButton("OK", self))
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
        # run 2
        for cmb in (self.cmb_hole_extent, self.cmb_hole_direction):
            cmb.currentIndexChanged.connect(self._changed)
        for spin in (*self.hole_spins.values(), self.spin_csk_angle, self.spin_radius, self.spin_edge_distance):
            spin.valueChanged.connect(self._changed)
        self.chk_drill_point.toggled.connect(self._changed)
        self.cmb_hole_type.currentIndexChanged.connect(self._on_hole_type)
        self.cmb_size.activated.connect(lambda *_: self._on_preset(self.cmb_size))
        self.cmb_fit.activated.connect(lambda *_: self._on_preset(self.cmb_fit))
        self.edge_list.currentRowChanged.connect(lambda _row: self._update_edge_buttons())
        self._has_placement = False
        # run 2: fields the user changed since the last (re)load; only these are sent (``values``)
        self._touched: set[str] = set()
        self.cmb_hole_extent.currentIndexChanged.connect(lambda *_: self._touch("extent"))
        self.cmb_hole_direction.currentIndexChanged.connect(lambda *_: self._touch("direction"))
        self.chk_drill_point.toggled.connect(lambda *_: self._touch("drill_point"))
        self.spin_csk_angle.valueChanged.connect(lambda *_: self._touch("csk_angle"))
        for key, spin in self.hole_spins.items():
            spin.valueChanged.connect(lambda *_, k=key: self._touch(k))
        self.spin_radius.valueChanged.connect(lambda *_: self._touch("fillet"))
        self.spin_edge_distance.valueChanged.connect(lambda *_: self._touch("chamfer"))
        self._can_place = False
        self._update_rows()

    def _length_spin(self) -> QDoubleSpinBox:
        spin = QDoubleSpinBox(self)
        spin.setDecimals(3)
        spin.setKeyboardTracking(True)
        return spin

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

    def _begin_load(self, kind: str, units: DocumentUnits, title: str, sketch_name: str, note: str) -> None:
        self.kind = kind
        self._units = units
        self.title_label.setText(f"<b>{title}</b>")
        self.sketch_label.setText(f"Sketch: {sketch_name}" if sketch_name else "")
        self.note_label.setText(note)
        self.note_label.setVisible(bool(note))
        self._exact.clear()
        self._shown.clear()
        u = units.display_unit
        min_disp = 0.001 if u == Unit.INCH else units.to_display(Length.from_mm(0.01))
        for spin in (*self.hole_spins.values(), self.spin_radius, self.spin_edge_distance):
            spin.setSuffix(f" {u.value}")
            spin.setRange(min_disp, units.to_display(Length.from_mm(100000.0)))
            spin.setSingleStep(0.5 if u == Unit.MM else 0.02)
        self.error_label.setText("")
        self.warning_label.setText("")

    def load_hole(
        self,
        feature: HoleFeature,
        units: DocumentUnits,
        *,
        title: str,
        sketch_name: str = "",
        positions: str = "",
        can_place: bool = False,
        has_placement: bool = False,
        custom_note: str = "",
        note: str = "",
    ) -> None:
        """Show a hole's fields (no change signals while loading). ``can_place``: a new hole (Pick Face offered);
        ``has_placement``: holes placed by clicking (Remove Last / Clear offered)."""
        self._loading = True
        try:
            self._begin_load("hole", units, title, sketch_name, note)
            self._fill_hole_fields(feature)
            self.set_positions(positions, can_place=can_place, has_placement=has_placement)
            self.set_custom_note(custom_note)
            self._update_rows()
        finally:
            self._loading = False

    def refresh_hole_fields(self, feature: HoleFeature, custom_note: str | None = None) -> None:
        """Show the hole's current fields again (after a preset / type change), without change signals."""
        self._loading = True
        try:
            self._fill_hole_fields(feature)
            if custom_note is not None:
                self.set_custom_note(custom_note)
            self._update_rows()
        finally:
            self._loading = False

    def _fill_hole_fields(self, f: HoleFeature) -> None:
        units = self._units
        self._touched.clear()  # the fields show the session's values again
        self._set_combo(self.cmb_hole_type, f.hole_type.value)
        self._set_combo(self.cmb_hole_extent, f.extent.value)
        self._set_combo(self.cmb_hole_direction, f.direction.value)
        self._set_preset_combo(self.cmb_size, f.size, f.size or "(custom)")
        self._set_preset_combo(self.cmb_fit, f.fit, FITS.get(f.fit, f.fit) if f.fit else "(custom)")
        self._offer_fits(f.size)
        for key, spin in self.hole_spins.items():
            value: Length | None = getattr(f, key)
            shown = value if value is not None else self._placeholder_length(f, key)
            spin.setValue(units.to_display(shown))
            self._remember(key, value.mm if value is not None else None, spin.value())
        self.spin_csk_angle.setValue(f.csk_angle.degrees)
        self._remember("csk_angle", f.csk_angle.degrees, self.spin_csk_angle.value())
        self.chk_drill_point.setChecked(bool(f.drill_point))

    @staticmethod
    def _placeholder_length(f: HoleFeature, key: str) -> Length:
        """What an unset optional dimension shows (it is only stored once the user changes it)."""
        d = f.diameter.mm
        mm = {"cbore_diameter": 1.8 * d, "cbore_depth": d, "csk_diameter": 2.0 * d}.get(key, d)
        return Length.from_mm(max(mm, 0.01))

    def _offer_fits(self, size: str) -> None:
        """Only the fits there are for this screw size can be chosen."""
        for key in FITS:
            self.cmb_fit.model().item(self.cmb_fit.findData(key)).setEnabled(key in fits_of(size))

    @staticmethod
    def _set_preset_combo(cmb: QComboBox, data: str, text: str) -> None:
        """Select ``data``; a value the list does not offer (a custom hole) gets its own first item."""
        idx = cmb.findData(data)
        extra = cmb.findData("__other__")
        if idx < 0:
            if extra < 0:
                cmb.insertItem(0, text, "__other__")
                extra = 0
            else:
                cmb.setItemText(extra, text)
            cmb.setItemData(extra, "__other__")
            cmb.setCurrentIndex(extra)
            return
        if extra >= 0:
            cmb.removeItem(extra)
            idx = cmb.findData(data)
        cmb.setCurrentIndex(idx)

    def set_positions(self, text: str, *, can_place: bool | None = None, has_placement: bool | None = None) -> None:
        """The hole positions line ("Sketch 2: 4 positions" / "On Face #3: 2 positions - click to add")."""
        if can_place is not None:
            self._can_place = can_place
        if has_placement is not None:
            self._has_placement = has_placement
        self.positions_label.setText(text)
        self.btn_hole_pick_face.setVisible(self._can_place)
        self.btn_remove_last.setVisible(self._has_placement)
        self.btn_clear_positions.setVisible(self._has_placement)

    def set_position_buttons(self, *, can_remove: bool) -> None:
        self.btn_remove_last.setEnabled(can_remove)
        self.btn_clear_positions.setEnabled(can_remove)

    def set_custom_note(self, text: str) -> None:
        """The "Custom" note (the dimensions no longer match the preset); "" hides it."""
        self.custom_label.setText(text)
        if self.kind == "hole":
            self.form.setRowVisible(self.custom_label, bool(text))

    def load_edges(
        self,
        feature: FilletFeature | ChamferFeature,
        units: DocumentUnits,
        *,
        title: str,
        labels: Sequence[str] = (),
        note: str = "",
    ) -> None:
        """Show a fillet's radius / a chamfer's distance and its picked edges (no change signals while loading)."""
        self._loading = True
        try:
            kind = "fillet" if isinstance(feature, FilletFeature) else "chamfer"
            self._begin_load(kind, units, title, "", note)
            self._touched.clear()
            spin = self.spin_radius if kind == "fillet" else self.spin_edge_distance
            value = feature.radius if isinstance(feature, FilletFeature) else feature.distance
            spin.setValue(units.to_display(value))
            self._remember(kind, value.mm, spin.value())
            self.set_edges(labels)
            self._update_rows()
        finally:
            self._loading = False

    def set_edges(self, labels: Sequence[str]) -> None:
        """Show the picked edges (list order = the session's)."""
        row = self.edge_list.currentRow()
        self.edge_list.clear()
        for i, text in enumerate(labels):
            self.edge_list.addItem(f"{i + 1}. {text}")
        if labels:
            self.edge_list.setCurrentRow(min(max(row, 0), len(labels) - 1) if row >= 0 else -1)
        self._update_edge_buttons()

    def edge_labels(self) -> list[str]:
        return [self.edge_list.item(i).text() for i in range(self.edge_list.count())]

    def _update_edge_buttons(self) -> None:
        self.btn_remove_edge.setEnabled(self.edge_list.currentRow() >= 0)
        self.btn_clear_edges.setEnabled(self.edge_list.count() > 0)

    def _on_remove_edge(self) -> None:
        row = self.edge_list.currentRow()
        if row >= 0:
            self.remove_edge_requested.emit(row)

    def _on_hole_type(self, *_: object) -> None:
        if self._loading:
            return
        self._update_rows()
        self.hole_type_changed.emit(str(self.cmb_hole_type.currentData()))

    def _on_preset(self, chosen: QComboBox | None = None, *_: object) -> None:
        """Size or fit chosen: apply that preset. Choosing "(custom)" itself changes nothing; when only the other
        combo still shows "(custom)" (a hole with no preset), it takes the default (M3 / normal) so the preset
        applied is the one the combos show."""
        if self._loading:
            return
        if chosen is not None and chosen.currentData() == "__other__":
            return
        if self.cmb_size.currentData() == "__other__":
            self._set_preset_combo(self.cmb_size, DEFAULT_SIZE if DEFAULT_SIZE in SIZES else SIZES[0], "")
        if self.cmb_fit.currentData() == "__other__":
            self._set_preset_combo(self.cmb_fit, DEFAULT_FIT if DEFAULT_FIT in FITS else next(iter(FITS)), "")
        size, fit = self.cmb_size.currentData(), self.cmb_fit.currentData()
        if size == "__other__" or fit == "__other__":
            return
        if fit not in fits_of(size):
            fit = DEFAULT_FIT
        self.preset_requested.emit(str(size), str(fit))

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
        if not hasattr(self, "positions_row"):
            return  # still building the widgets
        extrude = self.kind == "extrude"
        legacy = self.kind in ("extrude", "revolve")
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
        to_point = extrude and extent == ExtrudeExtent.TO_POINT.value
        self._enable_item(self.cmb_direction, ExtrudeDirection.SYMMETRIC.value, not to_point, "To a Point goes one way")
        for w in (self.cmb_extent, self.spin_distance, self.spin_draft, self.face_row):
            self.form.setRowVisible(w, extrude)
        self.spin_draft.setEnabled(not to_point)
        for w in (self.cmb_axis, self.spin_angle):
            self.form.setRowVisible(w, self.kind == "revolve")
        self.spin_distance.setEnabled(extent in (ExtrudeExtent.BLIND.value, ExtrudeExtent.TO_POINT.value))
        self.form.setRowVisible(self.face_row, extrude and extent == ExtrudeExtent.UP_TO_FACE.value)
        for w in (self.cmb_direction, self.cmb_operation):
            self.form.setRowVisible(w, legacy)
        # hole rows: the ones the type and the extent use
        hole = self.kind == "hole"
        ht = self.cmb_hole_type.currentData()
        blind = self.cmb_hole_extent.currentData() == ExtrudeExtent.BLIND.value
        cbore = ht == HoleType.COUNTERBORE.value
        csk = ht == HoleType.COUNTERSINK.value
        for w in (self.cmb_hole_type, self.cmb_size, self.cmb_fit, self.cmb_hole_extent, self.cmb_hole_direction,
                  self.hole_spins["diameter"], self.positions_row):
            self.form.setRowVisible(w, hole)
        self.form.setRowVisible(self.custom_label, hole and bool(self.custom_label.text()))
        self.form.setRowVisible(self.hole_spins["depth"], hole and blind)
        self.form.setRowVisible(self.chk_drill_point, hole and blind)
        self.form.setRowVisible(self.hole_spins["cbore_diameter"], hole and cbore)
        self.form.setRowVisible(self.hole_spins["cbore_depth"], hole and cbore)
        self.form.setRowVisible(self.hole_spins["csk_diameter"], hole and csk)
        self.form.setRowVisible(self.spin_csk_angle, hole and csk)
        # fillet / chamfer rows
        self.form.setRowVisible(self.spin_radius, self.kind == "fillet")
        self.form.setRowVisible(self.spin_edge_distance, self.kind == "chamfer")
        self.form.setRowVisible(self.edges_row, self.kind in ("fillet", "chamfer"))

    # -- values -----------------------------------------------------------------------------------------------------

    def values(self) -> dict[str, Any]:
        """The fields for ``SolidFeatureSession.update`` (mm / degrees / enum values / an AxisChoice)."""
        if self.kind in RUN2_KINDS:
            return self._run2_values()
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

    def _spin_mm(self, spin: QDoubleSpinBox) -> float:
        return Length.from_value(spin.value(), self._units.display_unit).mm

    def _run2_values(self) -> dict[str, Any]:
        """Only the fields the user changed since the panel was (re)loaded (the session keeps every other value
        exactly; display rounding never reaches it). Hole: extent / direction / drill point and the dimensions
        (a spin box shown again at its loaded value sends the exact stored value); the type is not here: a type
        change is sent on its own (``hole_type_changed``). Fillet: ``radius``; chamfer: ``distance`` (mm)."""
        t = self._touched
        if self.kind == "fillet":
            if "fillet" not in t:
                return {}
            return {"radius": self._value("fillet", self.spin_radius.value(), self._spin_mm(self.spin_radius))}
        if self.kind == "chamfer":
            if "chamfer" not in t:
                return {}
            spin = self.spin_edge_distance
            return {"distance": self._value("chamfer", spin.value(), self._spin_mm(spin))}
        out: dict[str, Any] = {}
        if "extent" in t:
            out["extent"] = self.cmb_hole_extent.currentData()
        if "direction" in t:
            out["direction"] = self.cmb_hole_direction.currentData()
        if "drill_point" in t:
            out["drill_point"] = self.chk_drill_point.isChecked()
        if "csk_angle" in t:
            out["csk_angle"] = self._value("csk_angle", self.spin_csk_angle.value(), float(self.spin_csk_angle.value()))
        for key, spin in self.hole_spins.items():
            if key in t:
                out[key] = self._value(key, spin.value(), self._spin_mm(spin))
        return out

    def _touch(self, key: str) -> None:
        if not self._loading:
            self._touched.add(key)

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
            self._set_combo(self.cmb_hole_direction, ExtrudeDirection(direction).value)  # (run 2: hole)
        finally:
            self._loading = False

    def set_face_label(self, text: str) -> None:
        self.face_label.setText(text or "(no face picked)")

    def set_picking_face(self, picking: bool) -> None:
        for btn in (self.btn_pick_face, self.btn_hole_pick_face):
            btn.setText("Picking... (Esc stops)" if picking else "Pick Face")
            btn.setEnabled(not picking)

    def set_hint(self, text: str) -> None:
        """Not an error, a next step (no positions / edges yet): shown in place of the result, OK disabled."""
        self.error_label.setText("")
        self.warning_label.setText("")
        self.hint_label.setText(f"{text}\nEnter = OK, Esc = Cancel" if text else "Enter = OK, Esc = Cancel")
        self.btn_ok.setEnabled(False)

    def set_result(self, result: PreviewResult) -> None:
        """Show the preview's outcome: red error text (OK disabled while the feature itself fails), amber warning."""
        self.hint_label.setText("Enter = OK, Esc = Cancel")
        self.error_label.setText(result.message)
        warnings = result.warnings
        self.warning_label.setText("Warning: " + "\n".join(warnings) if warnings else "")
        self.btn_ok.setEnabled(result.ok)

    def focus_value(self) -> None:
        """Typed value: the distance (extrude) or angle (revolve) field takes the focus, its text selected (hole:
        the diameter; fillet: the radius; chamfer: the distance)."""
        spin = {
            "extrude": self.spin_distance, "revolve": self.spin_angle, "hole": self.hole_spins["diameter"],
            "fillet": self.spin_radius, "chamfer": self.spin_edge_distance,
        }.get(self.kind, self.spin_distance)
        spin.setFocus(Qt.FocusReason.OtherFocusReason)
        spin.selectAll()

    def flush_edits(self) -> None:
        """Commit text still being typed in the spin boxes (Enter = OK reads the typed value)."""
        for spin in (self.spin_distance, self.spin_draft, self.spin_angle, *self.hole_spins.values(),
                     self.spin_csk_angle, self.spin_radius, self.spin_edge_distance):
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


"""Property & Dimension Inspector dock widget."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cad_core.modeling.document import PartDocument
from cad_core.modeling.edge_refs import describe_edge_ref
from cad_core.modeling.feature_edit import axis_choices, describe_axis, describe_face_ref, kind_of
from cad_core.modeling.features import (
    BooleanFeature,
    BooleanOp,
    ChamferFeature,
    EdgeSelector,
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    Feature,
    FilletFeature,
    HoleFeature,
    HoleType,
    OperationType,
    RevolveFeature,
    SketchFeature,
)
from cad_core.modeling.hole_ops import describe_hole, hole_centers
from cad_core.modeling.hole_standards import FITS, preset_matches, size_label
from cad_core.modeling.operations import EdgeInfo, FaceInfo
from cad_core.modeling.sizes import followed
from cad_core.modeling.tool_edit import TOOL_KINDS
from cad_core.units import Angle, DocumentUnits, Length
from ui_desktop.theme import main_button
from ui_desktop.window_layout import scrolling


#: Readable extent names (Phase 3B)
EXTENT_TEXT = {
    ExtrudeExtent.BLIND: "Blind",
    ExtrudeExtent.THROUGH_ALL: "Through All",
    ExtrudeExtent.UP_TO_FACE: "Up to Face",
    ExtrudeExtent.TO_POINT: "To a Point",
}


#: What a face or an edge is called, by the kind of its surface or curve
FACE_WORDS = {"Plane": "Flat face", "Cylinder": "Round face", "Cone": "Cone", "Sphere": "Ball", "Torus": "Rounded face"}
EDGE_WORDS = {"Line": "Straight edge", "Circle/Arc": "Round edge", "Ellipse": "Oval edge"}
_DIRECTIONS = {(1, 0, 0): "right (+X)", (-1, 0, 0): "left (-X)", (0, 1, 0): "back (+Y)", (0, -1, 0): "front (-Y)", (0, 0, 1): "up (+Z)", (0, 0, -1): "down (-Z)"}


def _direction_words(normal: tuple[float, float, float]) -> str:
    """"up (+Z)", or the numbers of a slanted direction."""
    x, y, z = normal
    exact = tuple(round(v) for v in normal)
    if max(abs(a - b) for a, b in zip(normal, exact)) < 1e-6 and exact in _DIRECTIONS:
        return _DIRECTIONS[exact]
    return f"slanted ({x:.3f}, {y:.3f}, {z:.3f})"


class PropertyInspectorWidget(QWidget):
    """The sizes of the selected step, and what the selected face or edge of the part measures."""

    feature_modified = Signal()
    chosen_changed = Signal()  # a step, a face or an edge is shown, or no longer
    add_fillet_on_edge_requested = Signal(int, float)  # edge_index, radius_mm
    add_chamfer_on_edge_requested = Signal(int, float)  # edge_index, distance_mm

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._doc: PartDocument | None = None
        self._feature: Feature | None = None
        self._apply_callbacks: list[Callable[[], None]] = []
        self._selected_edge_id: int | None = None
        #: What a face or edge is called at the mouse: ("face", index) -> "Hole, 6.5 mm"
        self.words_for: Callable[[str, int], str] = lambda _kind, _index: ""
        self._last_face_info: FaceInfo | None = None
        self._last_edge_info: EdgeInfo | None = None
        self._units = DocumentUnits()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        container = QWidget()
        outer.addWidget(scrolling(container))
        self._root_layout = QVBoxLayout(container)
        self._root_layout.setSpacing(10)

        # Card 1: Parametric Feature & Dimension Editor
        self._feat_group = QGroupBox("Selected step", container)
        feat_vbox = QVBoxLayout(self._feat_group)
        self._feat_header = QLabel("Click a step in Feature History to see its sizes.", self._feat_group)
        self._feat_header.setWordWrap(True)
        feat_vbox.addWidget(self._feat_header)

        self._form_widget = QWidget(self._feat_group)
        self._form_layout = QFormLayout(self._form_widget)
        self._form_layout.setContentsMargins(0, 4, 0, 4)
        feat_vbox.addWidget(self._form_widget)

        self._apply_btn = main_button(QPushButton("Apply", self._feat_group))
        self._apply_btn.setEnabled(False)
        self._apply_btn.clicked.connect(self._on_apply_clicked)
        feat_vbox.addWidget(self._apply_btn)
        self._root_layout.addWidget(self._feat_group)

        # Card 2: Selected Face / Edge B-Rep Inspector
        self._sel_group = QGroupBox("Selected face or edge", container)
        sel_vbox = QVBoxLayout(self._sel_group)
        self._sel_form = QFormLayout()
        self._sel_placeholder = QLabel("Click a face or an edge of the part.", self._sel_group)
        self._sel_placeholder.setWordWrap(True)
        sel_vbox.addWidget(self._sel_placeholder)
        sel_vbox.addLayout(self._sel_form)

        # Contextual edge fillet/chamfer quick actions
        self._edge_action_box = QWidget(self._sel_group)
        ea_layout = QVBoxLayout(self._edge_action_box)
        ea_layout.setContentsMargins(0, 6, 0, 0)

        row1 = QHBoxLayout()
        self._edge_op_spin = QDoubleSpinBox(self._edge_action_box)
        self._edge_op_spin.setRange(0.01, 500.0)
        self._edge_op_spin.setDecimals(3)
        self._edge_op_spin.setValue(1.5)
        row1.addWidget(QLabel("Size:", self._edge_action_box))
        row1.addWidget(self._edge_op_spin)
        ea_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self._btn_edge_fillet = QPushButton("Round It (Fillet)", self._edge_action_box)
        self._btn_edge_chamfer = QPushButton("Bevel It (Chamfer)", self._edge_action_box)
        self._btn_edge_fillet.clicked.connect(self._on_add_fillet)
        self._btn_edge_chamfer.clicked.connect(self._on_add_chamfer)
        row2.addWidget(self._btn_edge_fillet)
        row2.addWidget(self._btn_edge_chamfer)
        ea_layout.addLayout(row2)

        self._edge_action_box.setVisible(False)
        sel_vbox.addWidget(self._edge_action_box)

        self._root_layout.addWidget(self._sel_group)
        self._root_layout.addStretch(1)

    def set_document_units(self, units: DocumentUnits) -> None:
        self._units = units
        self._edge_op_spin.setSuffix(f" {units.display_unit.value}")
        if self._doc is not None and self._feature is not None:
            self.set_feature(self._doc, self._feature)
        if self._last_face_info is not None:
            self.show_face_info(self._last_face_info, units)
        elif self._last_edge_info is not None:
            self.show_edge_info(self._last_edge_info, units)

    @property
    def has_geometry(self) -> bool:
        """A face or an edge is chosen."""
        return self._last_face_info is not None or self._last_edge_info is not None

    def _show_cards(self) -> None:
        """Only the card that has something to say; both when neither has."""
        self._feat_group.setVisible(self._feature is not None or not self.has_geometry)
        self._sel_group.setVisible(self.has_geometry or self._feature is None)

    @property
    def has_something(self) -> bool:
        """A step, a face or an edge is chosen."""
        return self._feature is not None or self._last_face_info is not None or self._last_edge_info is not None

    def set_feature(self, doc: PartDocument, feature: Feature | None) -> None:
        self._set_feature(doc, feature)
        self._show_cards()
        self.chosen_changed.emit()

    def _set_feature(self, doc: PartDocument, feature: Feature | None) -> None:
        self._doc = doc
        self._feature = feature
        self._units = doc.units
        self._apply_callbacks.clear()
        self._clear_form(self._form_layout)

        if feature is None:
            self._feat_header.setText("Click a step in Feature History to see its sizes.")
            self._apply_btn.setEnabled(False)
            return

        self._feat_header.setText(f"<b>{feature.name}</b>")
        self._apply_btn.setEnabled(True)

        # Common Suppressed checkbox
        chk_sup = QCheckBox(self._form_widget)
        chk_sup.setChecked(feature.suppressed)
        self._form_layout.addRow("Switched off:", chk_sup)
        self._apply_callbacks.append(lambda f=feature, c=chk_sup: setattr(f, "suppressed", c.isChecked()))
        self._add_build_status_row(doc, feature)
        formulas = [f"{label} = {formula}" for _ref, label, formula in followed(doc, feature.id)]
        if formulas:
            lbl = QLabel("\n".join(formulas), self._form_widget)
            lbl.setWordWrap(True)
            lbl.setToolTip("Change these in the Sizes panel. A number typed here ends the formula")
            self._form_layout.addRow("Formulas:", lbl)

        if isinstance(feature, SketchFeature):
            self._build_sketch_fields(feature)
        elif isinstance(feature, ExtrudeFeature):
            self._build_extrude_fields(feature)
        elif isinstance(feature, RevolveFeature):
            self._build_revolve_fields(feature)
        elif isinstance(feature, FilletFeature):
            self._build_fillet_fields(feature)
        elif isinstance(feature, ChamferFeature):
            self._build_chamfer_fields(feature)
        elif isinstance(feature, BooleanFeature):
            self._build_boolean_fields(feature)
        elif isinstance(feature, HoleFeature):
            self._build_hole_fields(feature)
        elif kind_of(feature) in TOOL_KINDS:
            self._build_tool_fields(doc, feature)

    def _make_length_spin(self, length: Length, *, min_mm: float = 0.01, max_mm: float = 10000.0) -> QDoubleSpinBox:
        spin = QDoubleSpinBox(self._form_widget)
        spin.setDecimals(3)
        u = self._units.display_unit
        spin.setSuffix(f" {u.value}")
        spin.setRange(
            self._units.to_display(Length.from_mm(min_mm)),
            self._units.to_display(Length.from_mm(max_mm)),
        )
        spin.setSingleStep(1.0 if u.value == "mm" else 0.05)
        spin.setValue(self._units.to_display(length))
        return spin

    def _add_build_status_row(self, doc: PartDocument, feature: Feature) -> None:
        """The last rebuild's error (red) or warning (amber) for this feature, if any."""
        build = doc.last_build
        st = next((s for s in build.feature_statuses if s.feature_id == feature.id), None) if build else None
        self._add_other_warnings(doc, feature)
        if st is None or st.skipped:
            return
        warning = str(getattr(st, "warning", "") or "")
        if not st.success:
            # a failure caused by e.g. a lost face link carries the reason in the warning
            lbl = QLabel(st.message + (f" ({warning})" if warning else ""), self._form_widget)
            lbl.setStyleSheet("color:#F0706A; font-weight:600;")
        elif warning:
            lbl = QLabel(f"Warning: {warning}", self._form_widget)
            lbl.setStyleSheet("color:#F2B457;")
        else:
            return
        lbl.setWordWrap(True)
        self._form_layout.addRow("Build:", lbl)

    def _add_other_warnings(self, doc: PartDocument, feature: Feature) -> None:
        """Warnings and errors of other rows: changing one feature can spoil a later one, such as a hole near an edge."""
        build = doc.last_build
        names = {f.id: f.name for f in doc.features}
        texts = [
            f"{names[s.feature_id]}: {getattr(s, 'warning', '') or s.message}" for s in (build.feature_statuses if build else [])
            if s.feature_id != feature.id and s.feature_id in names and not s.skipped
            and (getattr(s, "warning", "") or not s.success)
        ]
        if texts:
            lbl = QLabel("\n".join(texts), self._form_widget)
            lbl.setStyleSheet("color:#F2B457;")
            lbl.setWordWrap(True)
            self._form_layout.addRow("Other steps:", lbl)

    def _build_sketch_fields(self, feat: SketchFeature) -> None:
        self._form_layout.addRow("Plane:", QLabel("on a face" if feat.plane.name.startswith("Face ") else feat.plane.name, self._form_widget))
        if feat.face_ref is not None and self._doc is not None:
            if feat.face_ref.is_linked:
                text = "linked to " + describe_face_ref(self._doc, feat.face_ref).removesuffix(" (linked)")
            else:
                text = "not linked (fixed plane)"
            face_lbl = QLabel(text, self._form_widget)
            face_lbl.setWordWrap(True)
            on_plane = feat.face_ref.role == "plane"
            self._form_layout.addRow("On plane:" if on_plane else "On face:", face_lbl)
        dims = feat.sketch.get_named_dimensions()
        if not dims:
            self._form_layout.addRow("Dimensions:", QLabel("All sizes are in the Sizes panel.", self._form_widget))
            return

        for dim in dims:
            val = feat.sketch.get_dimension_value(dim.id)
            if isinstance(val, Length):
                spin = self._make_length_spin(val, min_mm=0.05)
                self._form_layout.addRow(f"{dim.name}:", spin)
                # unchanged spin boxes keep the exact stored value (no rounding to the displayed decimals)
                self._apply_callbacks.append(
                    lambda s=feat.sketch, did=dim.id, sp=spin, u=self._units, shown=spin.value(): sp.value() != shown
                    and s.set_dimension(did, Length.from_value(sp.value(), u.display_unit))
                )
            elif isinstance(val, Angle):
                spin = QDoubleSpinBox(self._form_widget)
                spin.setDecimals(2)
                spin.setSuffix(" deg")
                spin.setRange(0.1, 179.9)
                spin.setValue(val.degrees)
                self._form_layout.addRow(f"{dim.name}:", spin)
                self._apply_callbacks.append(
                    lambda s=feat.sketch, did=dim.id, sp=spin, shown=spin.value(): sp.value() != shown
                    and s.set_dimension(did, Angle.from_degrees(sp.value()))
                )

    def _build_extrude_fields(self, feat: ExtrudeFeature) -> None:
        spin_d = self._make_length_spin(feat.distance, min_mm=0.05)
        self._form_layout.addRow("Distance:", spin_d)

        cmb_op = QComboBox(self._form_widget)
        for op in OperationType:
            cmb_op.addItem(op.value, op.value)
        cmb_op.setCurrentIndex(cmb_op.findData(feat.operation.value))
        self._form_layout.addRow("Operation:", cmb_op)

        cmb_dir = QComboBox(self._form_widget)
        for d in ExtrudeDirection:
            cmb_dir.addItem(d.value, d.value)
        cmb_dir.setCurrentIndex(cmb_dir.findData(feat.direction.value))
        self._form_layout.addRow("Direction:", cmb_dir)

        # Phase 3B: extent and draft (the up-to face is picked in the feature panel: double-click the feature)
        cmb_ext = QComboBox(self._form_widget)
        for ext, text in EXTENT_TEXT.items():
            cmb_ext.addItem(text, ext.value)
        if feat.up_to_face is None:
            # Up to Face needs a picked face: that happens in the feature panel
            item = cmb_ext.model().item(cmb_ext.findData(ExtrudeExtent.UP_TO_FACE.value))
            if item is not None:
                item.setEnabled(False)
                item.setToolTip("Pick the face in the feature panel (double-click the feature)")
        cmb_ext.setCurrentIndex(cmb_ext.findData(feat.extent.value))
        self._form_layout.addRow("Extent:", cmb_ext)
        spin_draft = QDoubleSpinBox(self._form_widget)
        spin_draft.setDecimals(2)
        spin_draft.setRange(-60.0, 60.0)
        spin_draft.setSuffix(" deg")
        spin_draft.setValue(feat.draft.degrees)
        self._form_layout.addRow("Draft:", spin_draft)
        if feat.extent == ExtrudeExtent.UP_TO_FACE or feat.up_to_face is not None:
            text = describe_face_ref(self._doc, feat.up_to_face) if self._doc is not None else ""
            face_lbl = QLabel(text or "(no face picked)", self._form_widget)
            face_lbl.setWordWrap(True)
            face_lbl.setToolTip("Double-click the feature in Feature History to pick another face")
            self._form_layout.addRow("Up to face:", face_lbl)

        def to_one_side() -> None:
            """A point and a face are reached one way, and a point has no draft."""
            extent = ExtrudeExtent(cmb_ext.currentData())
            one_way = extent in (ExtrudeExtent.TO_POINT, ExtrudeExtent.UP_TO_FACE)
            both = cmb_dir.findData(ExtrudeDirection.SYMMETRIC.value)
            cmb_dir.model().item(both).setEnabled(not one_way)
            if one_way and cmb_dir.currentIndex() == both:
                cmb_dir.setCurrentIndex(cmb_dir.findData(ExtrudeDirection.NORMAL.value))
            spin_draft.setEnabled(extent != ExtrudeExtent.TO_POINT)

        to_one_side()
        cmb_ext.currentIndexChanged.connect(to_one_side)
        shown_d, shown_draft = spin_d.value(), spin_draft.value()

        def apply() -> None:
            # unchanged spin boxes keep the exact stored value (no rounding to the displayed decimals)
            if spin_d.value() != shown_d:
                feat.distance = Length.from_value(spin_d.value(), self._units.display_unit)
            feat.operation = OperationType(cmb_op.currentData())
            feat.direction = ExtrudeDirection(cmb_dir.currentData())
            feat.extent = ExtrudeExtent(cmb_ext.currentData())
            if feat.extent != ExtrudeExtent.UP_TO_FACE:
                feat.up_to_face = None  # no stale hidden reference
            if spin_draft.value() != shown_draft:
                feat.draft = Angle.from_degrees(spin_draft.value())

        self._apply_callbacks.append(apply)

    def _build_revolve_fields(self, feat: RevolveFeature) -> None:
        spin_a = QDoubleSpinBox(self._form_widget)
        spin_a.setDecimals(2)
        spin_a.setSuffix(" deg")
        spin_a.setRange(1.0, 360.0)
        spin_a.setValue(feat.angle.degrees)
        self._form_layout.addRow("Angle:", spin_a)

        cmb_op = QComboBox(self._form_widget)
        for op in OperationType:
            cmb_op.addItem(op.value, op.value)
        cmb_op.setCurrentIndex(cmb_op.findData(feat.operation.value))
        self._form_layout.addRow("Operation:", cmb_op)

        # Phase 3B: side of a partial revolve, and the axis (changed in the feature panel: double-click)
        cmb_dir = QComboBox(self._form_widget)
        for d in ExtrudeDirection:
            cmb_dir.addItem(d.value, d.value)
        cmb_dir.setCurrentIndex(cmb_dir.findData(feat.direction.value))
        self._form_layout.addRow("Direction:", cmb_dir)
        self._form_layout.addRow("Axis:", QLabel(self._revolve_axis_label(feat), self._form_widget))
        shown_a = spin_a.value()

        def apply() -> None:
            if spin_a.value() != shown_a:
                feat.angle = Angle.from_degrees(spin_a.value())
            feat.operation = OperationType(cmb_op.currentData())
            feat.direction = ExtrudeDirection(cmb_dir.currentData())

        self._apply_callbacks.append(apply)

    def _revolve_axis_label(self, feat: RevolveFeature) -> str:
        sk = self._doc.get_feature(feat.sketch_id) if self._doc is not None else None
        return describe_axis(feat, axis_choices(sk) if isinstance(sk, SketchFeature) else [])

    def _build_fillet_fields(self, feat: FilletFeature) -> None:
        spin_r = self._make_length_spin(feat.radius, min_mm=0.05, max_mm=200.0)
        self._form_layout.addRow("Radius:", spin_r)
        self._add_edge_rows(feat)
        shown = spin_r.value()

        def apply() -> None:
            if spin_r.value() != shown:  # an unchanged spin box keeps the exact stored value
                feat.radius = Length.from_value(spin_r.value(), self._units.display_unit)

        self._apply_callbacks.append(apply)

    def _build_chamfer_fields(self, feat: ChamferFeature) -> None:
        spin_d = self._make_length_spin(feat.distance, min_mm=0.05, max_mm=200.0)
        self._form_layout.addRow("Distance:", spin_d)
        self._add_edge_rows(feat)
        shown = spin_d.value()

        def apply() -> None:
            if spin_d.value() != shown:
                feat.distance = Length.from_value(spin_d.value(), self._units.display_unit)

        self._apply_callbacks.append(apply)

    def _add_edge_rows(self, feat: FilletFeature | ChamferFeature) -> None:
        """Selector and edges: picked edges (Phase 3B run 2) as a count and their labels, else the old rows."""
        if feat.edge_selector == EdgeSelector.PICKED:
            names = {f.id: f.name for f in self._doc.features} if self._doc is not None else {}
            n = len(feat.edge_refs)
            self._form_layout.addRow("Edges:", QLabel(f"{n} picked edge{'' if n == 1 else 's'}", self._form_widget))
            if feat.edge_refs:
                labels = QLabel(
                    "\n".join(f"{i + 1}. {describe_edge_ref(r, names)}" for i, r in enumerate(feat.edge_refs)),
                    self._form_widget,
                )
                labels.setWordWrap(True)
                self._form_layout.addRow("", labels)
            hint = QLabel("Double-click in Feature History to pick other edges.", self._form_widget)
            hint.setWordWrap(True)
            hint.setStyleSheet("color:#A3AEBD; font-style:italic;")
            self._form_layout.addRow("", hint)
            return
        self._form_layout.addRow("Selector:", QLabel(feat.edge_selector.value, self._form_widget))
        if feat.edge_selector == EdgeSelector.EXPLICIT:
            self._form_layout.addRow("Edges:", QLabel(str(feat.edge_indices), self._form_widget))

    def _build_tool_fields(self, doc: PartDocument, feat: Feature) -> None:
        """A stage 2 tool is edited in its own panel: its result here."""
        measured = doc.last_build.measurements.get(feat.id) if doc.last_build is not None else None
        for row in measured.rows if measured is not None else ():
            self._form_layout.addRow(f"{row.label}:", QLabel(row.format(self._units), self._form_widget))
        hint = QLabel("Double-click it in Feature History to edit it.", self._form_widget)
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#A3AEBD; font-style:italic;")
        self._form_layout.addRow("", hint)

    def _build_hole_fields(self, feat: HoleFeature) -> None:
        """A hole is edited in the feature panel: a read-only summary here."""
        sk = self._doc.get_feature(feat.sketch_id) if self._doc is not None else None
        count: int | None = None
        if isinstance(sk, SketchFeature):
            try:
                count = len(hole_centers(sk))
            except Exception:
                count = None
        # the count is of positions: the build cuts only the holes that touch the body (its status says how many)
        summary = QLabel(describe_hole(feat, None, self._units), self._form_widget)
        summary.setWordWrap(True)
        self._form_layout.addRow("Hole:", summary)
        where = sk.name if sk is not None else f"{feat.sketch_id} (missing)"
        if count is not None:
            where += f": {count} position" + ("" if count == 1 else "s")
        self._form_layout.addRow("Positions:", QLabel(where, self._form_widget))
        self._form_layout.addRow("Preset:", QLabel(self._hole_preset_text(feat), self._form_widget))
        self._form_layout.addRow("Diameter:", QLabel(self._units.format_length(feat.diameter.mm), self._form_widget))
        if feat.extent == ExtrudeExtent.THROUGH_ALL:
            depth = "Through All"
        else:
            depth = self._units.format_length(feat.depth.mm) + (" + drill point" if feat.drill_point else "")
        self._form_layout.addRow("Depth:", QLabel(depth, self._form_widget))
        if feat.hole_type == HoleType.COUNTERBORE and feat.cbore_diameter is not None and feat.cbore_depth is not None:
            fmt = self._units.format_length
            text = f"{fmt(feat.cbore_diameter.mm)} x {fmt(feat.cbore_depth.mm)} deep"
            self._form_layout.addRow("Counterbore:", QLabel(text, self._form_widget))
        if feat.hole_type == HoleType.COUNTERSINK and feat.csk_diameter is not None:
            text = f"{self._units.format_length(feat.csk_diameter.mm)} at {feat.csk_angle.degrees:g} deg"
            self._form_layout.addRow("Countersink:", QLabel(text, self._form_widget))
        hint = QLabel("Double-click the hole in Feature History to edit it.", self._form_widget)
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#A3AEBD; font-style:italic;")
        self._form_layout.addRow("", hint)

    @staticmethod
    def _hole_preset_text(feat: HoleFeature) -> str:
        """"M3 clearance (normal)" while the dimensions are that preset's, "custom (was M3 clearance (normal))" once
        they differ, "custom" when the hole has no preset."""
        if not (feat.size and feat.fit):
            return "custom"
        try:
            label = size_label(feat.size, feat.fit)
        except KeyError:
            label = f"{feat.size} {FITS.get(feat.fit, feat.fit).lower()}"
        try:
            matches = preset_matches(feat)
        except Exception:
            matches = False
        return label if matches else f"custom (was {label})"

    def _build_boolean_fields(self, feat: BooleanFeature) -> None:
        cmb_op = QComboBox(self._form_widget)
        for op in BooleanOp:
            cmb_op.addItem(op.value, op.value)
        cmb_op.setCurrentIndex(cmb_op.findData(feat.op.value))
        self._form_layout.addRow("How:", cmb_op)
        self._form_layout.addRow("Target:", QLabel(feat.target_body, self._form_widget))
        self._form_layout.addRow("Tool:", QLabel(feat.tool_body, self._form_widget))
        self._apply_callbacks.append(lambda: setattr(feat, "op", BooleanOp(cmb_op.currentData())))

    def show_face_info(self, info: FaceInfo, units: DocumentUnits) -> None:
        self._units = units
        self._last_face_info = info
        self._last_edge_info = None
        self._show_cards()
        self.chosen_changed.emit()
        self._selected_edge_id = None
        self._edge_action_box.setVisible(False)
        self._sel_placeholder.setVisible(False)
        self._clear_form(self._sel_form)

        area_disp = info.area_mm2 * units.area_scale()
        cx, cy, cz = (units.to_display(c) for c in info.centroid_mm)
        suf = units.display_unit.value

        self._sel_form.addRow("Selection:", QLabel(self.words_for("face", info.face_index) or FACE_WORDS.get(info.surface_type, "Curved face"), self._sel_group))
        self._sel_form.addRow("Area:", QLabel(f"{area_disp:.3f} {units.area_suffix().replace('^2', '²')}", self._sel_group))
        if info.radius_mm is not None:
            self._sel_form.addRow("Radius:", QLabel(units.format_length(info.radius_mm), self._sel_group))
        if info.normal is not None and info.radius_mm is None:
            self._sel_form.addRow("Faces:", QLabel(_direction_words(info.normal), self._sel_group))
        self._sel_form.addRow("Middle:", QLabel(f"({cx:.2f}, {cy:.2f}, {cz:.2f}) {suf}", self._sel_group))

    def show_edge_info(self, info: EdgeInfo, units: DocumentUnits) -> None:
        self._units = units
        self._last_edge_info = info
        self._last_face_info = None
        self._show_cards()
        self.chosen_changed.emit()
        self._selected_edge_id = info.edge_index
        self._sel_placeholder.setVisible(False)
        self._clear_form(self._sel_form)

        suf = units.display_unit.value
        sx, sy, sz = (units.to_display(c) for c in info.start_mm)
        ex, ey, ez = (units.to_display(c) for c in info.end_mm)

        self._sel_form.addRow("Selection:", QLabel(self.words_for("edge", info.edge_index) or EDGE_WORDS.get(info.curve_type, "Curved edge"), self._sel_group))
        self._sel_form.addRow("Length:", QLabel(units.format_length(info.length_mm), self._sel_group))
        if info.radius_mm is not None:
            self._sel_form.addRow("Radius:", QLabel(units.format_length(info.radius_mm), self._sel_group))
        self._sel_form.addRow("Start:", QLabel(f"({sx:.2f}, {sy:.2f}, {sz:.2f}) {suf}", self._sel_group))
        self._sel_form.addRow("End:", QLabel(f"({ex:.2f}, {ey:.2f}, {ez:.2f}) {suf}", self._sel_group))

        self._edge_op_spin.setSuffix(f" {suf}")
        self._edge_action_box.setVisible(True)

    def clear_geometry_selection(self) -> None:
        self._last_face_info = None
        self._last_edge_info = None
        self._selected_edge_id = None
        self._edge_action_box.setVisible(False)
        self._clear_form(self._sel_form)
        self._sel_placeholder.setVisible(True)
        self._show_cards()
        self.chosen_changed.emit()

    def _on_apply_clicked(self) -> None:
        if not self.isEnabled():  # locked while a sketch / the feature panel is open
            return
        for cb in self._apply_callbacks:
            cb()
        self.feature_modified.emit()

    def _on_add_fillet(self) -> None:
        if self._selected_edge_id is not None:
            val_mm = Length.from_value(self._edge_op_spin.value(), self._units.display_unit).mm
            self.add_fillet_on_edge_requested.emit(self._selected_edge_id, val_mm)

    def _on_add_chamfer(self) -> None:
        if self._selected_edge_id is not None:
            val_mm = Length.from_value(self._edge_op_spin.value(), self._units.display_unit).mm
            self.add_chamfer_on_edge_requested.emit(self._selected_edge_id, val_mm)

    @staticmethod
    def _clear_form(layout: QFormLayout) -> None:
        while layout.rowCount() > 0:
            layout.removeRow(0)

"""Which printer: a list to choose from by name, and its size, nozzle and limits."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox, QPushButton,
    QSpinBox, QVBoxLayout, QWidget,
)

from cad_core.units import MM_PER_INCH, Unit
from print_export.printers import CATALOG, MAKERS, Setup, by_key, suggested_hole_mm, suggested_wall_mm
from sketch_ingest.size_text import short_size
from ui_desktop.length_box import LengthBox
from ui_desktop.printer_store import CUSTOM, CUSTOM_NAME, RANGES, PrinterStore
from ui_desktop.theme import dim

_SAME = 1e-6


class PrinterBox(QWidget):
    changed = Signal()  # another printer, size or limit

    def __init__(self, store: PrinterStore, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.store = store
        self._unit = Unit.MM
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Printer:", self))
        self.cmb_printer = QComboBox(self)
        self.cmb_printer.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_printer.setMinimumContentsLength(14)
        self.cmb_printer.setMaxVisibleItems(18)
        self.cmb_printer.setToolTip("The printer the part is checked for. Its size, nozzle and limits are filled in")
        row.addWidget(self.cmb_printer, 1)
        outer.addLayout(row)
        self.lbl_size = QLabel(self)
        self.lbl_size.setWordWrap(True)
        dim(self.lbl_size)
        outer.addWidget(self.lbl_size)
        self.btn_details = QPushButton(self)
        self.btn_details.setCheckable(True)
        self.btn_details.setToolTip("Another size, nozzle or limits, and your own printers")
        self.btn_details.toggled.connect(self._show_details)
        outer.addWidget(self.btn_details)

        self.group = QGroupBox("Your printer", self)
        form = self._form = QFormLayout(self.group)
        self.lbl_source = QLabel(self.group)
        self.lbl_source.setWordWrap(True)
        self.lbl_source.setOpenExternalLinks(True)
        dim(self.lbl_source)
        form.addRow(self.lbl_source)
        self.cmb_shape = QComboBox(self.group)
        self.cmb_shape.addItems(["Rectangular", "Round"])
        form.addRow("Bed:", self.cmb_shape)
        self.box_bed = [self._length_box(name) for name in ("x_mm", "y_mm", "z_mm")]
        self._lbl_width = QLabel(self.group)
        form.addRow(self._lbl_width, self.box_bed[0])
        form.addRow("Depth (Y):", self.box_bed[1])
        form.addRow("Height (Z):", self.box_bed[2])
        self.box_nozzle = QDoubleSpinBox(self.group)  # nozzles are sold in mm everywhere
        self.box_nozzle.setRange(*RANGES["nozzle_mm"])
        self.box_nozzle.setDecimals(2)
        self.box_nozzle.setSingleStep(0.2)
        self.box_nozzle.setSuffix(" mm")
        self.box_nozzle.setKeyboardTracking(False)
        self.box_nozzle.setToolTip("Fills in the thinnest wall and the smallest hole for this nozzle. What you typed there stays")
        form.addRow("Nozzle:", self.box_nozzle)
        self.box_wall = self._length_box("wall_mm")
        form.addRow("Thinnest wall:", self.box_wall)
        self.box_hole = self._length_box("hole_mm")
        form.addRow("Smallest hole:", self.box_hole)
        self.box_angle = QSpinBox(self.group)
        self.box_angle.setRange(*(int(v) for v in RANGES["overhang_deg"]))
        self.box_angle.setSuffix("°")
        self.box_angle.setKeyboardTracking(False)
        self.box_angle.setToolTip("How far a face may lean out from upright before it counts as steep")
        form.addRow("Steepest overhang:", self.box_angle)
        self.lbl_suggested = QLabel(self.group)
        self.lbl_suggested.setWordWrap(True)
        dim(self.lbl_suggested)
        form.addRow(self.lbl_suggested)
        self.btn_suggested = QPushButton("Use Suggested Limits", self.group)
        self.btn_suggested.setToolTip("Wall, hole and overhang as suggested for this nozzle. The size of the printer stays")
        self.btn_suggested.clicked.connect(self._use_suggested)
        form.addRow(self.btn_suggested)
        self.chk_default = QCheckBox("My default printer", self.group)
        self.chk_default.setToolTip("The program starts with it. Without a default it starts with the printer used last")
        self.chk_default.clicked.connect(self._set_default)
        form.addRow(self.chk_default)
        self.btn_add = QPushButton("Add to My Printers...", self.group)
        self.btn_add.setToolTip("Keeps this size, nozzle and limits under a name of your own")
        self.btn_add.clicked.connect(self._add)
        form.addRow(self.btn_add)
        self._mine = QWidget(self.group)
        buttons = QHBoxLayout(self._mine)
        buttons.setContentsMargins(0, 0, 0, 0)
        self.btn_rename = QPushButton("Rename...", self._mine)
        self.btn_rename.clicked.connect(self._rename)
        self.btn_delete = QPushButton("Delete...", self._mine)
        self.btn_delete.clicked.connect(self._delete)
        buttons.addWidget(self.btn_rename)
        buttons.addWidget(self.btn_delete)
        form.addRow(self._mine)
        outer.addWidget(self.group)

        self._boxes = {
            "x_mm": self.box_bed[0], "y_mm": self.box_bed[1], "z_mm": self.box_bed[2], "nozzle_mm": self.box_nozzle, "wall_mm": self.box_wall,
            "hole_mm": self.box_hole, "overhang_deg": self.box_angle,
        }
        for name, box in self._boxes.items():
            box.valueChanged.connect(lambda value, name=name: self._typed(name, float(value)))
        self.cmb_shape.activated.connect(lambda i: self._typed("is_round", bool(i)))
        self.cmb_printer.activated.connect(self._chosen)
        for widget in (self.cmb_printer, self.cmb_shape, *self._boxes.values()):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            widget.installEventFilter(self)
        self._show_details(False)
        self._show()

    def _length_box(self, name: str) -> LengthBox:
        box = LengthBox(lambda _unit: "", self.group)
        box.setRange(*RANGES[name])
        return box

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt API)
        """The wheel scrolls the panel: a printer or size under the mouse changed on the way."""
        if event.type() == QEvent.Type.Wheel and (isinstance(obj, QComboBox) or not obj.hasFocus()):  # type: ignore[attr-defined]
            event.ignore()
            return True
        return super().eventFilter(obj, event)

    # -- showing it -------------------------------------------------------------------------------------------------

    def set_unit(self, unit: Unit) -> None:
        self.finish_typing()
        self._unit = unit
        self._show()

    def finish_typing(self) -> None:
        """A number that is still being typed counts."""
        for box in self._boxes.values():
            if box.hasFocus() or box.lineEdit().hasFocus() or box.lineEdit().text() != box.prefix() + box.textFromValue(box.value()) + box.suffix():
                box.interpretText()

    def _length(self, mm: float) -> str:
        return short_size(mm, self._unit.value)

    def _show_details(self, on: bool) -> None:
        with QSignalBlocker(self.btn_details):
            self.btn_details.setChecked(on)
        self.btn_details.setText("Hide Size, Nozzle and Limits" if on else "Size, Nozzle and Limits...")
        self.group.setVisible(on)

    def _fill_list(self) -> None:
        combo, store = self.cmb_printer, self.store
        with QSignalBlocker(combo):
            combo.clear()

            def title(text: str) -> None:
                combo.addItem(text)
                model = combo.model()
                assert isinstance(model, QStandardItemModel)
                item = model.item(combo.count() - 1)
                item.setEnabled(False)
                font = item.font()
                font.setBold(True)
                item.setFont(font)

            def entry(name: str, key: str) -> None:
                combo.addItem(name + (" (default)" if key == store.default else ""), key)

            entry(CUSTOM_NAME, CUSTOM)
            if store.mine():
                title("My printers")
                for key in store.mine():
                    entry(store.setup(key).name, key)
            for maker in MAKERS:
                title(maker)
                for p in CATALOG:
                    if p.maker == maker:
                        entry(p.name, p.key)
            combo.setCurrentIndex(combo.findData(store.chosen))

    def _show(self) -> None:
        store, setup, unit = self.store, self.store.setup(), self._unit
        self._fill_list()
        for name, box in self._boxes.items():
            with QSignalBlocker(box):
                if isinstance(box, LengthBox):
                    box.set_unit(unit)
                value = getattr(setup, name)
                box.setValue(round(value) if box is self.box_angle else value)
        for box in (self.box_wall, self.box_hole):
            box.setSingleStep(0.1 if unit == Unit.MM else 0.005 * MM_PER_INCH)
        with QSignalBlocker(self.cmb_shape):
            self.cmb_shape.setCurrentIndex(int(setup.is_round))
        self._lbl_width.setText("Width across:" if setup.is_round else "Width (X):")
        self._form.setRowVisible(self.box_bed[1], not setup.is_round)
        for widget in (self.cmb_shape, *self.box_bed):
            widget.setEnabled(not store.is_listed)
        x, y, z = (self._length(v) for v in (setup.x_mm, setup.y_mm, setup.z_mm))
        room = f"Round bed {x} wide, {z} in height" if setup.is_round else f"{x} x {y} x {z}"
        printer = by_key(store.chosen)
        note = f". {printer.note}" if printer is not None and printer.note else ""
        self.lbl_size.setText(f"{room}, nozzle {setup.nozzle_mm:g} mm{note}")
        if printer is not None:
            self.lbl_source.setText(
                f'Size as given by <a href="{printer.source.replace(chr(39), "%27")}">{printer.maker}</a>. For another size, add it to your printers.'
            )
        self._form.setRowVisible(self.lbl_source, printer is not None)
        wall, hole = suggested_wall_mm(setup.nozzle_mm), suggested_hole_mm(setup.nozzle_mm)
        self.lbl_suggested.setText(
            f"Suggested for a {setup.nozzle_mm:g} mm nozzle: walls from {self._length(wall)}, holes from {self._length(hole)}. A rule of thumb, not measured."
        )
        same = abs(setup.wall_mm - wall) < _SAME and abs(setup.hole_mm - hole) < _SAME and setup.overhang_deg == Setup().overhang_deg
        self.btn_suggested.setEnabled(not same)
        self.chk_default.setChecked(store.default == store.chosen)
        self._form.setRowVisible(self._mine, store.is_mine)

    # -- changing it ------------------------------------------------------------------------------------------------

    def _done(self) -> None:
        self._show()
        self.changed.emit()

    def choose(self, key: str) -> None:
        self.store.choose(key)
        self._done()

    def _chosen(self, index: int) -> None:
        key = self.cmb_printer.itemData(index)
        if key is None:
            self._show()  # the name of a maker is no printer
            return
        if key == CUSTOM:
            self._show_details(True)  # there the size is typed
        if key != self.store.chosen:
            self.choose(key)

    def _typed(self, name: str, value: float | bool) -> None:
        values: dict[str, float | bool] = {name: value}
        if name == "nozzle_mm":
            now = self.store.setup()
            for limit, suggested in (("wall_mm", suggested_wall_mm), ("hole_mm", suggested_hole_mm)):
                if abs(getattr(now, limit) - suggested(now.nozzle_mm)) < _SAME:  # one that was typed stays
                    values[limit] = suggested(value)
        self.store.change(**values)
        self._done()

    def _use_suggested(self) -> None:
        setup = self.store.setup()
        self.store.change(
            wall_mm=suggested_wall_mm(setup.nozzle_mm), hole_mm=suggested_hole_mm(setup.nozzle_mm), overhang_deg=Setup().overhang_deg
        )
        self._done()

    def _set_default(self, on: bool) -> None:
        self.store.set_default(on)
        self._show()

    def _ask_name(self, title: str, name: str, besides: str = "") -> str:
        """A name that can be used, or nothing."""
        text = "Name of the printer:"
        while True:
            name, ok = QInputDialog.getText(self, title, text, QLineEdit.EchoMode.Normal, name)
            if not ok:
                return ""
            problem = self.store.name_problem(name, besides)
            if not problem:
                return name
            text = f"{problem}\nName of the printer:"

    def _do(self, change: Callable[[], object]) -> None:
        change()
        self._done()

    def _add(self) -> None:
        name = self._ask_name("Add to My Printers", "My " + self.store.setup().name if self.store.is_listed else "")
        if name:
            self._do(lambda: self.store.add(name))

    def _rename(self) -> None:
        name = self._ask_name("Rename Printer", self.store.setup().name, self.store.chosen)
        if name:
            self._do(lambda: self.store.rename(name))

    def _delete(self) -> None:
        name = self.store.setup().name
        if QMessageBox.question(self, "Delete Printer", f"Delete the printer \"{name}\"?") == QMessageBox.StandardButton.Yes:
            self._do(self.store.delete)

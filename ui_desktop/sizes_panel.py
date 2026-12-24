"""The Sizes panel: every length of the part in one table, each of which can be changed there."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from cad_core.modeling.sizes import SizeRef, SizeRow
from sketch_ingest.size_text import size_text

COL_WHERE, COL_SIZE, COL_VALUE = range(3)
_RED, _AMBER, _GREY = "#EF5350", "#FFB74D", "#9AA5B1"


class SizesPanel(QWidget):
    """Shows the sizes it is given and says what was typed; the window tries the change and answers with ``show_message``."""

    size_typed = Signal(object, str)  # SizeRef, the text

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        box = QVBoxLayout(self)
        box.setContentsMargins(6, 6, 6, 6)
        self.lbl_hint = QLabel(self)
        self.lbl_hint.setWordWrap(True)
        self.lbl_hint.setStyleSheet(f"color:{_GREY};")
        box.addWidget(self.lbl_hint)
        self.table = QTableWidget(0, 3, self)
        self.table.setHorizontalHeaderLabels(["Feature", "Size", "Value"])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)  # long names wrap
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(COL_WHERE, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(COL_SIZE, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(COL_VALUE, QHeaderView.ResizeMode.ResizeToContents)
        box.addWidget(self.table, 1)
        self.lbl_message = QLabel(self)
        self.lbl_message.setWordWrap(True)
        self.lbl_message.hide()
        box.addWidget(self.lbl_message)
        self._rows: list[SizeRow] = []
        self._unit = "mm"
        self.table.itemChanged.connect(self._on_item_changed)
        self.set_sizes([], "mm")

    def set_sizes(self, rows: Sequence[SizeRow], unit: str) -> None:
        """Show ``rows`` with their values in ``unit``; the selected row stays selected if it is still there."""
        selected = self.selected_ref()
        self._rows, self._unit = list(rows), unit
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(self._rows))
            for i, row in enumerate(self._rows):
                texts = {COL_WHERE: row.where, COL_SIZE: row.label, COL_VALUE: size_text(row.mm, unit)}
                for col, text in texts.items():
                    # the items stay: this runs while one of them is still being edited
                    item = self.table.item(i, col) or QTableWidgetItem()
                    item.setText(text)
                    item.setForeground(QColor(_GREY) if row.suppressed else QBrush())
                    item.setToolTip("Double-click to change this size" if col == COL_VALUE else text)
                    if col != COL_VALUE:
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    if row.suppressed:
                        item.setToolTip("This feature is suppressed")
                    if item.tableWidget() is None:
                        self.table.setItem(i, col, item)
                if row.ref == selected:
                    self.table.setCurrentCell(i, COL_VALUE)
        finally:
            self.table.blockSignals(False)
        self.lbl_hint.setText(
            "Double-click a value to change it. The part changes only if everything still works." if self._rows
            else "The part has no sizes yet. Dimensions of sketches and sizes of features show up here."
        )

    def selected_ref(self) -> SizeRef | None:
        i = self.table.currentRow()
        return self._rows[i].ref if 0 <= i < len(self._rows) else None

    def row_of(self, ref: SizeRef) -> int:
        return next((i for i, row in enumerate(self._rows) if row.ref == ref), -1)

    def show_message(self, text: str, *, error: bool = False) -> None:
        self.lbl_message.setText(text)
        self.lbl_message.setStyleSheet(f"color:{_RED if error else _AMBER};" + (" font-weight:600;" if error else ""))
        self.lbl_message.setVisible(bool(text))

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != COL_VALUE or not 0 <= item.row() < len(self._rows):
            return
        row = self._rows[item.row()]
        if item.text().strip() != size_text(row.mm, self._unit):  # a box that was only opened changes nothing
            self.size_typed.emit(row.ref, item.text())

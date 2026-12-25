"""The Sizes panel: the named sizes and every length of the part in one table, each of which can be changed there."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from cad_core.modeling.document import PartDocument
from cad_core.modeling.sizes import SizeRef, list_sizes, name_values
from sketch_ingest.size_text import size_text
from ui_desktop.window_layout import WholeLabel

COL_SIZE, COL_VALUE, COL_FORMULA = range(3)
WAS = "was "
_RED, _AMBER, _GREY, _BLUE = "#F0706A", "#F2B457", "#A3AEBD", "#64B5F6"


@dataclass(frozen=True, slots=True)
class PanelRow:
    """``key``: a name, or which length of the part."""

    key: str | SizeRef
    title: str
    value: str
    formula: str = ""
    linked: bool = False
    was: str = ""
    suppressed: bool = False

    @property
    def is_name(self) -> bool:
        return isinstance(self.key, str)

    def texts(self) -> tuple[str, str, str]:
        return self.title, self.value, self.formula or (WAS + self.was if self.was else "")


def panel_rows(doc: PartDocument) -> list[PanelRow]:
    """The names first, then every length in the order of the Feature History."""
    unit, links = doc.units.display_unit.value, doc.size_links
    values = name_values(doc)
    rows = [PanelRow(n, n, size_text(values[n], unit), f.text if f.names else "", bool(f.names)) for n, f in links.names.items()]
    for row in list_sizes(doc):
        link, was = links.links.get(row.ref), links.dropped.get(row.ref)
        rows.append(PanelRow(
            row.ref, f"{row.label}\n{row.where}", size_text(row.mm, unit), link.formula.text if link else "", link is not None,
            was.text if was else "", row.suppressed,
        ))
    return rows


class _Table(QTableWidget):
    """Typing starts to edit the current cell, also for letters that are shortcuts of the window (H opens the Hole panel)."""

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride:
            item = self.currentItem()
            plain = event.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier)
            if plain and event.text().strip() and event.text().isprintable() and item and item.flags() & Qt.ItemFlag.ItemIsEditable:
                event.accept()
                return True
        return super().event(event)


class SizesPanel(QWidget):
    """Shows the sizes of a part and says what was typed or asked for; the window tries it and answers with ``show_message``."""

    value_typed = Signal(object, str)  # the key of the row, the text
    renamed = Signal(str, str)  # old name, new name
    name_requested = Signal(object)  # SizeRef
    delete_requested = Signal(str)  # name
    unlink_requested = Signal(object)  # the key of the row
    relink_requested = Signal(object)  # SizeRef

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        box = QVBoxLayout(self)
        box.setContentsMargins(6, 6, 6, 6)
        self.lbl_hint = WholeLabel(self)
        self.lbl_hint.setStyleSheet(f"color:{_GREY};")
        box.addWidget(self.lbl_hint)
        self.table = _Table(0, 3, self)
        self.table.setHorizontalHeaderLabels(["Size", "Value", "Formula"])
        self.table.setMinimumHeight(80)  # it scrolls
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)  # long names wrap
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(COL_SIZE, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(COL_VALUE, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(COL_FORMULA, QHeaderView.ResizeMode.Stretch)
        box.addWidget(self.table, 1)
        self.lbl_message = QLabel(self)
        self.lbl_message.setWordWrap(True)
        self.lbl_message.hide()
        box.addWidget(self.lbl_message)
        self.btn_name = QPushButton("Name This Size...", self)
        self.btn_name.setToolTip("Give the selected size a name, to use it in the formulas of other sizes")
        self.btn_plain = QPushButton("Use a Plain Number", self)
        self.btn_plain.setToolTip("The selected size keeps its value and no longer follows a formula")
        self.btn_again = QPushButton("Follow the Formula Again", self)
        self.btn_delete = QPushButton("Delete Name", self)
        buttons = QHBoxLayout()
        for button in (self.btn_name, self.btn_plain, self.btn_again, self.btn_delete):
            buttons.addWidget(button)
        box.addLayout(buttons)
        self._rows: list[PanelRow] = []
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.btn_name.clicked.connect(lambda: self._ask(self.name_requested))
        self.btn_plain.clicked.connect(lambda: self._ask(self.unlink_requested))
        self.btn_again.clicked.connect(lambda: self._ask(self.relink_requested))
        self.btn_delete.clicked.connect(lambda: self._ask(self.delete_requested))
        self.set_rows([])

    def set_rows(self, rows: Sequence[PanelRow]) -> None:
        """Show ``rows``; the selected one stays selected if it is still there."""
        selected, column = self.selected_key(), max(self.table.currentColumn(), 0)
        self._rows = list(rows)
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(self._rows))
            for i, row in enumerate(self._rows):
                for col, text in enumerate(row.texts()):
                    # the items stay: this runs while one of them is still being edited
                    item = self.table.item(i, col) or QTableWidgetItem()
                    item.setText(text)
                    was = col == COL_FORMULA and bool(row.was)
                    colour = _GREY if row.suppressed else _AMBER if was else _BLUE if row.is_name and col == COL_SIZE else ""
                    item.setForeground(QColor(colour) if colour else QBrush())
                    item.setToolTip(self._tip(row, col))
                    editable = col != COL_SIZE or row.is_name
                    flags = item.flags() | Qt.ItemFlag.ItemIsEditable
                    item.setFlags(flags if editable else flags & ~Qt.ItemFlag.ItemIsEditable)
                    if item.tableWidget() is None:
                        self.table.setItem(i, col, item)
            i = self.row_of(selected) if selected is not None else -1
            if i >= 0:
                self.table.setCurrentCell(i, column)
            else:
                self.table.setCurrentCell(-1, -1)
        finally:
            self.table.blockSignals(False)
        self.lbl_hint.setText(
            "Double-click a value to change it. A formula can use names: wall * 2 + 1 mm. The part changes only if everything still works."
            if self._rows else "The part has no sizes yet. Dimensions of sketches and sizes of features show up here."
        )
        self._update_buttons()

    @staticmethod
    def _tip(row: PanelRow, col: int) -> str:
        if row.suppressed:
            return "This feature is suppressed"
        if col == COL_SIZE:
            return "A named size. Double-click to rename it" if row.is_name else row.title
        if col == COL_VALUE:
            return "Double-click to type a number or a formula"
        if row.was:
            return f"It followed {row.was} until a number was typed for it"
        return "Double-click to type a formula, such as wall * 2 + 1 mm"

    def selected_row(self) -> PanelRow | None:
        i = self.table.currentRow()
        return self._rows[i] if 0 <= i < len(self._rows) else None

    def selected_key(self) -> str | SizeRef | None:
        row = self.selected_row()
        return row.key if row is not None else None

    def row_of(self, key: str | SizeRef) -> int:
        return next((i for i, row in enumerate(self._rows) if row.key == key), -1)

    def show_message(self, text: str, *, error: bool = False) -> None:
        self.lbl_message.setText(text)
        self.lbl_message.setStyleSheet(f"color:{_RED if error else _AMBER};" + (" font-weight:600;" if error else ""))
        self.lbl_message.setVisible(bool(text))

    def _update_buttons(self) -> None:
        row = self.selected_row()
        is_size = row is not None and not row.is_name
        self.btn_name.setVisible(row is None or is_size)
        self.btn_name.setEnabled(is_size)
        self.btn_plain.setVisible(is_size and row.linked)  # type: ignore[union-attr]
        self.btn_again.setVisible(is_size and bool(row.was))  # type: ignore[union-attr]
        self.btn_delete.setVisible(row is not None and row.is_name)

    def _ask(self, signal) -> None:
        key = self.selected_key()
        if key is not None:
            signal.emit(key)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if not 0 <= item.row() < len(self._rows):
            return
        row, text = self._rows[item.row()], item.text().strip()
        if text == row.texts()[item.column()]:
            item.setText(row.texts()[item.column()])
            return  # a box that was only opened changes nothing
        if item.column() == COL_SIZE:
            self.renamed.emit(str(row.key), text)
        elif item.column() == COL_FORMULA and not text:
            self.unlink_requested.emit(row.key)
        else:
            self.value_typed.emit(row.key, text.removeprefix(WAS) if row.was else text)

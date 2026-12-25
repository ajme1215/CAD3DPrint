"""The AI helper's line at the top of the window, and the card that says what was understood and asks for what is missing.

Only the look and the typing. What is done with it is in ``ui_desktop/helper_mode.py``.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLineEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget

from assistant.edges import EdgeOrder
from assistant.order import TYPED, Order, Question
from ui_desktop.theme import DIM, GOOD, LINE, WARN, main_button
from ui_desktop.window_layout import WholeLabel

EXAMPLE = "Type what you want, for example: add a 5 mm hole in each corner"


class HelperLine(QWidget):
    """Always there. ``sent``: Enter or the button; ``cancelled``: the button while the helper thinks, or Esc."""

    sent = Signal(str)
    cancelled = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(4, 1, 4, 1)
        self.edit = _Line(self)
        self.edit.setPlaceholderText(EXAMPLE)
        self.edit.setMaxLength(400)
        self.edit.setClearButtonEnabled(True)
        self.edit.setToolTip("<b>AI helper</b><br>Makes holes, and rounds or slants edges, from a sentence. You see what it understood and a preview first. It runs on this computer only.")
        self.edit.returnPressed.connect(self._send)
        self.edit.escaped.connect(self.cancelled)
        self.button = QPushButton("Go", self)
        self.button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.button.setStyleSheet("padding: 1px 12px;")  # low: the view needs the room in a small window
        self.button.clicked.connect(lambda: self.cancelled.emit() if self.busy else self._send())
        row.addWidget(self.edit, 1)
        row.addWidget(self.button)
        self.busy = False
        self.setMinimumWidth(200)

    def _send(self) -> None:
        if not self.busy:
            self.sent.emit(self.edit.text())

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.edit.setReadOnly(busy)
        self.button.setText("Cancel" if busy else "Go")


class _Line(QLineEdit):
    escaped = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt API)
        if event.key() == Qt.Key.Key_Escape:
            self.escaped.emit()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and event.isAutoRepeat():
            return  # a key that is held down is one Enter
        super().keyPressEvent(event)


class _Rows(QScrollArea):
    """As high as what is on the card now. (Qt's own one remembers the height of the card before while it is hidden.)"""

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return self.widget().sizeHint() if self.widget() is not None else super().sizeHint()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        inside = self.widget().minimumSizeHint().width() if self.widget() is not None else 0
        return QSize(inside + self.verticalScrollBar().sizeHint().width(), 60)


class HelperCard(QWidget):
    """``chosen``: (question, which of its choices); ``typed``: {field: text} of all boxes, when Enter or the button is pressed."""

    chosen = Signal(object, int)
    typed = Signal(object)  # (a dict would arrive sorted by name; the size has to be read first)
    closed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 2, 8, 6)
        self.rows = QWidget(self)
        self.rows_box = QVBoxLayout(self.rows)
        self.rows_box.setContentsMargins(0, 0, 0, 0)
        self.rows_box.setSpacing(6)
        area = _Rows()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(self.rows)
        box.addWidget(area, 1)
        foot = QHBoxLayout()
        self.btn_go = main_button(QPushButton("Next", self))
        self.btn_go.clicked.connect(self._read_boxes)
        self.btn_close = QPushButton("Cancel", self)
        self.btn_close.clicked.connect(self.closed)
        foot.addStretch(1)
        foot.addWidget(self.btn_go)
        foot.addWidget(self.btn_close)
        box.addLayout(foot)
        self.boxes: dict[str, QLineEdit] = {}
        self.buttons: dict[str, list[QPushButton]] = {}
        self.said: list[str] = []  # everything on the card, for tests and for the status bar

    # -- what it shows ------------------------------------------------------------------------------------------------------------------

    def show_refusal(self, sentence: str, reason: str) -> None:
        self._clear()
        self._sentence(sentence)
        self._text(reason, WARN)
        self._finish("Close")

    def show_order(self, order: Order | EdgeOrder, questions: Sequence[Question], *, where: str = "", notes: Sequence[str] = (), wrong: dict[str, tuple[str, str]] | None = None) -> None:
        """``where``: the place in words, when it is known. ``wrong``: {field: (what was typed, what is wrong with it)}."""
        kept, wrong = {f: b.text() for f, b in self.boxes.items()}, wrong or {}
        self._clear()
        self._sentence(order.sentence)
        taken: dict[str, list[str]] = {}
        for m in order.marks:
            taken.setdefault(m.meaning, []).append(order.sentence[m.start : m.end])
        for meaning, words in taken.items():
            self._text(f'"{" ".join(words)}" = {meaning}', GOOD)
        if where:
            self._text(f"Where: {where}", GOOD)
        for note in notes:
            self._text(note, DIM)
        for q in questions:
            self._question(q, *wrong.get(q.key, (kept.get(q.key, ""), "")))
        self._finish("Cancel")

    def focus_first(self) -> None:
        """Into the first box that is still empty."""
        boxes = list(self.boxes.values())
        for box in [b for b in boxes if not b.text()] or boxes[:1]:
            box.setFocus()
            box.selectAll()
            return

    # -- its parts ----------------------------------------------------------------------------------------------------------------------

    def _clear(self) -> None:
        self.boxes, self.buttons, self.said = {}, {}, []
        while (item := self.rows_box.takeAt(0)) is not None:
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()

    def _finish(self, close: str) -> None:
        self.rows_box.addStretch(1)
        self.btn_close.setText(close)
        self.btn_go.setVisible(bool(self.boxes))
        self.rows.setMinimumHeight(0)
        self.rows_box.activate()  # its new height counts at once
        self.rows.parentWidget().parentWidget().updateGeometry()

    def _text(self, text: str, color: str = "", bold: bool = False) -> None:
        label = WholeLabel(self.rows)
        label.setTextFormat(Qt.TextFormat.PlainText)  # what was typed is never read as markup
        label.setStyleSheet(f"{f'color:{color};' if color else ''}{'font-weight:600;' if bold else ''}")
        label.setText(text)
        self.rows_box.addWidget(label)
        self.said.append(text)

    def _sentence(self, sentence: str) -> None:
        self._text(f"You typed: {sentence}", bold=True)

    def _question(self, q: Question, typed: str, problem: str) -> None:
        line = QFrame(self.rows)
        line.setFixedHeight(1)
        line.setStyleSheet(f"background:{LINE};")
        self.rows_box.addWidget(line)
        self._text(q.text, WARN if q.key in ("words", "face", "click", "edge") else "")
        if q.key in TYPED:
            box = QLineEdit(typed, self.rows)
            box.setPlaceholderText("for example 3" if q.key == "how_many" else "for example 5 mm")
            box.returnPressed.connect(self._read_boxes)
            self.rows_box.addWidget(box)
            self.boxes[q.key] = box
        if problem:
            self._text(problem, WARN)
        for i, choice in enumerate(q.choices):
            button = QPushButton(choice[:1].upper() + choice[1:], self.rows)
            button.setAutoDefault(False)
            button.clicked.connect(lambda _=False, i=i: self.chosen.emit(q, i))
            self.rows_box.addWidget(button)
            self.buttons.setdefault(q.key, []).append(button)
        self.said.extend(q.choices)

    def _read_boxes(self) -> None:
        self.typed.emit({field: box.text() for field, box in self.boxes.items()})

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt API)
        if event.key() == Qt.Key.Key_Escape:
            self.closed.emit()
            return
        super().keyPressEvent(event)

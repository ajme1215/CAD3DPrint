"""Sketch-mode discoverability widgets (Qt only; texts come from ``cad_core.sketch.commands``).

* ``command_icon``: small line-art icons painted in code (no image files in the repo).
* ``FlowLayout``: lays widgets out left to right and wraps to the next row -- the tool panel never hides
  tools behind a toolbar's overflow arrow.
* ``SketchRibbon``: the grouped tool panel (labeled sections Draw / Modify / Constrain / Dimension /
  Sketch; icon + text buttons; rarely used tools in dropdowns).
* ``CommandLine``: the prompt line under the viewport (AutoCAD-style), with a Shortcuts (F1) link.
* ``HoverTip``: the small label naming the geometry / constraint under the cursor.
* ``QuickTipsPanel``: the dismissible first-run tips.
"""

from __future__ import annotations

import html
import math

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetItem,
)

from cad_core.sketch.commands import SKETCH_COMMANDS
from ui_desktop.icons import DRAWINGS, draw
from ui_desktop.theme import ACCENT_HOVER, BACK, DEEP, DIM, LINE, main_button

_INK = QColor("#D7E3F0")
_ACCENT = QColor("#59C7FF")
_GLYPHS = {
    "coincident": "•", "horizontal": "H", "vertical": "V", "parallel": "//", "perpendicular": "⊥",
    "tangent": "tan", "equal": "=", "concentric": "◎", "midpoint": "mid", "fix": "fix", "symmetric": "sym",
}


def command_icon(key: str, size: int = 24) -> QIcon:
    """A line-art icon for a command key (constraints show their glyph), sharp on every screen scaling."""
    icon = QIcon()
    for pixels in (18, size, 27, 36, 48):
        icon.addPixmap(_command_pixmap(key, pixels))
    return icon


def _command_pixmap(key: str, size: int) -> QPixmap:
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size / 24.0
    pen = QPen(_INK, 1.7 * s)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    dot = QPen(_ACCENT, 3.2 * s)
    dot.setCapStyle(Qt.PenCapStyle.RoundCap)

    def pt(x: float, y: float) -> QPointF:
        return QPointF(x * s, y * s)

    def dots(*xy: tuple[float, float]) -> None:
        p.setPen(dot)
        for x, y in xy:
            p.drawPoint(pt(x, y))
        p.setPen(pen)

    if key in _GLYPHS:
        f = QFont("Segoe UI", max(6, int((11 if len(_GLYPHS[key]) <= 2 else 8) * s)))
        f.setBold(True)
        p.setFont(f)
        p.setPen(QPen(_ACCENT))
        p.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, _GLYPHS[key])
    elif key == "line":
        p.drawLine(pt(4, 19), pt(20, 5))
        dots((4, 19), (20, 5))
    elif key == "polyline":
        p.drawPolyline([pt(3, 18), pt(9, 7), pt(15, 15), pt(21, 5)])
        dots((3, 18), (9, 7), (15, 15), (21, 5))
    elif key in ("rectangle", "center_rectangle"):
        p.drawRect(QRectF(pt(4, 6), pt(20, 18)))
        dots((12, 12) if key == "center_rectangle" else (4, 18), (20, 6))
    elif key == "circle":
        p.drawEllipse(pt(12, 12), 8 * s, 8 * s)
        dots((12, 12))
    elif key == "arc":
        p.drawArc(QRectF(pt(4, 6), pt(20, 22)), 0, 180 * 16)
        dots((4, 14), (20, 14))
    elif key == "polygon":
        p.drawPolygon([pt(12 + 8 * math.cos(math.radians(90 + 60 * i)), 12 - 8 * math.sin(math.radians(90 + 60 * i))) for i in range(6)])
    elif key == "ellipse":
        p.drawEllipse(pt(12, 12), 9 * s, 5.5 * s)
    elif key == "spline":
        path = QPainterPath(pt(3, 17))
        path.cubicTo(pt(8, 2), pt(14, 22), pt(21, 7))
        p.drawPath(path)
    elif key == "slot":
        p.drawRoundedRect(QRectF(pt(3, 8), pt(21, 16)), 4 * s, 4 * s)
    elif key == "trim":
        p.drawLine(pt(4, 12), pt(20, 12))
        p.drawLine(pt(12, 4), pt(12, 20))
        p.setPen(QPen(QColor("#EF5350"), 2.2 * s))
        p.drawLine(pt(15, 9), pt(21, 15))
        p.drawLine(pt(15, 15), pt(21, 9))
    elif key == "extend":
        p.drawLine(pt(4, 12), pt(13, 12))
        p.drawLine(pt(20, 4), pt(20, 20))
        p.setPen(QPen(_ACCENT, 1.5 * s, Qt.PenStyle.DashLine))
        p.drawLine(pt(13, 12), pt(20, 12))
    elif key in ("fillet", "chamfer"):
        p.drawLine(pt(4, 20), pt(4, 11))
        p.drawLine(pt(13, 4), pt(20, 4))
        if key == "fillet":
            p.drawArc(QRectF(pt(4, 4), pt(22, 18)), 90 * 16, 90 * 16)
        else:
            p.drawLine(pt(4, 11), pt(13, 4))
    elif key == "offset":
        p.drawPolyline([pt(4, 20), pt(4, 8), pt(16, 8)])
        p.setPen(QPen(_ACCENT, 1.5 * s, Qt.PenStyle.DashLine))
        p.drawPolyline([pt(8, 20), pt(8, 12), pt(16, 12)])
    elif key == "mirror":
        p.setPen(QPen(_ACCENT, 1.3 * s, Qt.PenStyle.DashLine))
        p.drawLine(pt(12, 3), pt(12, 21))
        p.setPen(pen)
        p.drawPolyline([pt(9, 6), pt(4, 12), pt(9, 18)])
        p.drawPolyline([pt(15, 6), pt(20, 12), pt(15, 18)])
    elif key == "construction":
        p.setPen(QPen(QColor("#8C94A3"), 1.8 * s, Qt.PenStyle.DashLine))
        p.drawLine(pt(4, 19), pt(20, 5))
    elif key == "linear_pattern":
        for x in (4, 10, 16):
            p.drawRect(QRectF(pt(x, 9), pt(x + 4, 15)))
    elif key == "circular_pattern":
        for i in range(6):
            a = math.radians(60 * i)
            p.drawEllipse(pt(12 + 7 * math.cos(a), 12 + 7 * math.sin(a)), 1.8 * s, 1.8 * s)
    elif key == "dimension":
        p.drawLine(pt(4, 8), pt(4, 18))
        p.drawLine(pt(20, 8), pt(20, 18))
        p.setPen(QPen(_ACCENT, 1.5 * s))
        p.drawLine(pt(5, 13), pt(19, 13))
        p.drawPolyline([pt(8, 10), pt(5, 13), pt(8, 16)])
        p.drawPolyline([pt(16, 10), pt(19, 13), pt(16, 16)])
    elif key == "select":
        path = QPainterPath(pt(6, 3))
        for x, y in ((6, 19), (10, 15), (13, 21), (16, 20), (13, 14), (18, 14)):
            path.lineTo(pt(x, y))
        path.closeSubpath()
        p.drawPath(path)
    elif key == "look_at":
        p.drawRect(QRectF(pt(5, 5), pt(19, 19)))
        dots((12, 12))
    elif key == "grid_snap":
        for v in (6, 12, 18):
            p.drawLine(pt(v, 3), pt(v, 21))
            p.drawLine(pt(3, v), pt(21, v))
    elif key in ("undo", "redo"):
        p.drawArc(QRectF(pt(5, 6), pt(19, 20)), 0 if key == "redo" else 0, 180 * 16)
        x = 5 if key == "undo" else 19
        p.drawPolyline([pt(x - 3, 10), pt(x, 13), pt(x + 3, 10)])
    elif key == "delete":
        p.setPen(QPen(QColor("#EF5350"), 2.0 * s))
        p.drawLine(pt(6, 6), pt(18, 18))
        p.drawLine(pt(6, 18), pt(18, 6))
    elif key == "finish":
        p.setPen(QPen(QColor("#66CC73"), 2.4 * s))
        p.drawPolyline([pt(4, 13), pt(10, 19), pt(20, 5)])
    elif key == "cancel":
        p.setPen(QPen(QColor("#EF5350"), 2.0 * s))
        p.drawEllipse(pt(12, 12), 8 * s, 8 * s)
        p.drawLine(pt(7, 17), pt(17, 7))
    elif key == "extrude":  # Phase 3B: a profile pulled up into a box, with the depth arrow
        p.drawPolygon([pt(3, 19), pt(13, 19), pt(17, 15), pt(7, 15)])
        p.drawLine(pt(3, 19), pt(3, 11))
        p.drawLine(pt(13, 19), pt(13, 11))
        p.drawPolygon([pt(3, 11), pt(13, 11), pt(17, 7), pt(7, 7)])
        p.setPen(QPen(_ACCENT, 1.7 * s))
        p.drawLine(pt(20, 18), pt(20, 4))
        p.drawPolyline([pt(17.5, 7), pt(20, 4), pt(22.5, 7)])
    elif key == "revolve":
        p.setPen(QPen(_ACCENT, 1.3 * s, Qt.PenStyle.DashLine))
        p.drawLine(pt(12, 2), pt(12, 22))
        p.setPen(pen)
        p.drawRect(QRectF(pt(14, 7), pt(19, 17)))
        p.drawArc(QRectF(pt(4, 14), pt(20, 22)), 180 * 16, 180 * 16)
        p.drawPolyline([pt(4, 16), pt(4, 19), pt(7, 18)])
    elif key == "hole":  # Phase 3B run 2: a plate with a drilled (counterbored) hole, in section
        p.drawLine(pt(2, 7), pt(7, 7))
        p.drawLine(pt(17, 7), pt(22, 7))
        p.drawLine(pt(2, 20), pt(22, 20))
        p.drawLine(pt(2, 7), pt(2, 20))
        p.drawLine(pt(22, 7), pt(22, 20))
        p.setPen(QPen(_ACCENT, 1.7 * s))
        p.drawPolyline([pt(7, 7), pt(7, 11), pt(9.5, 11), pt(9.5, 20)])
        p.drawPolyline([pt(17, 7), pt(17, 11), pt(14.5, 11), pt(14.5, 20)])
        p.setPen(QPen(_ACCENT, 1.1 * s, Qt.PenStyle.DashLine))
        p.drawLine(pt(12, 3), pt(12, 22))
    elif key in ("solid_fillet", "solid_chamfer"):  # Phase 3B run 2: a block with a rounded / cut edge
        p.drawPolyline([pt(3, 21), pt(3, 9), pt(9, 3), pt(21, 3), pt(21, 15), pt(15, 21), pt(3, 21)])
        p.drawLine(pt(15, 21), pt(15, 9))
        p.drawLine(pt(3, 9), pt(11, 9))
        p.drawLine(pt(21, 3), pt(18, 6))
        p.setPen(QPen(_ACCENT, 2.0 * s))
        if key == "solid_fillet":
            path = QPainterPath(pt(11, 9))
            path.quadTo(pt(15, 9), pt(15, 13))
            p.drawPath(path)
        else:
            p.drawLine(pt(11, 9), pt(15, 13))
        p.drawLine(pt(15, 13), pt(15, 21))
        p.drawLine(pt(11, 9), pt(17, 3))
    elif key in DRAWINGS:
        draw(p, key, s)
    else:
        p.drawRect(QRectF(pt(5, 5), pt(19, 19)))
    p.end()
    return pix


class FlowLayout(QLayout):
    """Left-to-right layout that wraps onto more rows when it runs out of width (Qt's flow layout)."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 6) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._spacing = spacing
        self.setContentsMargins(4, 2, 4, 2)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802 (Qt API)
        self._items.append(item)

    def addWidget(self, w: QWidget) -> None:  # noqa: N802 (Qt API)
        self.addChildWidget(w)
        self.addItem(QWidgetItem(w))

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i: int) -> QLayoutItem | None:  # noqa: N802 (Qt API)
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i: int) -> QLayoutItem | None:  # noqa: N802 (Qt API)
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802 (Qt API)
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt API)
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 (Qt API)
        return self._layout(QRect(0, 0, width, 0), dry=True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 (Qt API)
        super().setGeometry(rect)
        self._layout(rect, dry=False)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802 (Qt API)
        size = QSize()
        for it in self._items:
            size = size.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def rows(self, width: int) -> int:
        """Number of rows the items need at ``width`` (for tests and sizing)."""
        return len({y for y in self._positions(QRect(0, 0, width, 0)).values()})

    def _positions(self, rect: QRect) -> dict[int, int]:
        m = self.contentsMargins()
        x, y, row_h = rect.x() + m.left(), rect.y() + m.top(), 0
        right = rect.right() - m.right()
        out: dict[int, int] = {}
        for i, it in enumerate(self._items):
            if it.widget() is not None and not it.widget().isVisibleTo(it.widget().parentWidget()):
                continue
            w = it.sizeHint().width()
            if x + w > right + 1 and row_h > 0:
                x, y, row_h = rect.x() + m.left(), y + row_h + self._spacing, 0
            out[i] = y
            x += w + self._spacing
            row_h = max(row_h, it.sizeHint().height())
        return out

    def _layout(self, rect: QRect, *, dry: bool) -> int:
        m = self.contentsMargins()
        x, y, row_h = rect.x() + m.left(), rect.y() + m.top(), 0
        right = rect.right() - m.right()
        for it in self._items:
            wdg = it.widget()
            if wdg is not None and not wdg.isVisibleTo(wdg.parentWidget()):
                continue
            hint = it.sizeHint()
            if x + hint.width() > right + 1 and row_h > 0:
                x, y, row_h = rect.x() + m.left(), y + row_h + self._spacing, 0
            if not dry:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._spacing
            row_h = max(row_h, hint.height())
        return y + row_h - rect.y() + m.bottom()


def flow_row(parent: QWidget) -> tuple[QWidget, FlowLayout]:
    """A row of buttons that goes on in the next line in a narrow window: (the row, the layout to add to)."""
    row = QWidget(parent)
    flow = FlowLayout(row)
    flow.setContentsMargins(0, 0, 0, 0)
    return row, flow


class RibbonGroup(QFrame):
    """One labeled section of the tool panel: a grid of icon + text buttons, title underneath."""

    def __init__(self, title: str, parent: QWidget | None = None, rows: int = 2) -> None:
        super().__init__(parent)
        self.setObjectName(f"ribbon_{title.lower()}")
        self.title = title
        self.setStyleSheet(
            f"RibbonGroup {{ border: 1px solid {LINE}; border-radius: 4px; }}"
            "QToolButton { padding: 2px 4px; }"
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 3, 4, 2)
        outer.setSpacing(1)
        self._grid = QGridLayout()
        self._grid.setHorizontalSpacing(2)
        self._grid.setVerticalSpacing(1)
        outer.addLayout(self._grid)
        lbl = QLabel(title, self)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet(f"color:{DIM}; font-size:8.5pt;")
        outer.addWidget(lbl)
        self.title_label = lbl
        self._with_text: list[QToolButton] = []
        self._rows = max(1, rows)
        self.buttons: dict[str, QToolButton] = {}
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def add_action(self, key: str, action: QAction, *, icon_only: bool = False) -> QToolButton:
        btn = QToolButton(self)
        btn.setDefaultAction(action)
        btn.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonIconOnly if icon_only else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        btn.setIconSize(QSize(18, 18))
        btn.setAutoRaise(True)
        self._place(btn)
        self.buttons[key] = btn
        if not icon_only:
            self._with_text.append(btn)
        return btn

    def set_compact(self, *, icons_only: bool, title: bool) -> None:
        """Take less room: the names of the tools go to their tooltips, the title of the group goes away."""
        style = Qt.ToolButtonStyle.ToolButtonIconOnly if icons_only else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        for btn in self._with_text:
            btn.setToolButtonStyle(style)
        self.title_label.setVisible(title)
        self._grid.invalidate()
        self.layout().activate()
        self.updateGeometry()

    def _place(self, btn: QToolButton) -> None:
        n = len(self.buttons)
        self._grid.addWidget(btn, n % self._rows, n // self._rows)  # fill the rows column by column

    def add_menu(self, key: str, text: str, icon_key: str, actions: list[QAction], tooltip: str) -> QToolButton:
        """A dropdown button for less common tools."""
        btn = QToolButton(self)
        btn.setText(text)
        btn.setIcon(command_icon(icon_key))
        btn.setToolTip(tooltip)
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        btn.setIconSize(QSize(18, 18))
        btn.setAutoRaise(True)
        menu = QMenu(btn)
        for a in actions:
            menu.addAction(a)
        btn.setMenu(menu)
        btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._place(btn)
        self.buttons[key] = btn
        return btn


class SketchRibbon(QWidget):
    """The sketch tool panel: labeled groups in a wrapping flow (never hides tools)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.flow = FlowLayout(self)
        self.groups: dict[str, RibbonGroup] = {}
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)

    def add_group(self, title: str, rows: int = 2) -> RibbonGroup:
        g = RibbonGroup(title, self, rows)
        self.flow.addWidget(g)
        self.groups[title] = g
        return g

    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt API)
        return True

    def heightForWidth(self, w: int) -> int:  # noqa: N802 (Qt API)
        return self.flow.heightForWidth(w)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        w = max(self.width(), 400)
        return QSize(w, self.flow.heightForWidth(w))

    #: The most of the height of the window the tools may take
    MOST = 0.32

    def fit(self, width: int, window_height: int) -> None:
        """Take the height the groups need at ``width``. In a low window they lose their titles, and only when that is not enough
        the constraints show just their signs (with the name in the tooltip)."""
        for step in range(3):
            for title, group in self.groups.items():
                group.set_compact(icons_only=step == 2 and title == "Constrain", title=step == 0)
            self.flow.invalidate()
            if self.flow.heightForWidth(width) <= self.MOST * window_height:
                break
        self.setFixedHeight(self.flow.heightForWidth(width))

    def all_buttons(self) -> dict[str, QToolButton]:
        out: dict[str, QToolButton] = {}
        for g in self.groups.values():
            out.update(g.buttons)
        return out


#: Below this width (pixels) the bar has three lines, and no link to the shortcuts (the Help menu has it too)
NARROW_BAR = 480


class CommandLine(QFrame):
    """AutoCAD-style prompt line under the viewport: what to do next, plus a Shortcuts (F1) link. The keys that
    help right now stand beside it. It is always equally high, so that the view above it does not jump."""

    shortcuts_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(f"CommandLine {{ background:{DEEP}; border-top:1px solid {LINE}; }}")
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 3, 8, 3)
        self.prompt_label = QLabel("", self)
        self.prompt_label.setWordWrap(True)
        self.prompt_label.setTextFormat(Qt.TextFormat.PlainText)
        # a long prompt must never widen the window: it wraps (full text in the tooltip too)
        self.prompt_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.next_label = QLabel("<span style='color:#59C7FF;font-weight:600'>Next:</span>", self)
        row.addWidget(self.next_label)
        row.addWidget(self.prompt_label, 1)
        self.keys: list[tuple[str, str]] = []  # the keys that help right now, the most useful first
        self.keys_label = QLabel("", self)
        self.keys_label.setTextFormat(Qt.TextFormat.RichText)
        self.keys_label.setMinimumWidth(1)  # it must never keep the window from getting narrower
        row.addWidget(self.keys_label)
        self.link = QLabel("<a href='#shortcuts'>Shortcuts (F1)</a>", self)
        self.link.setToolTip("All keyboard shortcuts (Help > Keyboard Shortcuts)")
        self.link.linkActivated.connect(lambda _href: self.shortcuts_requested.emit())
        row.addWidget(self.link)

    def set_prompt(self, text: str) -> None:
        self.prompt_label.setText(text)
        self.prompt_label.setToolTip(text)  # the whole step, should the window be too narrow for it
        self._fit_keys()
        self._grow()

    def set_keys(self, keys: list[tuple[str, str]]) -> None:
        """(key, what it does); in a narrow window only the first ones are shown."""
        if keys != self.keys:
            self.keys = list(keys)
            self._fit_keys()
            self._grow()

    def _fit_keys(self) -> None:
        """As many keys as there is room for beside the prompt."""
        metrics = self.keys_label.fontMetrics()
        words = self.prompt_label.fontMetrics().horizontalAdvance(self.prompt_label.text())
        self.link.setVisible(self.width() >= NARROW_BAR)
        link = self.link.sizeHint().width() if self.width() >= NARROW_BAR else 0
        free = self.width() - self.next_label.sizeHint().width() - link - 5 * self.layout().spacing() - 16
        needs = [metrics.horizontalAdvance(f"{key}: {what}   ") + 4 for key, what in self.keys]
        room, shown = max(free - 1.24 * words / self._lines(), 0.3 * free, min(needs[0] if needs else 0.0, 0.6 * free)), []
        for (key, what), need in zip(self.keys, needs, strict=True):
            if need > room:
                continue
            room -= need
            shown.append(f"<span style='color:#E8D58A'>{html.escape(key)}</span>: {html.escape(what)}")
        text = "&nbsp;&nbsp;&nbsp;".join(shown)
        if text != self.keys_label.text():
            self.keys_label.setText(text)
            self.keys_label.setVisible(bool(shown))
            self.layout().activate()

    def _lines(self) -> int:
        return 2 if self.width() >= NARROW_BAR else 3

    def _grow(self) -> None:
        """Always the same number of lines, so that the view above does not jump."""
        need = self.prompt_label.heightForWidth(max(self.prompt_label.width(), 100))
        line = self.prompt_label.fontMetrics().lineSpacing()
        self.prompt_label.setMinimumHeight(max(self.prompt_label.minimumHeight(), self._lines() * line, min(need, 3 * line)))

    def resizeEvent(self, ev) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(ev)
        if ev.size().width() != ev.oldSize().width():
            self._fit_keys()
            self.prompt_label.setMinimumHeight(0)
            self._grow()

    @property
    def text(self) -> str:
        return self.prompt_label.text()


class HoverTip(QLabel):
    """Names the geometry / constraint under the cursor (never takes focus or mouse input)."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setStyleSheet(
            "background: rgba(20,24,30,225); color:#E4E8EE; border:1px solid #4A5563; border-radius:3px; padding:2px 6px;"
        )
        self.hide()

    def show_at(self, text: str, pos: QPoint) -> None:
        if not text:
            self.hide()
            return
        self.setText(text)
        self.adjustSize()
        parent = self.parentWidget()
        x, y = pos.x() + 16, pos.y() - self.height() - 10
        if parent is not None:
            x = max(0, min(x, parent.width() - self.width() - 2))
            y = max(0, min(y, parent.height() - self.height() - 2))
        self.move(x, y)
        self.show()
        self.raise_()


QUICK_TIPS: tuple[str, ...] = (
    "Pick a tool in the <b>Draw</b> group. Rest the mouse on a tool to see what it does and its key. "
    "The <b>Next</b> line under the view always says what to click next, and which keys help right now.",
    "While drawing, <b>type numbers</b> for exact sizes: <b>Tab</b> moves to the next box, <b>Enter</b> places the point.",
    "Select geometry and <b>right-click</b>: the menu lists only the constraints and dimensions that fit it.",
    "Constraint buttons work both ways: select first and click the button, or click the button and then pick.",
    "<b>Green</b> lines are fixed, <b>blue</b> ones can still move: drag them with the Select tool.",
    "<b>Esc</b> cancels, and <b>Help &gt; Keyboard Shortcuts</b> lists every key.",
)


#: For a small window, where all of them would cover the sketch
SHORT_TIPS: tuple[str, ...] = (
    "Pick a tool above. The <b>Next</b> line below says what to click.",
    "While drawing, <b>type numbers</b> for exact sizes.",
    "<b>Esc</b> cancels. Rest the mouse on a tool to see its key.",
)


class QuickTipsPanel(QFrame):
    """Dismissible first-run tips over the top-right of the viewport."""

    dismissed = Signal(bool)  # True: "don't show again"

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            f"QuickTipsPanel {{ background: {BACK}; border:1px solid {ACCENT_HOVER}; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        title = QLabel("<b>Quick tips for sketching</b>", self)
        lay.addWidget(title)
        self._title = title
        self.tips_label = QLabel(self._list(QUICK_TIPS), self)
        self.tips_label.setWordWrap(True)
        self.tips_label.setTextFormat(Qt.TextFormat.RichText)
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidget(self.tips_label)
        lay.addWidget(self._scroll)
        row = QHBoxLayout()
        self.chk_dont_show = QCheckBox("Don't show again", self)
        self.btn_close = main_button(QPushButton("Got it", self))
        self.btn_close.clicked.connect(self._close)
        row.addWidget(self.chk_dont_show)
        row.addStretch(1)
        row.addWidget(self.btn_close)
        lay.addLayout(row)
        parent.installEventFilter(self)
        self.hide()

    @staticmethod
    def _list(tips: tuple[str, ...]) -> str:
        return "<ul style='margin-left:-20px'>" + "".join(f"<li style='margin-bottom:4px'>{t}</li>" for t in tips) + "</ul>"

    def _place(self) -> None:
        """At the top right of the view and no bigger than it: the tips scroll when it is low."""
        parent = self.parentWidget()
        room = parent.size() if parent is not None else QSize(400, 500)
        self.tips_label.setText(self._list(QUICK_TIPS if room.height() > 420 and room.width() > 560 else SHORT_TIPS))
        self.setFixedWidth(max(220, min(380, room.width() - 24)))
        m = self.layout().contentsMargins()
        need = self.tips_label.heightForWidth(self.width() - m.left() - m.right())  # wrapped rich text: no clipping
        rest = self._title.sizeHint().height() + self.btn_close.sizeHint().height() + m.top() + m.bottom() + 2 * self.layout().spacing()
        self._scroll.setFixedHeight(max(60, min(need, room.height() - 24 - rest)))
        self.adjustSize()
        self.move(max(0, room.width() - self.width() - 12), 12)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() == QEvent.Type.Resize and self.isVisible():
            self._place()
        return super().eventFilter(obj, event)

    def show_panel(self) -> None:
        self._place()
        self.show()
        self.raise_()

    def _close(self) -> None:
        self.hide()
        self.dismissed.emit(self.chk_dont_show.isChecked())


def tooltip_for(key: str) -> str:
    """Convenience re-export for the window (rich tooltip of a command)."""
    from cad_core.sketch.commands import rich_tooltip

    return rich_tooltip(key)


__all__ = [
    "SKETCH_COMMANDS", "CommandLine", "FlowLayout", "HoverTip", "QUICK_TIPS", "QuickTipsPanel", "RibbonGroup",
    "SketchRibbon", "command_icon", "flow_row", "tooltip_for",
]

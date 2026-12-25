"""How the main window is laid out: the tools with icon and name down the left side (or across the top), the history on the other side,
the panels that open when they are needed, and what the window remembers.

``CadMainWindow`` inherits ``WindowLayoutMixin``.
"""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QEvent, QPoint, QRect, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QMouseEvent, QPainter, QPaintEvent, QResizeEvent
from PySide6.QtWidgets import QDockWidget, QFrame, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from cad_core.modeling.features import OperationType
from ui_desktop.theme import ACCENT_HOVER, BACK, OFF

#: Changed when docks or toolbars get other names, so that an old layout is not forced onto them
#: (the one with the tools at the top is the next number)
LAYOUT_VERSION = 3
COLUMN_WIDTH = 324  # to begin with
HISTORY_LEAST, PANEL_LEAST = 200, 324
ON_TOP_KEY = "view/tools_on_top"


class ShortLabel(QLabel):
    """One line that never widens the window: what does not fit ends in "...", and all of it is in the tooltip."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setTextFormat(Qt.TextFormat.PlainText)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt API)
        super().setText(text)
        self.setToolTip(text)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt API)
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width())
        painter.drawText(self.rect(), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), text)


class WholeLabel(QLabel):
    """Words that go on in the next line, and that no low window squeezes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWordWrap(True)

    def _keep_height(self) -> None:
        self.setMinimumHeight(self.heightForWidth(max(self.width(), 260)))  # (before it is shown it is very narrow)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt API)
        super().setText(text)
        self._keep_height()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._keep_height()


class NoTitle(QWidget):
    """In place of the title of a dock that needs none."""

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return QSize(0, 0)

    minimumSizeHint = sizeHint


def scrolling(inside: QWidget) -> QScrollArea:
    """``inside`` in a frame that scrolls when the window is too low for it. It is never cut off at the side."""
    area = _Scrolling()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(inside)
    return area


class _Scrolling(QScrollArea):
    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        inside = self.widget().minimumSizeHint().width() if self.widget() is not None else 0
        return QSize(inside + self.verticalScrollBar().sizeHint().width(), 60)


class FloatingPanel(QFrame):
    """The sizes of the tool that is open: it lies over the view beside the tools, so the view keeps its size. It can be dragged away from
    what it covers. In a small window it lies over the history, which does nothing while a tool is open."""

    GRIP = 12
    #: With less room than this for the view (pixels) the panel leaves it alone
    ROOM = 640

    def __init__(self, inside: QWidget, window: QWidget, view: QWidget) -> None:
        super().__init__(window)
        self.setObjectName("floating_panel")
        self.setStyleSheet(f"#floating_panel {{ background: {BACK}; border: 1px solid {ACCENT_HOVER}; border-radius: 5px; }}")
        self.setAutoFillBackground(True)
        self.inside, self.view = inside, view
        self.at_right = False
        self._moved: QPoint | None = None  # where the user dragged it, until it closes
        self._grab: QPoint | None = None
        box = QVBoxLayout(self)
        box.setContentsMargins(1, self.GRIP, 1, 3)
        box.addWidget(inside)
        self._later = QTimer(self)
        self._later.setSingleShot(True)
        self._later.setInterval(0)
        self._later.timeout.connect(self.place)
        self.setToolTip("")
        view.installEventFilter(self)
        self.hide()

    def place(self) -> None:
        """Beside the tools, as high as what is in it needs."""
        window = self.window()
        room = QRect(self.view.mapTo(window, QPoint(0, 0)), self.view.size())
        wide = max(self.inside.minimumSizeHint().width(), 290) + 2
        # (what scrolls asks for less than it needs, so that has to be added)
        hidden = sum(max(0, a.widget().sizeHint().height() - a.sizeHint().height()) for a in self.inside.findChildren(QScrollArea) if a.widget() is not None and not a.isHidden())
        high = min(max(self.sizeHint().height() + hidden, self.minimumSizeHint().height()), room.height() - 16)
        if self.at_right or room.width() < self.ROOM:
            spot = QPoint(window.width() - wide - 6, room.top() + 8)
        else:
            spot = QPoint(room.left() + 10, room.top() + 8)
        if self._moved is not None:
            spot = QPoint(max(0, min(self._moved.x(), window.width() - wide)), max(room.top(), min(self._moved.y(), room.bottom() - high)))
        self.setGeometry(QRect(spot, QSize(wide, high)))

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self.place()
        self.raise_()
        self._later.start()  # once more when the panel knows how high it is

    def hideEvent(self, event) -> None:  # noqa: N802
        self._moved = None
        super().hideEvent(event)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.LayoutRequest and self.isVisible():
            self._later.start()
        return super().event(event)

    def eventFilter(self, obj, event: QEvent) -> bool:  # noqa: N802
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move) and self.isVisible():
            self._later.start()
        return False

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() <= self.GRIP:
            self._grab = event.position().toPoint()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._grab is not None:
            self._moved = self.mapToParent(event.position().toPoint()) - self._grab
            self.place()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._grab = None

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(OFF))
        for k in range(-3, 4):  # dots that say "drag me"
            painter.drawEllipse(QPoint(self.width() // 2 + 7 * k, self.GRIP // 2 + 1), 1, 1)
        painter.end()


class TopRow(QWidget):
    """At the right end of the menu bar: files, undo, the whole part, the units, the search."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(1)

    def add_action(self, action: QAction) -> QToolButton:
        button = QToolButton(self)
        button.setDefaultAction(action)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setIconSize(QSize(18, 18))
        button.setAutoRaise(True)
        button.setStyleSheet("padding: 2px;")
        self.row.addWidget(button)
        return button


class WindowLayoutMixin:
    """Part of ``CadMainWindow`` (see the module docstring)."""

    #: Set by ``remember_layout``: only the program itself reads and writes the user's layout, not a window made by a test
    _remembers = False

    #: The panels that open below the history when they are needed
    tools_on_top = False
    _inspector_kept = False  # opened by hand (View > Panels), so it stays

    def arrange_tools(self) -> None:
        """The tools for what is being done, in the room there is."""
        sketching = self.sketch_state == "editing"
        self.part_tools.setVisible(not sketching)
        self.sketch_ribbon.setVisible(sketching)
        tools = self.sketch_ribbon if sketching else self.part_tools
        area = self.tools_area
        if self.tools_on_top:
            tools.fit_top(self.width(), self.height())
            area.setMinimumWidth(0)
            area.setMaximumWidth(16777215)
            area.setFixedHeight(tools.height())
        else:
            wide = self._side_width
            area.setMinimumHeight(60)
            area.setMaximumHeight(16777215)
            area.setFixedWidth(wide + area.verticalScrollBar().sizeHint().width())
            used = self.menuBar().height() + self.statusBar().height() + self.command_bar.height()
            tools.fit_side(wide, self.height() - used)

    def set_tools_on_top(self, on: bool) -> None:
        """View > Tools on Top: the other of the two layouts. The history and the panels change sides with it."""
        if on == self.tools_on_top:
            return
        self.settings.setValue(ON_TOP_KEY, on)
        self.tools_on_top = on
        self._line_up()

    def _line_up(self) -> None:
        """Every panel where it starts."""
        area = Qt.DockWidgetArea
        open_now = [d for d in self._panels() if not d.isHidden()]
        for dock in (self.ribbon_dock, self.history_dock, *self._panels()):
            self.removeDockWidget(dock)
        self.addDockWidget(area.TopDockWidgetArea if self.tools_on_top else area.LeftDockWidgetArea, self.ribbon_dock)
        self.addDockWidget(area.LeftDockWidgetArea if self.tools_on_top else area.RightDockWidgetArea, self.history_dock)
        first, *rest = self._panels()
        self.addDockWidget(area.RightDockWidgetArea, first)
        if not self.tools_on_top:
            self.splitDockWidget(self.history_dock, first, Qt.Orientation.Vertical)
        for dock in rest:
            self.addDockWidget(area.RightDockWidgetArea, dock)
            self.tabifyDockWidget(first, dock)
        for floating in (self.feature_dock, self.tool_dock):
            floating.at_right = self.tools_on_top
        self.ribbon_dock.show()
        self.history_dock.show()
        for dock in self._panels():
            dock.setVisible(dock in open_now)
        self.arrange_tools()
        self._set_first_sizes()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        if hasattr(self, "top_row"):
            self.arrange_tools()

    # -- panels that open when they are needed ------------------------------------------------------------------------

    def _open_panel(self, dock: QDockWidget, *, in_front: bool = True) -> None:
        """Show a panel below the history. The view keeps its size."""
        others = [d for d in self._panels() if d is not dock and not d.isHidden()]
        new = dock.isHidden()
        dock.show()
        if in_front or not others:
            dock.raise_()
        if new and not others and not self.tools_on_top:
            high = self.history_dock.height()
            self.resizeDocks([self.history_dock, dock], [round(0.36 * high), round(0.64 * high)], Qt.Orientation.Vertical)

    def _show_inspector(self) -> None:
        """Open while a step, a face or an edge is chosen."""
        chosen = self.inspector.has_something and self.sketch_state == "idle"
        if chosen and self.inspector_dock.isHidden():
            self._open_panel(self.inspector_dock, in_front=False)
        elif not chosen and not self._inspector_kept:
            self.inspector_dock.hide()

    def _mark_open_tool(self) -> None:
        """The button of the tool that is open stays lit."""
        command = {"pick_face": "sketch_face", "lay_flat": "lay_flat"}.get(self.sketch_state, "")
        if self.sketch_state == "tool" and self.tool_session is not None:
            command = self.tool_session.kind
        elif self.sketch_state == "feature" and self.feature_session is not None:
            command = self.feature_session.kind
            if command == "extrude" and self.feature_session.feature.operation == OperationType.CUT:
                command = "cut"
        for button in self.part_tools.all_buttons().values():
            actions = button.menu().actions() if button.menu() is not None else [button.defaultAction()]
            if button.menu() is not None:
                button.setEnabled(any(a.isEnabled() for a in actions))
            on = bool(command) and any(a.property("command") == command for a in actions)
            if bool(button.property("open")) != on:
                button.setProperty("open", on)
                button.style().unpolish(button)
                button.style().polish(button)
        self.part_tools.update()  # (a button's frame leaves a line behind on a scaled screen)

    # -- what the window remembers ---------------------------------------------------------------------------------

    def _panels(self) -> list[QDockWidget]:
        return [self.inspector_dock, self.sketch_dock, self.sizes_dock, self.print_dock]

    def _set_first_sizes(self) -> None:
        # (in one column with the others it is as wide as they are, so that the view keeps its size when one opens)
        self.history_dock.setMinimumWidth(HISTORY_LEAST if self.tools_on_top else PANEL_LEAST)
        for dock in self._panels():
            dock.setMinimumWidth(PANEL_LEAST)
        docks = [self.history_dock, *([self.inspector_dock] if self.tools_on_top else [])]
        self.resizeDocks(docks, [COLUMN_WIDTH] * len(docks), Qt.Orientation.Horizontal)

    def _version(self) -> int:
        return LAYOUT_VERSION + int(self.tools_on_top)

    def remember_layout(self) -> None:
        """Take the size of the window and of its panels from the last time, and write them down when it closes."""
        self._remembers = True
        saved = QSettings()
        shape, state = saved.value("window/geometry"), saved.value("window/state")
        if isinstance(shape, QByteArray):
            self.restoreGeometry(shape)
        if isinstance(state, QByteArray) and self.restoreState(state, self._version()):
            for dock in self._panels():
                dock.hide()  # they open when they are needed
            self.ribbon_dock.show()
            self.arrange_tools()

    def _save_layout(self) -> None:
        if self._remembers:
            saved = QSettings()
            saved.setValue("window/geometry", self.saveGeometry())
            saved.setValue("window/state", self.saveState(self._version()))

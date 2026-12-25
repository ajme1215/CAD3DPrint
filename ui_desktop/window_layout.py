"""How the main window is laid out: the tools with icon and name down the left side (or across the top), the history on the other side,
the panels that open when they are needed, and what the window remembers.

``CadMainWindow`` inherits ``WindowLayoutMixin``.
"""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QEvent, QObject, QPoint, QRect, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QMouseEvent, QPainter, QPaintEvent, QResizeEvent
from PySide6.QtWidgets import QApplication, QDockWidget, QFrame, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from cad_core.modeling.features import OperationType
from ui_desktop.theme import ACCENT_HOVER, BACK, OFF
from ui_desktop.view_cube import CUBE_GAP_PX, CUBE_PX

#: Changed when docks or toolbars get other names, so that an old layout is not forced onto them
#: (the one with the tools at the top is the next number)
LAYOUT_VERSION = 3
COLUMN_WIDTH = 324  # to begin with
PANEL_LEAST = 324
#: So much of its column the history keeps when a panel opens below it, until the user moves the line between them
HISTORY_SHARE = 0.36
ON_TOP_KEY = "view/tools_on_top"
SHARE_KEY = "window/history_share"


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
        self.setMinimumHeight(max(0, self.heightForWidth(max(self.width(), 260))))  # (before it is shown it is very narrow)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt API)
        super().setText(text)
        self._keep_height()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._keep_height()


class Message(WholeLabel):
    """A warning or an error; it takes no room while there is none."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.hide()

    def setText(self, text: str) -> None:  # noqa: N802 (Qt API)
        super().setText(text)
        self.setVisible(bool(text))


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
    what it covers, and the next tool opens there too; a double click on its upper edge puts it back. In a small window it lies over the
    history, which does nothing while a tool is open."""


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

    def _shared(self) -> dict[str, QPoint]:
        """The place is the same for all tools of a window."""
        window = self.parentWidget()
        if not hasattr(window, "_panel_place"):
            window._panel_place = {}
        return window._panel_place

    def put_back(self) -> None:
        self._shared().clear()
        self.place()

    def place(self) -> None:
        """Beside the tools, as high as what is in it needs."""
        window = self.window()
        room = QRect(self.view.mapTo(window, QPoint(0, 0)), self.view.size())
        wide = max(self.inside.minimumSizeHint().width(), 290) + 2
        # (what scrolls asks for less than it needs, so that has to be added)
        hidden = sum(max(0, a.widget().sizeHint().height() - a.sizeHint().height()) for a in self.inside.findChildren(QScrollArea) if a.widget() is not None and not a.isHidden())
        high = min(max(self.sizeHint().height() + hidden, self.minimumSizeHint().height()), room.height() - 16)
        moved = self._shared().get("spot")
        if moved is not None:
            spot = QPoint(max(0, min(moved.x(), window.width() - wide)), max(room.top(), min(moved.y(), room.bottom() - high)))
        elif room.width() < self.ROOM:  # over the history
            spot = QPoint(6 if self.at_right else window.width() - wide - 6, room.top() + 8)
        elif self.at_right:
            cube = CUBE_PX + 2 * CUBE_GAP_PX
            spot = QPoint(room.right() - wide - 6, room.top() + (cube if high + cube + 8 <= room.height() else 8))
        else:
            spot = QPoint(room.left() + 10, room.top() + 8)
        self.setGeometry(QRect(spot, QSize(wide, high)))

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self.place()
        self.raise_()
        self._later.start()  # once more when the panel knows how high it is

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
            self._shared()["spot"] = self.mapToParent(event.position().toPoint()) - self._grab
            self.place()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._grab = None

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.position().y() <= self.GRIP:
            self.put_back()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(OFF))
        for k in range(-3, 4):  # dots that say "drag me"
            painter.drawEllipse(QPoint(self.width() // 2 + 7 * k, self.GRIP // 2 + 1), 1, 1)
        painter.end()


class _PanelWatch(QObject):
    """Notices when a panel goes away: how high it was, and whether the user closed it with its X."""

    def eventFilter(self, dock, event: QEvent) -> bool:  # noqa: N802 (Qt API)
        if event.type() == QEvent.Type.Hide and not event.spontaneous():
            self.parent()._note_share(dock)
        elif event.type() == QEvent.Type.Close and dock is self.parent().inspector_dock:
            self.parent()._inspector_kept = False
        return False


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
    _share = HISTORY_SHARE
    _lining_up = False
    _in_front: QDockWidget | None = None  # the panel the Inspector went in front of

    def _init_panels(self) -> None:
        self._watch = _PanelWatch(self)
        for dock in self._panels():
            dock.installEventFilter(self._watch)
        self._inspector_later = QTimer(self)
        self._inspector_later.setSingleShot(True)
        self._inspector_later.timeout.connect(lambda: self._show_inspector(at_once=True))
        self.inspector.chosen_changed.connect(self._on_chosen)

    def _note_share(self, dock: QDockWidget) -> None:
        """Remember where the user has put the line between the history and the panel below it."""
        if self._lining_up or dock.isFloating() or self.history_dock.isHidden() or dock.x() != self.history_dock.x() or dock.y() <= self.history_dock.y():
            return
        self._share = self.history_dock.height() / max(1, self.history_dock.height() + dock.height())

    def _split_column(self, dock: QDockWidget) -> None:
        total = max(self.centralWidget().height(), 200)
        self.resizeDocks([self.history_dock, dock], [round(total * self._share), round(total * (1 - self._share))], Qt.Orientation.Vertical)
        QTimer.singleShot(0, self._show_current_step)

    def _show_current_step(self) -> None:
        """The history is lower now: keep the chosen step in sight, or the last ones."""
        tree = self.feature_tree.tree
        item = tree.currentItem() or (tree.topLevelItem(0).child(tree.topLevelItem(0).childCount() - 1) if tree.topLevelItemCount() else None)
        if item is not None:
            tree.scrollToItem(item)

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
        self._lining_up = True
        for dock in (self.history_dock, *self._panels()):
            dock.setFloating(False)  # (Qt loses a loose panel that is put somewhere else)
        open_now = [d for d in self._panels() if not d.isHidden()]
        for dock in (self.ribbon_dock, self.history_dock, *self._panels()):
            self.removeDockWidget(dock)
        self.addDockWidget(area.TopDockWidgetArea if self.tools_on_top else area.LeftDockWidgetArea, self.ribbon_dock)
        column = area.LeftDockWidgetArea if self.tools_on_top else area.RightDockWidgetArea
        self.addDockWidget(column, self.history_dock)
        first, *rest = self._panels()
        self.addDockWidget(column, first)
        self.splitDockWidget(self.history_dock, first, Qt.Orientation.Vertical)
        for dock in rest:
            self.addDockWidget(column, dock)
            self.tabifyDockWidget(first, dock)
        for floating in (self.feature_dock, self.tool_dock):
            floating.at_right = self.tools_on_top
        self.ribbon_dock.show()
        self.history_dock.show()
        for dock in self._panels():
            dock.setVisible(dock in open_now)
        self.arrange_tools()
        self._set_first_sizes()
        if open_now:
            self._split_column(open_now[0])
        self._lining_up = False

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        if hasattr(self, "top_row"):
            self._fit_helper_line()
            self.arrange_tools()

    # -- panels that open when they are needed ------------------------------------------------------------------------

    def _open_panel(self, dock: QDockWidget, *, in_front: bool = True) -> None:
        """Show a panel below the history. The view keeps its size."""
        others = [d for d in self._panels() if d is not dock and not d.isHidden()]
        new = dock.isHidden()
        dock.show()
        if in_front or not others:
            dock.raise_()
        if new and not others and not dock.isFloating():
            self._split_column(dock)

    def _on_chosen(self) -> None:
        """A step, a face or an edge was chosen, or none is any more."""
        self._show_inspector()
        if self.inspector_dock.isHidden() or not (self.inspector.has_geometry or self.feature_tree.tree.hasFocus()):
            return
        for dock in self._panels():
            if dock is not self.inspector_dock and not dock.isHidden() and not dock.visibleRegion().isEmpty():
                self._in_front = dock
        self.inspector_dock.raise_()

    def _show_inspector(self, *, at_once: bool = False) -> None:
        """Open while a step, a face or an edge is chosen. After a click on a step it waits until that can no longer become a double
        click: the steps move when it opens, and the second click would miss."""
        chosen = self.inspector.has_something and self.sketch_state == "idle"
        if chosen and self.inspector_dock.isHidden():
            if at_once or self.inspector.has_geometry:
                self._open_panel(self.inspector_dock, in_front=at_once and self.feature_tree.tree.hasFocus())
            else:
                self._inspector_later.start(QApplication.doubleClickInterval() + 50)
                # On a slow computer the first click may keep the program busy for longer than that: count from when it is free again
                QTimer.singleShot(0, lambda: self._inspector_later.isActive() and self._inspector_later.start())
        elif not chosen:
            self._inspector_later.stop()
            if not self._inspector_kept and not self.inspector_dock.isHidden():
                self.inspector_dock.hide()
                if self._in_front is not None and not self._in_front.isHidden():
                    self._in_front.raise_()
            self._in_front = None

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
        self.history_dock.setMinimumWidth(PANEL_LEAST)
        for dock in self._panels():
            dock.setMinimumWidth(PANEL_LEAST)
        self.resizeDocks([self.history_dock], [COLUMN_WIDTH], Qt.Orientation.Horizontal)

    def _version(self) -> int:
        return LAYOUT_VERSION + int(self.tools_on_top)

    def remember_layout(self) -> None:
        """Take the size of the window and of its panels from the last time, and write them down when it closes."""
        self._remembers = True
        saved = QSettings()
        shape, state = saved.value("window/geometry"), saved.value("window/state")
        self._share = min(0.8, max(0.15, saved.value(SHARE_KEY, HISTORY_SHARE, type=float)))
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
            for dock in self._panels():
                if not dock.isHidden():
                    self._note_share(dock)
            saved.setValue(SHARE_KEY, self._share)
            saved.setValue("window/geometry", self.saveGeometry())
            saved.setValue("window/state", self.saveState(self._version()))

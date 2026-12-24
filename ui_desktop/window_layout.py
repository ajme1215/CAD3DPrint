"""How the main window is laid out: rows of toolbars that wrap, the sketch tools over the view, what the window remembers.

``CadMainWindow`` inherits ``WindowLayoutMixin``.
"""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QSettings, QSize, Qt
from PySide6.QtGui import QPainter, QPaintEvent, QResizeEvent
from PySide6.QtWidgets import QDockWidget, QLabel, QScrollArea, QSizePolicy, QToolBar, QWidget

#: Changed when docks or toolbars get other names, so that an old layout is not forced onto them
LAYOUT_VERSION = 2
HISTORY_WIDTH, PANEL_WIDTH = 270, 330  # to begin with
HISTORY_LEAST, PANEL_LEAST = 200, 290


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


class WindowLayoutMixin:
    """Part of ``CadMainWindow`` (see the module docstring)."""

    #: Set by ``remember_layout``: only the program itself reads and writes the user's layout, not a window made by a test
    _remembers = False

    def _wrapping_toolbars(self) -> list[QToolBar]:
        """In the order they are lined up."""
        return [self.start_sketch_toolbar, self.solid_toolbar, self.view_toolbar, self.file_toolbar]

    def arrange_toolbars(self) -> None:
        """As many toolbars in a row as fit; none of their buttons hides behind a ">>". While a sketch is drawn, the ones that do
        nothing then make room for the sketch tools."""
        sketching = self.sketch_state == "editing"
        x = 0
        for bar in self._wrapping_toolbars():
            bar.setIconSize(QSize(18, 18))
            bar.setVisible(not sketching or bar is self.view_toolbar)
            if bar.isHidden():
                continue
            wide = bar.sizeHint().width()
            new_row = x > 0 and x + wide > self.width()
            if new_row != self.toolBarBreak(bar):
                self.insertToolBarBreak(bar) if new_row else self.removeToolBarBreak(bar)
            x = wide if new_row else x + wide

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        if hasattr(self, "file_toolbar"):
            self.arrange_toolbars()
            self.sketch_ribbon.fit(self.width(), self.height())

    # -- what the window remembers ---------------------------------------------------------------------------------

    def _right_docks(self) -> list[QDockWidget]:
        return [self.inspector_dock, self.sketch_dock, self.feature_dock, self.tool_dock, self.sizes_dock, self.print_dock]

    def _set_first_sizes(self) -> None:
        self.history_dock.setMinimumWidth(HISTORY_LEAST)
        for dock in self._right_docks():
            dock.setMinimumWidth(PANEL_LEAST)
        self.resizeDocks([self.history_dock, self.inspector_dock], [HISTORY_WIDTH, PANEL_WIDTH], Qt.Orientation.Horizontal)

    def remember_layout(self) -> None:
        """Take the size of the window and of its panels from the last time, and write them down when it closes."""
        self._remembers = True
        saved = QSettings()
        shape, state = saved.value("window/geometry"), saved.value("window/state")
        if isinstance(shape, QByteArray):
            self.restoreGeometry(shape)
        if isinstance(state, QByteArray) and self.restoreState(state, LAYOUT_VERSION):
            for dock in (self.ribbon_dock, self.sketch_dock, self.feature_dock, self.tool_dock):
                dock.hide()  # they open with what they are for
            self.arrange_toolbars()

    def _save_layout(self) -> None:
        if self._remembers:
            saved = QSettings()
            saved.setValue("window/geometry", self.saveGeometry())
            saved.setValue("window/state", self.saveState(LAYOUT_VERSION))

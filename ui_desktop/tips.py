"""Help where it is needed: a card with a moving picture at every tool, the keys that work right now, a search box for tools, and the list
of shortcuts, where they can be changed.

``CadMainWindow`` inherits ``TipsMixin``. All names, sentences and keys come from ``ui_desktop/commands.py``, the pictures from
``ui_desktop/tip_pictures.py``.
"""

from __future__ import annotations

import html
import time
from collections.abc import Callable, Mapping

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QHelpEvent, QIcon, QKeyEvent, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from cad_core.sketch.tool_state import MODIFY_TOOLS, SELECT
from ui_desktop import tip_pictures
from ui_desktop.commands import COMMANDS, FIXED_KEYS, PART, SKETCH, WHERE_WORDS, Command, Keymap, find, key_words
from ui_desktop.sketch_ui import command_icon
from ui_desktop.theme import ACCENT_HOVER, BACK, DEEP, LINE, RAISED, WARN, main_button

#: How long one round of a moving picture takes
ROUND_S = 2.8
#: Their key is only shown in the menu: Esc and the "next" key are handled by the window itself, not by Qt
SHOWN_KEYS = ("sketch.select", "next_thing")
#: These keys never change
FIXED_COMMANDS = ("sketch.select",)


def picture_icon(command: Command) -> QIcon:
    return command_icon(command.picture)


class MovingPicture(QWidget):
    """The picture of one command, moving while it is seen."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(QSize(*tip_pictures.SIZE))
        self.picture = ""
        self._since = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self.update)

    def show_picture(self, picture: str) -> None:
        self.picture, self._since = picture, time.monotonic()
        self.update()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self._since = time.monotonic()
        self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), DEEP)
        if not tip_pictures.paint(painter, self.picture, ((time.monotonic() - self._since) / ROUND_S) % 1.0):
            self._timer.stop()
            side = 44
            command_icon(self.picture).paint(painter, QRect((self.width() - side) // 2, (self.height() - side) // 2, side, side))
        painter.end()


class TipCard(QFrame):
    """What a tool is called, its key, what it does in one sentence, and a small moving picture."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, Qt.WindowType.ToolTip)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setObjectName("tip_card")
        self.setStyleSheet(f"#tip_card {{ background: {RAISED}; border: 1px solid {ACCENT_HOVER}; }}")
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 8, 10, 8)
        row.setSpacing(10)
        self.picture = MovingPicture(self)
        row.addWidget(self.picture, 0, Qt.AlignmentFlag.AlignTop)
        self.words = QLabel(self)
        self.words.setWordWrap(True)
        self.words.setTextFormat(Qt.TextFormat.RichText)
        self.words.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.words.setFixedWidth(230)
        row.addWidget(self.words)
        self.command = ""

    def show_for(self, command: Command, key: str, note: str, at: QPoint, screen: QRect) -> None:
        """With its corner at ``at`` (on the screen), moved so that all of it is seen."""
        self.command = command.id
        cap = f"&nbsp;&nbsp;<span style='color:#E8D58A'>{html.escape(key_words(key))}</span>" if key else ""
        extra = f"<p style='color:{WARN};margin:6px 0 0 0'>{html.escape(note)}</p>" if note else ""
        self.words.setText(f"<b style='font-size:10.5pt'>{html.escape(command.name)}</b>{cap}<p style='margin:5px 0 0 0'>{html.escape(command.sentence)}</p>{extra}")
        self.words.setFixedHeight(self.words.heightForWidth(self.words.width()))
        self.picture.show_picture(command.picture)
        self.adjustSize()
        x = max(screen.left() + 4, min(at.x(), screen.right() - self.width() - 4))
        y = at.y() if at.y() + self.height() <= screen.bottom() - 4 else max(screen.top() + 4, at.y() - self.height() - 48)
        self.move(x, y)
        self.show()
        self.raise_()


class ToolSearch(QLineEdit):
    """"What do you want to do?": finds tools by name or by plain words. The list hangs below it, inside the window."""

    chosen = Signal(str)  # the id of a command

    def __init__(self, window: QWidget, keymap: Keymap, ready: Callable[[str], bool]) -> None:
        super().__init__(window)
        self._keymap, self._ready = keymap, ready
        self.setClearButtonEnabled(True)
        self.setMinimumWidth(230)
        self.setMaximumWidth(230)
        self.setAccessibleName("Find a tool")
        self.setStyleSheet(f"QLineEdit {{ background: {BACK}; border: 1px solid {LINE}; border-radius: 3px; padding: 1px 6px; margin: 2px 6px 2px 0; }} QLineEdit:focus {{ border-color: {ACCENT_HOVER}; }}")
        self.list = QListWidget(window)
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.list.setIconSize(QSize(24, 24))
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setStyleSheet(f"QListWidget {{ background: {BACK}; border: 1px solid {ACCENT_HOVER}; }} QListWidget::item {{ padding: 5px 4px; border-bottom: 1px solid {LINE}; }}")
        self.list.setWordWrap(True)
        self.list.hide()
        self.list.itemClicked.connect(self._take)
        self.textEdited.connect(self.look)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API): the menu bar goes by this, not by the fixed width
        return QSize(230, super().sizeHint().height())

    def look(self, text: str) -> None:
        self.list.clear()
        found = find(text, self._ready)
        for c in found:
            key = self._keymap.key(c.id)
            head = c.name + (f"  ({key_words(key)})" if key else "")
            where = "" if self._ready(c.id) else "In a sketch: " if c.where == SKETCH else "After the open sketch or tool: "
            item = QListWidgetItem(picture_icon(c), f"{head}\n{where}{c.sentence}")
            item.setData(Qt.ItemDataRole.UserRole, c.id)
            self.list.addItem(item)
        if text.strip() and not found:
            item = QListWidgetItem("Nothing found. Try another word, such as round, hole, copy or size.")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list.addItem(item)
        self.list.setCurrentRow(0 if found else -1)
        self.list.setVisible(bool(text.strip()))
        if text.strip():
            self._place()

    def _place(self) -> None:
        window = self.window()
        wide = min(400, window.width() - 16)
        self.list.setFixedWidth(wide)
        metrics, rows = self.list.fontMetrics(), 6
        for i in range(self.list.count()):  # the height for the wrapped text beside the icon, with room for a scroll bar
            item = self.list.item(i)
            tall = metrics.boundingRect(QRect(0, 0, wide - 64, 1000), int(Qt.TextFlag.TextWordWrap), item.text()).height() + 14
            item.setSizeHint(QSize(wide - 30, tall))
            rows += tall
        corner = self.mapTo(window, QPoint(0, self.height() + 2))
        self.list.setFixedHeight(max(40, min(rows, window.height() - corner.y() - 12)))
        self.list.move(max(8, min(corner.x(), window.width() - wide - 8)), corner.y())
        self.list.raise_()

    def _take(self, item: QListWidgetItem | None) -> None:
        command = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if command:
            self.leave()
            self.chosen.emit(command)

    def leave(self) -> None:
        self.clear()
        self.list.hide()
        self.clearFocus()

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride and event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()  # they are for the search, not for the open tool
            return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt API)
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.leave()
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._take(self.list.currentItem())
        elif key in (Qt.Key.Key_Down, Qt.Key.Key_Up) and self.list.count():
            step = 1 if key == Qt.Key.Key_Down else -1
            self.list.setCurrentRow((self.list.currentRow() + step) % self.list.count())
        else:
            super().keyPressEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        super().focusOutEvent(event)
        QTimer.singleShot(150, self.list.hide)  # after a click on the list has done its work


class ShortcutsDialog(QDialog):
    """Help > Keyboard Shortcuts: every key, with a search; the keys of the commands can be changed."""

    changed = Signal()

    def __init__(self, keymap: Keymap, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts")
        self.keymap = keymap
        layout = QVBoxLayout(self)
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Search for a command or a key")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        layout.addWidget(self.search)
        self.table = QTableWidget(0, 3, self)
        self.table.setHorizontalHeaderLabels(["Key", "What it does", "Where"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._row_chosen)
        layout.addWidget(self.table, 1)

        self.lbl_command = QLabel(self)
        self.lbl_command.setWordWrap(True)
        layout.addWidget(self.lbl_command)
        row = QHBoxLayout()
        self.edit = QKeySequenceEdit(self)
        self.edit.setMaximumSequenceLength(1)
        self.edit.keySequenceChanged.connect(self._key_pressed)
        self.btn_use = main_button(QPushButton("Use This Key", self))
        self.btn_none = QPushButton("No Key", self)
        self.btn_reset = QPushButton("Reset", self)
        for button, do in ((self.btn_use, self.use), (self.btn_none, self.use_none), (self.btn_reset, self.reset)):
            button.setAutoDefault(False)
            button.clicked.connect(do)
        row.addWidget(self.edit, 1)
        for button in (self.btn_use, self.btn_none, self.btn_reset):
            row.addWidget(button)
        layout.addLayout(row)
        self.lbl_warning = QLabel(self)
        self.lbl_warning.setWordWrap(True)
        self.lbl_warning.setStyleSheet(f"color:{WARN};")
        layout.addWidget(self.lbl_warning)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        self.btn_reset_all = buttons.addButton("Reset All Keys", QDialogButtonBox.ButtonRole.ResetRole)
        self.btn_reset_all.clicked.connect(self.reset_all)
        for button in buttons.buttons():
            button.setAutoDefault(False)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.rows: list[str | None] = []  # the command of each row; None: a key that always does the same
        self._fill()
        self._row_chosen()
        self.resize(640, 560)

    def _fill(self) -> None:
        chosen = self.command()
        self.rows = [*COMMANDS, *(None for _ in FIXED_KEYS)]
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.rows))
        for r, command in enumerate(self.rows):
            if command is None:
                key, what, where = FIXED_KEYS[r - len(COMMANDS)]
            else:
                c = COMMANDS[command]
                key, what, where = key_words(self.keymap.key(command)), c.name, c.where
            for col, text in enumerate((key, what, WHERE_WORDS[where])):
                item = QTableWidgetItem(text)
                if command is not None:
                    item.setToolTip(COMMANDS[command].sentence)
                    if col == 1:
                        item.setIcon(picture_icon(COMMANDS[command]))
                    font = item.font()
                    font.setBold(col == 0 and self.keymap.is_changed(command))
                    item.setFont(font)
                self.table.setItem(r, col, item)
        if chosen is not None:
            self.table.selectRow(self.rows.index(chosen))
        self.table.blockSignals(False)
        self._filter(self.search.text())

    def _filter(self, text: str) -> None:
        wanted = {c.id for c in find(text, limit=len(COMMANDS))} if text.strip() else None
        plain = text.strip().lower()
        for r, command in enumerate(self.rows):
            key, what = self.table.item(r, 0).text().lower(), self.table.item(r, 1).text().lower()
            shown = wanted is None or command in wanted or key == plain or (len(plain) > 1 and (plain in key or plain in what))
            self.table.setRowHidden(r, not shown)

    def command(self) -> str | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() is not None else []
        return self.rows[rows[0].row()] if rows else None

    def choose(self, command: str) -> None:
        self.table.selectRow(self.rows.index(command))

    def _row_chosen(self) -> None:
        command = self.command()
        free = command is not None and command not in FIXED_COMMANDS
        for w in (self.edit, self.btn_none, self.btn_reset):
            w.setEnabled(free)
        self.btn_use.setEnabled(False)
        self.lbl_warning.setText("")
        self.edit.blockSignals(True)
        self.edit.setKeySequence(QKeySequence(self.keymap.key(command) if free else ""))
        self.edit.blockSignals(False)
        if free:
            c = COMMANDS[command]
            self.lbl_command.setText(f"New key for <b>{html.escape(c.name)}</b> ({WHERE_WORDS[c.where].lower()}): click the box and press it.")
            self.btn_none.setEnabled(bool(self.keymap.key(command)))
            self.btn_reset.setEnabled(self.keymap.is_changed(command))
        elif self.table.selectedItems():
            self.lbl_command.setText("This key always does the same.")
        else:
            self.lbl_command.setText("Click a command to change its key.")

    def _typed(self) -> str:
        return self.edit.keySequence().toString(QKeySequence.SequenceFormat.PortableText)

    def _key_pressed(self) -> None:
        command, key = self.command(), self._typed()
        if command is None:
            return
        refusal = self.keymap.refusal(key, command) if key else ""
        others = " and ".join(c.name for c in self.keymap.users(key, command))
        self.btn_use.setEnabled(bool(key) and not refusal and key != self.keymap.key(command))
        self.lbl_warning.setText(refusal or (f"{key_words(key)} belongs to {others}. If you use it here, {others} will have no key." if others else ""))

    def _done(self) -> None:
        self._fill()
        self._row_chosen()
        self.changed.emit()

    def use(self) -> None:
        command, key = self.command(), self._typed()
        if command is not None and key and not self.keymap.refusal(key, command):
            self.keymap.set(command, key)
            self._done()

    def use_none(self) -> None:
        if (command := self.command()) is not None:
            self.keymap.set(command, "")
            self._done()

    def reset(self) -> None:
        command = self.command()
        if command is None:
            return
        first = COMMANDS[command].key
        others = " and ".join(c.name for c in self.keymap.users(first, command))
        self.keymap.reset(command)
        self._done()
        if others:
            self.lbl_warning.setText(f"{key_words(first)} is back here. {others} has no key now.")

    def reset_all(self) -> None:
        self.keymap.reset_all()
        self._done()


class TipsMixin:
    """Part of ``CadMainWindow`` (see the module docstring)."""

    command_actions: dict[str, QAction] = {}
    _tip_of: QWidget | None = None  # the button or menu a card is shown for

    def _init_tips(self, actions: Mapping[str, QAction], also: Mapping[str, list[QAction]]) -> None:
        """``actions``: the one action of each command that listens to its key; ``also``: more buttons for the same."""
        assert set(actions) == set(COMMANDS), set(actions) ^ set(COMMANDS)
        self.command_actions = dict(actions)
        for command, action in actions.items():
            for act in (action, *also.get(command, ())):
                act.setProperty("command", command)
        self._tip_actions = [*actions.values(), *(act for more in also.values() for act in more)]
        self.tip_card = TipCard(self)
        self.tool_search = ToolSearch(self, self.keymap, self.command_ready)
        self.tool_search.chosen.connect(self.run_command)
        self.top_row.row.addWidget(self.tool_search)
        self.menuBar().setCornerWidget(self.top_row, Qt.Corner.TopRightCorner)
        self.apply_keys()

    def apply_keys(self) -> None:
        """The keys as they are now, on every action and in every menu."""
        for command, action in self.command_actions.items():
            key = self.keymap.key(command)
            if command in SHOWN_KEYS:
                action.setText(f"{action.text().split(chr(9))[0]}\t{key_words(key)}" if key else action.text().split(chr(9))[0])
                continue
            keys = [QKeySequence(key)] if key else []
            if command == "redo":
                keys.append(QKeySequence("Ctrl+Shift+Z"))
            action.setShortcuts(keys)
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        find_key = self.keymap.key("find")
        self.tool_search.setPlaceholderText(f"Find a tool ({key_words(find_key)})" if find_key else "Find a tool")
        help_key = self.keymap.key("shortcuts")
        self.command_line.link.setText(f"<a href='#shortcuts'>Shortcuts{f' ({key_words(help_key)})' if help_key else ''}</a>")
        self._refresh_prompt()

    def show_key(self, action: QAction, command: str) -> None:
        """Write the key of ``command`` beside an entry of a menu that opens at the mouse, without listening to it twice."""
        action.setShortcut(QKeySequence(self.keymap.key(command)))
        action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)

    # -- running a command by its id -----------------------------------------------------------------------------------

    def command_ready(self, command: str) -> bool:
        return self.command_actions[command].isEnabled()

    def why_not(self, command: str) -> str:
        """Why it cannot be used right now; "" when it can."""
        if self.command_ready(command):
            return ""
        if command in ("undo", "redo") and self.sketch_state in ("idle", "editing"):
            return "There is nothing to " + command + "."
        if COMMANDS[command].where == SKETCH:
            return "Works in a sketch: start or open one first."
        return "Finish or cancel what is open first."

    def run_command(self, command: str) -> None:
        why = self.why_not(command)
        if why:
            self._status_label.setText(f"{COMMANDS[command].name}: {why[0].lower()}{why[1:]}")
        else:
            self.command_actions[command].trigger()

    def focus_search(self) -> None:
        self.tool_search.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.tool_search.selectAll()

    def explain_key(self, event: QKeyEvent) -> None:
        """A key whose command cannot be used right now says why, instead of doing nothing (Save with a sketch open)."""
        key = QKeySequence(event.keyCombination()).toString()
        if event.isAutoRepeat() or not key:
            return
        meant = [c for c in COMMANDS if self.keymap.key(c) == key]
        if meant and not any(self.command_ready(c) for c in meant):
            self.run_command(meant[0])

    # -- the cards ------------------------------------------------------------------------------------------------------

    def _tip_event(self, obj: QWidget, event: QEvent) -> bool:
        """From the window's event filter. True: a card is shown instead of Qt's own tooltip."""
        kind = event.type()
        if kind != QEvent.Type.ToolTip:
            if self._tip_of is not None and (
                obj is self._tip_of and kind in (QEvent.Type.Leave, QEvent.Type.Hide)
                or obj is self._tip_of and kind == QEvent.Type.MouseMove and isinstance(obj, QMenu) and obj.actionAt(event.position().toPoint()) is not self._tip_action
                or kind in (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress, QEvent.Type.ShortcutOverride, QEvent.Type.Wheel, QEvent.Type.WindowDeactivate)
            ):
                self.hide_tip()
            return False
        if isinstance(obj, QToolButton):
            action = obj.defaultAction()
            at = obj.mapToGlobal(QPoint(0, obj.height() + 6))
        elif isinstance(obj, QMenu) and isinstance(event, QHelpEvent):
            action = obj.actionAt(event.pos())
            at = obj.mapToGlobal(QPoint(obj.width() + 4, obj.actionGeometry(action).top())) if action is not None else QPoint()
        else:
            return False
        command = action.property("command") if action is not None and action in self._tip_actions else None
        if not command:
            self.hide_tip()
            return False
        self._tip_of, self._tip_action = obj, action
        screen = (obj.screen() or self.screen()).availableGeometry()
        self.tip_card.show_for(COMMANDS[command], self.keymap.key(command), self.why_not(command), at, screen)
        return True

    def hide_tip(self) -> None:
        self._tip_of = None
        self.tip_card.hide()

    # -- the keys that help right now -----------------------------------------------------------------------------------

    def keys_now(self) -> list[tuple[str, str]]:
        """(key, what it does) for the bottom bar, the most useful first."""
        def key_of(command: str, what: str) -> list[tuple[str, str]]:
            key = self.keymap.key(command)
            return [(key_words(key), what)] if key else []

        state = self.sketch_state
        behind = key_of("next_thing", "next thing")
        if state in ("pick_face", "lay_flat"):
            return [("Esc", "cancel"), *behind]
        if state == "feature":
            if self.feature_picking_face or self.hole_picking_face:
                return [("Esc", "stop picking"), *behind]
            ok = [("Enter", "OK")] if self.feature_panel.btn_ok.isEnabled() else []
            return [*ok, ("Esc", "cancel"), *(behind if self.pick_needs() == "" else [])]
        if state == "tool":
            ok = [("Enter", "OK")] if self.tool_panel.btn_ok.isEnabled() else []
            return [*ok, ("Esc", "cancel"), *(behind if self.pick_needs() is not None else [])]
        if state != "editing":
            if self._last_build is None or self._last_build.shape is None:
                return key_of("sketch_xy", "sketch from the top") + key_of("find", "find a tool")
            view = self.viewport.mouse_preset
            return [*behind, (view.turn, "turn"), (view.shift, "shift"), ("Wheel", "zoom"), *key_of("fit", "show all"), *key_of("find", "find a tool")]
        return self._sketch_keys_now(key_of, behind)

    def _sketch_keys_now(self, key_of, behind: list[tuple[str, str]]) -> list[tuple[str, str]]:
        t = self.sketch_tools
        if self.inline_editor.is_open:
            return [("Enter", "use this size"), ("Esc", "cancel")]
        if self.constraint_pick is not None:
            return ([("Enter", "apply")] if self.constraint_pick.complete else []) + [("Esc", "cancel"), ("Click again", "let go")]
        if t.tool == SELECT:
            if self.sketch_selection:
                return (key_of("sketch.delete", "delete") + key_of("sketch.construction", "helper line") + [("Ctrl+click", "add"), ("Right-click", "what fits"), ("Esc", "let go")]
                        + key_of("sketch.finish", "finish the sketch"))
            return key_of("sketch.line", "line") + key_of("sketch.dimension", "set a size") + behind + key_of("sketch.finish", "finish the sketch")
        fields = t.hud.visible and len(t.hud.fields) > 1
        size = [("0-9", "type the size")] if t.hud.visible else []
        if fields:
            size.append(("Tab", "next size"))
        if t.tool in MODIFY_TOOLS or t.tool == "dimension":
            return size + [("Esc", "back to Select")]
        if not t.pending:
            return [("Esc", "back to Select"), ("Ctrl", "no snapping")]
        if t.tool == "polyline":
            return size + [("Enter", "end the chain")] + key_of("sketch.arc", "line / arc") + [("Shift", "level"), ("Esc", "cancel")]
        if t.tool == "spline":
            return [("Enter", "finish"), ("Esc", "cancel")]
        if t.tool == "polygon":
            size.insert(0, ("+ / -", "more / fewer sides"))
        return size + ([("Enter", "finish")] if t.hud.visible else []) + [("Esc", "cancel")] + ([("Shift", "level")] if t.tool in ("line", "arc", "slot") else [])

    # -- the list of shortcuts -----------------------------------------------------------------------------------------

    def show_shortcuts(self) -> ShortcutsDialog:
        """Help > Keyboard Shortcuts (non-modal)."""
        if self.shortcuts_dialog is None:
            self.shortcuts_dialog = ShortcutsDialog(self.keymap, self)
            self.shortcuts_dialog.changed.connect(self.apply_keys)
        self.shortcuts_dialog.show()
        self.shortcuts_dialog.raise_()
        self.shortcuts_dialog.activateWindow()
        self.shortcuts_dialog.search.setFocus()
        return self.shortcuts_dialog


__all__ = ["MovingPicture", "ShortcutsDialog", "TipCard", "TipsMixin", "ToolSearch", "PART"]

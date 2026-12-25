"""Edit > Settings: how the mouse moves the view, and the switch of the AI helper. A change works at once and is kept for the next start."""

from __future__ import annotations

from PySide6.QtCore import QSettings, QSignalBlocker, Signal
from PySide6.QtWidgets import QButtonGroup, QCheckBox, QDialog, QDialogButtonBox, QGroupBox, QLabel, QMessageBox, QPushButton, QRadioButton, QVBoxLayout, QWidget

from assistant.engine import WARNING_TEXT, WARNING_TITLE, HelperSwitch
from sketch_ingest.local_ai import QtSettingsAdapter
from ui_desktop import mouse
from ui_desktop.theme import dim


class SettingsDialog(QDialog):
    changed = Signal()
    helper_changed = Signal()
    ai_settings_requested = Signal()

    def __init__(self, settings: QSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self._settings = settings
        box = QVBoxLayout(self)
        group = QGroupBox("Moving the view: like in", self)
        rows = QVBoxLayout(group)
        self.buttons: dict[str, QRadioButton] = {}
        self._group = QButtonGroup(self)
        now = mouse.preset(settings.value(mouse.PRESET_KEY)).key
        for p in mouse.PRESETS.values():
            btn = QRadioButton(p.name + (" (as set at first)" if p.key == mouse.DEFAULT else ""), group)
            btn.setChecked(p.key == now)
            btn.toggled.connect(lambda on, key=p.key: on and self._save(mouse.PRESET_KEY, key))
            self._group.addButton(btn)
            self.buttons[p.key] = btn
            what = QLabel(f"Turn: {p.turn}.  Shift: {p.shift}.  Zoom: wheel.", group)
            what.setWordWrap(True)
            what.setContentsMargins(24, 0, 0, 6)
            dim(what)
            rows.addWidget(btn)
            rows.addWidget(what)
        self.chk_reversed = QCheckBox("Turn the zoom of the wheel around", group)
        self.chk_reversed.setChecked(settings.value(mouse.REVERSE_KEY, False, type=bool))
        self.chk_reversed.toggled.connect(lambda on: self._save(mouse.REVERSE_KEY, on))
        rows.addWidget(self.chk_reversed)
        note = QLabel("With each of them: a double-click with the middle button shows the whole part, and the cube at the top right turns the view.", group)
        note.setWordWrap(True)
        dim(note)
        rows.addWidget(note)
        box.addWidget(group)
        box.addWidget(self._helper_group())
        box.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self.resize(430, 470)

    def _helper_group(self) -> QGroupBox:
        """Its own switch: who agreed to the AI that reads drawings has not agreed to this one."""
        self.helper_switch = HelperSwitch(QtSettingsAdapter(self._settings))
        #: Asks before it is switched on for the first time; tests replace it
        self.confirm = self._confirm
        group = QGroupBox("AI helper: the line at the top", self)
        rows = QVBoxLayout(group)
        self.chk_helper = QCheckBox("Make holes from a typed sentence", group)
        self.chk_helper.setChecked(self.helper_switch.on)
        self.chk_helper.toggled.connect(self._on_helper)
        rows.addWidget(self.chk_helper)
        note = QLabel("An AI model on this computer reads the sentence. Nothing is sent over the internet. You always see a preview first.", group)
        note.setWordWrap(True)
        dim(note)
        rows.addWidget(note)
        self.btn_ai = QPushButton("AI Model and Download...", group)
        self.btn_ai.setAutoDefault(False)
        self.btn_ai.clicked.connect(self.ai_settings_requested)
        rows.addWidget(self.btn_ai)
        return group

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        with QSignalBlocker(self.chk_helper):  # it may have been switched on from the line
            self.chk_helper.setChecked(self.helper_switch.on)
        super().showEvent(event)

    def _on_helper(self, on: bool) -> None:
        if not on:
            self.helper_switch.turn_off()
        elif self.helper_switch.warned or self.confirm():
            self.helper_switch.turn_on()
        else:
            with QSignalBlocker(self.chk_helper):
                self.chk_helper.setChecked(False)
            return
        self.helper_changed.emit()

    def _confirm(self) -> bool:
        return QMessageBox.question(self, WARNING_TITLE, WARNING_TEXT, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def _save(self, key: str, value: object) -> None:
        self._settings.setValue(key, value)
        self._settings.sync()
        self.changed.emit()

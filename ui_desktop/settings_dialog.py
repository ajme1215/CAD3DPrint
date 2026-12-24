"""Edit > Settings: how the mouse moves the view. A change works at once and is kept for the next start."""

from __future__ import annotations

from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import QButtonGroup, QCheckBox, QDialog, QDialogButtonBox, QGroupBox, QLabel, QRadioButton, QVBoxLayout, QWidget

from ui_desktop import mouse
from ui_desktop.theme import dim


class SettingsDialog(QDialog):
    changed = Signal()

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
        box.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self.resize(430, 330)

    def _save(self, key: str, value: object) -> None:
        self._settings.setValue(key, value)
        self._settings.sync()
        self.changed.emit()

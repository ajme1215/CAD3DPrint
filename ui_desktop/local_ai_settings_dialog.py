"""Settings & one-click Local AI Setup dialog for CAD3DPrint Drawing Ingest.

Manages the persistent opt-in toggle (with mandatory AI Disclosure & Accuracy Warning),
hardware detection, SHA-256-verified runtime/model downloads strictly from official hosts,
and offline loopback-only status display.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QSettings, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sketch_ingest.local_ai import (
    AI_DISCLOSURE_MESSAGE,
    AI_DISCLOSURE_TITLE,
    ENGINE_CATALOG,
    MODEL_CATALOG,
    DownloadCancelledError,
    DownloadProgress,
    HardwareProfile,
    LocalAiSettingsManager,
    QtSettingsAdapter,
    detect_hardware_profile,
    get_default_data_dir,
    get_installed_paths,
    install_tier_bundle,
    is_tier_installed,
    list_model_tiers,
    recommend_model_tier,
)
from ui_desktop.worker_utils import release_worker
from ui_desktop.theme import main_button

_LOG = logging.getLogger("cad3dprint.local_ai_settings")


def _fmt_bytes_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GB"


class _LocalAiDownloadWorker(QThread):
    """Runs resumable SHA-256-verified downloads off the Qt UI thread."""

    progress_updated = Signal(object)
    finished_ok = Signal(object)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        install_fn: Callable[..., object],
        tier_id: str,
        engine_id: str,
        data_dir: Path,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._install_fn = install_fn
        self._tier_id = tier_id
        self._engine_id = engine_id
        self._data_dir = data_dir
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            result = self._install_fn(
                self._tier_id,
                engine_id=self._engine_id,
                data_dir=self._data_dir,
                progress_cb=lambda prog: self.progress_updated.emit(prog),
                cancel_check=self._cancel_event.is_set,
            )
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.finished_ok.emit(result)
        except DownloadCancelledError:
            self.cancelled.emit()
        except BaseException as exc:
            _LOG.error("Local AI download failed", exc_info=True)
            self.failed.emit(str(exc) or type(exc).__name__)


class _VerifyInstallWorker(QThread):
    """Verifies installed engine + GGUF SHA-256 hashes off the Qt UI thread."""

    finished_verify = Signal(bool, str)

    def __init__(
        self,
        tier_id: str,
        engine_id: str,
        data_dir: Path,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tier_id = tier_id
        self._engine_id = engine_id
        self._data_dir = data_dir

    def run(self) -> None:
        try:
            paths = get_installed_paths(
                self._tier_id,
                engine_id=self._engine_id,
                data_dir=self._data_dir,
                verify_hashes=True,
            )
            if paths is not None:
                srv, mod, mm = paths
                self.finished_verify.emit(
                    True,
                    f"SHA-256 verified OK: {srv.name}, {mod.name}, {mm.name}",
                )
            else:
                self.finished_verify.emit(
                    False,
                    f"Files missing or SHA-256 mismatch for {self._tier_id} ({self._engine_id}).",
                )
        except BaseException as exc:
            _LOG.error("Local AI verification failed", exc_info=True)
            self.finished_verify.emit(False, str(exc) or type(exc).__name__)


class LocalAiSettingsDialog(QDialog):
    """Dialog to opt in/out of Local AI Drawing Ingest and manage runtime/model downloads."""

    settings_changed = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        settings_manager: LocalAiSettingsManager | None = None,
        hardware_profile: HardwareProfile | None = None,
        install_fn: Callable[..., object] | None = None,
        disclosure_confirm_fn: Callable[[str, str], bool] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Drawing Ingest & Local AI Settings")
        self.resize(760, 680)

        self.settings_manager = (
            settings_manager if settings_manager is not None else LocalAiSettingsManager(QtSettingsAdapter(QSettings()))
        )
        self.hardware_profile = hardware_profile if hardware_profile is not None else detect_hardware_profile()
        self._install_fn = install_fn if install_fn is not None else install_tier_bundle
        self._disclosure_confirm_fn = disclosure_confirm_fn
        self._worker: _LocalAiDownloadWorker | None = None
        self._verify_worker: _VerifyInstallWorker | None = None
        self._suppress_signals = False

        self._rec_tier, self._rec_engine, self._rec_reason = recommend_model_tier(self.hardware_profile)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        # Effective Mode Banner
        self.lbl_mode_banner = QLabel(self)
        self.lbl_mode_banner.setWordWrap(True)
        self.lbl_mode_banner.setMargin(8)
        root.addWidget(self.lbl_mode_banner)

        # Consent & Persistent Toggle
        consent_box = QGroupBox("Local AI Drawing Ingest (Opt-In, Offline Loopback Only)", self)
        consent_vbox = QVBoxLayout(consent_box)
        self.chk_enable_ai = QCheckBox(
            "Enable Local AI Drawing Ingest (stays ON across sessions until turned off here)",
            consent_box,
        )
        self.chk_enable_ai.toggled.connect(self._on_toggle_ai)
        consent_vbox.addWidget(self.chk_enable_ai)

        privacy_note = QLabel(
            "Privacy guarantee: drawings, photos, and CAD files never leave your computer. "
            "Inference runs locally on 127.0.0.1 via llama-server + quantized Qwen3-VL GGUF. "
            "When turned OFF, CAD3DPrint falls back to deterministic OpenCV + Tesseract.",
            consent_box,
        )
        privacy_note.setWordWrap(True)
        privacy_note.setStyleSheet("color: #9EB0C4; font-size: 8.5pt;")
        consent_vbox.addWidget(privacy_note)
        root.addWidget(consent_box)

        # Hardware Card
        hw_box = QGroupBox("Detected Hardware && Recommendation", self)
        hw_vbox = QVBoxLayout(hw_box)
        self.lbl_hw_summary = QLabel(self._format_hardware_summary(), hw_box)
        self.lbl_hw_summary.setWordWrap(True)
        hw_vbox.addWidget(self.lbl_hw_summary)
        root.addWidget(hw_box)

        # Model Tier & Runtime Selection
        model_box = QGroupBox("Runtime Engine && Model Tier", self)
        form = QFormLayout(model_box)
        self.cmb_tier = QComboBox(model_box)
        self.cmb_tier.currentIndexChanged.connect(self._on_selection_changed)
        form.addRow("Model Tier:", self.cmb_tier)

        self.cmb_engine = QComboBox(model_box)
        self.cmb_engine.currentIndexChanged.connect(self._on_selection_changed)
        form.addRow("Server Runtime:", self.cmb_engine)

        # Storage directory row
        dir_row = QHBoxLayout()
        self.edit_data_dir = QLineEdit(model_box)
        self.edit_data_dir.setReadOnly(True)
        self.btn_browse_dir = QPushButton("Browse...", model_box)
        self.btn_browse_dir.clicked.connect(self._browse_data_dir)
        self.btn_reset_dir = QPushButton("Default", model_box)
        self.btn_reset_dir.setToolTip("Reset storage directory to default (%LOCALAPPDATA%\\CAD3DPrint\\local_ai on Windows)")
        self.btn_reset_dir.clicked.connect(self._reset_data_dir)
        dir_row.addWidget(self.edit_data_dir, 1)
        dir_row.addWidget(self.btn_browse_dir)
        dir_row.addWidget(self.btn_reset_dir)
        form.addRow("Storage Folder:", dir_row)
        root.addWidget(model_box)

        # Download & Verification Box
        dl_box = QGroupBox("Setup && SHA-256 Verification", self)
        dl_vbox = QVBoxLayout(dl_box)
        btn_row = QHBoxLayout()
        self.btn_download = main_button(QPushButton("Download / Setup Selected Model", dl_box))
        self.btn_download.clicked.connect(self.start_download)
        self.btn_cancel_download = QPushButton("Cancel Download", dl_box)
        self.btn_cancel_download.setEnabled(False)
        self.btn_cancel_download.clicked.connect(self.cancel_download)
        self.btn_verify = QPushButton("Verify Installed Files (SHA-256)", dl_box)
        self.btn_verify.clicked.connect(self.start_verify)
        btn_row.addWidget(self.btn_download)
        btn_row.addWidget(self.btn_cancel_download)
        btn_row.addWidget(self.btn_verify)
        dl_vbox.addLayout(btn_row)

        self.progress_bar = QProgressBar(dl_box)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        dl_vbox.addWidget(self.progress_bar)

        self.lbl_progress = QLabel("Idle.", dl_box)
        self.lbl_progress.setWordWrap(True)
        self.lbl_progress.setStyleSheet("color: #A8B6C6; font-size: 8.5pt;")
        dl_vbox.addWidget(self.lbl_progress)
        root.addWidget(dl_box)

        root.addStretch(1)

        # Close button row
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.btn_close = QPushButton("Close", self)
        self.btn_close.clicked.connect(self.accept)
        bottom.addWidget(self.btn_close)
        root.addLayout(bottom)

        self._populate_combos()
        self.refresh_status()

    def _format_hardware_summary(self) -> str:
        hw = self.hardware_profile
        plat = "Windows" if hw.os_platform.startswith("win") else hw.os_platform
        ram_gb = hw.total_ram_mb / 1024.0
        if hw.gpu_name:
            gpu_txt = f"{hw.gpu_name} ({hw.gpu_vram_mb / 1024.0:.1f} GB VRAM)"
        else:
            gpu_txt = "No dedicated GPU detected (CPU fallback)"
        return (
            f"<b>Platform:</b> {plat} &nbsp;|&nbsp; "
            f"<b>CPU:</b> {hw.cpu_logical_cores} logical cores &nbsp;|&nbsp; "
            f"<b>RAM:</b> {ram_gb:.1f} GB &nbsp;|&nbsp; "
            f"<b>GPU:</b> {gpu_txt}<br>"
            f"<b>Recommended:</b> {self._rec_tier.display_name} + {self._rec_engine.id}<br>"
            f"<span style='color:#9EB0C4'>{self._rec_reason}</span>"
        )

    def _platform_engine_ids(self) -> list[str]:
        plat = "win32" if self.hardware_profile.os_platform.startswith("win") else "linux"
        return [eid for eid, entry in ENGINE_CATALOG.items() if entry.platform == plat]

    def _populate_combos(self) -> None:
        self._suppress_signals = True
        try:
            prefs = self.settings_manager.load()
            data_dir = self.settings_manager.effective_data_dir()
            engine_ids = self._platform_engine_ids()
            active_engine = prefs.selected_engine_id if prefs.selected_engine_id in engine_ids else self._rec_engine.id
            active_tier = prefs.selected_tier_id if prefs.selected_tier_id in MODEL_CATALOG else self._rec_tier.id

            self.cmb_engine.clear()
            for eid in engine_ids:
                entry = ENGINE_CATALOG[eid]
                self.cmb_engine.addItem(f"{entry.id} ({entry.version_tag}) — {entry.backend.upper()}", eid)
            e_idx = self.cmb_engine.findData(active_engine)
            if e_idx >= 0:
                self.cmb_engine.setCurrentIndex(e_idx)

            self.cmb_tier.clear()
            for tier in list_model_tiers():
                installed = is_tier_installed(tier.id, engine_id=active_engine, data_dir=data_dir)
                badge = "Installed" if installed else "Not downloaded"
                size_txt = _fmt_bytes_gb(tier.total_download_bytes)
                self.cmb_tier.addItem(f"{tier.display_name} — {size_txt} [{badge}]", tier.id)
            t_idx = self.cmb_tier.findData(active_tier)
            if t_idx >= 0:
                self.cmb_tier.setCurrentIndex(t_idx)
        finally:
            self._suppress_signals = False

    def selected_tier_id(self) -> str:
        return str(self.cmb_tier.currentData() or self._rec_tier.id)

    def selected_engine_id(self) -> str:
        return str(self.cmb_engine.currentData() or self._rec_engine.id)

    def refresh_status(self) -> None:
        """Sync checkbox, storage dir text, tier install badges, and mode banner."""
        self._suppress_signals = True
        try:
            prefs = self.settings_manager.load()
            self.chk_enable_ai.setChecked(prefs.use_local_ai)
            self.edit_data_dir.setText(str(self.settings_manager.effective_data_dir()))

            cur_tier = self.selected_tier_id()
            cur_engine = self.selected_engine_id()
            data_dir = self.settings_manager.effective_data_dir()
            for idx in range(self.cmb_tier.count()):
                tid = str(self.cmb_tier.itemData(idx))
                tier = MODEL_CATALOG[tid]
                installed = is_tier_installed(tid, engine_id=cur_engine, data_dir=data_dir)
                badge = "Installed" if installed else "Not downloaded"
                self.cmb_tier.setItemText(idx, f"{tier.display_name} — {_fmt_bytes_gb(tier.total_download_bytes)} [{badge}]")

            mode, reason = self.settings_manager.resolve_effective_ingest_mode(profile=self.hardware_profile)
            if mode == "local_ai":
                style = "background:#193426; border:1px solid #2E7D52; border-radius:4px; color:#A8F0C4; font-weight:600;"
                prefix = "LOCAL AI READY (Offline 127.0.0.1)"
            elif mode == "setup_required":
                style = "background:#382C16; border:1px solid #9B7424; border-radius:4px; color:#FFD782; font-weight:600;"
                prefix = "SETUP REQUIRED"
            else:
                style = "background:#1B2838; border:1px solid #35587D; border-radius:4px; color:#B4D4F4; font-weight:600;"
                prefix = "NON-AI FALLBACK ACTIVE"
            self.lbl_mode_banner.setStyleSheet(style)
            self.lbl_mode_banner.setText(f"{prefix}: {reason}")
            self._set_busy(self.is_busy())
            if not self.is_busy():
                tier_ready = is_tier_installed(cur_tier, engine_id=cur_engine, data_dir=data_dir)
                self.btn_verify.setEnabled(tier_ready)
        finally:
            self._suppress_signals = False

    def _confirm_disclosure(self) -> bool:
        if self._disclosure_confirm_fn is not None:
            return bool(self._disclosure_confirm_fn(AI_DISCLOSURE_TITLE, AI_DISCLOSURE_MESSAGE))
        box = QMessageBox(self)
        box.setWindowTitle(AI_DISCLOSURE_TITLE)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(AI_DISCLOSURE_MESSAGE)
        btn_ok = box.addButton("I Understand — Enable Local AI", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_ok)
        box.exec()
        return box.clickedButton() is btn_ok

    def _on_toggle_ai(self, checked: bool) -> None:
        if self._suppress_signals:
            return
        if checked:
            if self.settings_manager.needs_disclosure_warning():
                if not self._confirm_disclosure():
                    self._suppress_signals = True
                    self.chk_enable_ai.setChecked(False)
                    self._suppress_signals = False
                    self.refresh_status()
                    return
            self.settings_manager.enable_local_ai(warning_acknowledged=True)
        else:
            self.settings_manager.disable_local_ai()
        self.refresh_status()
        self.settings_changed.emit()

    def _on_selection_changed(self) -> None:
        if self._suppress_signals:
            return
        self.settings_manager.set_selected_tier(self.selected_tier_id(), self.selected_engine_id())
        self.refresh_status()
        self.settings_changed.emit()

    def _browse_data_dir(self) -> None:
        start = str(self.settings_manager.effective_data_dir())
        picked = QFileDialog.getExistingDirectory(self, "Select Local AI Storage Folder", start)
        if not picked:
            return
        self.settings_manager.set_custom_data_dir(picked)
        self.refresh_status()
        self.settings_changed.emit()

    def _reset_data_dir(self) -> None:
        self.settings_manager.set_custom_data_dir("")
        self.edit_data_dir.setText(str(get_default_data_dir()))
        self.refresh_status()
        self.settings_changed.emit()

    def is_busy(self) -> bool:
        return (self._worker is not None and self._worker.isRunning()) or (
            self._verify_worker is not None and self._verify_worker.isRunning()
        )

    def _set_busy(self, busy: bool) -> None:
        self.btn_download.setEnabled(not busy)
        self.btn_cancel_download.setEnabled(self._worker is not None and self._worker.isRunning())
        self.btn_verify.setEnabled(not busy)
        self.cmb_tier.setEnabled(not busy)
        self.cmb_engine.setEnabled(not busy)
        self.btn_browse_dir.setEnabled(not busy)
        self.btn_reset_dir.setEnabled(not busy)

    def start_download(self) -> bool:
        if self.is_busy():
            return False
        tier_id = self.selected_tier_id()
        engine_id = self.selected_engine_id()
        data_dir = self.settings_manager.effective_data_dir()
        self.settings_manager.set_selected_tier(tier_id, engine_id)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.lbl_progress.setText(f"Starting download for {tier_id} ({engine_id})...")

        worker = _LocalAiDownloadWorker(self._install_fn, tier_id, engine_id, data_dir, self)
        worker.progress_updated.connect(self._on_download_progress)
        worker.finished_ok.connect(self._on_download_finished)
        worker.cancelled.connect(self._on_download_cancelled)
        worker.failed.connect(self._on_download_failed)
        self._worker = worker
        worker.start()
        self._set_busy(True)
        return True

    def cancel_download(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.lbl_progress.setText("Cancelling download (partial .part file kept for resume)...")
            self._worker.request_cancel()

    def start_verify(self) -> bool:
        if self.is_busy():
            return False
        tier_id = self.selected_tier_id()
        engine_id = self.selected_engine_id()
        data_dir = self.settings_manager.effective_data_dir()
        self.lbl_progress.setText(f"Verifying SHA-256 checksums for {tier_id}...")
        worker = _VerifyInstallWorker(tier_id, engine_id, data_dir, self)
        worker.finished_verify.connect(self._on_verify_finished)
        self._verify_worker = worker
        worker.start()
        self._set_busy(True)
        return True

    def _on_download_progress(self, prog: object) -> None:
        if not isinstance(prog, DownloadProgress):
            return
        pct = int(round(100.0 * prog.downloaded_bytes / max(1, prog.total_bytes))) if prog.total_bytes > 0 else 0
        pct = max(0, min(100, pct))
        self.progress_bar.setValue(pct)
        done_mb = prog.downloaded_bytes / (1024 ** 2)
        tot_mb = prog.total_bytes / (1024 ** 2)
        self.lbl_progress.setText(
            f"{prog.phase.title()}: {prog.artifact_name} ({done_mb:.1f} / {tot_mb:.1f} MB — {pct}%)"
        )

    def _on_download_finished(self, _result: object) -> None:
        if self._worker is not None:
            self._worker.wait(2000)
        self._worker = None
        self.progress_bar.setValue(100)
        self.lbl_progress.setText("Download complete and SHA-256 verified.")
        self.refresh_status()
        self.settings_changed.emit()

    def _on_download_cancelled(self) -> None:
        if self._worker is not None:
            self._worker.wait(2000)
        self._worker = None
        self.lbl_progress.setText("Download cancelled. Partial .part file retained for resume.")
        self.refresh_status()

    def _on_download_failed(self, message: str) -> None:
        if self._worker is not None:
            self._worker.wait(2000)
        self._worker = None
        self.lbl_progress.setText(f"Download failed: {message}")
        self.refresh_status()

    def _on_verify_finished(self, ok: bool, message: str) -> None:
        if self._verify_worker is not None:
            self._verify_worker.wait(2000)
        self._verify_worker = None
        prefix = "OK" if ok else "Check failed"
        self.lbl_progress.setText(f"{prefix}: {message}")
        self.refresh_status()

    def wait_for_idle(self, timeout_ms: int = 10000) -> bool:
        """Pump Qt events until background download/verification workers exit."""
        deadline = time.monotonic() + (timeout_ms / 1000.0)
        while self.is_busy() and time.monotonic() < deadline:
            QCoreApplication.processEvents()
            time.sleep(0.01)
        QCoreApplication.processEvents()
        return not self.is_busy()

    def _shutdown_workers(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
        # A stalled connection or a 5 GB checksum can outlast the wait: the thread then ends on its own
        release_worker(self._worker, 5000)
        release_worker(self._verify_worker, 1000)
        self._worker = None
        self._verify_worker = None

    def reject(self) -> None:
        self._shutdown_workers()
        super().reject()

    def accept(self) -> None:
        self._shutdown_workers()
        super().accept()

    def closeEvent(self, event) -> None:
        self._shutdown_workers()
        super().closeEvent(event)

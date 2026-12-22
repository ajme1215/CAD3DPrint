"""Consent, disclosure text, and persistent toggle settings for local-only AI drawing ingest."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sketch_ingest.local_ai.catalog import get_default_data_dir
from sketch_ingest.local_ai.downloader import is_tier_installed
from sketch_ingest.local_ai.hardware import (
    HardwareProfile,
    detect_hardware_profile,
    recommend_model_tier,
)

AI_DISCLOSURE_TITLE = "Enable Local AI Drawing Ingest?"

AI_DISCLOSURE_MESSAGE = (
    "CAD3DPrint can use a local vision-language model (Qwen3-VL via llama-server) to read "
    "handwritten notes, arrows, 2.5D thickness callouts, and multi-view sketches.\n\n"
    "Privacy: Everything runs 100% locally on your computer (127.0.0.1 loopback only). "
    "Your photos, drawings, and CAD files are never uploaded to the cloud. Network access is "
    "used only when you choose to download or update SHA-256-verified runtime/model files.\n\n"
    "Accuracy warning: AI interpretations and drawing suggestions are estimates that can make "
    "mistakes. Always verify every extracted dimension, hole size, and geometry detail before "
    "3D printing.\n\n"
    "Once enabled, Local AI Drawing Ingest stays ON for future sessions until you turn it off "
    "in Settings."
)

KEY_USE_LOCAL_AI = "drawing_ingest/use_local_ai"
KEY_WARNING_ACK = "drawing_ingest/ai_warning_acknowledged"
KEY_TIER_ID = "drawing_ingest/selected_tier_id"
KEY_ENGINE_ID = "drawing_ingest/selected_engine_id"
KEY_DATA_DIR = "drawing_ingest/custom_data_dir"


class SettingsStore(Protocol):
    """Minimal QSettings-compatible persistence interface."""

    def value(self, key: str, default: object = None) -> object: ...

    def setValue(self, key: str, value: object) -> None: ...

    def sync(self) -> None: ...


class JsonFileSettingsStore:
    """Plain JSON file settings store for headless/non-Qt callers and tests."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._data: dict[str, object] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            self._data = {}
            return
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            self._data = loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            self._data = {}

    def value(self, key: str, default: object = None) -> object:
        return self._data.get(key, default)

    def setValue(self, key: str, value: object) -> None:
        self._data[key] = value

    def sync(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class QtSettingsAdapter:
    """Thin adapter around a ``QSettings``-like object (duck-typed; no top-level Qt import)."""

    def __init__(self, qsettings: object) -> None:
        self._qs = qsettings

    def value(self, key: str, default: object = None) -> object:
        return self._qs.value(key, default)  # type: ignore[attr-defined]

    def setValue(self, key: str, value: object) -> None:
        self._qs.setValue(key, value)  # type: ignore[attr-defined]

    def sync(self) -> None:
        self._qs.sync()  # type: ignore[attr-defined]


def create_default_settings_store() -> SettingsStore:
    """Use ``PySide6.QtCore.QSettings`` when available, otherwise a JSON file in the data dir."""
    try:
        from PySide6.QtCore import QSettings

        return QtSettingsAdapter(QSettings())
    except ImportError:
        return JsonFileSettingsStore(get_default_data_dir() / "preferences.json")


def _coerce_bool(val: object, default: bool = False) -> bool:
    """Convert bool or QSettings INI string booleans ('true'/'false'/'1'/'0') safely."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off", ""):
            return False
    return default


@dataclass(frozen=True, slots=True)
class LocalAiPreferences:
    """Persisted user preferences for local AI drawing ingestion."""

    use_local_ai: bool = False
    ai_warning_acknowledged: bool = False
    selected_tier_id: str = ""
    selected_engine_id: str = ""
    custom_data_dir: str = ""


class LocalAiSettingsManager:
    """Manages opt-in consent, persistent toggle state, and effective drawing-ingest mode."""

    def __init__(self, store: SettingsStore | None = None) -> None:
        self._store: SettingsStore = store if store is not None else create_default_settings_store()

    def load(self) -> LocalAiPreferences:
        return LocalAiPreferences(
            use_local_ai=_coerce_bool(self._store.value(KEY_USE_LOCAL_AI, False), False),
            ai_warning_acknowledged=_coerce_bool(self._store.value(KEY_WARNING_ACK, False), False),
            selected_tier_id=str(self._store.value(KEY_TIER_ID, "") or "").strip(),
            selected_engine_id=str(self._store.value(KEY_ENGINE_ID, "") or "").strip(),
            custom_data_dir=str(self._store.value(KEY_DATA_DIR, "") or "").strip(),
        )

    def needs_disclosure_warning(self) -> bool:
        """Return True when the AI Disclosure & Accuracy Warning has not yet been acknowledged."""
        return not self.load().ai_warning_acknowledged

    def enable_local_ai(self, *, warning_acknowledged: bool = False) -> LocalAiPreferences:
        """Turn Local AI Drawing Ingest ON and persist it across launches.

        Raises ``ValueError`` if the user has not acknowledged the AI Disclosure & Accuracy Warning.
        """
        prefs = self.load()
        if not warning_acknowledged and not prefs.ai_warning_acknowledged:
            raise ValueError(
                "Local AI Drawing Ingest cannot be enabled until the AI Disclosure & Accuracy Warning is acknowledged."
            )
        self._store.setValue(KEY_USE_LOCAL_AI, True)
        self._store.setValue(KEY_WARNING_ACK, True)
        self._store.sync()
        return self.load()

    def disable_local_ai(self, *, reset_acknowledgment: bool = False) -> LocalAiPreferences:
        """Turn Local AI Drawing Ingest OFF (returning to the deterministic OpenCV + Tesseract fallback)."""
        self._store.setValue(KEY_USE_LOCAL_AI, False)
        if reset_acknowledgment:
            self._store.setValue(KEY_WARNING_ACK, False)
        self._store.sync()
        return self.load()

    def set_selected_tier(self, tier_id: str, engine_id: str = "") -> LocalAiPreferences:
        self._store.setValue(KEY_TIER_ID, tier_id.strip())
        self._store.setValue(KEY_ENGINE_ID, engine_id.strip())
        self._store.sync()
        return self.load()

    def set_custom_data_dir(self, data_dir: str | Path | None) -> LocalAiPreferences:
        self._store.setValue(KEY_DATA_DIR, str(data_dir).strip() if data_dir else "")
        self._store.sync()
        return self.load()

    def effective_data_dir(self) -> Path:
        custom = self.load().custom_data_dir
        if custom:
            return Path(custom).expanduser().resolve()
        return get_default_data_dir()

    def resolve_effective_ingest_mode(
        self,
        *,
        profile: HardwareProfile | None = None,
    ) -> tuple[str, str]:
        """Resolve which ingest path should run: ``non_ai_fallback``, ``local_ai``, or ``setup_required``."""
        prefs = self.load()
        if not prefs.use_local_ai:
            return (
                "non_ai_fallback",
                "Local AI Drawing Ingest is turned off; using deterministic OpenCV + Tesseract fallback.",
            )

        tier_id = prefs.selected_tier_id
        engine_id: str | None = prefs.selected_engine_id or None
        if not tier_id:
            hw = profile if profile is not None else detect_hardware_profile()
            tier, rec_engine, _ = recommend_model_tier(hw)
            tier_id = tier.id
            if engine_id is None:
                engine_id = rec_engine.id

        data_dir = self.effective_data_dir()
        if is_tier_installed(tier_id, engine_id=engine_id, data_dir=data_dir):
            return (
                "local_ai",
                f"Local AI ready ({tier_id}, offline 127.0.0.1 loopback).",
            )
        return (
            "setup_required",
            f"Local AI is enabled, but runtime/model files for {tier_id} are not downloaded yet in {data_dir}.",
        )

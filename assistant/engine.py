"""Starts the local model for the helper, asks it, and stops it again. No window in here; the program calls ``ask`` from another thread.

One model fits on most graphics cards: the helper's is stopped as soon as a drawing is read (``LlamaServerManager(gives_way=True)``), and while
one is being read the helper says so. Two switches, one for drawings and one for this, share the downloaded model and nothing else.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from assistant.order import Order
from assistant.question import Client, ask, tidy
from sketch_ingest.local_ai import (
    HardwareProfile,
    LlamaServerConfig,
    LlamaServerManager,
    LocalAiRuntimeError,
    LocalAiSettingsManager,
    LocalVlmClient,
    detect_hardware_profile,
    get_engine_entry,
    get_installed_paths,
    recommend_model_tier,
)
from sketch_ingest.local_ai.runtime import another_model_runs
from sketch_ingest.local_ai.settings import SettingsStore, _coerce_bool, create_default_settings_store

KEY_ON = "helper/use_local_ai"
KEY_WARNED = "helper/ai_warning_acknowledged"
#: So long after the last sentence the model is stopped, to free the graphics card
IDLE_S = 300.0
START_LIMIT_S = 90.0
REPLY_LIMIT_S = 45.0
REPLY_LIMIT_CPU_S = 240.0

WARNING_TITLE = "Switch on the AI helper?"
WARNING_TEXT = (
    "Type what you want, such as \"add a 5 mm hole in each corner\". A language model turns the sentence into an order for the Hole tool.\n\n"
    "Privacy: the model runs on this computer. Your sentences and your part never leave it.\n\n"
    "It can misunderstand you. So you always see first what was understood and where the holes go, and nothing changes before you press OK. "
    "Check the sizes before you print.\n\n"
    "It stays on until you switch it off in Edit > Settings. The AI that reads drawings has a switch of its own."
)


class HelperCancelled(Exception):
    """The user pressed Cancel, or the program needed the graphics card for a drawing."""


class HelperNotReady(Exception):
    """The model is not downloaded, or cannot run now. The text says why, in plain words."""


class HelperNoModel(HelperNotReady):
    """The model has to be downloaded first."""


class HelperSwitch:
    """On or off, and whether the warning was read. Off at first."""

    def __init__(self, store: SettingsStore | None = None) -> None:
        self._store = store if store is not None else create_default_settings_store()

    @property
    def on(self) -> bool:
        return self.warned and _coerce_bool(self._store.value(KEY_ON, False))

    @property
    def warned(self) -> bool:
        return _coerce_bool(self._store.value(KEY_WARNED, False))

    def turn_on(self) -> None:
        """Only after the warning was read and accepted."""
        self._store.setValue(KEY_WARNED, True)
        self._store.setValue(KEY_ON, True)
        self._store.sync()

    def turn_off(self) -> None:
        self._store.setValue(KEY_ON, False)
        self._store.sync()


class HelperEngine:
    """``ask`` blocks and belongs in another thread; everything else can be called from anywhere."""

    def __init__(
        self,
        store: SettingsStore | None = None,
        *,
        make_server: Callable[[LlamaServerConfig], LlamaServerManager] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = LocalAiSettingsManager(store)
        self._make_server = make_server or (lambda config: LlamaServerManager(config, gives_way=True))
        self._clock = clock
        self._lock = threading.Lock()
        self._server: LlamaServerManager | None = None
        self._round = 0  # goes up with every stop: an answer from before does not count
        self._asking = False
        self._last_used = 0.0
        self._hardware: HardwareProfile | None = None

    # -- what is there ------------------------------------------------------------------------------------------------------------------

    def _config(self) -> LlamaServerConfig | None:
        """The model that is chosen in the AI settings, or else the one that suits this computer; None if it is not downloaded."""
        if self._hardware is None:
            self._hardware = detect_hardware_profile()  # asks other programs, which can take seconds: once, and not in the window's thread
        prefs, hw = self._settings.load(), self._hardware
        tier, engine, _why = recommend_model_tier(hw)
        tier_id, engine_id = prefs.selected_tier_id or tier.id, prefs.selected_engine_id or engine.id
        try:
            paths = get_installed_paths(tier_id, engine_id=engine_id, data_dir=self._settings.effective_data_dir())
            gpu = get_engine_entry(engine_id).backend == "vulkan"
        except (KeyError, ValueError):
            return None  # a name from another version of the program
        if paths is None:
            return None
        binary, model, mmproj = paths
        threads = None if gpu else max(1, hw.cpu_logical_cores // 2)
        return LlamaServerConfig(binary, model, mmproj, n_gpu_layers=-1 if gpu else 0, threads=threads, startup_timeout_s=START_LIMIT_S)

    @property
    def downloaded(self) -> bool:
        return self._config() is not None

    @property
    def running(self) -> bool:
        server = self._server
        return server is not None and server.is_running()

    # -- asking -------------------------------------------------------------------------------------------------------------------------

    def ask(self, sentence: str, unit: str = "mm") -> Order:
        """The checked order. ``ValueError``: nothing or too much was typed. ``HelperNotReady``, ``HelperCancelled``: see there."""
        sentence = tidy(sentence)
        with self._lock:
            if self._asking:
                raise HelperNotReady("The helper is still thinking about the last sentence.")
            self._asking, now = True, self._round
        try:
            return ask(self._client(now), sentence, unit)
        except LocalAiRuntimeError as exc:
            self._raise_if_stopped(now)
            if not self.running:
                self.stop()
            raise HelperNotReady("The AI on this computer did not answer. Try again; if it stays like this, look at Edit > Settings.") from exc
        finally:
            with self._lock:
                self._asking = False
            self._last_used = self._clock()

    def _client(self, now: int) -> Client:
        config = self._config()
        if config is None:
            raise HelperNoModel("The AI model is not on this computer yet.")
        if another_model_runs(self._server):
            raise HelperNotReady("A drawing is being read. Try again when it is done.")
        with self._lock:
            self._raise_if_stopped(now)
            if self._server is None or not self._server.is_running() or self._server.config != config or self._server.gave_way:
                old, self._server = self._server, self._make_server(config)
            else:
                old = None
            server = self._server
        if old is not None:
            old.stop()
        try:
            url = server.start(lambda: self._round != now)
        finally:
            if self._round != now:
                server.stop()  # it was cancelled before there was a process to stop
        self._raise_if_stopped(now)
        return LocalVlmClient(url, timeout_s=REPLY_LIMIT_S if config.n_gpu_layers else REPLY_LIMIT_CPU_S)

    def _raise_if_stopped(self, now: int) -> None:
        if self._round != now:
            raise HelperCancelled("Cancelled.")
        if self._server is not None and self._server.gave_way:
            raise HelperCancelled("The helper stopped because a drawing is being read.")

    # -- stopping -----------------------------------------------------------------------------------------------------------------------

    def stop(self) -> None:
        """Ends the model, also in the middle of an answer; ``ask`` then raises ``HelperCancelled``."""
        with self._lock:
            self._round += 1
            server, self._server = self._server, None
        if server is not None:
            server.stop(timeout_s=1.0)

    def stop_if_idle(self) -> bool:
        """Called now and then: the model ends when nothing was asked for ``IDLE_S``."""
        if self._server is None or self._asking or self._clock() - self._last_used < IDLE_S:
            return False
        self.stop()
        return True

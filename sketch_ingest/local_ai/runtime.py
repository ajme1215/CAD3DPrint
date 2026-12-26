"""Loopback-locked llama-server subprocess lifecycle manager and schema-constrained VLM client."""

from __future__ import annotations

import atexit
import base64
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import weakref
from collections.abc import Sequence
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

from sketch_ingest.image_files import read_image

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

_LIVE_MANAGERS: weakref.WeakSet[LlamaServerManager] = weakref.WeakSet()


class LocalAiPrivacyError(ValueError):
    """Raised whenever a host or URL attempts to point local AI traffic off loopback."""


class LocalAiRuntimeError(RuntimeError):
    """Raised when llama-server fails to start, stops unexpectedly, or returns invalid output."""


def assert_loopback_host(host: str) -> str:
    """Validate that ``host`` is strictly a loopback address."""
    cleaned = host.strip().strip("[]").lower()
    if cleaned not in LOOPBACK_HOSTS:
        raise LocalAiPrivacyError(
            f"Refusing non-loopback host {host!r}; local AI inference is restricted to 127.0.0.1/localhost/::1."
        )
    return cleaned


def assert_loopback_url(url: str) -> str:
    """Validate that ``url`` is plain HTTP targeting a loopback host with no credentials."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "http":
        raise LocalAiPrivacyError(
            f"Refusing non-http local AI URL scheme in {url!r}; only http:// loopback URLs are allowed."
        )
    if parsed.username or parsed.password:
        raise LocalAiPrivacyError(f"Refusing local AI URL with embedded credentials: {url!r}")
    host = (parsed.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        raise LocalAiPrivacyError(
            f"Refusing non-loopback local AI URL {url!r}; user photos may never leave this machine."
        )
    return url


def _format_host_for_url(host: str) -> str:
    return f"[{host}]" if ":" in host else host


def find_free_loopback_port() -> int:
    """Reserve and return an ephemeral TCP port bound to 127.0.0.1."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_direct_opener() -> urllib.request.OpenerDirector:
    """Create an HTTP opener that bypasses system/env proxies (HTTP_PROXY, HTTPS_PROXY)."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True, slots=True)
class LlamaServerConfig:
    """Launch configuration for the managed local llama-server subprocess."""

    server_binary: Path
    model_path: Path
    mmproj_path: Path
    host: str = "127.0.0.1"
    port: int = 0
    ctx_size: int = 8192
    n_gpu_layers: int = -1
    threads: int | None = None
    startup_timeout_s: float = 90.0


class LlamaServerManager:
    """Manages a single loopback-bound llama-server subprocess with clean shutdown guarantees."""

    def __init__(self, config: LlamaServerConfig, *, gives_way: bool = False) -> None:
        """``gives_way``: this one is stopped when another one starts (only one model fits on most graphics cards)."""
        self.config = config
        self.gives_way = gives_way
        self.gave_way = False  # it was stopped for another one
        assert_loopback_host(config.host)
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file = None
        self._port: int = 0
        self._base_url: str = ""
        self._opener = _make_direct_opener()
        self._watcher: subprocess.Popen[bytes] | None = None

    @property
    def port(self) -> int:
        return self._port

    @property
    def base_url(self) -> str:
        return self._base_url

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _build_command(self, host: str, port: int) -> list[str]:
        cmd = [
            str(self.config.server_binary),
            "--model",
            str(self.config.model_path),
            "--mmproj",
            str(self.config.mmproj_path),
            "--host",
            host,
            "--port",
            str(port),
            "--ctx-size",
            str(int(self.config.ctx_size)),
            "--n-gpu-layers",
            str(int(self.config.n_gpu_layers)),
            "--jinja",
            "--no-webui",
        ]
        if self.config.threads is not None and int(self.config.threads) > 0:
            cmd.extend(["--threads", str(int(self.config.threads))])
        return cmd

    def _read_log_tail(self, max_bytes: int = 4096) -> str:
        if self._log_file is None:
            return ""
        try:
            self._log_file.flush()
            self._log_file.seek(0, os.SEEK_END)
            size = self._log_file.tell()
            self._log_file.seek(max(0, size - max_bytes))
            return self._log_file.read().decode("utf-8", errors="replace").strip()
        except OSError:
            return ""

    def _watch(self) -> None:
        """Should this program crash or be killed, its end of the pipe closes, and a tiny shell process ends the model. (Not on Windows.)"""
        if os.name == "nt" or self._proc is None:
            return
        try:
            self._watcher = subprocess.Popen(
                ["/bin/sh", "-c", f"cat >/dev/null; kill -9 {self._proc.pid}"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
            )
        except OSError:
            self._watcher = None  # the model works without it

    def _end_watch(self) -> None:
        watcher, self._watcher = self._watcher, None
        if watcher is not None:
            watcher.kill()  # before its pipe is closed: the number of the process may belong to another one by now
            watcher.wait()
            if watcher.stdin is not None:
                watcher.stdin.close()

    def start(self, cancelled: Callable[[], bool] = lambda: False) -> str:
        """Start llama-server on loopback, wait until ``/health`` reports OK, and return base URL. ``cancelled``: asked when the process is
        there, for a stop that came before there was anything to stop."""
        if self.is_running() and self._base_url:
            return self._base_url

        _LIVE_MANAGERS.add(self)  # from now on another one can see it, and stop it if it gives way
        for other in list(_LIVE_MANAGERS):
            if other is not self and other.gives_way:
                other.gave_way = True
                other.stop()

        host = assert_loopback_host(self.config.host)
        for label, path in (
            ("server binary", self.config.server_binary),
            ("model GGUF", self.config.model_path),
            ("mmproj GGUF", self.config.mmproj_path),
        ):
            if not Path(path).is_file():
                raise LocalAiRuntimeError(f"Local AI {label} not found: {path}")

        port = int(self.config.port) if int(self.config.port) > 0 else find_free_loopback_port()
        base_url = f"http://{_format_host_for_url(host)}:{port}"
        assert_loopback_url(base_url)

        env = os.environ.copy()
        lib_dir = str(Path(self.config.server_binary).resolve().parent)
        if os.name != "nt":
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else lib_dir

        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._log_file = tempfile.TemporaryFile(mode="w+b")
        try:
            self._proc = subprocess.Popen(
                self._build_command(host, port),
                cwd=lib_dir,
                env=env,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )
        except OSError as exc:
            self._close_log()
            raise LocalAiRuntimeError(f"Failed to launch llama-server: {exc}") from exc

        self._port = port
        self._base_url = base_url
        self._watch()
        if self.gave_way or cancelled():
            self.stop()
            raise LocalAiRuntimeError("llama-server was stopped while it was starting.")

        health_url = assert_loopback_url(f"{base_url}/health")
        deadline = time.monotonic() + float(self.config.startup_timeout_s)
        proc = self._proc
        while time.monotonic() < deadline:
            if self._proc is not proc:
                raise LocalAiRuntimeError("llama-server was stopped while it was starting.")
            if proc.poll() is not None:
                code = proc.returncode
                tail = self._read_log_tail()
                self.stop()
                detail = f"\n{tail}" if tail else ""
                raise LocalAiRuntimeError(f"llama-server exited early with code {code}.{detail}")
            try:
                req = urllib.request.Request(health_url, method="GET")
                with self._opener.open(req, timeout=2.0) as resp:
                    if int(getattr(resp, "status", 200)) == 200:
                        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                        if isinstance(payload, dict) and payload.get("status") == "ok":
                            return base_url
            except (urllib.error.URLError, json.JSONDecodeError, TimeoutError, OSError):
                pass
            time.sleep(0.15)

        tail = self._read_log_tail()
        self.stop()
        detail = f"\n{tail}" if tail else ""
        raise LocalAiRuntimeError(
            f"Timed out waiting {self.config.startup_timeout_s:.1f}s for llama-server /health.{detail}"
        )

    def _close_log(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

    def stop(self, timeout_s: float = 5.0) -> None:
        """Terminate the managed subprocess cleanly and close its log file."""
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    pass
            except OSError:
                pass
        self._end_watch()
        self._close_log()
        self._port = 0
        self._base_url = ""
        _LIVE_MANAGERS.discard(self)

    def __enter__(self) -> LlamaServerManager:
        self.start()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()


def another_model_runs(than: LlamaServerManager | None = None) -> bool:
    """Is a model running that does not give way, such as the one that reads a drawing?"""
    return any(m is not than and not m.gives_way and m.is_running() for m in list(_LIVE_MANAGERS))


def _cleanup_live_managers() -> None:
    for manager in list(_LIVE_MANAGERS):
        manager.stop(timeout_s=2.0)


atexit.register(_cleanup_live_managers)


def encode_image_data_url(image: Path | bytes | np.ndarray, *, max_side_px: int = 1600) -> str:
    """Decode, optionally downscale, and re-encode an image as a clean EXIF-free PNG data URL."""
    if isinstance(image, Path):
        arr = read_image(image)
        if arr is None:
            raise LocalAiRuntimeError(f"Failed to decode image for local VLM: {image}")
    elif isinstance(image, (bytes, bytearray)):
        buf = np.frombuffer(image, dtype=np.uint8)
        arr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if arr is None:
            raise LocalAiRuntimeError("Failed to decode raw image bytes for local VLM.")
    elif isinstance(image, np.ndarray):
        arr = image
    else:
        raise TypeError(f"Unsupported image input type: {type(image).__name__}")

    if arr.ndim == 2:
        h, w = arr.shape
    else:
        h, w = arr.shape[:2]
    max_dim = max(h, w)
    if max_side_px > 0 and max_dim > max_side_px:
        scale = float(max_side_px) / float(max_dim)
        arr = cv2.resize(
            arr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    ok, png_buf = cv2.imencode(".png", arr)
    if not ok:
        raise LocalAiRuntimeError("Failed to PNG-encode image for local VLM request.")
    b64 = base64.b64encode(png_buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class LocalVlmClient:
    """HTTP client targeting only a loopback llama-server ``/v1/chat/completions`` endpoint."""

    def __init__(self, base_url: str, *, timeout_s: float = 120.0) -> None:
        self.base_url = assert_loopback_url(base_url.rstrip("/"))
        self.timeout_s = float(timeout_s)
        self._opener = _make_direct_opener()

    def health_check(self, timeout_s: float = 5.0) -> bool:
        url = assert_loopback_url(f"{self.base_url}/health")
        try:
            req = urllib.request.Request(url, method="GET")
            with self._opener.open(req, timeout=timeout_s) as resp:
                if int(getattr(resp, "status", 200)) != 200:
                    return False
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                return isinstance(data, dict) and data.get("status") == "ok"
        except (urllib.error.URLError, json.JSONDecodeError, TimeoutError, OSError):
            return False

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        images: Sequence[Path | bytes | np.ndarray] = (),
        json_schema: dict[str, object],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        max_side_px: int = 1600,
    ) -> dict[str, object]:
        """Send a multimodal chat completion constrained by ``json_schema`` and validate top-level keys."""
        url = assert_loopback_url(f"{self.base_url}/v1/chat/completions")
        # Images go first: a follow-up question about the same picture then reuses the server's cached reading of
        # it, which is most of the time on a CPU.
        user_content: list[dict[str, object]] = []
        for img in images:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": encode_image_data_url(img, max_side_px=max_side_px)},
                }
            )
        user_content.append({"type": "text", "text": user_prompt})

        body = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": float(temperature),
            "seed": 42,
            "max_tokens": int(max_tokens),
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "drawing_response",
                    "strict": True,
                    "schema": json_schema,
                },
            },
        }
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
            raise LocalAiRuntimeError(
                f"Local VLM request failed: HTTP {exc.code} {exc.reason} {err_body}".strip()
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LocalAiRuntimeError(f"Local VLM request failed: {exc}") from exc

        try:
            envelope = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise LocalAiRuntimeError(f"Local VLM returned non-JSON HTTP response: {exc}") from exc

        try:
            content = envelope["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LocalAiRuntimeError(f"Unexpected local VLM response structure: {envelope!r}") from exc

        if not isinstance(content, str):
            raise LocalAiRuntimeError(f"Expected JSON string message content, got {type(content).__name__}.")

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LocalAiRuntimeError(f"Local VLM message content is not valid JSON: {exc}") from exc

        if not isinstance(parsed, dict):
            raise LocalAiRuntimeError(f"Expected JSON object from local VLM, got {type(parsed).__name__}.")

        required = json_schema.get("required", ())
        if isinstance(required, (list, tuple)):
            missing = [k for k in required if k not in parsed]
            if missing:
                raise LocalAiRuntimeError(f"Local VLM JSON response missing required key(s): {missing}")

        return parsed

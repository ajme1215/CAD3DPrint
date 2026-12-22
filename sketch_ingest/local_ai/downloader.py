"""Resumable SHA-256-verified downloader and safe extractor for local AI runtime and GGUF models."""

from __future__ import annotations

import hashlib
import os
import stat
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from sketch_ingest.local_ai.catalog import (
    ALLOWED_DOWNLOAD_HOSTS,
    ArtifactSpec,
    EngineCatalogEntry,
    get_default_data_dir,
    get_engine_entry,
    get_model_tier,
    validate_artifact_filename,
    validate_artifact_spec,
    validate_download_url,
)
from sketch_ingest.local_ai.hardware import detect_hardware_profile, recommend_model_tier

_CHUNK_BYTES = 256 * 1024


class DownloadError(RuntimeError):
    """Raised when downloading or extracting a local AI artifact fails."""


class DownloadCancelledError(DownloadError):
    """Raised when the caller cancels an in-progress download (partial ``.part`` file is kept)."""


class ChecksumMismatchError(DownloadError):
    """Raised when a downloaded file's SHA-256 does not match the catalog checksum."""


@dataclass(frozen=True, slots=True)
class DownloadProgress:
    """Progress notification emitted while downloading, verifying, or extracting."""

    artifact_name: str
    downloaded_bytes: int
    total_bytes: int
    phase: str  # "downloading" | "verifying" | "extracting" | "ready"


ProgressCallback = Callable[[DownloadProgress], None]
CancelCheck = Callable[[], bool]


def _assert_test_loopback_url(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() not in ("http", "https") or host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"allow_loopback_for_tests only permits loopback URLs, got: {url!r}")
    if parsed.username or parsed.password:
        raise ValueError(f"Download URL must not contain credentials: {url!r}")
    return url


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect stays on HTTPS and allowlisted hosts (or loopback in tests)."""

    def __init__(self, *, allow_loopback_for_tests: bool) -> None:
        super().__init__()
        self._allow_loopback = allow_loopback_for_tests

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        if self._allow_loopback:
            _assert_test_loopback_url(newurl)
        else:
            validate_download_url(newurl, allowed_hosts=ALLOWED_DOWNLOAD_HOSTS)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_default_opener(*, allow_loopback_for_tests: bool) -> urllib.request.OpenerDirector:
    handlers: list[object] = [_SafeRedirectHandler(allow_loopback_for_tests=allow_loopback_for_tests)]
    if allow_loopback_for_tests:
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)  # type: ignore[arg-type]


def _emit(cb: ProgressCallback | None, name: str, done: int, total: int, phase: str) -> None:
    if cb is not None:
        cb(DownloadProgress(artifact_name=name, downloaded_bytes=int(done), total_bytes=int(total), phase=phase))


def verify_sha256(file_path: Path, expected_sha256: str, *, chunk_size: int = 1024 * 1024) -> bool:
    """Stream-hash ``file_path`` and compare against lowercase hex ``expected_sha256``."""
    if not file_path.is_file():
        return False
    expected = expected_sha256.strip().lower()
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower() == expected


def _content_range_start(header_value: str | None) -> int | None:
    if not header_value:
        return None
    text = header_value.strip()
    if not text.lower().startswith("bytes "):
        return None
    rng = text[6:].split("/", 1)[0].strip()
    start_s, sep, _ = rng.partition("-")
    if not sep or not start_s.isdigit():
        return None
    return int(start_s)


def download_artifact(
    artifact: ArtifactSpec,
    dest_dir: Path,
    *,
    progress_cb: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
    opener: urllib.request.OpenerDirector | None = None,
    allow_loopback_for_tests: bool = False,
    timeout_s: float = 30.0,
) -> Path:
    """Download ``artifact`` into ``dest_dir`` with ``.part`` resume and SHA-256 verification."""
    if allow_loopback_for_tests:
        validate_artifact_filename(artifact.filename)
        _assert_test_loopback_url(artifact.url)
        if int(artifact.size_bytes) <= 0:
            raise ValueError(f"Artifact size_bytes must be positive: {artifact.size_bytes!r}")
    else:
        validate_artifact_spec(artifact)

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / artifact.filename
    part_path = dest_dir / f"{artifact.filename}.part"
    total_expected = int(artifact.size_bytes)

    if dest_path.is_file() and dest_path.stat().st_size == total_expected:
        _emit(progress_cb, artifact.filename, total_expected, total_expected, "verifying")
        if verify_sha256(dest_path, artifact.sha256):
            _emit(progress_cb, artifact.filename, total_expected, total_expected, "ready")
            return dest_path

    if cancel_check is not None and cancel_check():
        raise DownloadCancelledError(f"Download cancelled before starting {artifact.filename}.")

    active_opener = opener or _build_default_opener(allow_loopback_for_tests=allow_loopback_for_tests)
    resume_from = part_path.stat().st_size if part_path.is_file() else 0
    if resume_from > total_expected:
        part_path.unlink(missing_ok=True)
        resume_from = 0

    for attempt in range(2):
        headers = {"User-Agent": "CAD3DPrint-LocalAI/1.0"}
        use_range = resume_from > 0 and attempt == 0
        if use_range:
            headers["Range"] = f"bytes={resume_from}-"
        req = urllib.request.Request(artifact.url, headers=headers)

        try:
            resp = active_opener.open(req, timeout=timeout_s)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and use_range:
                if part_path.is_file() and part_path.stat().st_size == total_expected:
                    break
                part_path.unlink(missing_ok=True)
                resume_from = 0
                continue
            raise DownloadError(f"Failed to download {artifact.filename}: HTTP {exc.code} {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise DownloadError(f"Failed to download {artifact.filename}: {exc}") from exc

        with resp:
            status = int(getattr(resp, "status", None) or resp.getcode() or 200)
            content_range = resp.headers.get("Content-Range") if hasattr(resp, "headers") else None
            range_start = _content_range_start(content_range)
            if use_range and status == 206 and range_start == resume_from:
                mode = "ab"
                downloaded = resume_from
            else:
                mode = "wb"
                downloaded = 0

            with part_path.open(mode) as fh:
                _emit(progress_cb, artifact.filename, downloaded, total_expected, "downloading")
                while True:
                    if cancel_check is not None and cancel_check():
                        raise DownloadCancelledError(f"Download cancelled for {artifact.filename}.")
                    try:
                        chunk = resp.read(_CHUNK_BYTES)
                    except (TimeoutError, OSError) as exc:
                        raise DownloadError(f"Network error while reading {artifact.filename}: {exc}") from exc
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    _emit(progress_cb, artifact.filename, downloaded, max(total_expected, downloaded), "downloading")
        if downloaded < total_expected:
            # A dropped connection ends the stream early without an error: keep the .part file, so the next
            # try resumes instead of failing the checksum and starting a multi-GB download again.
            raise DownloadError(
                f"The connection ended before {artifact.filename} was complete. "
                "Click Download again to continue where it stopped."
            )
        break

    if cancel_check is not None and cancel_check():
        raise DownloadCancelledError(f"Download cancelled for {artifact.filename}.")

    _emit(progress_cb, artifact.filename, part_path.stat().st_size if part_path.is_file() else 0, total_expected, "verifying")
    if not verify_sha256(part_path, artifact.sha256):
        part_path.unlink(missing_ok=True)
        raise ChecksumMismatchError(
            f"SHA-256 verification failed for {artifact.filename}. Partial file removed; please retry."
        )

    os.replace(part_path, dest_path)
    _emit(progress_cb, artifact.filename, total_expected, total_expected, "ready")
    return dest_path


def _is_within_dir(base_dir: Path, target: Path) -> bool:
    base_res = base_dir.resolve()
    target_res = target.resolve()
    try:
        target_res.relative_to(base_res)
        return True
    except ValueError:
        return False


def _validate_archive_member_path(member_name: str, extract_dir: Path) -> Path:
    if not member_name or "\x00" in member_name:
        raise DownloadError(f"Unsafe archive member name: {member_name!r}")
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise DownloadError(f"Archive contains absolute path member: {member_name!r}")
    parts = [p for p in normalized.split("/") if p]
    if ".." in parts:
        raise DownloadError(f"Archive member escapes destination directory: {member_name!r}")
    dest = extract_dir.joinpath(*parts)
    if not _is_within_dir(extract_dir, dest):
        raise DownloadError(f"Archive member escapes destination directory: {member_name!r}")
    return dest


def _mark_posix_executable(path: Path) -> None:
    if os.name == "nt" or not path.is_file():
        return
    try:
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass


def extract_engine_archive(archive_path: Path, extract_dir: Path, expected_binary_name: str) -> Path:
    """Safely extract a ``.zip`` or ``.tar.gz`` runtime archive and return the server binary path."""
    validate_artifact_filename(expected_binary_name)
    extract_dir.mkdir(parents=True, exist_ok=True)
    lower_name = archive_path.name.lower()

    if lower_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                unix_mode = (info.external_attr >> 16) & 0o170000
                if unix_mode == stat.S_IFLNK:
                    raise DownloadError(f"Zip archive contains disallowed symlink: {info.filename!r}")
                target = _validate_archive_member_path(info.filename, extract_dir)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    while True:
                        chunk = src.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        dst.write(chunk)
                if os.name != "nt" and ((info.external_attr >> 16) & 0o111):
                    _mark_posix_executable(target)
    elif lower_name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                target = _validate_archive_member_path(member.name, extract_dir)
                if member.issym() or member.islnk():
                    link_dest = (
                        Path(member.linkname)
                        if os.path.isabs(member.linkname)
                        else (target.parent / member.linkname)
                    )
                    if not _is_within_dir(extract_dir, link_dest):
                        raise DownloadError(
                            f"Tar archive symlink escapes destination: {member.name!r} -> {member.linkname!r}"
                        )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists() or target.is_symlink():
                        target.unlink()
                    if member.issym():
                        os.symlink(member.linkname, target)
                    else:
                        os.link(link_dest, target)
                    continue
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                with extracted, target.open("wb") as dst:
                    while True:
                        chunk = extracted.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        dst.write(chunk)
                if os.name != "nt" and (member.mode & 0o111):
                    _mark_posix_executable(target)
    else:
        raise DownloadError(f"Unsupported engine archive format: {archive_path.name!r}")

    matches = sorted(p for p in extract_dir.rglob(expected_binary_name) if p.is_file())
    if not matches:
        raise DownloadError(f"Extracted archive {archive_path.name!r} does not contain {expected_binary_name!r}.")
    binary_path = matches[0].resolve()
    if not _is_within_dir(extract_dir, binary_path):
        raise DownloadError(f"Resolved binary escapes extract directory: {binary_path}")
    _mark_posix_executable(binary_path)
    if os.name != "nt":
        for sibling in binary_path.parent.iterdir():
            if sibling.is_file() and (sibling.name.startswith("llama-") or ".so" in sibling.name):
                _mark_posix_executable(sibling)
    return binary_path


def _find_engine_binary(engine_dir: Path, expected_binary_name: str) -> Path | None:
    if not engine_dir.is_dir():
        return None
    direct = engine_dir / expected_binary_name
    if direct.is_file():
        return direct.resolve()
    matches = sorted(p for p in engine_dir.rglob(expected_binary_name) if p.is_file())
    if matches:
        return matches[0].resolve()
    return None


def _candidate_engine_entries(engine_id: str | None) -> list[EngineCatalogEntry]:
    if engine_id is not None:
        return [get_engine_entry(engine_id)]
    plat = "win" if (sys.platform == "win32" or os.name == "nt") else "linux"
    return [get_engine_entry(f"{plat}-vulkan-x64"), get_engine_entry(f"{plat}-cpu-x64")]


def get_installed_paths(
    tier_id: str,
    *,
    engine_id: str | None = None,
    data_dir: Path | None = None,
    verify_hashes: bool = False,
) -> tuple[Path, Path, Path] | None:
    """Return ``(server_binary, model_path, mmproj_path)`` if installed, else ``None``."""
    base = Path(data_dir) if data_dir is not None else get_default_data_dir()
    tier = get_model_tier(tier_id)
    model_path = base / "models" / tier.model_artifact.filename
    mmproj_path = base / "models" / tier.mmproj_artifact.filename
    if not model_path.is_file() or not mmproj_path.is_file():
        return None
    if model_path.stat().st_size != int(tier.model_artifact.size_bytes):
        return None
    if mmproj_path.stat().st_size != int(tier.mmproj_artifact.size_bytes):
        return None

    server_binary: Path | None = None
    for entry in _candidate_engine_entries(engine_id):
        eng_dir = base / "engines" / entry.id / entry.version_tag
        found = _find_engine_binary(eng_dir, entry.server_binary_name)
        if found is not None:
            server_binary = found
            break
    if server_binary is None:
        return None

    if verify_hashes:
        if not verify_sha256(model_path, tier.model_artifact.sha256):
            return None
        if not verify_sha256(mmproj_path, tier.mmproj_artifact.sha256):
            return None
    return (server_binary, model_path.resolve(), mmproj_path.resolve())


def is_tier_installed(
    tier_id: str,
    *,
    engine_id: str | None = None,
    data_dir: Path | None = None,
    verify_hashes: bool = False,
) -> bool:
    """Return True if the runtime binary and both GGUF files for ``tier_id`` are present."""
    return (
        get_installed_paths(tier_id, engine_id=engine_id, data_dir=data_dir, verify_hashes=verify_hashes)
        is not None
    )


def install_tier_bundle(
    tier_id: str,
    *,
    engine_id: str | None = None,
    data_dir: Path | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
    opener: urllib.request.OpenerDirector | None = None,
    allow_loopback_for_tests: bool = False,
) -> tuple[Path, Path, Path]:
    """Download and verify the engine archive plus model/mmproj GGUF pair for ``tier_id``."""
    base = Path(data_dir) if data_dir is not None else get_default_data_dir()
    tier = get_model_tier(tier_id)
    if engine_id is not None:
        engine = get_engine_entry(engine_id)
    else:
        _, engine, _ = recommend_model_tier(detect_hardware_profile())

    engine_dir = base / "engines" / engine.id / engine.version_tag
    existing_bin = _find_engine_binary(engine_dir, engine.server_binary_name)
    if existing_bin is None:
        archive_path = download_artifact(
            engine.artifact,
            base / "downloads",
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            opener=opener,
            allow_loopback_for_tests=allow_loopback_for_tests,
        )
        _emit(progress_cb, engine.artifact.filename, engine.artifact.size_bytes, engine.artifact.size_bytes, "extracting")
        existing_bin = extract_engine_archive(archive_path, engine_dir, engine.server_binary_name)
        _emit(progress_cb, engine.artifact.filename, engine.artifact.size_bytes, engine.artifact.size_bytes, "ready")

    models_dir = base / "models"
    model_path = download_artifact(
        tier.model_artifact,
        models_dir,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
        opener=opener,
        allow_loopback_for_tests=allow_loopback_for_tests,
    )
    mmproj_path = download_artifact(
        tier.mmproj_artifact,
        models_dir,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
        opener=opener,
        allow_loopback_for_tests=allow_loopback_for_tests,
    )
    return (existing_bin.resolve(), model_path.resolve(), mmproj_path.resolve())

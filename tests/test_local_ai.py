"""Offline tests for sketch_ingest.local_ai (zero internet downloads, zero ML packages)."""

from __future__ import annotations

import ast
import base64
import hashlib
import http.server
import io
import json
import os
import stat
import sys
import tarfile
import textwrap
import threading
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from sketch_ingest.local_ai import (
    AI_DISCLOSURE_MESSAGE,
    AI_DISCLOSURE_TITLE,
    ENGINE_CATALOG,
    LOCAL_AI_CATALOG_VERSION,
    MODEL_CATALOG,
    ArtifactSpec,
    ChecksumMismatchError,
    DownloadCancelledError,
    DownloadError,
    EngineCatalogEntry,
    HardwareProfile,
    JsonFileSettingsStore,
    LlamaServerConfig,
    LlamaServerManager,
    LocalAiPrivacyError,
    LocalAiRuntimeError,
    LocalAiSettingsManager,
    LocalVlmClient,
    ModelTierSpec,
    QtSettingsAdapter,
    assert_loopback_host,
    assert_loopback_url,
    detect_hardware_profile,
    download_artifact,
    encode_image_data_url,
    extract_engine_archive,
    get_default_data_dir,
    get_engine_entry,
    get_installed_paths,
    get_model_tier,
    install_tier_bundle,
    is_tier_installed,
    list_model_tiers,
    load_catalog_override,
    recommend_model_tier,
    validate_artifact_spec,
)
import sketch_ingest.local_ai.catalog as local_ai_catalog
import sketch_ingest.local_ai.downloader as local_ai_downloader


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# 0. Architectural boundary: GUI-free top-level imports
# ---------------------------------------------------------------------------


def test_local_ai_modules_have_no_top_level_gui_or_ml_imports():
    forbidden = {
        "PySide6",
        "PyQt5",
        "PyQt6",
        "vtk",
        "vtkmodules",
        "torch",
        "tensorflow",
        "keras",
        "onnx",
        "transformers",
        "openai",
        "anthropic",
        "sklearn",
    }
    pkg_dir = Path(__file__).resolve().parent.parent / "sketch_ingest" / "local_ai"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) == 6
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{py_file.name}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{py_file.name}: {node.module}"


# ---------------------------------------------------------------------------
# 1. Loopback privacy enforcement & proxy bypass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "[::1]", "LOCALHOST"])
def test_assert_loopback_host_accepts_loopback(host: str):
    assert assert_loopback_host(host) in {"127.0.0.1", "localhost", "::1"}


@pytest.mark.parametrize(
    "host",
    ["0.0.0.0", "192.168.1.10", "10.0.0.1", "example.com", "api.openai.com", ""],
)
def test_assert_loopback_host_rejects_non_loopback(host: str):
    with pytest.raises(LocalAiPrivacyError):
        assert_loopback_host(host)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8080",
        "http://localhost:8080/v1/chat/completions",
        "http://[::1]:9090/health",
    ],
)
def test_assert_loopback_url_accepts_http_loopback(url: str):
    assert assert_loopback_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:8080/health",
        "http://api.openai.com/v1/chat/completions",
        "https://huggingface.co/model.gguf",
        "http://192.168.1.50:8080/health",
        "http://user:pass@127.0.0.1:8080/health",
        "ftp://127.0.0.1:21/file",
    ],
)
def test_assert_loopback_url_rejects_unsafe_urls(url: str):
    with pytest.raises(LocalAiPrivacyError):
        assert_loopback_url(url)


def test_vlm_client_ignores_poisoned_http_proxy(monkeypatch: pytest.MonkeyPatch):
    seen_paths: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen_paths.append(self.path)
            body = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt, *_args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://192.0.2.1:9")
        monkeypatch.setenv("HTTPS_PROXY", "http://192.0.2.1:9")
        monkeypatch.setenv("http_proxy", "http://192.0.2.1:9")
        monkeypatch.setenv("https_proxy", "http://192.0.2.1:9")
        client = LocalVlmClient(f"http://127.0.0.1:{port}", timeout_s=5.0)
        assert client.health_check(timeout_s=3.0) is True
        assert seen_paths == ["/health"]
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 2. Catalog validation & override loader
# ---------------------------------------------------------------------------


def test_builtin_catalog_entries_pass_validation():
    assert LOCAL_AI_CATALOG_VERSION
    assert {"win-vulkan-x64", "win-cpu-x64", "linux-vulkan-x64", "linux-cpu-x64"} <= set(ENGINE_CATALOG)
    assert {"qwen3-vl-8b-q4", "qwen3-vl-4b-q4", "qwen3-vl-2b-q4"} == set(MODEL_CATALOG)

    for entry in ENGINE_CATALOG.values():
        validate_artifact_spec(entry.artifact)
        assert get_engine_entry(entry.id) is entry

    for tier in list_model_tiers():
        validate_artifact_spec(tier.model_artifact)
        validate_artifact_spec(tier.mmproj_artifact)
        assert tier.total_download_bytes == tier.model_artifact.size_bytes + tier.mmproj_artifact.size_bytes
        assert get_model_tier(tier.id) is tier


def test_default_data_dir_respects_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    target = tmp_path / "custom_local_ai"
    monkeypatch.setenv("CAD3DPRINT_LOCAL_AI_DIR", str(target))
    assert get_default_data_dir() == target.resolve()


def test_load_catalog_override_validates_and_rejects_untrusted(tmp_path: Path):
    good_sha = "a" * 64
    valid_path = tmp_path / "valid_catalog.json"
    valid_path.write_text(
        json.dumps(
            {
                "version": "2027.01.0",
                "engines": {
                    "win-vulkan-x64": {
                        "platform": "win32",
                        "backend": "vulkan",
                        "version_tag": "b99999",
                        "server_binary_name": "llama-server.exe",
                        "artifact": {
                            "filename": "llama-b99999-bin-win-vulkan-x64.zip",
                            "url": "https://github.com/ggml-org/llama.cpp/releases/download/b99999/llama-b99999-bin-win-vulkan-x64.zip",
                            "sha256": good_sha,
                            "size_bytes": 123456,
                            "archive_format": "zip",
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    ver, engines, models = load_catalog_override(valid_path)
    assert ver == "2027.01.0"
    assert engines["win-vulkan-x64"].version_tag == "b99999"
    assert models == {}

    bad_host_path = tmp_path / "bad_host.json"
    bad_host_path.write_text(
        json.dumps(
            {
                "version": "2027.01.0",
                "engines": {
                    "evil": {
                        "platform": "win32",
                        "backend": "cpu",
                        "version_tag": "b1",
                        "server_binary_name": "llama-server.exe",
                        "artifact": {
                            "filename": "evil.zip",
                            "url": "https://evil.example.com/evil.zip",
                            "sha256": good_sha,
                            "size_bytes": 100,
                            "archive_format": "zip",
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ALLOWED_DOWNLOAD_HOSTS"):
        load_catalog_override(bad_host_path)

    bad_sha_path = tmp_path / "bad_sha.json"
    bad_sha_path.write_text(
        json.dumps(
            {
                "version": "2027.01.0",
                "engines": {
                    "bad": {
                        "platform": "win32",
                        "backend": "cpu",
                        "version_tag": "b1",
                        "server_binary_name": "llama-server.exe",
                        "artifact": {
                            "filename": "a.zip",
                            "url": "https://github.com/ggml-org/llama.cpp/releases/download/b1/a.zip",
                            "sha256": "not-a-sha256",
                            "size_bytes": 100,
                            "archive_format": "zip",
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256"):
        load_catalog_override(bad_sha_path)


# ---------------------------------------------------------------------------
# 3. Hardware detection & tier recommendation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("profile", "expected_tier", "expected_engine"),
    [
        (
            HardwareProfile("win32", 16, 32768, "NVIDIA GeForce RTX 4060", 8188, "nvidia", True),
            "qwen3-vl-8b-q4",
            "win-vulkan-x64",
        ),
        (
            HardwareProfile("win32", 12, 16384, "NVIDIA GeForce GTX 1060 4GB", 4096, "nvidia", True),
            "qwen3-vl-4b-q4",
            "win-vulkan-x64",
        ),
        (
            HardwareProfile("win32", 16, 16384, None, 0, None, False),
            "qwen3-vl-4b-q4",
            "win-cpu-x64",
        ),
        (
            HardwareProfile("win32", 4, 6144, "Intel UHD Graphics 620", 0, "intel", False),
            "qwen3-vl-2b-q4",
            "win-cpu-x64",
        ),
    ],
)
def test_recommend_model_tier_matrix(profile: HardwareProfile, expected_tier: str, expected_engine: str):
    tier, engine, reason = recommend_model_tier(profile)
    assert tier.id == expected_tier
    assert engine.id == expected_engine
    assert reason


def test_detect_hardware_profile_mocked_nvidia_and_windows_amd():
    rtx = detect_hardware_profile(
        run_cmd=lambda cmd: "NVIDIA GeForce RTX 4060, 8188\n" if cmd[0] == "nvidia-smi" else None,
        platform_override="win32",
        ram_mb_override=32768,
        cores_override=16,
    )
    assert rtx.gpu_name == "NVIDIA GeForce RTX 4060"
    assert rtx.gpu_vram_mb == 8188
    assert rtx.gpu_vendor == "nvidia"
    assert rtx.has_dedicated_gpu is True

    amd_json = json.dumps([{"Name": "AMD Radeon RX 6700 XT", "MemoryBytes": 12884901888}])
    amd = detect_hardware_profile(
        run_cmd=lambda cmd: amd_json if cmd[0] == "powershell" else None,
        platform_override="win32",
        ram_mb_override=16384,
        cores_override=16,
    )
    assert amd.gpu_name == "AMD Radeon RX 6700 XT"
    assert amd.gpu_vram_mb == 12288
    assert amd.gpu_vendor == "amd"
    assert amd.has_dedicated_gpu is True

    # Live smoke check (must never raise even when nvidia-smi is absent)
    live = detect_hardware_profile()
    assert live.cpu_logical_cores >= 1
    assert live.total_ram_mb >= 0


def test_linux_amd_card_is_found_next_to_the_integrated_one(tmp_path: Path):
    for card, vram_mb in (("card0", 512), ("card1", 24560)):
        device = tmp_path / card / "device"
        device.mkdir(parents=True)
        (device / "mem_info_vram_total").write_text(f"{vram_mb * 1024 * 1024}\n", encoding="utf-8")
    found = detect_hardware_profile(
        run_cmd=lambda _cmd: None, platform_override="linux", ram_mb_override=61943, cores_override=16, drm_root=tmp_path
    )
    assert (found.gpu_vendor, found.gpu_vram_mb, found.has_dedicated_gpu) == ("amd", 24560, True)
    assert recommend_model_tier(found)[1].id == "linux-vulkan-x64"

    none = detect_hardware_profile(
        run_cmd=lambda _cmd: None, platform_override="linux", ram_mb_override=16384, cores_override=8, drm_root=tmp_path / "x"
    )
    assert none.gpu_name is None and not none.has_dedicated_gpu


# ---------------------------------------------------------------------------
# 4. Resumable SHA-256 downloader & safe archive extraction
# ---------------------------------------------------------------------------


def _start_file_server(payloads: dict[str, bytes], *, support_range: bool = True):
    seen_ranges: list[str | None] = []
    request_count = {"n": 0}

    class _RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            request_count["n"] += 1
            data = payloads.get(self.path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            seen_ranges.append(rng)
            if support_range and rng and rng.startswith("bytes="):
                start_str, _, end_str = rng[6:].partition("-")
                start = int(start_str) if start_str else 0
                end = int(end_str) if end_str else len(data) - 1
                if start >= len(data):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(data)}")
                    self.end_headers()
                    return
                chunk = data[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{start + len(chunk) - 1}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, _fmt, *_args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}", seen_ranges, request_count


def test_download_artifact_full_cached_resume_fallback_mismatch_and_cancel(tmp_path: Path):
    data = b"CAD3DPRINT-LOCAL-AI-PAYLOAD-" * 2048
    sha = _sha256_bytes(data)

    server, base_url, seen_ranges, req_count = _start_file_server({"/model.gguf": data}, support_range=True)
    try:
        spec = ArtifactSpec("model.gguf", f"{base_url}/model.gguf", sha, len(data))

        # 1) Full download + progress callbacks
        events = []
        out = download_artifact(spec, tmp_path / "full", progress_cb=events.append, allow_loopback_for_tests=True)
        assert out.read_bytes() == data
        assert events[-1].phase == "ready"
        assert req_count["n"] == 1

        # 2) Cached skip when file exists with matching size + SHA-256
        out2 = download_artifact(spec, tmp_path / "full", allow_loopback_for_tests=True)
        assert out2 == out
        assert req_count["n"] == 1

        # 3) Interrupted .part resume (HTTP 206)
        resume_dir = tmp_path / "resume"
        resume_dir.mkdir()
        prefix_len = 5000
        (resume_dir / "model.gguf.part").write_bytes(data[:prefix_len])
        out3 = download_artifact(spec, resume_dir, allow_loopback_for_tests=True)
        assert out3.read_bytes() == data
        assert seen_ranges[-1] == f"bytes={prefix_len}-"

        # 4) Checksum mismatch deletes .part
        bad_spec = ArtifactSpec("bad.gguf", f"{base_url}/model.gguf", "0" * 64, len(data))
        bad_dir = tmp_path / "bad"
        with pytest.raises(ChecksumMismatchError):
            download_artifact(bad_spec, bad_dir, allow_loopback_for_tests=True)
        assert not (bad_dir / "bad.gguf.part").exists()
        assert not (bad_dir / "bad.gguf").exists()

        # 5) Cancellation preserves .part
        cancel_dir = tmp_path / "cancel"
        calls = {"n": 0}

        def _cancel_after_one() -> bool:
            calls["n"] += 1
            return calls["n"] >= 3

        with pytest.raises(DownloadCancelledError):
            download_artifact(
                spec,
                cancel_dir,
                cancel_check=_cancel_after_one,
                allow_loopback_for_tests=True,
            )
        assert (cancel_dir / "model.gguf.part").is_file()
        assert not (cancel_dir / "model.gguf").exists()
    finally:
        server.shutdown()
        server.server_close()

    # 6) Non-range server fallback (HTTP 200 truncates and writes cleanly from 0)
    srv2, base2, _, _ = _start_file_server({"/model.gguf": data}, support_range=False)
    try:
        fb_dir = tmp_path / "fallback"
        fb_dir.mkdir()
        (fb_dir / "model.gguf.part").write_bytes(b"stale-garbage")
        spec2 = ArtifactSpec("model.gguf", f"{base2}/model.gguf", sha, len(data))
        out_fb = download_artifact(spec2, fb_dir, allow_loopback_for_tests=True)
        assert out_fb.read_bytes() == data
    finally:
        srv2.shutdown()
        srv2.server_close()


def test_dropped_connection_keeps_the_partial_file_and_the_next_try_resumes(tmp_path: Path):
    data = b"MULTI-GB-MODEL-" * 4096
    cut = 20_000

    class _DropsOnce(http.server.BaseHTTPRequestHandler):
        ranges: list[str | None] = []

        def do_GET(self):
            rng = self.headers.get("Range")
            self.ranges.append(rng)
            start = int(rng[6:-1]) if rng else 0
            self.send_response(206 if rng else 200)
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            self.wfile.write(data[start:] if rng else data[:cut])

        def log_message(self, _fmt, *_args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DropsOnce)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/model.gguf"
        spec = ArtifactSpec("model.gguf", url, _sha256_bytes(data), len(data))
        with pytest.raises(DownloadError, match="Click Download again"):
            download_artifact(spec, tmp_path, allow_loopback_for_tests=True)
        assert (tmp_path / "model.gguf.part").stat().st_size == cut
        assert download_artifact(spec, tmp_path, allow_loopback_for_tests=True).read_bytes() == data
        assert _DropsOnce.ranges == [None, f"bytes={cut}-"]
    finally:
        server.shutdown()
        server.server_close()


def test_hugging_face_storage_hosts_are_allowed_but_lookalikes_are_not():
    validate = local_ai_catalog.validate_download_url
    assert validate("https://cas-bridge.xethub.hf.co/x")
    assert validate("https://us.aws.cdn.hf.co/x")
    for bad in ("https://evilhf.co/x", "https://hf.co.evil.com/x", "http://us.aws.cdn.hf.co/x"):
        with pytest.raises(ValueError):
            validate(bad)


def test_extract_engine_archive_zip_targz_and_zip_slip_rejection(tmp_path: Path):
    # Safe zip with nested folder
    zip_path = tmp_path / "engine.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("build/bin/llama-server", "#!/bin/sh\necho ok\n")
    bin_zip = extract_engine_archive(zip_path, tmp_path / "out_zip", "llama-server")
    assert bin_zip.is_file()
    if os.name != "nt":
        assert bool(bin_zip.stat().st_mode & stat.S_IXUSR)

    # Safe tar.gz
    tar_path = tmp_path / "engine.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        payload = b"#!/bin/sh\necho ok\n"
        info = tarfile.TarInfo("pkg/llama-server")
        info.size = len(payload)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(payload))
    bin_tar = extract_engine_archive(tar_path, tmp_path / "out_tar", "llama-server")
    assert bin_tar.is_file()

    # Zip-Slip rejection
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(DownloadError, match="escapes destination"):
        extract_engine_archive(evil_zip, tmp_path / "out_evil_zip", "llama-server")

    # Tar symlink escape rejection
    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        link = tarfile.TarInfo("escape_link")
        link.type = tarfile.SYMTYPE
        link.linkname = "../../etc/passwd"
        tf.addfile(link)
    with pytest.raises(DownloadError, match="symlink escapes"):
        extract_engine_archive(evil_tar, tmp_path / "out_evil_tar", "llama-server")


def test_install_tier_bundle_offline_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    eng_buf = io.BytesIO()
    with tarfile.open(fileobj=eng_buf, mode="w:gz") as tf:
        payload = b"#!/bin/sh\necho mock\n"
        info = tarfile.TarInfo("llama-server")
        info.size = len(payload)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(payload))
    eng_bytes = eng_buf.getvalue()
    model_bytes = b"MODEL-WEIGHTS" * 16
    mmproj_bytes = b"MMPROJ-WEIGHTS" * 8

    server, base_url, _, _ = _start_file_server(
        {
            "/engine.tar.gz": eng_bytes,
            "/model.gguf": model_bytes,
            "/mmproj.gguf": mmproj_bytes,
        }
    )
    try:
        test_engine = EngineCatalogEntry(
            id="test-cpu-x64",
            platform="linux",
            backend="cpu",
            version_tag="btest",
            server_binary_name="llama-server",
            artifact=ArtifactSpec("engine.tar.gz", f"{base_url}/engine.tar.gz", _sha256_bytes(eng_bytes), len(eng_bytes), "tar.gz"),
            description="Test engine",
        )
        test_tier = ModelTierSpec(
            id="test-tier",
            display_name="Test Tier",
            family="qwen3-vl",
            min_vram_mb=0,
            min_ram_mb=1024,
            recommended_for="tests",
            model_artifact=ArtifactSpec("model.gguf", f"{base_url}/model.gguf", _sha256_bytes(model_bytes), len(model_bytes)),
            mmproj_artifact=ArtifactSpec("mmproj.gguf", f"{base_url}/mmproj.gguf", _sha256_bytes(mmproj_bytes), len(mmproj_bytes)),
        )
        monkeypatch.setitem(local_ai_catalog.ENGINE_CATALOG, "test-cpu-x64", test_engine)
        monkeypatch.setitem(local_ai_catalog.MODEL_CATALOG, "test-tier", test_tier)

        data_dir = tmp_path / "ai_data"
        assert is_tier_installed("test-tier", engine_id="test-cpu-x64", data_dir=data_dir) is False
        srv_bin, mdl_path, mm_path = install_tier_bundle(
            "test-tier",
            engine_id="test-cpu-x64",
            data_dir=data_dir,
            allow_loopback_for_tests=True,
        )
        assert srv_bin.is_file() and mdl_path.is_file() and mm_path.is_file()
        assert is_tier_installed("test-tier", engine_id="test-cpu-x64", data_dir=data_dir, verify_hashes=True) is True
        assert get_installed_paths("test-tier", engine_id="test-cpu-x64", data_dir=data_dir) == (srv_bin, mdl_path, mm_path)
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 5. LlamaServerManager + LocalVlmClient mock subprocess integration
# ---------------------------------------------------------------------------


def _write_mock_llama_server(path: Path) -> Path:
    script = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import argparse, http.server, json, sys

        parser = argparse.ArgumentParser()
        parser.add_argument("--model", required=True)
        parser.add_argument("--mmproj", required=True)
        parser.add_argument("--host", required=True)
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--ctx-size", type=int, default=8192)
        parser.add_argument("--n-gpu-layers", type=int, default=-1)
        parser.add_argument("--threads", type=int, default=0)
        parser.add_argument("--jinja", action="store_true")
        parser.add_argument("--no-webui", action="store_true")
        args = parser.parse_args()

        if args.model.endswith("fail.gguf"):
            sys.stderr.write("simulated load failure\\n")
            sys.exit(7)

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({{"status": "ok", "host": args.host, "jinja": args.jinja, "no_webui": args.no_webui}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                user_content = req["messages"][1]["content"]
                mode = next(item["text"] for item in user_content if item.get("type") == "text")
                has_img = any(item.get("type") == "image_url" for item in user_content)
                schema_type = req.get("response_format", {{}}).get("type")
                if mode == "bad_json":
                    content = "not-json"
                elif mode == "missing_key":
                    content = json.dumps({{"other": 1}})
                else:
                    content = json.dumps({{
                        "width_mm": 80.0,
                        "height_mm": 50.0,
                        "saw_image": has_img,
                        "schema_type": schema_type,
                    }})
                resp = {{"choices": [{{"message": {{"content": content}}}}]}}
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, _fmt, *_args):
                return

        srv = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
        try:
            srv.serve_forever()
        finally:
            srv.server_close()
        """
    )
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_encode_image_data_url_downscales_and_returns_png():
    img = np.full((2400, 1200, 3), 200, dtype=np.uint8)
    data_url = encode_image_data_url(img, max_side_px=800)
    assert data_url.startswith("data:image/png;base64,")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert max(decoded.shape[:2]) == 800


def test_llama_server_manager_and_vlm_client_lifecycle(tmp_path: Path):
    mock_bin = _write_mock_llama_server(tmp_path / "mock_llama_server")
    model_file = tmp_path / "model.gguf"
    mmproj_file = tmp_path / "mmproj.gguf"
    model_file.write_bytes(b"gguf")
    mmproj_file.write_bytes(b"mmproj")

    with pytest.raises(LocalAiPrivacyError):
        LlamaServerManager(LlamaServerConfig(mock_bin, model_file, mmproj_file, host="0.0.0.0"))

    schema = {
        "type": "object",
        "properties": {"width_mm": {"type": "number"}, "height_mm": {"type": "number"}},
        "required": ["width_mm", "height_mm"],
    }
    img = np.full((64, 96, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (8, 8), (88, 56), (0, 0, 0), 2)

    cfg = LlamaServerConfig(mock_bin, model_file, mmproj_file, threads=4, startup_timeout_s=10.0)
    mgr = LlamaServerManager(cfg)
    with mgr:
        assert mgr.is_running()
        base_url = mgr.base_url
        assert base_url.startswith("http://127.0.0.1:")
        client = LocalVlmClient(base_url, timeout_s=5.0)
        assert client.health_check() is True

        out = client.chat_json("sys", "ok", images=[img], json_schema=schema)
        assert out["width_mm"] == pytest.approx(80.0)
        assert out["height_mm"] == pytest.approx(50.0)
        assert out["saw_image"] is True
        assert out["schema_type"] == "json_schema"

        with pytest.raises(LocalAiRuntimeError, match="not valid JSON"):
            client.chat_json("sys", "bad_json", json_schema=schema)

        with pytest.raises(LocalAiRuntimeError, match="missing required key"):
            client.chat_json("sys", "missing_key", json_schema=schema)

    assert not mgr.is_running()
    assert mgr.port == 0

    # Early-exit diagnostic error includes stderr tail
    fail_model = tmp_path / "fail.gguf"
    fail_model.write_bytes(b"fail")
    fail_mgr = LlamaServerManager(LlamaServerConfig(mock_bin, fail_model, mmproj_file, startup_timeout_s=5.0))
    with pytest.raises(LocalAiRuntimeError, match="simulated load failure"):
        fail_mgr.start()
    assert not fail_mgr.is_running()


# ---------------------------------------------------------------------------
# 6. LocalAiSettingsManager consent & persistent toggle (JSON + QSettings)
# ---------------------------------------------------------------------------


def _exercise_settings_flow(make_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "127.0.0.1" in AI_DISCLOSURE_MESSAGE
    assert AI_DISCLOSURE_TITLE

    mgr = LocalAiSettingsManager(make_store())
    assert mgr.load().use_local_ai is False
    assert mgr.needs_disclosure_warning() is True

    # Cannot enable before warning acknowledgment
    with pytest.raises(ValueError, match="Disclosure"):
        mgr.enable_local_ai(warning_acknowledged=False)

    # Off -> non_ai_fallback
    mode, _ = mgr.resolve_effective_ingest_mode()
    assert mode == "non_ai_fallback"

    # Acknowledge & enable -> persists across fresh manager instances until toggled off
    prefs = mgr.enable_local_ai(warning_acknowledged=True)
    assert prefs.use_local_ai is True
    assert prefs.ai_warning_acknowledged is True

    data_dir = tmp_path / "local_ai_store"
    mgr.set_custom_data_dir(data_dir)
    mgr.set_selected_tier("qwen3-vl-4b-q4", "linux-cpu-x64")

    mgr2 = LocalAiSettingsManager(make_store())
    assert mgr2.load().use_local_ai is True
    assert mgr2.needs_disclosure_warning() is False
    mode, _ = mgr2.resolve_effective_ingest_mode()
    assert mode == "setup_required"

    # Simulate installed bundle -> local_ai
    monkeypatch.setattr(
        local_ai_downloader,
        "get_installed_paths",
        lambda *_a, **_kw: (data_dir / "llama-server", data_dir / "m.gguf", data_dir / "mm.gguf"),
    )
    mode, _ = mgr2.resolve_effective_ingest_mode()
    assert mode == "local_ai"

    # Toggle off -> persists non_ai_fallback, re-enable works without forcing warning again
    mgr2.disable_local_ai()
    mgr3 = LocalAiSettingsManager(make_store())
    assert mgr3.load().use_local_ai is False
    mode, _ = mgr3.resolve_effective_ingest_mode()
    assert mode == "non_ai_fallback"
    assert mgr3.enable_local_ai().use_local_ai is True


def test_settings_manager_json_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_path = tmp_path / "prefs.json"
    _exercise_settings_flow(lambda: JsonFileSettingsStore(cfg_path), tmp_path, monkeypatch)


def test_settings_manager_qt_ini_qsettings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from PySide6.QtCore import QSettings

    ini_path = tmp_path / "cad3dprint_settings.ini"
    _exercise_settings_flow(
        lambda: QtSettingsAdapter(QSettings(str(ini_path), QSettings.Format.IniFormat)),
        tmp_path,
        monkeypatch,
    )

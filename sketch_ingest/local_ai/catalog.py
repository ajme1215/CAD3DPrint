"""Versioned local runtime and quantized GGUF model catalog for CAD3DPrint drawing ingest.

Pure stdlib module with zero network side effects on import. All download URLs are pinned to
official HTTPS release hosts and carry SHA-256 checksums for offline verification after download.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

LOCAL_AI_CATALOG_VERSION = "2026.12.1"

ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "huggingface.co",
        "cdn-lfs.hf.co",
        "cdn-lfs-us-1.hf.co",
        "cas-bridge.xethub.hf.co",
    }
)

# Hugging Face sends model downloads to storage hosts under this domain and changes their names from time
# to time. Every file is still checked against its pinned SHA-256.
ALLOWED_DOWNLOAD_HOST_SUFFIXES: tuple[str, ...] = (".hf.co",)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_ARCHIVES = frozenset({"none", "zip", "tar.gz"})


def get_default_data_dir() -> Path:
    """Return the per-user directory for downloaded local runtimes and GGUF weights.

    Respects ``CAD3DPRINT_LOCAL_AI_DIR`` when set. Defaults to
    ``%LOCALAPPDATA%\\CAD3DPrint\\local_ai`` on Windows and
    ``$XDG_DATA_HOME/cad3dprint/local_ai`` (or ``~/.local/share/cad3dprint/local_ai``) elsewhere.
    """
    override = os.environ.get("CAD3DPRINT_LOCAL_AI_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "win32" or os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        return base / "CAD3DPrint" / "local_ai"
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
    return base / "cad3dprint" / "local_ai"


@dataclass(frozen=True, slots=True)
class ArtifactSpec:
    """One pinned downloadable binary archive or GGUF weight file."""

    filename: str
    url: str
    sha256: str
    size_bytes: int
    archive_format: str = "none"


@dataclass(frozen=True, slots=True)
class EngineCatalogEntry:
    """Standalone llama.cpp server binary package for one OS/backend target."""

    id: str
    platform: str
    backend: str
    version_tag: str
    server_binary_name: str
    artifact: ArtifactSpec
    description: str


@dataclass(frozen=True, slots=True)
class ModelTierSpec:
    """Paired quantized vision-language model and multimodal projector GGUFs."""

    id: str
    display_name: str
    family: str
    min_vram_mb: int
    min_ram_mb: int
    recommended_for: str
    model_artifact: ArtifactSpec
    mmproj_artifact: ArtifactSpec
    default_ctx_size: int = 8192

    @property
    def total_download_bytes(self) -> int:
        return int(self.model_artifact.size_bytes) + int(self.mmproj_artifact.size_bytes)


ENGINE_CATALOG: dict[str, EngineCatalogEntry] = {
    "win-vulkan-x64": EngineCatalogEntry(
        id="win-vulkan-x64",
        platform="win32",
        backend="vulkan",
        version_tag="b13598",
        server_binary_name="llama-server.exe",
        artifact=ArtifactSpec(
            filename="llama-b13598-bin-win-vulkan-x64.zip",
            url="https://github.com/ggml-org/llama.cpp/releases/download/b13598/llama-b13598-bin-win-vulkan-x64.zip",
            sha256="affdf5a87f6bf6cc6ace883b0c848b80b85fc5303aa399fe3834906fee840fa6",
            size_bytes=31131509,
            archive_format="zip",
        ),
        description="Windows x64 Vulkan GPU server (NVIDIA, AMD, Intel Arc — no CUDA Toolkit required).",
    ),
    "win-cpu-x64": EngineCatalogEntry(
        id="win-cpu-x64",
        platform="win32",
        backend="cpu",
        version_tag="b13598",
        server_binary_name="llama-server.exe",
        artifact=ArtifactSpec(
            filename="llama-b13598-bin-win-cpu-x64.zip",
            url="https://github.com/ggml-org/llama.cpp/releases/download/b13598/llama-b13598-bin-win-cpu-x64.zip",
            sha256="570a05048497678f732a779620721096a44110b7f1ee064cb8388e02fa875577",
            size_bytes=27749401,
            archive_format="zip",
        ),
        description="Windows x64 CPU fallback server (works without a compatible GPU driver).",
    ),
    "linux-vulkan-x64": EngineCatalogEntry(
        id="linux-vulkan-x64",
        platform="linux",
        backend="vulkan",
        version_tag="b13598",
        server_binary_name="llama-server",
        artifact=ArtifactSpec(
            filename="llama-b13598-bin-ubuntu-vulkan-x64.tar.gz",
            url="https://github.com/ggml-org/llama.cpp/releases/download/b13598/llama-b13598-bin-ubuntu-vulkan-x64.tar.gz",
            sha256="5ef7bdaf358989e046cb9260bb35b4b2f0afcecf0e85b1a8b3cab0d3feb54843",
            size_bytes=29466124,
            archive_format="tar.gz",
        ),
        description="Linux x64 Vulkan GPU server.",
    ),
    "linux-cpu-x64": EngineCatalogEntry(
        id="linux-cpu-x64",
        platform="linux",
        backend="cpu",
        version_tag="b13598",
        server_binary_name="llama-server",
        artifact=ArtifactSpec(
            filename="llama-b13598-bin-ubuntu-x64.tar.gz",
            url="https://github.com/ggml-org/llama.cpp/releases/download/b13598/llama-b13598-bin-ubuntu-x64.tar.gz",
            sha256="dcd784b4287a24f57f3632809ad7483e3ba96aebbffba5689a98e6c0de4633d8",
            size_bytes=24796026,
            archive_format="tar.gz",
        ),
        description="Linux x64 CPU fallback server.",
    ),
}


MODEL_CATALOG: dict[str, ModelTierSpec] = {
    "qwen3-vl-8b-q4": ModelTierSpec(
        id="qwen3-vl-8b-q4",
        display_name="Qwen3-VL 8B (Recommended — 8 GB+ VRAM)",
        family="qwen3-vl",
        min_vram_mb=7400,
        min_ram_mb=12000,
        recommended_for="RTX 4060 (8 GB VRAM) or better",
        model_artifact=ArtifactSpec(
            filename="Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            url="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            sha256="67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2",
            size_bytes=5027784800,
        ),
        mmproj_artifact=ArtifactSpec(
            filename="mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
            url="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
            sha256="c6ba85508d82f42590e6eb77d5340369ab6fecf107a7561d809523d8aa5f3bfd",
            size_bytes=752289728,
        ),
    ),
    "qwen3-vl-4b-q4": ModelTierSpec(
        id="qwen3-vl-4b-q4",
        display_name="Qwen3-VL 4B (Universal — 4 GB+ GPU or 8-Core CPU)",
        family="qwen3-vl",
        min_vram_mb=3800,
        min_ram_mb=8000,
        recommended_for="Older 4–6 GB GPUs or Ryzen AM4 8-core CPU (16 GB RAM)",
        model_artifact=ArtifactSpec(
            filename="Qwen3VL-4B-Instruct-Q4_K_M.gguf",
            url="https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q4_K_M.gguf",
            sha256="66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a",
            size_bytes=2497281664,
        ),
        mmproj_artifact=ArtifactSpec(
            filename="mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
            url="https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
            sha256="30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d",
            size_bytes=453974304,
        ),
    ),
    "qwen3-vl-2b-q4": ModelTierSpec(
        id="qwen3-vl-2b-q4",
        display_name="Qwen3-VL 2B (Compact Fallback — Low Memory)",
        family="qwen3-vl",
        min_vram_mb=0,
        min_ram_mb=4096,
        recommended_for="Legacy GPUs (< 4 GB VRAM) or low-RAM laptops",
        model_artifact=ArtifactSpec(
            filename="Qwen3VL-2B-Instruct-Q4_K_M.gguf",
            url="https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3VL-2B-Instruct-Q4_K_M.gguf",
            sha256="089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
            size_bytes=1107409952,
        ),
        mmproj_artifact=ArtifactSpec(
            filename="mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
            url="https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
            sha256="f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82",
            size_bytes=445053216,
        ),
    ),
}


def validate_artifact_filename(filename: str) -> str:
    """Ensure an artifact filename is a safe single path segment (no traversal)."""
    if not filename or filename in (".", ".."):
        raise ValueError(f"Invalid artifact filename: {filename!r}")
    if "/" in filename or "\\" in filename or Path(filename).name != filename:
        raise ValueError(f"Artifact filename must not contain path separators: {filename!r}")
    return filename


def validate_download_url(url: str, *, allowed_hosts: frozenset[str] = ALLOWED_DOWNLOAD_HOSTS) -> str:
    """Ensure a download URL uses HTTPS and targets one of the allowlisted official hosts."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Download URL must use https://: {url!r}")
    if parsed.username or parsed.password:
        raise ValueError(f"Download URL must not contain credentials: {url!r}")
    host = (parsed.hostname or "").lower()
    if host not in allowed_hosts and not host.endswith(ALLOWED_DOWNLOAD_HOST_SUFFIXES):
        raise ValueError(f"Download host {host!r} is not in ALLOWED_DOWNLOAD_HOSTS.")
    return url


def validate_artifact_spec(spec: ArtifactSpec) -> ArtifactSpec:
    """Validate filename safety, HTTPS allowlisted host, 64-char hex SHA-256, size, and archive format."""
    validate_artifact_filename(spec.filename)
    validate_download_url(spec.url)
    digest = spec.sha256.strip().lower()
    if not _SHA256_RE.fullmatch(digest):
        raise ValueError(f"Invalid SHA-256 digest for {spec.filename!r}: {spec.sha256!r}")
    if int(spec.size_bytes) <= 0:
        raise ValueError(f"Artifact size_bytes must be positive for {spec.filename!r}: {spec.size_bytes!r}")
    if spec.archive_format not in _VALID_ARCHIVES:
        raise ValueError(f"Unsupported archive_format {spec.archive_format!r} for {spec.filename!r}")
    return spec


def get_engine_entry(engine_id: str) -> EngineCatalogEntry:
    """Look up an engine runtime package by ID."""
    if engine_id not in ENGINE_CATALOG:
        raise KeyError(f"Unknown local AI engine ID: {engine_id!r}")
    return ENGINE_CATALOG[engine_id]


def get_model_tier(tier_id: str) -> ModelTierSpec:
    """Look up a model tier by ID."""
    if tier_id not in MODEL_CATALOG:
        raise KeyError(f"Unknown local AI model tier ID: {tier_id!r}")
    return MODEL_CATALOG[tier_id]


def list_model_tiers() -> list[ModelTierSpec]:
    """Return available model tiers ordered from most capable to most compact."""
    return list(MODEL_CATALOG.values())


def _parse_artifact_dict(raw: dict[str, object]) -> ArtifactSpec:
    spec = ArtifactSpec(
        filename=str(raw["filename"]),
        url=str(raw["url"]),
        sha256=str(raw["sha256"]).strip().lower(),
        size_bytes=int(raw["size_bytes"]),
        archive_format=str(raw.get("archive_format", "none")),
    )
    return validate_artifact_spec(spec)


def load_catalog_override(
    json_path: str | Path,
) -> tuple[str, dict[str, EngineCatalogEntry], dict[str, ModelTierSpec]]:
    """Load and strictly validate a local catalog manifest JSON for future version updates.

    Every engine and model artifact must pass ``validate_artifact_spec`` (HTTPS + allowlisted host
    + 64-char hex SHA-256 + positive size + safe filename).
    """
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Catalog JSON root must be an object.")
    version = str(raw.get("version", "")).strip()
    if not version:
        raise ValueError("Catalog JSON must include a non-empty 'version' string.")

    engines: dict[str, EngineCatalogEntry] = {}
    for eid, entry in dict(raw.get("engines", {})).items():
        if not isinstance(entry, dict):
            raise ValueError(f"Engine entry {eid!r} must be an object.")
        bin_name = validate_artifact_filename(str(entry["server_binary_name"]))
        art = _parse_artifact_dict(dict(entry["artifact"]))
        engines[str(eid)] = EngineCatalogEntry(
            id=str(entry.get("id", eid)),
            platform=str(entry["platform"]),
            backend=str(entry["backend"]),
            version_tag=str(entry["version_tag"]),
            server_binary_name=bin_name,
            artifact=art,
            description=str(entry.get("description", "")),
        )

    models: dict[str, ModelTierSpec] = {}
    for tid, entry in dict(raw.get("models", {})).items():
        if not isinstance(entry, dict):
            raise ValueError(f"Model entry {tid!r} must be an object.")
        models[str(tid)] = ModelTierSpec(
            id=str(entry.get("id", tid)),
            display_name=str(entry["display_name"]),
            family=str(entry["family"]),
            min_vram_mb=int(entry["min_vram_mb"]),
            min_ram_mb=int(entry["min_ram_mb"]),
            recommended_for=str(entry.get("recommended_for", "")),
            model_artifact=_parse_artifact_dict(dict(entry["model_artifact"])),
            mmproj_artifact=_parse_artifact_dict(dict(entry["mmproj_artifact"])),
            default_ctx_size=int(entry.get("default_ctx_size", 8192)),
        )

    if not engines and not models:
        raise ValueError("Catalog override JSON contained neither 'engines' nor 'models'.")
    return version, engines, models

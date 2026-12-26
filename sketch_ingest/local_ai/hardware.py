"""Hardware detection and local VLM tier recommendation (Windows-first, zero AI dependencies)."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sketch_ingest.local_ai.catalog import (
    ENGINE_CATALOG,
    MODEL_CATALOG,
    EngineCatalogEntry,
    ModelTierSpec,
)

CommandRunner = Callable[[list[str]], str | None]


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Detected local CPU, RAM, and GPU capabilities used to choose a model tier."""

    os_platform: str
    cpu_logical_cores: int
    total_ram_mb: int
    gpu_name: str | None
    gpu_vram_mb: int
    gpu_vendor: str | None
    has_dedicated_gpu: bool


def _default_run_cmd(cmd: list[str], timeout_s: float = 3.0) -> str | None:
    """Run a short diagnostic command without flashing a console window; return stdout or None."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    out = (proc.stdout or "").strip()
    return out or None


def _detect_ram_mb(platform_name: str) -> int:
    """Detect total physical system RAM in MiB without extra dependencies."""
    if platform_name.startswith("win"):
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return max(0, int(stat.ullTotalPhys // (1024 * 1024)))
        except (AttributeError, OSError):
            pass
        return 0

    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return (page_size * phys_pages) // (1024 * 1024)
    except (AttributeError, OSError, ValueError):
        pass

    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) // 1024
    except OSError:
        pass
    return 0


def _infer_vendor(gpu_name: str | None) -> str | None:
    if not gpu_name:
        return None
    low = gpu_name.lower()
    if any(tok in low for tok in ("nvidia", "geforce", "rtx", "gtx", "quadro")):
        return "nvidia"
    if any(tok in low for tok in ("amd", "radeon", "rx ")):
        return "amd"
    if any(tok in low for tok in ("intel", "arc ", "iris", "uhd")):
        return "intel"
    return "unknown"


def _is_dedicated_gpu(name: str | None, vendor: str | None, vram_mb: int) -> bool:
    if not name:
        return False
    low = name.lower()
    if any(tok in low for tok in ("microsoft basic", "llvmpipe", "swiftshader", "virtual")):
        return False
    if vendor == "nvidia":
        return vram_mb >= 1024
    if vendor == "amd":
        return vram_mb >= 2048 and "vega" not in low
    if vendor == "intel":
        return "arc" in low and vram_mb >= 2048
    return vram_mb >= 2048


def _parse_nvidia_smi(output: str | None) -> tuple[str | None, int]:
    """Parse ``nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits``."""
    if not output:
        return None, 0
    best_name: str | None = None
    best_vram = 0
    for line in output.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        try:
            vram_mb = int(round(float(parts[1])))
        except ValueError:
            continue
        if vram_mb > best_vram or (best_name is None and name):
            best_name = name
            best_vram = max(0, vram_mb)
    return best_name, best_vram


def _parse_windows_video_controllers(output: str | None) -> tuple[str | None, int]:
    """Parse JSON returned by PowerShell querying registry 64-bit qwMemorySize + Win32_VideoController."""
    if not output:
        return None, 0
    try:
        data = json.loads(output)
    except json.JSONDecodeError:
        return None, 0
    items = data if isinstance(data, list) else [data]
    best_name: str | None = None
    best_vram = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or item.get("DriverDesc") or "").strip()
        if not name:
            continue
        raw_mem = item.get("MemoryBytes") or item.get("qwMemorySize") or item.get("AdapterRAM") or 0
        try:
            mem_bytes = int(raw_mem)
        except (TypeError, ValueError):
            mem_bytes = 0
        vram_mb = max(0, mem_bytes // (1024 * 1024))
        if vram_mb > best_vram or best_name is None:
            best_name = name
            best_vram = vram_mb
    return best_name, best_vram


_WIN_GPU_PS_SCRIPT = (
    "$ErrorActionPreference='SilentlyContinue'; "
    "$out=@(); "
    "$reg='HKLM:\\SYSTEM\\ControlSet001\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*'; "
    "foreach($k in Get-ItemProperty $reg){"
    " if($k.'HardwareInformation.qwMemorySize'){"
    "  $n=if($k.'HardwareInformation.AdapterString'){$k.'HardwareInformation.AdapterString'}else{$k.DriverDesc};"
    "  if($n -is [byte[]]){$n=[System.Text.Encoding]::Unicode.GetString($n).Trim([char]0)};"
    "  $out+=@{Name=[string]$n;MemoryBytes=[uint64]$k.'HardwareInformation.qwMemorySize'}"
    " }"
    "}; "
    "if($out.Count -eq 0){"
    " foreach($g in Get-CimInstance Win32_VideoController){"
    "  $out+=@{Name=[string]$g.Name;MemoryBytes=[uint64]($g.AdapterRAM)}"
    " }"
    "}; "
    "$out | ConvertTo-Json -Compress"
)


def _read_linux_amd_gpu(drm_root: Path) -> tuple[str | None, int]:
    """Largest AMD card known to the Linux ``amdgpu`` driver, which has no counterpart to ``nvidia-smi``."""
    best_name: str | None = None
    best_vram = 0
    for vram_file in sorted(drm_root.glob("card*/device/mem_info_vram_total")):
        try:
            vram_mb = int(vram_file.read_text(encoding="utf-8").strip()) // (1024 * 1024)
        except (OSError, ValueError):
            continue
        if vram_mb <= best_vram:
            continue
        try:
            name = (vram_file.parent / "product_name").read_text(encoding="utf-8").strip()
        except OSError:
            name = ""
        best_vram = vram_mb
        best_name = (name if "amd" in name.lower() or "radeon" in name.lower() else f"AMD {name}") if name else "AMD Radeon"
    return best_name, best_vram


def detect_hardware_profile(
    *,
    run_cmd: CommandRunner | None = None,
    platform_override: str | None = None,
    ram_mb_override: int | None = None,
    cores_override: int | None = None,
    drm_root: Path = Path("/sys/class/drm"),
) -> HardwareProfile:
    """Detect OS, CPU logical cores, RAM MiB, and primary GPU without raising on missing tools."""
    plat = (platform_override or sys.platform).lower()
    cores = max(1, int(cores_override if cores_override is not None else (os.cpu_count() or 1)))
    ram_mb = max(0, int(ram_mb_override if ram_mb_override is not None else _detect_ram_mb(plat)))
    runner: CommandRunner = run_cmd or _default_run_cmd

    gpu_name: str | None = None
    gpu_vram_mb = 0
    try:
        nvsmi_out = runner(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
        )
        gpu_name, gpu_vram_mb = _parse_nvidia_smi(nvsmi_out)
    except Exception:
        gpu_name, gpu_vram_mb = None, 0

    if not gpu_name and plat.startswith("win"):
        try:
            ps_out = runner(["powershell", "-NoProfile", "-Command", _WIN_GPU_PS_SCRIPT])
            gpu_name, gpu_vram_mb = _parse_windows_video_controllers(ps_out)
        except Exception:
            gpu_name, gpu_vram_mb = None, 0

    if not gpu_name and plat.startswith("linux"):
        gpu_name, gpu_vram_mb = _read_linux_amd_gpu(drm_root)

    vendor = _infer_vendor(gpu_name)
    dedicated = _is_dedicated_gpu(gpu_name, vendor, gpu_vram_mb)
    return HardwareProfile(
        os_platform=plat,
        cpu_logical_cores=cores,
        total_ram_mb=ram_mb,
        gpu_name=gpu_name,
        gpu_vram_mb=gpu_vram_mb,
        gpu_vendor=vendor,
        has_dedicated_gpu=dedicated,
    )


def recommend_model_tier(profile: HardwareProfile) -> tuple[ModelTierSpec, EngineCatalogEntry, str]:
    """Recommend the best quantized Qwen3-VL model tier and llama-server backend for ``profile``."""
    plat_prefix = "win" if profile.os_platform.startswith("win") else "linux"
    use_vulkan = bool(profile.has_dedicated_gpu or profile.gpu_vram_mb >= 2048)
    backend = "vulkan" if use_vulkan else "cpu"
    engine_id = f"{plat_prefix}-{backend}-x64"
    engine = ENGINE_CATALOG[engine_id]

    gpu_desc = f"{profile.gpu_name} ({profile.gpu_vram_mb} MiB VRAM)" if profile.gpu_name else "no dedicated GPU detected"
    ram_gb = profile.total_ram_mb / 1024.0

    if profile.gpu_vram_mb >= 7400 and profile.total_ram_mb >= 12000:
        tier = MODEL_CATALOG["qwen3-vl-8b-q4"]
        reason = f"Selected 8B tier for {gpu_desc} and {ram_gb:.1f} GB RAM (Vulkan GPU acceleration)."
    elif profile.gpu_vram_mb >= 3800 or profile.total_ram_mb >= 12000:
        tier = MODEL_CATALOG["qwen3-vl-4b-q4"]
        mode_note = "Vulkan GPU" if use_vulkan else f"CPU ({profile.cpu_logical_cores} threads)"
        reason = f"Selected universal 4B tier for {gpu_desc} and {ram_gb:.1f} GB RAM ({mode_note})."
    else:
        tier = MODEL_CATALOG["qwen3-vl-2b-q4"]
        mode_note = "Vulkan GPU" if use_vulkan else f"CPU ({profile.cpu_logical_cores} threads)"
        reason = f"Selected compact 2B tier for {gpu_desc} and {ram_gb:.1f} GB RAM ({mode_note})."

    return tier, engine, reason

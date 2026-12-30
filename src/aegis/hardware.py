"""What the machine can hold. Unknown values are None, never guesses."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .types import Frozen, ModelSpec

VRAM_FACTOR = 1.2  # weights plus a rough share for context; `aegis scan --bench` measures the truth


class Hardware(Frozen):
    free_disk_gb: float | None = None
    vram_gb: float | None = None
    vram_used_gb: float | None = None
    gpu: str | None = None
    ram_gb: float | None = None
    ram_free_gb: float | None = None
    cpu: str | None = None
    cores: int | None = None
    os: str | None = None


def probe(models_dir: Path) -> Hardware:
    """Blocking: call through asyncio.to_thread."""
    existing = next((p for p in (models_dir, *models_dir.parents) if p.exists()), None)
    gpu, vram, used = _gpu() or (None, None, None)
    ram, ram_free = _ram() or (None, None)
    return Hardware(
        free_disk_gb=shutil.disk_usage(existing).free / 1e9 if existing else None,
        vram_gb=vram,
        vram_used_gb=used,
        gpu=gpu,
        ram_gb=ram,
        ram_free_gb=ram_free,
        cpu=_cpu(),
        cores=os.cpu_count(),
        os=f"{platform.system()} {platform.release()}",
    )


def parse_nvidia_smi(text: str) -> tuple[str, float, float] | None:
    """Name, total and used GiB of the largest GPU, or None if nothing is usable."""
    found = []
    for line in text.splitlines():
        try:
            name, total, used = (part.strip() for part in line.rsplit(",", 2))
            found.append((name, float(total) / 1024, float(used) / 1024))
        except ValueError:
            continue
    return max(found, key=lambda g: g[1]) if found else None


def _gpu() -> tuple[str, float, float] | None:
    query = ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(query, capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        return None  # no NVIDIA GPU or no driver
    return parse_nvidia_smi(out)


class _MemoryStatus(ctypes.Structure):
    """MEMORYSTATUSEX of the Windows API."""

    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64)
        for name in ("total", "free", "page_total", "page_free", "virt_total", "virt_free", "ext_free")
    ]


def _ram() -> tuple[float, float] | None:
    """Total and available GiB."""
    try:
        if sys.platform == "win32":
            status = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return status.total / 2**30, status.free / 2**30
        lines = Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
        kib = {key: int(rest.split()[0]) for key, rest in (line.split(":", 1) for line in lines)}
        return kib["MemTotal"] / 2**20, kib["MemAvailable"] / 2**20
    except (OSError, ValueError, KeyError, IndexError):
        return None


def _cpu() -> str | None:
    try:
        if sys.platform == "win32":
            import winreg

            path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def exceeds_gpu(size_gb: float, hw: Hardware) -> bool:
    """True only if the whole GPU is known to be too small."""
    return hw.vram_gb is not None and size_gb * VRAM_FACTOR > hw.vram_gb


def pull_problems(spec: ModelSpec, hw: Hardware) -> tuple[str | None, str | None]:
    """Return (blocking problem, warning)."""
    if hw.free_disk_gb is not None and hw.free_disk_gb < spec.size_gb * 1.1:
        return f"needs {spec.size_gb * 1.1:.1f} GB of disk, {hw.free_disk_gb:.1f} GB free", None
    if hw.vram_gb is None:
        return None, "VRAM is unknown, the model may run on the CPU"
    if exceeds_gpu(spec.size_gb, hw):
        need = spec.size_gb * VRAM_FACTOR
        return None, f"needs about {need:.0f} GB VRAM, {hw.vram_gb:.0f} GB found: expect slow answers"
    return None, None

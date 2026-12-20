"""Lightweight hardware, container, headless, and optional-dependency detection.

Designed to run cleanly on minimal CPU-only Linux containers (including
Antigravity Remote Agents) without importing PyTorch, CUDA, or GUI libraries.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

OPTIONAL_PACKAGES: tuple[str, ...] = (
    "numpy",
    "scipy",
    "pydantic",
    "yaml",
    "pytest",
    "ruff",
    "sklearn",
    "pandas",
    "matplotlib",
    "Bio",
    "torch",
    "transformers",
    "safetensors",
)


class AcceleratorInfo(BaseModel):
    """Availability summary for a hardware accelerator backend."""

    backend: Literal["cuda", "rocm", "mps"]
    available: bool = False
    devices: list[str] = Field(default_factory=list)
    detection_method: str = "probe"


class EnvironmentReport(BaseModel):
    """Structured snapshot of the local or container execution environment."""

    os_name: str
    os_release: str
    machine: str
    python_version: str
    in_virtualenv: bool
    cpu_count_logical: int
    memory_total_gb: float | None = None
    is_headless: bool
    in_container: bool
    is_remote_agent: bool
    accelerators: list[AcceleratorInfo] = Field(default_factory=list)
    optional_packages: dict[str, bool] = Field(default_factory=dict)
    recommended_profile: Literal["cpu-minimal", "cpu-scientific", "gpu-accelerated"]
    recommended_threads: int

    @property
    def has_gpu(self) -> bool:
        return any(acc.available for acc in self.accelerators)


def configure_headless_env() -> dict[str, str]:
    """Ensure headless defaults for plotting and GUI-capable libraries."""
    defaults = {
        "MPLBACKEND": "Agg",
        "QT_QPA_PLATFORM": "offscreen",
    }
    applied: dict[str, str] = {}
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
        applied[key] = os.environ[key]
    return applied


def _detect_memory_total_gb() -> float | None:
    """Estimate total system memory in GiB without external dependencies."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = int(parts[1])
                        return round(kb / (1024 * 1024), 2)
        except OSError:
            pass

    if hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if isinstance(page_size, int) and isinstance(phys_pages, int) and phys_pages > 0:
                return round((page_size * phys_pages) / (1024**3), 2)
        except (OSError, ValueError):
            pass

    return None


def _detect_in_container() -> bool:
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
        return True
    if os.environ.get("KUBERNETES_SERVICE_HOST") or os.environ.get("container"):
        return True
    cgroup = Path("/proc/1/cgroup")
    if cgroup.is_file():
        try:
            text = cgroup.read_text(encoding="utf-8", errors="ignore").lower()
            if any(token in text for token in ("docker", "kubepods", "containerd", "lxc")):
                return True
        except OSError:
            pass
    return False


def _detect_remote_agent() -> bool:
    env_keys = set(os.environ.keys())
    return any(
        key.startswith("ANTIGRAVITY_") or key in {"CLOUD_RUN_JOB", "CODESPACES", "CI"}
        for key in env_keys
    )


def _probe_nvidia_smi() -> AcceleratorInfo:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return AcceleratorInfo(backend="cuda", available=False, detection_method="nvidia-smi")
    try:
        completed = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        if completed.returncode == 0:
            devices = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
            return AcceleratorInfo(
                backend="cuda",
                available=bool(devices),
                devices=devices,
                detection_method="nvidia-smi",
            )
    except (OSError, subprocess.TimeoutExpired):
        pass
    return AcceleratorInfo(backend="cuda", available=False, detection_method="nvidia-smi")


def _probe_rocm_smi() -> AcceleratorInfo:
    exe = shutil.which("rocm-smi")
    if not exe:
        return AcceleratorInfo(backend="rocm", available=False, detection_method="rocm-smi")
    try:
        completed = subprocess.run(
            [exe, "--showproductname"],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            devices = [
                line.strip()
                for line in completed.stdout.splitlines()
                if "card" in line.lower() or "gpu" in line.lower()
            ]
            return AcceleratorInfo(
                backend="rocm",
                available=bool(devices),
                devices=devices,
                detection_method="rocm-smi",
            )
    except (OSError, subprocess.TimeoutExpired):
        pass
    return AcceleratorInfo(backend="rocm", available=False, detection_method="rocm-smi")


def _probe_mps() -> AcceleratorInfo:
    is_apple_silicon = platform.system() == "Darwin" and platform.machine().lower() in {
        "arm64",
        "aarch64",
    }
    return AcceleratorInfo(
        backend="mps",
        available=is_apple_silicon,
        devices=["Apple Silicon MPS"] if is_apple_silicon else [],
        detection_method="platform",
    )


def _probe_optional_packages() -> dict[str, bool]:
    """Check package availability via find_spec without importing heavy modules."""
    return {name: importlib.util.find_spec(name) is not None for name in OPTIONAL_PACKAGES}


def detect_environment() -> EnvironmentReport:
    """Inspect hardware, container/headless status, and installed optional stacks."""
    cpu_count = os.cpu_count() or 1
    in_venv = (
        hasattr(sys, "real_prefix")
        or (getattr(sys, "base_prefix", sys.prefix) != sys.prefix)
        or bool(os.environ.get("VIRTUAL_ENV"))
    )
    is_headless = (
        platform.system() != "Darwin"
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    )
    in_container = _detect_in_container()
    is_remote_agent = _detect_remote_agent()

    accelerators = [_probe_nvidia_smi(), _probe_rocm_smi(), _probe_mps()]
    optional_packages = _probe_optional_packages()

    has_gpu = any(acc.available for acc in accelerators)
    if has_gpu and optional_packages.get("torch", False):
        profile: Literal["cpu-minimal", "cpu-scientific", "gpu-accelerated"] = "gpu-accelerated"
    elif optional_packages.get("sklearn", False) or optional_packages.get("Bio", False):
        profile = "cpu-scientific"
    else:
        profile = "cpu-minimal"

    recommended_threads = max(1, min(cpu_count, 8))

    return EnvironmentReport(
        os_name=platform.system(),
        os_release=platform.release(),
        machine=platform.machine(),
        python_version=platform.python_version(),
        in_virtualenv=in_venv,
        cpu_count_logical=cpu_count,
        memory_total_gb=_detect_memory_total_gb(),
        is_headless=is_headless,
        in_container=in_container,
        is_remote_agent=is_remote_agent,
        accelerators=accelerators,
        optional_packages=optional_packages,
        recommended_profile=profile,
        recommended_threads=recommended_threads,
    )

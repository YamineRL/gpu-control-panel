"""GPU backends: one protocol, AMD hwmon, NVIDIA NVML, and a null fallback."""

from .base import GpuBackend, GpuCapabilities, GpuDevice, discover_all, select_default
from .null import NullBackend

__all__ = [
    "GpuBackend",
    "GpuCapabilities",
    "GpuDevice",
    "discover_all",
    "select_default",
    "NullBackend",
]

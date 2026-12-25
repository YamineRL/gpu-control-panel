"""The unified GPU backend protocol and multi-GPU discovery.

Every backend the UI talks to satisfies :class:`GpuBackend`. Capability
flags let the UI hide (or explain) controls a card cannot support: fanless
APUs, EC-locked laptops, cards without a power cap file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..hwmon import GpuLimits, PcieLink, Sample


@dataclass(frozen=True)
class GpuCapabilities:
    """What this card can actually do, discovered once at startup."""

    fan_mode: str = "none"  # "pwm" | "od_curve" | "nvml" | "none"
    power_cap_write: bool = False
    sensors: frozenset[str] = frozenset()
    has_gtt: bool = False
    has_fan_rpm: bool = False
    has_throttle_reasons: bool = False


@dataclass
class GpuDevice:
    """One discovered card plus the backend that reads it."""

    backend: "GpuBackend"
    name: str
    pci_slot: str
    vram_total_kib: int = 0
    discrete: bool = True


@runtime_checkable
class GpuBackend(Protocol):
    """The surface :class:`GpuCtlApp` consumes; hwmon sources already fit."""

    capabilities: GpuCapabilities
    gpu_name: str
    pci_slot: str
    card_index: int
    link: PcieLink

    def limits(self) -> GpuLimits: ...
    def processes(self) -> list: ...
    def read_sample(self) -> Sample: ...
    def read_link(self) -> PcieLink: ...
    def refresh_link(self) -> PcieLink: ...


def discover_all() -> list[GpuDevice]:
    """Every AMD and NVIDIA card on this machine, deduplicated by PCI slot."""
    from .amd_hwmon import discover as discover_amd
    from .nvidia_nvml import discover as discover_nvidia

    out: list[GpuDevice] = []
    seen: set[str] = set()
    for device in discover_amd():
        if device.pci_slot not in seen:
            seen.add(device.pci_slot)
            out.append(device)
    for device in discover_nvidia():
        if device.pci_slot not in seen:
            seen.add(device.pci_slot)
            out.append(device)
    return out


def select_default(devices: list[GpuDevice], wanted: str | None = None) -> GpuDevice | None:
    """Pick the card to drive.

    ``wanted`` is a CLI ``--gpu`` value: a device index into ``devices`` or
    a PCI slot substring. With no preference, pick a discrete card with the
    most VRAM — never silently drive a fanless iGPU over a dGPU.
    """
    if not devices:
        return None
    if wanted:
        if wanted.isdigit():
            index = int(wanted)
            if 0 <= index < len(devices):
                return devices[index]
        for device in devices:
            if wanted.lower() in device.pci_slot.lower():
                return device
        return None
    discrete = [d for d in devices if d.discrete]
    pool = discrete or devices
    return max(pool, key=lambda d: (d.vram_total_kib, len(d.name)))

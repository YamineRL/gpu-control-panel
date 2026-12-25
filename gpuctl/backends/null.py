"""Monitor-only backend for hosts with no supported GPU.

The app still runs: host CPU/RAM/PSI tiles, inference panels and the request
table all work; every hardware control reports why it is unavailable.
"""

from __future__ import annotations

import time

from ..hwmon import GpuLimits, PcieLink, Sample
from .base import GpuCapabilities, GpuDevice


class NullBackend:
    """A backend that reads nothing and can control nothing."""

    is_nvidia = False

    def __init__(self) -> None:
        self.device_dir = ""
        self.hwmon_dir = ""
        self._pwm_enable = 2
        self._limits = GpuLimits(pwm_min=0, pwm_max=0, fan_min=0, fan_max=0)
        self._link: PcieLink | None = None

    def limits(self) -> GpuLimits:
        return self._limits

    def processes(self) -> list:
        return []

    @property
    def gpu_name(self) -> str:
        return "No GPU (monitor-only)"

    @property
    def pci_slot(self) -> str:
        return ""

    @property
    def card_index(self) -> int:
        return -1

    @property
    def capabilities(self) -> GpuCapabilities:
        return GpuCapabilities(
            fan_mode="none",
            power_cap_write=False,
            sensors=frozenset(),
            has_gtt=False,
            has_fan_rpm=False,
            has_throttle_reasons=False,
        )

    def read_sample(self) -> Sample:
        return Sample(t=time.monotonic())

    def read_link(self) -> PcieLink:
        return PcieLink()

    @property
    def link(self) -> PcieLink:
        if self._link is None:
            self._link = self.read_link()
        return self._link

    def refresh_link(self) -> PcieLink:
        return self.link

    def pct_to_pwm(self, pct: float) -> int:
        return 0

    def pwm_to_pct(self, pwm: int) -> float:
        return 0.0

    @classmethod
    def discover(cls) -> list[GpuDevice]:
        return [GpuDevice(backend=cls(), name="monitor-only", pci_slot="", discrete=False)]

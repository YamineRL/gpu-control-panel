"""AMD amdgpu backend: sysfs hwmon reads plus capability discovery.

Covers Polaris through RDNA4 and APUs. RDNA3/RDNA4 cards with the overdrive
bit enabled expose ``gpu_od/fan_ctrl`` and can run the curve in hardware
(``fan_mode="od_curve"``); older cards use the pwm1 loop.
"""

from __future__ import annotations

import glob
import os

from ..hwmon import HwmonSource, Sample, _read_int, _read_text
from .amd_metrics import AmdMetrics, parse_gpu_metrics
from .base import GpuCapabilities, GpuDevice

_OVERDRIVE_BIT = 0x4000


def _read_module_int(path: str) -> int | None:
    """Read kernel module parameters, which may be decimal or hexadecimal."""
    raw = _read_text(path)
    if raw is None:
        return None
    try:
        return int(raw, 0)
    except ValueError:
        return None


class AmdBackend(HwmonSource):
    """amdgpu hwmon source with capability flags for the UI."""

    def __init__(
        self, hwmon_dir: str, device_dir: str,
        ppfeaturemask_path: str = "/sys/module/amdgpu/parameters/ppfeaturemask",
    ) -> None:
        super().__init__(hwmon_dir, device_dir)
        self._capabilities: GpuCapabilities | None = None
        self.ppfeaturemask_path = ppfeaturemask_path
        self.ttm_pages_limit_path: str | None = None

    @property
    def capabilities(self) -> GpuCapabilities:
        if self._capabilities is None:
            self._capabilities = self._detect_capabilities()
        return self._capabilities

    def _detect_capabilities(self) -> GpuCapabilities:
        sensors = frozenset(self.limits().temp_labels.values())
        od_ready = os.path.isfile(
            f"{self.device_dir}/gpu_od/fan_ctrl/fan_curve"
        ) and self._overdrive_enabled()
        fan_mode = (
            "od_curve"
            if od_ready
            else ("pwm" if os.path.exists(self.pwm1_path) else "none")
        )
        return GpuCapabilities(
            fan_mode=fan_mode,
            power_cap_write=os.path.exists(f"{self.hwmon_dir}/power1_cap"),
            sensors=sensors,
            has_gtt=os.path.exists(f"{self.device_dir}/mem_info_gtt_used"),
            has_fan_rpm=(
                os.path.exists(f"{self.hwmon_dir}/fan1_input")
                or os.path.exists(f"{self.device_dir}/gpu_od/fan_ctrl/fan_rpm")
            ),
            has_throttle_reasons=os.path.exists(f"{self.device_dir}/gpu_metrics"),
        )

    def _read_gpu_metrics(self) -> AmdMetrics | None:
        try:
            with open(self._dev("gpu_metrics"), "rb") as stream:
                return parse_gpu_metrics(stream.read())
        except OSError:
            return None

    def read_sample(self) -> Sample:
        sample = super().read_sample()
        metrics = self._read_gpu_metrics()
        if metrics is not None:
            # Keep a hwmon value when the binary table does not report that
            # field.  This is important for APUs and for unknown optional
            # attributes in a valid table.
            for name in (
                "edge_c", "junction_c", "mem_c", "soc_c", "gpu_busy_pct",
                "mem_busy_pct", "power_w", "apu_power_w", "gfx_power_w",
                "sclk_mhz", "mclk_mhz", "fan_pwm", "throttle_status",
                "indep_throttle_status", "dram_read_mbps", "dram_write_mbps",
            ):
                value = getattr(metrics, name, None)
                if value is not None:
                    setattr(sample, name, value)
        native_fan_dir = f"{self.device_dir}/gpu_od/fan_ctrl"
        native_rpm = _read_int(f"{native_fan_dir}/fan_rpm")
        if native_rpm is not None:
            # Zero is a real stopped-fan reading, not a missing tachometer.
            sample.fan_rpm = native_rpm
        native_pwm = _read_int(f"{native_fan_dir}/fan_pwm")
        if native_pwm is not None:
            sample.pwm = native_pwm
        # TTM's page limit is a module parameter on kernels that expose it;
        # absence is normal on older amdgpu drivers.  Tests and integrations
        # can supply an explicit path without touching host module state.
        paths = (
            (self.ttm_pages_limit_path,)
            if self.ttm_pages_limit_path is not None else
            (
                "/sys/module/ttm/parameters/pages_limit",
                "/sys/module/amdttm/parameters/pages_limit",
                "/sys/module/amdgpu/parameters/ttm_pages_limit",
            )
        )
        for path in paths:
            value = _read_module_int(path)
            if value is not None:
                sample.ttm_pages_limit = value
                break
        return sample

    @property
    def fan_curve_path(self) -> str:
        return self._dev("gpu_od/fan_ctrl/fan_curve")

    def read_link(self):
        link = super().read_link()
        if link.speed_gt is not None and link.width is not None:
            return link
        metrics = self._read_gpu_metrics()
        return metrics.pcie if metrics is not None and metrics.pcie is not None else link

    def _overdrive_enabled(self) -> bool:
        raw = _read_module_int(self.ppfeaturemask_path)
        return raw is not None and bool(raw & _OVERDRIVE_BIT)

    @classmethod
    def discover(cls) -> list[GpuDevice]:
        out: list[GpuDevice] = []
        for hwmon_path in sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*")):
            if _read_text(f"{hwmon_path}/name") != "amdgpu":
                continue
            device_dir = os.path.normpath(f"{hwmon_path}/../..")
            source = cls(hwmon_path, device_dir)
            vram_total = _read_int(f"{device_dir}/mem_info_vram_total") or 0
            # APUs carry their memory in GTT; a VRAM bar under 2 GiB with a
            # large GTT is an iGPU, not a discrete card.
            discrete = vram_total >= 2 * 1024 * 1024 * 1024
            out.append(
                GpuDevice(
                    backend=source,
                    name=source.gpu_name or "AMD GPU",
                    pci_slot=source.pci_slot,
                    vram_total_kib=vram_total // 1024,
                    discrete=discrete,
                )
            )
        return out


def discover() -> list[GpuDevice]:
    """Every amdgpu card on this machine."""
    return AmdBackend.discover()

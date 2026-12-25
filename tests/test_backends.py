from __future__ import annotations

import ctypes

from gpuctl.backends.base import GpuDevice, select_default
from gpuctl.backends.nvidia_nvml import NvmlBackend, _NvmlPciInfo, _NvmlMemory
from gpuctl.fancurve import DEFAULT_PROFILES, FanCurveController


def _device(name: str, slot: str, vram: int, discrete: bool = True) -> GpuDevice:
    return GpuDevice(backend=object(), name=name, pci_slot=slot, vram_total_kib=vram, discrete=discrete)


def test_default_gpu_prefers_discrete_vram_and_explicit_selection() -> None:
    integrated = _device("APU", "0000:00:02.0", 8 * 1024 * 1024, discrete=False)
    discrete = _device("dGPU", "0000:09:00.0", 16 * 1024 * 1024)
    devices = [integrated, discrete]

    assert select_default(devices) is discrete
    assert select_default(devices, "0") is integrated
    assert select_default(devices, "09:00") is discrete
    assert select_default(devices, "missing") is None


def test_fan_curve_selects_edge_and_fails_safe_when_primary_is_missing() -> None:
    profile = DEFAULT_PROFILES["balanced"]
    controller = FanCurveController(
        profile,
        crit={"edge": 90.0, "junction": 100.0},
        emergency_margin_c=10.0,
        start_pct=20.0,
        primary_sensor="edge",
    )

    assert controller.step(0.0, {"edge": 50.0}) < 100.0
    assert not controller.emergency

    missing = FanCurveController(
        profile,
        crit={"edge": 90.0, "junction": 100.0},
        emergency_margin_c=10.0,
        start_pct=20.0,
        primary_sensor="edge",
    )
    assert missing.step(0.0, {"junction": 50.0}) == 100.0
    assert missing.emergency

    hot = FanCurveController(
        profile,
        crit={"edge": 90.0},
        emergency_margin_c=10.0,
        start_pct=20.0,
        primary_sensor="edge",
    )
    assert hot.step(0.0, {"edge": 80.0}) == 100.0
    assert hot.emergency


class _FakeNvml:
    def __init__(self) -> None:
        self.count = 2

    def nvmlDeviceGetCount_v2(self, pointer) -> int:
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_uint)).contents.value = self.count
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index: int, pointer) -> int:
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p)).contents.value = index + 1
        return 0

    def nvmlDeviceGetName(self, handle, buffer, length: int) -> int:
        buffer.value = b"Fake NVIDIA GPU"
        return 0

    def nvmlDeviceGetPciInfo_v3(self, handle, pointer) -> int:
        info = ctypes.cast(pointer, ctypes.POINTER(_NvmlPciInfo)).contents
        info.busId = b"00000000:2e:00.0"
        return 0

    def nvmlDeviceGetMemoryInfo_v2(self, handle, pointer) -> int:
        memory = ctypes.cast(pointer, ctypes.POINTER(_NvmlMemory)).contents
        if memory.version != ctypes.sizeof(_NvmlMemory) | (2 << 24):
            return 1
        memory.total = 8 * 1024**3
        memory.free = 4 * 1024**3
        memory.used = 4 * 1024**3
        memory.reserved = 1024**3
        return 0


def test_nvml_discovery_checks_apis_and_reads_pci_and_memory(monkeypatch) -> None:
    import gpuctl.backends.nvidia_nvml as module

    monkeypatch.setattr(module, "_nvml", lambda: _FakeNvml())
    devices = NvmlBackend.discover()

    assert len(devices) == 2
    assert devices[0].pci_slot == "0000:2e:00.0"
    assert devices[0].vram_total_kib == 8 * 1024**2
    assert devices[0].backend.limits().pwm_max == 255
    assert devices[0].backend.processes() == []


def test_nvml_discovery_handles_missing_count_api(monkeypatch) -> None:
    import gpuctl.backends.nvidia_nvml as module

    monkeypatch.setattr(module, "_nvml", lambda: object())
    assert NvmlBackend.discover() == []

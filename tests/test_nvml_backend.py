from __future__ import annotations

import ctypes
from types import SimpleNamespace

from gpuctl.backends.nvidia_nvml import (
    NvmlBackend,
    _declare_signatures,
    _NvmlFanSpeedInfo,
    _NvmlMemory,
    _NvmlPciInfo,
    _NvmlProcessInfo,
    _NvmlProcessUtilization,
)


def _set_uint(pointer, value: int) -> None:
    ctypes.cast(pointer, ctypes.POINTER(ctypes.c_uint)).contents.value = value


def _set_ulonglong(pointer, value: int) -> None:
    ctypes.cast(pointer, ctypes.POINTER(ctypes.c_ulonglong)).contents.value = value


def _abi_callback(*argtypes):
    prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, *argtypes)
    return prototype(lambda *args: 0)


class _TelemetryNvml:
    """Small ctypes fake implementing the NVML calls used by the backend."""

    def nvmlDeviceGetPowerManagementLimitConstraints(self, handle, minimum, maximum) -> int:
        _set_uint(minimum, 100_000)
        _set_uint(maximum, 300_000)
        return 0

    def nvmlDeviceGetPowerManagementLimit(self, handle, pointer) -> int:
        _set_uint(pointer, 200_000)
        return 0

    def nvmlDeviceGetPowerManagementDefaultLimit(self, handle, pointer) -> int:
        _set_uint(pointer, 250_000)
        return 0

    def nvmlDeviceGetTemperatureThreshold(self, handle, threshold, pointer) -> int:
        _set_uint(pointer, 95 if threshold == 0 else 90)
        return 0

    def nvmlDeviceGetMinMaxFanSpeed(self, handle, minimum, maximum) -> int:
        _set_uint(minimum, 10)
        _set_uint(maximum, 90)
        return 0

    def nvmlDeviceGetTemperature(self, handle, sensor, pointer) -> int:
        _set_uint(pointer, 72)
        return 0

    def nvmlDeviceGetUtilizationRates(self, handle, pointer) -> int:
        utilization = ctypes.cast(pointer, ctypes.POINTER(ctypes.c_uint * 2)).contents
        utilization[0], utilization[1] = 63, 17
        return 0

    def nvmlDeviceGetMemoryInfo_v2(self, handle, pointer) -> int:
        memory = ctypes.cast(pointer, ctypes.POINTER(_NvmlMemory)).contents
        if memory.version != ctypes.sizeof(_NvmlMemory) | (2 << 24):
            return 1
        memory.total = 16 * 1024**3
        memory.reserved = 2 * 1024**3
        memory.free = 10 * 1024**3
        memory.used = 4 * 1024**3
        return 0

    def nvmlDeviceGetNumFans(self, handle, pointer) -> int:
        _set_uint(pointer, 2)
        return 0

    def nvmlDeviceGetFanSpeed_v2(self, handle, fan, pointer) -> int:
        _set_uint(pointer, (40, 70)[fan])
        return 0

    def nvmlDeviceGetFanSpeedRPM(self, handle, pointer) -> int:
        info = ctypes.cast(pointer, ctypes.POINTER(_NvmlFanSpeedInfo)).contents
        if info.version != ctypes.sizeof(_NvmlFanSpeedInfo) | (1 << 24):
            return 1
        info.speed = (2000, 3500)[info.fan]
        return 0

    def nvmlDeviceGetPowerUsage(self, handle, pointer) -> int:
        _set_uint(pointer, 123_000)
        return 0

    def nvmlDeviceGetClockInfo(self, handle, clock, pointer) -> int:
        _set_uint(pointer, 1800 if clock == 0 else 8000)
        return 0

    def nvmlDeviceGetCurrentClocksEventReasons(self, handle, pointer) -> int:
        _set_ulonglong(pointer, 0x0009)
        return 0

    def nvmlDeviceGetPcieThroughput(self, handle, counter, pointer) -> int:
        # KB/s: TX = 1 GiB/s and RX = 2 GiB/s after conversion.
        _set_uint(pointer, (1024 * 1024, 2 * 1024 * 1024)[counter])
        return 0

    def nvmlDeviceGetCurrPcieLinkGeneration(self, handle, pointer) -> int:
        _set_uint(pointer, 4)
        return 0

    def nvmlDeviceGetMaxPcieLinkGeneration(self, handle, pointer) -> int:
        _set_uint(pointer, 5)
        return 0

    def nvmlDeviceGetCurrPcieLinkWidth(self, handle, pointer) -> int:
        _set_uint(pointer, 16)
        return 0

    def nvmlDeviceGetMaxPcieLinkWidth(self, handle, pointer) -> int:
        _set_uint(pointer, 16)
        return 0


def _backend(lib) -> NvmlBackend:
    return NvmlBackend(1, 0, "Fake NVIDIA", "0000:2e:00.0", lib=lib)


def test_nvml_struct_layouts_match_c_abi() -> None:
    # These are the public NVML v1/v2 structures, including C alignment.
    assert ctypes.sizeof(_NvmlMemory) == 40
    assert ctypes.sizeof(_NvmlPciInfo) == 68
    assert ctypes.sizeof(_NvmlProcessInfo) == 24
    assert ctypes.sizeof(_NvmlProcessUtilization) == 32
    assert ctypes.sizeof(_NvmlFanSpeedInfo) == 12


def test_nvml_power_signatures_match_uint_abi() -> None:
    uint_ptr = ctypes.POINTER(ctypes.c_uint)
    lib = SimpleNamespace(
        nvmlDeviceGetPowerUsage=_abi_callback(uint_ptr),
        nvmlDeviceGetPowerManagementLimit=_abi_callback(uint_ptr),
        nvmlDeviceGetPowerManagementDefaultLimit=_abi_callback(uint_ptr),
        nvmlDeviceGetPowerManagementLimitConstraints=_abi_callback(uint_ptr, uint_ptr),
        nvmlDeviceSetPowerManagementLimit=_abi_callback(ctypes.c_uint),
    )
    _declare_signatures(lib)
    value = ctypes.c_uint(123_000)
    calls = (
        ("nvmlDeviceGetPowerUsage", (1, ctypes.byref(value))),
        ("nvmlDeviceGetPowerManagementLimit", (1, ctypes.byref(value))),
        ("nvmlDeviceGetPowerManagementDefaultLimit", (1, ctypes.byref(value))),
        ("nvmlDeviceGetPowerManagementLimitConstraints", (1, ctypes.byref(value), ctypes.byref(value))),
        ("nvmlDeviceSetPowerManagementLimit", (1, ctypes.c_uint(200_000))),
    )
    for name, args in calls:
        assert getattr(lib, name)(*args) == 0


def test_nvml_sample_reads_fans_pcie_memory_and_limits() -> None:
    backend = _backend(_TelemetryNvml())
    sample = backend.read_sample()

    assert sample.edge_c == 72.0
    assert sample.fan_speed_pct == (40, 70)
    assert sample.fan_rpms == (2000, 3500)
    assert sample.fan_rpm == 2000
    assert sample.pwm == 102
    assert sample.power_w == 123.0
    assert sample.vram_used == 4 * 1024**3
    assert sample.vram_reserved == 2 * 1024**3
    assert sample.pcie_tx_gbs == 1.0
    assert sample.pcie_rx_gbs == 2.0
    assert sample.throttle_reasons == ("GPU IDLE", "HW SLOWDOWN")
    assert sample.sclk_mhz == 1800
    assert sample.mclk_mhz == 8000

    limits = backend.limits()
    assert limits.power_cap == 200.0
    assert limits.power_cap_default == 250.0
    assert limits.power_cap_min == 100.0
    assert limits.power_cap_max == 300.0
    assert limits.fan_min == 10
    assert limits.fan_max == 90
    assert limits.temp_crit["edge"] == 95.0

    link = backend.read_link()
    assert link.speed_gt == 16.0
    assert link.max_speed_gt == 32.0
    assert link.width == 16
    assert link.max_width == 16


class _ProcessNvml:
    def nvmlDeviceGetComputeRunningProcesses_v3(self, handle, count, infos) -> int:
        if infos is None:
            _set_uint(count, 1)
            return 0
        info = ctypes.cast(infos, ctypes.POINTER(_NvmlProcessInfo)).contents
        info.pid = 101
        info.usedGpuMemory = 4 * 1024**3
        return 0

    def nvmlDeviceGetGraphicsRunningProcesses_v2(self, handle, count, infos) -> int:
        if infos is None:
            _set_uint(count, 2)
            return 0
        processes = ctypes.cast(infos, ctypes.POINTER(_NvmlProcessInfo))
        processes[0].pid = 101
        processes[0].usedGpuMemory = 4 * 1024**3
        processes[1].pid = 102
        processes[1].usedGpuMemory = 2 * 1024**3
        return 0

    def nvmlDeviceGetProcessUtilization(self, handle, utilization, count, timestamp) -> int:
        if utilization is None:
            _set_uint(count, 2)
            return 0
        samples = ctypes.cast(utilization, ctypes.POINTER(_NvmlProcessUtilization))
        samples[0].pid = 101
        samples[0].timeStamp = 123
        samples[0].smUtil = 88
        samples[1].pid = 102
        samples[1].timeStamp = 124
        samples[1].smUtil = 12
        _set_uint(count, 2)
        return 0


def test_nvml_processes_use_batched_utilization_without_double_vram(monkeypatch) -> None:
    import gpuctl.backends.nvidia_nvml as module

    monkeypatch.setattr(module, "_proc_uid", lambda pid: 1000)
    monkeypatch.setattr(module, "_username_for_uid", lambda uid: "tester")
    monkeypatch.setattr(module, "_proc_rss_kib", lambda pid: 1024)
    monkeypatch.setattr(module, "_proc_command", lambda pid: "fake-process")

    rows = _backend(_ProcessNvml()).processes()
    assert [(row.pid, row.vram_kib, row.gpu_pct) for row in rows] == [
        (101, 4 * 1024**2, 88.0),
        (102, 2 * 1024**2, 12.0),
    ]
    assert rows[0].type_label == "compute"
    assert rows[1].type_label == "graphics"


class _LegacyDiscoveryNvml:
    def nvmlDeviceGetCount(self, pointer) -> int:
        _set_uint(pointer, 1)
        return 0

    def nvmlDeviceGetHandleByIndex(self, index, pointer) -> int:
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p)).contents.value = 1
        return 0

    def nvmlDeviceGetName(self, handle, buffer, length) -> int:
        buffer.value = b"Legacy NVIDIA"
        return 0

    def nvmlDeviceGetPciInfo(self, handle, pointer) -> int:
        info = ctypes.cast(pointer, ctypes.POINTER(_NvmlPciInfo)).contents
        info.busIdLegacy = b"00000000:2e:00.0"
        return 0

    def nvmlDeviceGetMemoryInfo_v2(self, handle, pointer) -> int:
        memory = ctypes.cast(pointer, ctypes.POINTER(_NvmlMemory)).contents
        memory.total = 8 * 1024**3
        memory.reserved = 0
        memory.free = 4 * 1024**3
        memory.used = 4 * 1024**3
        return 0


def test_nvml_discovery_falls_back_to_unversioned_apis(monkeypatch) -> None:
    import gpuctl.backends.nvidia_nvml as module

    monkeypatch.setattr(module, "_nvml", lambda: _LegacyDiscoveryNvml())
    devices = NvmlBackend.discover()
    assert len(devices) == 1
    assert devices[0].name == "Legacy NVIDIA"
    assert devices[0].pci_slot == "0000:2e:00.0"


def test_nvml_optional_apis_leave_sample_fields_unknown() -> None:
    backend = NvmlBackend(1, 0, "Unknown", "", lib=object())
    sample = backend.read_sample()
    assert sample.edge_c is None
    assert sample.power_w is None
    assert sample.vram_total is None
    assert sample.fan_speed_pct == (None,)
    assert sample.fan_rpms == (None,)
    assert sample.pcie_tx_gbs is None
    assert sample.pcie_rx_gbs is None

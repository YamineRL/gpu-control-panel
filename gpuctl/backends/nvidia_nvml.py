"""NVIDIA backend using one persistent, in-process NVML library handle.

Every NVML call is checked.  A missing optional API or a failed query leaves
that field unknown instead of turning a monitor into a crash; discovery can
fall back to the legacy ``nvidia-smi`` source when NVML is unavailable.
"""

from __future__ import annotations

import ctypes
import os
import time

from ..gpu_processes import (
    GpuProcess,
    _proc_command,
    _proc_rss_kib,
    _proc_uid,
    _username_for_uid,
)
from ..hwmon import (
    GpuLimits,
    NvidiaHwmonSource,
    PcieLink,
    Sample,
    _parse_link_rate,
    _read_int,
    _read_text,
)
from .base import GpuCapabilities, GpuDevice

_NVML_TEMP_GPU = 0  # nvmlTemperatureSensors_t: GPU
_NVML_TEMP_SHUTDOWN = 0  # nvmlTemperatureThresholds_t: shutdown
_NVML_TEMP_SLOWDOWN = 1  # nvmlTemperatureThresholds_t: slowdown
_NVML_CLOCK_GRAPHICS = 0
_NVML_CLOCK_MEM = 2


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvmlMemory(ctypes.Structure):
    # nvmlMemory_v2_t: version, total, reserved, free, used.
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlMemoryLegacy(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlPciInfo(ctypes.Structure):
    # nvmlPciInfo_t (the v3/unversioned layout).
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


class _NvmlProcessInfo(ctypes.Structure):
    # nvmlProcessInfo_v2_t / nvmlProcessInfo_t.
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class _NvmlProcessInfoLegacy(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
    ]


class _NvmlProcessUtilization(ctypes.Structure):
    # nvmlProcessUtilizationSample_t.
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("timeStamp", ctypes.c_ulonglong),
        ("smUtil", ctypes.c_uint),
        ("memUtil", ctypes.c_uint),
        ("encUtil", ctypes.c_uint),
        ("decUtil", ctypes.c_uint),
    ]


class _NvmlFanSpeedInfo(ctypes.Structure):
    # nvmlFanSpeedInfo_v1_t.
    _fields_ = [
        ("version", ctypes.c_uint),
        ("fan", ctypes.c_uint),
        ("speed", ctypes.c_uint),
    ]


# NVML uses NVML_STRUCT_VERSION(data, version), which combines the C struct
# size with the version in the high byte.  These prototypes also prevent
# ctypes from truncating handles, pointers, or 64-bit output values.
_NVML_UINT_PTR = ctypes.POINTER(ctypes.c_uint)
_NVML_ULONG_PTR = ctypes.POINTER(ctypes.c_ulonglong)
_NVML_HANDLE_PTR = ctypes.POINTER(ctypes.c_void_p)
_NVML_ARG_TYPES = {
    "nvmlInit_v2": (),
    "nvmlDeviceGetCount_v2": (_NVML_UINT_PTR,),
    "nvmlDeviceGetCount": (_NVML_UINT_PTR,),
    "nvmlDeviceGetHandleByIndex_v2": (ctypes.c_uint, _NVML_HANDLE_PTR),
    "nvmlDeviceGetHandleByIndex": (ctypes.c_uint, _NVML_HANDLE_PTR),
    "nvmlDeviceGetName": (
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_char), ctypes.c_uint,
    ),
    "nvmlDeviceGetPciInfo_v3": (ctypes.c_void_p, ctypes.POINTER(_NvmlPciInfo)),
    "nvmlDeviceGetPciInfo_v2": (ctypes.c_void_p, ctypes.POINTER(_NvmlPciInfo)),
    "nvmlDeviceGetPciInfo": (ctypes.c_void_p, ctypes.POINTER(_NvmlPciInfo)),
    "nvmlDeviceGetMemoryInfo_v2": (ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)),
    "nvmlDeviceGetMemoryInfo": (ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryLegacy)),
    "nvmlDeviceGetPowerManagementLimitConstraints": (
        ctypes.c_void_p, _NVML_UINT_PTR, _NVML_UINT_PTR,
    ),
    "nvmlDeviceGetPowerManagementLimit": (ctypes.c_void_p, _NVML_UINT_PTR),
    "nvmlDeviceGetPowerManagementDefaultLimit": (ctypes.c_void_p, _NVML_UINT_PTR),
    "nvmlDeviceSetPowerManagementLimit": (ctypes.c_void_p, ctypes.c_uint),
    "nvmlDeviceGetPowerUsage": (ctypes.c_void_p, _NVML_UINT_PTR),
    "nvmlDeviceGetTemperatureThreshold": (
        ctypes.c_void_p, ctypes.c_int, _NVML_UINT_PTR,
    ),
    "nvmlDeviceGetTemperature": (ctypes.c_void_p, ctypes.c_int, _NVML_UINT_PTR),
    "nvmlDeviceGetUtilizationRates": (
        ctypes.c_void_p, ctypes.POINTER(_NvmlUtilization),
    ),
    "nvmlDeviceGetNumFans": (ctypes.c_void_p, _NVML_UINT_PTR),
    "nvmlDeviceGetMinMaxFanSpeed": (
        ctypes.c_void_p, _NVML_UINT_PTR, _NVML_UINT_PTR,
    ),
    "nvmlDeviceGetFanSpeed_v2": (
        ctypes.c_void_p, ctypes.c_uint, _NVML_UINT_PTR,
    ),
    "nvmlDeviceGetFanSpeed": (ctypes.c_void_p, _NVML_UINT_PTR),
    "nvmlDeviceSetFanSpeed_v2": (
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint,
    ),
    "nvmlDeviceSetFanSpeed": (ctypes.c_void_p, ctypes.c_uint),
    "nvmlDeviceGetFanSpeedRPM": (
        ctypes.c_void_p, ctypes.POINTER(_NvmlFanSpeedInfo),
    ),
    "nvmlDeviceGetClockInfo": (ctypes.c_void_p, ctypes.c_int, _NVML_UINT_PTR),
    "nvmlDeviceGetCurrentClocksEventReasons": (
        ctypes.c_void_p, _NVML_ULONG_PTR,
    ),
    "nvmlDeviceGetPcieThroughput": (
        ctypes.c_void_p, ctypes.c_int, _NVML_UINT_PTR,
    ),
    "nvmlDeviceGetCurrPcieLinkGeneration": (ctypes.c_void_p, _NVML_UINT_PTR),
    "nvmlDeviceGetMaxPcieLinkGeneration": (ctypes.c_void_p, _NVML_UINT_PTR),
    "nvmlDeviceGetPcieSpeed": (ctypes.c_void_p, _NVML_UINT_PTR),
    "nvmlDeviceGetPcieLinkMaxSpeed": (ctypes.c_void_p, _NVML_UINT_PTR),
    "nvmlDeviceGetCurrPcieLinkWidth": (ctypes.c_void_p, _NVML_UINT_PTR),
    "nvmlDeviceGetMaxPcieLinkWidth": (ctypes.c_void_p, _NVML_UINT_PTR),
    "nvmlDeviceGetProcessUtilization": (
        ctypes.c_void_p, ctypes.POINTER(_NvmlProcessUtilization),
        _NVML_UINT_PTR, ctypes.c_ulonglong,
    ),
    "nvmlDeviceGetComputeRunningProcesses_v3": (
        ctypes.c_void_p, _NVML_UINT_PTR, ctypes.POINTER(_NvmlProcessInfo),
    ),
    "nvmlDeviceGetComputeRunningProcesses_v2": (
        ctypes.c_void_p, _NVML_UINT_PTR, ctypes.POINTER(_NvmlProcessInfo),
    ),
    "nvmlDeviceGetComputeRunningProcesses": (
        ctypes.c_void_p, _NVML_UINT_PTR, ctypes.POINTER(_NvmlProcessInfoLegacy),
    ),
    "nvmlDeviceGetGraphicsRunningProcesses_v3": (
        ctypes.c_void_p, _NVML_UINT_PTR, ctypes.POINTER(_NvmlProcessInfo),
    ),
    "nvmlDeviceGetGraphicsRunningProcesses_v2": (
        ctypes.c_void_p, _NVML_UINT_PTR, ctypes.POINTER(_NvmlProcessInfo),
    ),
    "nvmlDeviceGetGraphicsRunningProcesses": (
        ctypes.c_void_p, _NVML_UINT_PTR, ctypes.POINTER(_NvmlProcessInfoLegacy),
    ),
    "nvmlDeviceGetMPSComputeRunningProcesses_v3": (
        ctypes.c_void_p, _NVML_UINT_PTR, ctypes.POINTER(_NvmlProcessInfo),
    ),
    "nvmlDeviceGetMPSComputeRunningProcesses_v2": (
        ctypes.c_void_p, _NVML_UINT_PTR, ctypes.POINTER(_NvmlProcessInfo),
    ),
    "nvmlDeviceGetMPSComputeRunningProcesses": (
        ctypes.c_void_p, _NVML_UINT_PTR, ctypes.POINTER(_NvmlProcessInfoLegacy),
    ),
}


def _declare_signatures(lib) -> None:
    """Declare prototypes only for a real CDLL; Python fakes need none."""
    for name, argtypes in _NVML_ARG_TYPES.items():
        function = getattr(lib, name, None)
        if function is not None:
            function.argtypes = argtypes
            function.restype = ctypes.c_int


_lib = None
_lib_failed = False


def _nvml():
    """Load and initialize NVML once; return ``None`` when unavailable."""
    global _lib, _lib_failed
    if _lib is not None or _lib_failed:
        return _lib
    for name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        _lib_failed = True
        return None
    try:
        _declare_signatures(lib)
        if lib.nvmlInit_v2() != 0:
            _lib_failed = True
            return None
    except (AttributeError, OSError):
        _lib_failed = True
        return None
    _lib = lib
    return lib


def _memory_info(lib, handle) -> tuple[int, int, int] | None:
    """Return ``(total, used, reserved)`` bytes, or ``None`` on failure."""
    if lib is None:
        return None
    memory = _NvmlMemory()
    memory.version = ctypes.sizeof(_NvmlMemory) | (2 << 24)
    try:
        function = getattr(lib, "nvmlDeviceGetMemoryInfo_v2", None)
        if function is not None and function(handle, ctypes.byref(memory)) == 0:
            return memory.total, memory.used, memory.reserved
    except (AttributeError, OSError, ctypes.ArgumentError):
        pass
    legacy = _NvmlMemoryLegacy()
    try:
        function = getattr(lib, "nvmlDeviceGetMemoryInfo", None)
        if function is not None and function(handle, ctypes.byref(legacy)) == 0:
            return legacy.total, legacy.used, 0
    except (AttributeError, OSError, ctypes.ArgumentError):
        pass
    return None


def _pci_slot(raw: bytes) -> str:
    value = raw.split(b"\0", 1)[0].decode(errors="replace").lower()
    if ":" in value:
        domain, rest = value.split(":", 1)
        # NVML commonly returns 00000000:2e:00.0; sysfs uses 0000:2e:00.0.
        if len(domain) == 8:
            return f"{domain[-4:]}:{rest}"
        return value
    return value


# Values from nvmlClocksEventReason*/nvmlClocksThrottleReason* in nvml.h.
_THROTTLE_BITS = (
    (0x0001, "GPU IDLE"),
    (0x0002, "APPLICATION CLOCKS"),
    (0x0004, "SW POWER CAP"),
    (0x0008, "HW SLOWDOWN"),
    (0x0010, "SYNC BOOST"),
    (0x0020, "SW THERMAL"),
    (0x0040, "HW THERMAL"),
    (0x0080, "HW POWER BRAKE"),
    (0x0100, "DISPLAY CLOCKS"),
    (0x0200, "BOARD LIMIT"),
    (0x0400, "RELIABILITY"),
)

_PCIE_GENERATION_RATES = {
    1: 2.5,
    2: 5.0,
    3: 8.0,
    4: 16.0,
    5: 32.0,
    6: 64.0,
}
_PCIE_TX_BYTES = 0
_PCIE_RX_BYTES = 1


def _pcie_rate(value: int | None) -> float | None:
    """Convert NVML link-generation/speed codes to PCIe GT/s."""
    if value is None:
        return None
    if value in _PCIE_GENERATION_RATES:
        return _PCIE_GENERATION_RATES[value]
    # Some bindings expose the legacy MB/s value instead of the enum code.
    if value in (2500, 5000, 8000, 16000, 32000, 64000):
        return value / 1000.0
    return None


class NvmlBackend:
    """One NVIDIA GPU read through NVML, with no polling subprocesses."""

    is_nvidia = True

    def __init__(self, handle, gpu_index: int, name: str, pci_slot: str, lib=None) -> None:
        self._handle = handle
        self._lib = lib
        self.gpu_index = gpu_index
        self._gpu_name = name
        self.device_dir = f"/sys/bus/pci/devices/{pci_slot}" if pci_slot else ""
        self.hwmon_dir = ""
        self._pwm_enable = 2
        self._link: PcieLink | None = None
        self._capabilities: GpuCapabilities | None = None
        self._limits = self._discover_limits()

    def limits(self) -> GpuLimits:
        return self._limits

    @property
    def gpu_name(self) -> str:
        return self._gpu_name or "NVIDIA GPU"

    @property
    def pci_slot(self) -> str:
        return os.path.basename(os.path.realpath(self.device_dir)) if self.device_dir else ""

    @property
    def card_index(self) -> int:
        return self.gpu_index

    @property
    def pwm1_path(self) -> str:
        return ""  # NVML sets fan speed directly; privileged.py handles root.

    @property
    def pwm1_enable_path(self) -> str:
        return ""

    @property
    def capabilities(self) -> GpuCapabilities:
        if self._capabilities is None:
            lib = self._library()
            self._capabilities = GpuCapabilities(
                fan_mode="nvml" if lib is not None else "none",
                power_cap_write=lib is not None and hasattr(lib, "nvmlDeviceSetPowerManagementLimit"),
                sensors=frozenset({"edge"}) if lib is not None else frozenset(),
                has_gtt=False,
                has_fan_rpm=lib is not None and hasattr(lib, "nvmlDeviceGetFanSpeedRPM"),
                has_throttle_reasons=lib is not None and hasattr(lib, "nvmlDeviceGetCurrentClocksEventReasons"),
            )
        return self._capabilities

    def _library(self):
        return self._lib if self._lib is not None else _nvml()

    def _invoke(self, name: str, *args) -> int | None:
        lib = self._library()
        if lib is None:
            return None
        function = getattr(lib, name, None)
        if function is None:
            return None
        try:
            result = function(*args)
        except (AttributeError, OSError, TypeError, ctypes.ArgumentError):
            return None
        # ctypes functions return an NVML status integer.  Treat a fake or
        # older binding returning None as success only for test doubles.
        return 0 if result is None else int(result)

    def _uint(self, name: str, *args) -> int | None:
        value = ctypes.c_uint(0)
        return value.value if self._invoke(name, *args, ctypes.byref(value)) == 0 else None

    def _int(self, name: str, *args) -> int | None:
        value = ctypes.c_int(0)
        return value.value if self._invoke(name, *args, ctypes.byref(value)) == 0 else None

    def _ulonglong(self, name: str, *args) -> int | None:
        value = ctypes.c_ulonglong(0)
        return value.value if self._invoke(name, *args, ctypes.byref(value)) == 0 else None

    def _discover_limits(self) -> GpuLimits:
        minimum = ctypes.c_uint(0)
        maximum = ctypes.c_uint(0)
        if self._invoke(
            "nvmlDeviceGetPowerManagementLimitConstraints",
            self._handle, ctypes.byref(minimum), ctypes.byref(maximum),
        ) != 0:
            minimum.value = maximum.value = 0

        current_value = self._uint("nvmlDeviceGetPowerManagementLimit", self._handle)
        default_value = self._uint("nvmlDeviceGetPowerManagementDefaultLimit", self._handle)
        if default_value is None:
            # Older drivers do not expose the default-limit query.  The
            # current limit is the best available restoration target.
            default_value = current_value

        shutdown = self._uint(
            "nvmlDeviceGetTemperatureThreshold", self._handle, _NVML_TEMP_SHUTDOWN
        )
        slowdown = self._uint(
            "nvmlDeviceGetTemperatureThreshold", self._handle, _NVML_TEMP_SLOWDOWN
        )
        critical = shutdown if shutdown is not None else slowdown
        if critical is None:
            critical = 94
        emergency = shutdown if shutdown is not None else critical + 10

        fan_min = ctypes.c_uint(0)
        fan_max = ctypes.c_uint(100)
        if self._invoke(
            "nvmlDeviceGetMinMaxFanSpeed",
            self._handle, ctypes.byref(fan_min), ctypes.byref(fan_max),
        ) != 0:
            fan_min.value, fan_max.value = 0, 100

        return GpuLimits(
            pwm_min=0,
            pwm_max=255,
            # NVML fan limits are percentages, unlike hwmon's RPM limits.
            fan_min=fan_min.value,
            fan_max=fan_max.value,
            temp_labels={"temp1": "edge"},
            temp_crit={"edge": float(critical)},
            temp_emergency={"edge": float(emergency)},
            power_cap=current_value / 1000.0 if current_value is not None else None,
            power_cap_default=default_value / 1000.0 if default_value is not None else None,
            power_cap_min=minimum.value / 1000.0 if minimum.value else None,
            power_cap_max=maximum.value / 1000.0 if maximum.value else None,
        )

    def _read_fans(self) -> tuple[list[int | None], list[int | None]]:
        """Return per-fan percentage and RPM readings, preserving fan indices."""
        count = self._uint("nvmlDeviceGetNumFans", self._handle)
        if count is None:
            # Legacy NVML has no fan-count query; fan zero is the old API's
            # only fan.
            count = 1
        if count <= 0:
            return [], []
        percentages: list[int | None] = []
        rpms: list[int | None] = []
        for fan_index in range(count):
            pct = self._uint("nvmlDeviceGetFanSpeed_v2", self._handle, fan_index)
            if pct is None and fan_index == 0:
                pct = self._uint("nvmlDeviceGetFanSpeed", self._handle)
            percentages.append(pct)

            info = _NvmlFanSpeedInfo()
            info.version = ctypes.sizeof(_NvmlFanSpeedInfo) | (1 << 24)
            info.fan = fan_index
            # nvmlDeviceGetFanSpeedRPM(device, &info); info.fan selects
            # the fan and is part of nvmlFanSpeedInfo_v1_t.
            if self._invoke(
                "nvmlDeviceGetFanSpeedRPM", self._handle, ctypes.byref(info)
            ) == 0:
                rpms.append(info.speed)
            else:
                rpms.append(None)
        return percentages, rpms

    def read_sample(self) -> Sample:
        lib = self._library()
        if lib is None:
            return Sample(t=time.monotonic())
        temp = self._uint("nvmlDeviceGetTemperature", self._handle, _NVML_TEMP_GPU)
        utilization = _NvmlUtilization()
        gpu_busy = mem_busy = None
        if self._invoke("nvmlDeviceGetUtilizationRates", self._handle, ctypes.byref(utilization)) == 0:
            gpu_busy, mem_busy = utilization.gpu, utilization.memory
        memory = _memory_info(lib, self._handle)
        fan_pcts, fan_rpms = self._read_fans()
        fan = fan_pcts[0] if fan_pcts else None
        power = self._uint("nvmlDeviceGetPowerUsage", self._handle)
        sclk = self._uint("nvmlDeviceGetClockInfo", self._handle, _NVML_CLOCK_GRAPHICS)
        mclk = self._uint("nvmlDeviceGetClockInfo", self._handle, _NVML_CLOCK_MEM)
        reasons = ctypes.c_ulonglong(0)
        throttle: tuple[str, ...] = ()
        if self._invoke(
            "nvmlDeviceGetCurrentClocksEventReasons", self._handle, ctypes.byref(reasons)
        ) == 0:
            throttle = tuple(label for bit, label in _THROTTLE_BITS if reasons.value & bit)

        # nvmlDeviceGetPcieThroughput(device, counter, value) returns KB/s.
        # TX and RX are separate counters, not three output parameters.
        tx_kib_s = self._uint("nvmlDeviceGetPcieThroughput", self._handle, _PCIE_TX_BYTES)
        rx_kib_s = self._uint("nvmlDeviceGetPcieThroughput", self._handle, _PCIE_RX_BYTES)
        tx_gbs = tx_kib_s / (1024.0 * 1024.0) if tx_kib_s is not None else None
        rx_gbs = rx_kib_s / (1024.0 * 1024.0) if rx_kib_s is not None else None
        pwm = None
        if fan is not None:
            pwm = max(0, min(255, round(fan * 255 / 100.0)))
        return Sample(
            t=time.monotonic(),
            edge_c=float(temp) if temp is not None else None,
            fan_rpm=fan_rpms[0] if fan_rpms else None,
            fan_speed_pct=tuple(fan_pcts),
            fan_rpms=tuple(fan_rpms),
            pwm=pwm,
            pwm_enable=self._pwm_enable,
            gpu_busy_pct=gpu_busy,
            mem_busy_pct=mem_busy,
            power_w=power / 1000.0 if power is not None else None,
            vram_used=memory[1] if memory else None,
            vram_total=memory[0] if memory else None,
            vram_reserved=memory[2] if memory else None,
            pcie_rx_gbs=rx_gbs,
            pcie_tx_gbs=tx_gbs,
            throttle_reasons=throttle,
            sclk_mhz=sclk,
            mclk_mhz=mclk,
        )

    def read_link(self) -> PcieLink:
        """Read live PCIe generation/width through NVML, with sysfs fallback."""
        current_gen = self._uint("nvmlDeviceGetCurrPcieLinkGeneration", self._handle)
        max_gen = self._uint("nvmlDeviceGetMaxPcieLinkGeneration", self._handle)
        speed_gt = _pcie_rate(current_gen)
        max_speed_gt = _pcie_rate(max_gen)
        if speed_gt is None:
            speed_gt = _pcie_rate(self._uint("nvmlDeviceGetPcieSpeed", self._handle))
        if max_speed_gt is None:
            max_speed_gt = _pcie_rate(self._uint("nvmlDeviceGetPcieLinkMaxSpeed", self._handle))

        width = self._uint("nvmlDeviceGetCurrPcieLinkWidth", self._handle)
        max_width = self._uint("nvmlDeviceGetMaxPcieLinkWidth", self._handle)
        device = self.device_dir
        if device:
            if speed_gt is None:
                speed_gt = _parse_link_rate(_read_text(f"{device}/current_link_speed"))
            if max_speed_gt is None:
                max_speed_gt = _parse_link_rate(_read_text(f"{device}/max_link_speed"))
            if width is None:
                width = _read_int(f"{device}/current_link_width")
            if max_width is None:
                max_width = _read_int(f"{device}/max_link_width")
        return PcieLink(
            speed_gt=speed_gt,
            width=width,
            max_speed_gt=max_speed_gt,
            max_width=max_width,
        )

    @property
    def link(self) -> PcieLink:
        if self._link is None:
            self._link = self.read_link()
        return self._link

    def refresh_link(self) -> PcieLink:
        self._link = self.read_link()
        return self._link

    def pct_to_pwm(self, pct: float) -> int:
        return round(255 * max(0.0, min(100.0, pct)) / 100.0)

    def pwm_to_pct(self, pwm: int) -> float:
        return max(0.0, min(100.0, pwm / 255 * 100.0))

    def set_fan_pct(self, pct: float) -> None:
        value = int(round(max(0.0, min(100.0, pct))))
        result = self._invoke("nvmlDeviceSetFanSpeed_v2", self._handle, 0, value)
        if result is None:
            result = self._invoke("nvmlDeviceSetFanSpeed", self._handle, value)
        if result != 0:
            raise RuntimeError(f"NVML fan write failed (status {result})")
        self._pwm_enable = 1

    def set_power_cap(self, watts: float | None) -> None:
        """Set a hardware-bounded cap; ``None`` restores the stock cap."""
        if watts is None:
            watts = self.limits().power_cap_default
        if watts is None:
            raise ValueError("NVML does not report a default power cap")
        if self.limits().power_cap_min is not None:
            watts = max(watts, self.limits().power_cap_min)
        if self.limits().power_cap_max is not None:
            watts = min(watts, self.limits().power_cap_max)
        result = self._invoke(
            "nvmlDeviceSetPowerManagementLimit", self._handle, int(round(watts * 1000))
        )
        if result != 0:
            raise RuntimeError(f"NVML power-cap write failed (status {result})")
        self._limits.power_cap = watts

    def _read_process_list(self, api: str, structure):
        """Read one NVML process-list API, or None when it is unavailable."""
        count = ctypes.c_uint(0)
        if self._invoke(api, self._handle, ctypes.byref(count), None) != 0:
            return None
        if count.value == 0:
            return []
        if count.value > 4096:
            return None
        array = (structure * count.value)()
        if self._invoke(api, self._handle, ctypes.byref(count), array) != 0:
            return None
        return list(array[: count.value])

    def _process_utilization(self) -> dict[int, _NvmlProcessUtilization]:
        """Read NVML's batched process-utilization sample array."""
        count = ctypes.c_uint(0)
        timestamp = ctypes.c_ulonglong(0)
        api = "nvmlDeviceGetProcessUtilization"
        if self._invoke(api, self._handle, None, ctypes.byref(count), timestamp) != 0:
            return {}
        if count.value == 0 or count.value > 4096:
            return {}
        array = (_NvmlProcessUtilization * count.value)()
        actual = ctypes.c_uint(count.value)
        if self._invoke(api, self._handle, array, ctypes.byref(actual), timestamp) != 0:
            return {}
        return {sample.pid: sample for sample in array[: actual.value]}

    def _process_rows(self) -> list[GpuProcess]:
        rows: dict[int, dict[str, float | int | str]] = {}
        api_groups = (
            ("compute", (
                "nvmlDeviceGetComputeRunningProcesses_v3",
                "nvmlDeviceGetComputeRunningProcesses_v2",
                "nvmlDeviceGetComputeRunningProcesses",
            )),
            ("graphics", (
                "nvmlDeviceGetGraphicsRunningProcesses_v3",
                "nvmlDeviceGetGraphicsRunningProcesses_v2",
                "nvmlDeviceGetGraphicsRunningProcesses",
            )),
            ("compute", (
                "nvmlDeviceGetMPSComputeRunningProcesses_v3",
                "nvmlDeviceGetMPSComputeRunningProcesses_v2",
                "nvmlDeviceGetMPSComputeRunningProcesses",
            )),
        )
        legacy_apis = {
            "nvmlDeviceGetComputeRunningProcesses",
            "nvmlDeviceGetGraphicsRunningProcesses",
            "nvmlDeviceGetMPSComputeRunningProcesses",
        }
        for label, api_names in api_groups:
            for api in api_names:
                structure = _NvmlProcessInfoLegacy if api in legacy_apis else _NvmlProcessInfo
                infos = self._read_process_list(api, structure)
                if infos is None:
                    continue
                for info in infos:
                    row = rows.setdefault(info.pid, {"vram": 0, "gpu": 0.0, "label": label})
                    # A process can occur in both compute and graphics lists;
                    # its allocation is not additive.
                    used = int(info.usedGpuMemory)
                    if used != 0xFFFFFFFFFFFFFFFF:
                        row["vram"] = max(int(row["vram"]), used)
                    if label == "compute":
                        row["label"] = label
                # The first successful API version wins; do not query v3,
                # v2, and the legacy alias and count the same processes again.
                break

        utilization = self._process_utilization()
        for pid, sample in utilization.items():
            row = rows.setdefault(pid, {"vram": 0, "gpu": 0.0, "label": "compute"})
            row["gpu"] = sample.smUtil

        result: list[GpuProcess] = []
        for pid, row in rows.items():
            uid = _proc_uid(pid)
            result.append(
                GpuProcess(
                    pid=pid,
                    user=_username_for_uid(uid) if uid is not None else "",
                    dev=self.gpu_index,
                    type_label=str(row["label"]),
                    gpu_pct=float(row["gpu"]),
                    vram_kib=int(row["vram"]) // 1024,
                    gtt_kib=0,
                    cpu_pct=0.0,
                    host_mem_kib=_proc_rss_kib(pid) or 0,
                    command=_proc_command(pid),
                )
            )
        return sorted(result, key=lambda process: (process.vram_kib, process.pid), reverse=True)

    def processes(self) -> list[GpuProcess]:
        """Per-process VRAM and SM utilization from NVML."""
        return self._process_rows()

    @classmethod
    def discover(cls) -> list[GpuDevice]:
        lib = _nvml()
        if lib is None:
            return []
        count = ctypes.c_uint(0)
        for api in ("nvmlDeviceGetCount_v2", "nvmlDeviceGetCount"):
            function = getattr(lib, api, None)
            if function is None:
                continue
            try:
                if function(ctypes.byref(count)) == 0:
                    break
            except (AttributeError, OSError, TypeError, ctypes.ArgumentError):
                continue
        else:
            return []

        out: list[GpuDevice] = []
        for index in range(count.value):
            handle = ctypes.c_void_p()
            for api in ("nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex"):
                function = getattr(lib, api, None)
                if function is None:
                    continue
                try:
                    if function(index, ctypes.byref(handle)) == 0:
                        break
                except (AttributeError, OSError, TypeError, ctypes.ArgumentError):
                    continue
            else:
                continue

            name_buf = ctypes.create_string_buffer(96)
            try:
                name_rc = lib.nvmlDeviceGetName(handle, name_buf, 96)
            except (AttributeError, OSError, TypeError, ctypes.ArgumentError):
                name_rc = 1
            name = name_buf.value.decode(errors="replace") if name_rc == 0 else "NVIDIA GPU"

            pci = _NvmlPciInfo()
            pci_slot = ""
            for api in ("nvmlDeviceGetPciInfo_v3", "nvmlDeviceGetPciInfo_v2", "nvmlDeviceGetPciInfo"):
                function = getattr(lib, api, None)
                if function is None:
                    continue
                try:
                    if function(handle, ctypes.byref(pci)) == 0:
                        pci_slot = _pci_slot(pci.busId or pci.busIdLegacy)
                        break
                except (AttributeError, OSError, TypeError, ctypes.ArgumentError):
                    continue

            memory = _memory_info(lib, handle)
            try:
                device = cls(handle, index, name, pci_slot, lib=lib)
            except (AttributeError, OSError, TypeError, ctypes.ArgumentError):
                continue
            out.append(
                GpuDevice(
                    backend=device,
                    name=name or "NVIDIA GPU",
                    pci_slot=pci_slot,
                    vram_total_kib=(memory[0] // 1024) if memory else 0,
                    discrete=True,
                )
            )
        return out


def discover() -> list[GpuDevice]:
    """NVML first; legacy nvidia-smi discovery only as a fallback."""
    devices = NvmlBackend.discover()
    if devices:
        return devices
    sources = NvidiaHwmonSource.discover_all()
    return [
        GpuDevice(
            backend=source,
            name=source.gpu_name,
            pci_slot=source.pci_slot,
            vram_total_kib=0,
            discrete=True,
        )
        for source in sources
    ]

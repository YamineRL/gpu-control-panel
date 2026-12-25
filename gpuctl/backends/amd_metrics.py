"""Decode the kernel's binary ``gpu_metrics`` tables.

The layouts below come from ``kgd_pp_interface.h``.  In particular, do not
infer a revision from the size of a sysfs file: the firmware can leave fields
unset, and v1.4/v1.6 have no known driver layout.  Unknown or malformed tables
return ``None`` and the hwmon reader keeps its ordinary telemetry instead.

Only fields whose units and positions are defined by the kernel header are
decoded.  Throttle bits are retained as raw values because their meaning is
ASIC-dependent in the older tables.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from ..hwmon import PcieLink


@dataclass(frozen=True)
class AmdMetrics:
    edge_c: float | None = None
    junction_c: float | None = None
    mem_c: float | None = None
    gpu_busy_pct: int | None = None
    mem_busy_pct: int | None = None
    power_w: float | None = None
    sclk_mhz: int | None = None
    mclk_mhz: int | None = None
    fan_pwm: int | None = None
    throttle_status: int | None = None
    indep_throttle_status: int | None = None
    pcie: PcieLink | None = None
    # APU fields are kept explicit; they are not interchangeable with dGPU
    # socket power or memory activity.
    soc_c: float | None = None
    apu_power_w: float | None = None
    gfx_power_w: float | None = None
    dram_read_mbps: int | None = None
    dram_write_mbps: int | None = None


class _BadMetrics(ValueError):
    pass


class _Reader:
    """Bounds-checked little-endian reader with C alignment for fixed heads."""

    def __init__(self, data: bytes, offset: int, end: int) -> None:
        self.data = data
        self.offset = offset
        self.end = end

    def align(self, alignment: int) -> None:
        self.offset = (self.offset + alignment - 1) & -alignment

    def take(self, size: int) -> bytes:
        if size < 0 or self.offset < 0 or self.offset + size > self.end:
            raise _BadMetrics("truncated metrics table")
        value = self.data[self.offset:self.offset + size]
        self.offset += size
        return value

    def unpack(self, fmt: str, alignment: int = 1):
        size = struct.calcsize(fmt)
        self.align(alignment)
        return struct.unpack(fmt, self.take(size))[0]

    def u8(self) -> int:
        return self.unpack("<B")

    def u16(self) -> int:
        return self.unpack("<H", 2)

    def u32(self) -> int:
        return self.unpack("<I", 4)

    def u64(self) -> int:
        return self.unpack("<Q", 8)

    def i32(self) -> int:
        return self.unpack("<i", 4)


def _clock(value: int) -> int | None:
    # 0xffff is the firmware's not-reported sentinel.  Zero is not a clock.
    return value if 0 < value < 0xFFFF else None


def _temp(value: int, scale: float = 1.0) -> float | None:
    return None if value == 0xFFFF else value / scale


def _activity(value: int, scale: float = 1.0) -> int | None:
    if value == 0xFFFF or value > 100 * scale:
        return None
    return round(value / scale)


def _power(value: int, scale: float = 1.0) -> float | None:
    if value == 0xFFFF:
        return None
    return value / scale


def _link(width: int, speed: int) -> PcieLink | None:
    # The kernel and nvtop agree on these exact wire values.  In particular,
    # do not guess when firmware stores a generation instead of GT/s.
    if width not in (1, 2, 4, 8, 12, 16, 32):
        return None
    if speed not in (25, 50, 80, 160, 320, 640):
        return None
    return PcieLink(speed_gt=speed / 10.0, width=width)


def _fixed_v1(reader: _Reader, revision: int) -> AmdMetrics:
    if revision == 0:
        reader.align(8)
        reader.u64()  # system_clock_counter
        temps = [reader.u16() for _ in range(6)]
        activities = [reader.u16() for _ in range(3)]
        power = reader.u16()
        reader.u32()  # energy_accumulator (32-bit in v1.0)
        reader.u16()  # average clocks
        for _ in range(6):
            reader.u16()
        current = [reader.u16() for _ in range(7)]
        throttle = reader.u32()
        fan = reader.u16()
        width = reader.u8()
        speed = reader.u8()
    else:
        temps = [reader.u16() for _ in range(6)]
        activities = [reader.u16() for _ in range(3)]
        power = reader.u16()
        reader.align(8)
        reader.u64()  # energy_accumulator
        reader.u64()  # system_clock_counter
        for _ in range(7):
            reader.u16()  # average clocks
        current = [reader.u16() for _ in range(7)]
        throttle = reader.u32()
        fan = reader.u16()
        width = reader.u16()
        speed = reader.u16()
    return AmdMetrics(
        edge_c=_temp(temps[0]),
        junction_c=_temp(temps[1]),
        mem_c=_temp(temps[2]),
        gpu_busy_pct=_activity(activities[0]),
        mem_busy_pct=_activity(activities[1]),
        power_w=_power(power),
        sclk_mhz=_clock(current[0]),
        mclk_mhz=_clock(current[2]),
        fan_pwm=None if fan == 0xFFFF else fan,
        throttle_status=throttle,
        pcie=_link(width, speed),
    )


def _fixed_v1_5(reader: _Reader) -> AmdMetrics:
    temps = [reader.u16() for _ in range(3)]
    power = reader.u16()
    activities = [reader.u16() for _ in range(2)]
    for _ in range(4 + 32):
        reader.u16()  # VCN and JPEG engine activity
    reader.align(8)
    reader.u64()  # energy
    reader.u64()  # system clock
    throttle = reader.u32()
    reader.u32()  # clock lock status
    width = reader.u16()
    speed = reader.u16()
    return AmdMetrics(
        junction_c=_temp(temps[0]),
        mem_c=_temp(temps[1]),
        gpu_busy_pct=_activity(activities[0]),
        mem_busy_pct=_activity(activities[1]),
        power_w=_power(power),
        throttle_status=throttle,
        pcie=_link(width, speed),
    )


def _fixed_v1_7(reader: _Reader) -> AmdMetrics:
    temps = [reader.u16() for _ in range(3)]
    power = reader.u16()
    activities = [reader.u16() for _ in range(2)]
    reader.align(8)
    reader.u64()  # VRAM maximum bandwidth
    reader.u64()  # energy
    reader.u64()  # system clock
    for _ in range(6):
        reader.u32()  # accumulation cycle + throttler residencies
    reader.u32()  # clock lock status
    width = reader.u16()
    speed = reader.u16()
    return AmdMetrics(
        junction_c=_temp(temps[0]),
        mem_c=_temp(temps[1]),
        gpu_busy_pct=_activity(activities[0]),
        mem_busy_pct=_activity(activities[1]),
        power_w=_power(power),
        pcie=_link(width, speed),
    )


# Attribute IDs from enum amdgpu_metrics_attribute_id.  Values are stored
# immediately after each encoding, not in a separate array.
_ATTR_TEMP_HOTSPOT = 0
_ATTR_TEMP_MEM = 1
_ATTR_TEMP_VRSOC = 2
_ATTR_SOCKET_POWER = 3
_ATTR_GFX_ACTIVITY = 4
_ATTR_UMC_ACTIVITY = 5
_ATTR_PCIE_WIDTH = 16
_ATTR_PCIE_SPEED = 17
_ATTR_PCIE_BANDWIDTH = 23
_ATTR_CURRENT_GFXCLK = 33
_ATTR_CURRENT_SOCCLK = 34
_ATTR_CURRENT_UCLK = 37


def _attribute_v1_9(reader: _Reader) -> AmdMetrics:
    count = reader.i32()
    if count < 0:
        raise _BadMetrics("negative attribute count")
    values: dict[int, tuple[int, int, int]] = {}
    for _ in range(count):
        # Attribute streams are packed: a two-byte value can be followed by
        # the next eight-byte encoding without C alignment padding.
        encoding = reader.unpack("<Q")
        attr_id = (encoding >> 10) & 0x3FF
        attr_type = (encoding >> 20) & 0x7
        unit = (encoding >> 24) & 0xFF
        instances = encoding & 0x3FF
        size = 1 << (attr_type // 2)
        raw = reader.take(size * instances)
        if instances and attr_id in {
            _ATTR_TEMP_HOTSPOT, _ATTR_TEMP_MEM, _ATTR_TEMP_VRSOC,
            _ATTR_SOCKET_POWER, _ATTR_GFX_ACTIVITY, _ATTR_UMC_ACTIVITY,
            _ATTR_PCIE_WIDTH, _ATTR_PCIE_SPEED, _ATTR_PCIE_BANDWIDTH,
            _ATTR_CURRENT_GFXCLK, _ATTR_CURRENT_SOCCLK, _ATTR_CURRENT_UCLK,
        }:
            first = int.from_bytes(raw[:size], "little", signed=False)
            values[attr_id] = (first, unit, instances)
    def value(attr_id: int) -> int | None:
        item = values.get(attr_id)
        return item[0] if item else None
    def unit(attr_id: int) -> int | None:
        item = values.get(attr_id)
        return item[1] if item else None
    def instances(attr_id: int) -> int:
        item = values.get(attr_id)
        return item[2] if item else 0

    # Unit values from enum amdgpu_metrics_unit: temperature=2, power=3,
    # percent=10, clock=1, speed=1/2, bandwidth=8/9, none=0.
    hotspot = value(_ATTR_TEMP_HOTSPOT)
    mem = value(_ATTR_TEMP_MEM)
    if hotspot is not None and unit(_ATTR_TEMP_HOTSPOT) != 2:
        hotspot = None
    if mem is not None and unit(_ATTR_TEMP_MEM) != 2:
        mem = None
    power = value(_ATTR_SOCKET_POWER)
    if power is not None and unit(_ATTR_SOCKET_POWER) != 3:
        power = None
    gfx = value(_ATTR_GFX_ACTIVITY)
    mem_activity = value(_ATTR_UMC_ACTIVITY)
    if gfx is not None and unit(_ATTR_GFX_ACTIVITY) != 10:
        gfx = None
    if mem_activity is not None and unit(_ATTR_UMC_ACTIVITY) != 10:
        mem_activity = None
    sclk = value(_ATTR_CURRENT_GFXCLK)
    mclk = value(_ATTR_CURRENT_UCLK)
    if sclk is not None and unit(_ATTR_CURRENT_GFXCLK) != 1:
        sclk = None
    if mclk is not None and unit(_ATTR_CURRENT_UCLK) != 1:
        mclk = None
    width = value(_ATTR_PCIE_WIDTH)
    speed = value(_ATTR_PCIE_SPEED)
    pcie = None
    if width is not None and speed is not None:
        if unit(_ATTR_PCIE_WIDTH) == 0 and unit(_ATTR_PCIE_SPEED) in (1, 2):
            if unit(_ATTR_PCIE_SPEED) == 1:
                speed *= 10
            pcie = _link(width, speed)
    return AmdMetrics(
        junction_c=_temp(hotspot) if hotspot is not None else None,
        mem_c=_temp(mem) if mem is not None else None,
        gpu_busy_pct=_activity(gfx) if gfx is not None else None,
        mem_busy_pct=_activity(mem_activity) if mem_activity is not None else None,
        power_w=_power(power) if power is not None else None,
        sclk_mhz=_clock(sclk) if sclk is not None else None,
        mclk_mhz=_clock(mclk) if mclk is not None else None,
        pcie=pcie,
    )


def _fixed_v2(reader: _Reader, revision: int) -> AmdMetrics:
    temp_scale = 100.0 if revision == 4 else 1.0
    activity_scale = 100.0 if revision == 4 else 1.0
    power_scale = 1000.0 if revision == 4 else 1.0
    temps = [reader.u16() for _ in range(2 + 8 + 2)]
    activities = [reader.u16() for _ in range(2)]
    reader.align(8)
    reader.u64()  # system clock
    powers = [reader.u16() for _ in range(4 + 8)]
    for _ in range(6):
        reader.u16()  # average clocks
    current = [reader.u16() for _ in range(6 + 8 + 2)]
    throttle = reader.u32()
    fan = reader.u16()
    for _ in range(3):
        reader.u16()
    independent = reader.u64() if revision >= 2 else None
    return AmdMetrics(
        edge_c=_temp(temps[0], temp_scale),
        soc_c=_temp(temps[1], temp_scale),
        gpu_busy_pct=_activity(activities[0], activity_scale),
        power_w=_power(powers[0], power_scale),
        apu_power_w=_power(powers[0], power_scale),
        gfx_power_w=_power(powers[3], power_scale),
        sclk_mhz=_clock(current[0]),
        mclk_mhz=_clock(current[2]),
        fan_pwm=None if fan == 0xFFFF else fan,
        throttle_status=throttle,
        indep_throttle_status=independent,
    )


def _fixed_v3(reader: _Reader) -> AmdMetrics:
    temps = [reader.u16() for _ in range(2 + 16 + 1)]
    activities = [reader.u16() for _ in range(2 + 8 + 16 + 2 + 2)]
    reader.align(8)
    reader.u64()  # system clock
    socket_power = reader.u32()
    reader.u16()  # IPU power
    reader.align(4)
    apu_power = reader.u32()
    gfx_power = reader.u32()
    reader.u32()  # dGPU power
    reader.u32()  # all-core power
    for _ in range(16):
        reader.u16()  # core power
    reader.u16()  # system power
    reader.u16()  # STAPM limit
    reader.u16()  # current STAPM limit
    clocks = [reader.u16() for _ in range(8)]
    return AmdMetrics(
        edge_c=_temp(temps[0]),
        soc_c=_temp(temps[1]),
        gpu_busy_pct=_activity(activities[0]),
        power_w=_power(socket_power, 1000.0),
        apu_power_w=_power(apu_power, 1000.0),
        gfx_power_w=_power(gfx_power, 1000.0),
        sclk_mhz=_clock(clocks[0]),
        mclk_mhz=_clock(clocks[6]),
        dram_read_mbps=None if activities[-4] == 0xFFFF else activities[-4],
        dram_write_mbps=None if activities[-3] == 0xFFFF else activities[-3],
    )


def parse_gpu_metrics(data: bytes) -> AmdMetrics | None:
    """Return a known table's decoded fields, or ``None`` if it is unsafe.

    ``structure_size`` is a hard bound: a short or corrupt sysfs read must not
    be interpreted using bytes belonging to another table.
    """
    if len(data) < 4:
        return None
    try:
        structure_size, format_revision, content_revision = struct.unpack_from("<HBB", data)
        if structure_size < 4 or structure_size > len(data):
            return None
        if format_revision not in (1, 2, 3):
            return None
        reader = _Reader(data, 4, structure_size)
        if format_revision == 1:
            if content_revision == 0:
                result = _fixed_v1(reader, 0)
            elif content_revision in (1, 2, 3):
                result = _fixed_v1(reader, content_revision)
            elif content_revision == 5:
                result = _fixed_v1_5(reader)
            elif content_revision in (7, 8):
                result = _fixed_v1_7(reader)
            elif content_revision == 9:
                result = _attribute_v1_9(reader)
            else:
                return None
        elif format_revision == 2:
            if content_revision not in (1, 2, 3, 4):
                return None
            result = _fixed_v2(reader, content_revision)
        else:
            if content_revision != 0:
                return None
            result = _fixed_v3(reader)
        return result
    except (struct.error, _BadMetrics, ValueError, OverflowError):
        return None

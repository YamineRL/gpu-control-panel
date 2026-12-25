"""Host readings the GPU's hwmon does not carry: CPU load, RAM and swap, disk.

Everything comes from /proc (stat, meminfo, diskstats), so the app still has
no third-party dependency, needs no root and never blocks on a device. The
counters are cumulative, so the source keeps the previous read and turns the
difference into a rate. A file that cannot be read yields None, never a zero
that would read as a real measurement.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

SECTOR_BYTES = 512
# /proc/stat column order after the "cpu" label.
CPU_FIELDS = (
    "user",
    "nice",
    "system",
    "idle",
    "iowait",
    "irq",
    "softirq",
    "steal",
    "guest",
    "guest_nice",
)


@dataclass(slots=True)
class HostSample:
    """One point-in-time reading of the machine around the card."""

    t: float = 0.0

    cpu_pct: float | None = None
    cores: int = 0
    threads: int = 0
    load1: float | None = None
    # Busy percent per hardware thread, in kernel order (cpu0, cpu1, ...).
    core_pcts: list[float | None] | None = None

    ram_used: int | None = None
    ram_total: int | None = None
    swap_used: int | None = None
    swap_total: int | None = None
    # Page cache, buffers and reclaimable slab: memory the kernel gives back
    # on demand. It is not part of ram_used (that is total - MemAvailable).
    ram_cache: int | None = None

    disk_read_bps: float | None = None
    disk_write_bps: float | None = None

    # PSI pressure (some fraction 0..1 over 10/60/300s windows).
    cpu_psi10: float | None = None
    cpu_psi60: float | None = None
    cpu_psi300: float | None = None
    memory_psi10: float | None = None
    memory_psi60: float | None = None
    memory_psi300: float | None = None
    io_psi10: float | None = None
    io_psi60: float | None = None
    io_psi300: float | None = None
    # Linux PSI values are percentages; these fields store fractions (0..1).
    memory_full_psi10: float | None = None
    memory_full_psi60: float | None = None
    memory_full_psi300: float | None = None
    # The inference cgroup's memory.current/max and anon/file breakdown.
    cgroup_used: int | None = None
    cgroup_max: int | None = None
    cgroup_anon: int | None = None
    cgroup_file: int | None = None
    # zram totals.  ``data`` is the kernel's uncompressed data size;
    # ``mem_used`` is the compressed memory actually consumed.
    zram_used: int | None = None
    zram_total: int | None = None
    zram_compressed: int | None = None
    # The model engine's RAM, split into anon and page cache.
    engine_own: int | None = None
    engine_cache: int | None = None
    engine_cap: int | None = None
    engine_name: str = ""

    @property
    def ram_pct(self) -> float | None:
        if self.ram_used is None or not self.ram_total:
            return None
        return self.ram_used / self.ram_total * 100.0

    @property
    def swap_pct(self) -> float | None:
        if self.swap_used is None or not self.swap_total:
            return None
        return self.swap_used / self.swap_total * 100.0

    @property
    def zram_pct(self) -> float | None:
        if self.zram_used is None or not self.zram_total:
            return None
        return self.zram_used / self.zram_total * 100.0

    @property
    def peak_psi10(self) -> float | None:
        values = [v for v in (self.cpu_psi10, self.memory_psi10, self.io_psi10) if v is not None]
        return max(values) if values else None

    @property
    def engine_total(self) -> int | None:
        if self.engine_own is None and self.engine_cache is None:
            return None
        return (self.engine_own or 0) + (self.engine_cache or 0)


def _read(path: str) -> str | None:
    try:
        with open(path, "r") as handle:
            return handle.read()
    except OSError:
        return None


def _read_int(path: str) -> int | None:
    raw = _read(path)
    if raw is None:
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def _meminfo(path: str) -> dict[str, int]:
    """MemTotal: 36847848 kB -> {"MemTotal": 37732200 (bytes), ...}"""
    text = _read(path)
    values: dict[str, int] = {}
    if not text:
        return values
    for line in text.splitlines():
        label, _, rest = line.partition(":")
        parts = rest.split()
        if not parts:
            continue
        try:
            value = int(parts[0])
        except ValueError:
            continue
        unit = parts[1].lower() if len(parts) > 1 else ""
        values[label.strip()] = value * 1024 if unit == "kb" else value
    return values


def _busy_total(parts: list[str]) -> tuple[int, int] | None:
    try:
        values = [int(part) for part in parts]
    except ValueError:
        return None
    total = sum(values)
    idle = values[3] if len(values) > 3 else 0
    iowait = values[4] if len(values) > 4 else 0
    return total - idle - iowait, total


def _cpu_counters(
    path: str,
) -> tuple[tuple[int, int] | None, dict[str, tuple[int, int]]]:
    """(busy, total) jiffies for the aggregate line and for each cpuN line."""
    text = _read(path)
    if not text:
        return None, {}
    aggregate = None
    per_cpu: dict[str, tuple[int, int]] = {}
    for line in text.splitlines():
        if not line.startswith("cpu"):
            continue
        label, *parts = line.split()
        counters = _busy_total(parts)
        if counters is None:
            continue
        if label == "cpu":
            aggregate = counters
        elif label[3:].isdigit():
            per_cpu[label] = counters
    return aggregate, per_cpu


def _pct(now: tuple[int, int], before: tuple[int, int]) -> float | None:
    total_delta = now[1] - before[1]
    if total_delta <= 0:
        return None
    return max(0.0, min(100.0, (now[0] - before[0]) / total_delta * 100.0))


def _disk_fields(path: str, names: set[str]) -> tuple[int, int] | None:
    """Sectors read and written by the whole disks named in *names*."""
    text = _read(path)
    if not text:
        return None
    read_sectors = written_sectors = 0
    seen = False
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 10 or parts[2] not in names:
            continue
        try:
            read_sectors += int(parts[5])
            written_sectors += int(parts[9])
        except ValueError:
            continue
        seen = True
    return (read_sectors, written_sectors) if seen else None


def _cpu_shape(sys_cpu_root: str) -> tuple[int, int]:
    """(physical cores, hardware threads) from the kernel's own view."""
    threads = os.cpu_count() or 0
    cores = threads
    try:
        names = os.listdir(sys_cpu_root)
    except OSError:
        return cores, threads
    physical = set()
    for name in names:
        if not name.startswith("cpu") or not name[3:].isdigit():
            continue
        base = os.path.join(sys_cpu_root, name, "topology")
        package = _read(os.path.join(base, "physical_package_id"))
        core = _read(os.path.join(base, "core_id"))
        if package is None or core is None:
            continue
        physical.add((package.strip(), core.strip()))
    if physical:
        cores = len(physical)
    return cores, threads


class HostSource:
    """Samples the host's CPU, memory and disk counters.

    The paths are injectable so the tests can feed fixture files instead of
    whatever machine happens to run them.
    """

    def __init__(
        self,
        stat_path: str = "/proc/stat",
        meminfo_path: str = "/proc/meminfo",
        diskstats_path: str = "/proc/diskstats",
        block_dir: str = "/sys/block",
        cpu_root: str = "/sys/devices/system/cpu",
        psi_root: str = "/proc/pressure",
        zram_dir: str = "/sys/block/zram0",
        cgroup_path: str | None = None,
    ) -> None:
        self.stat_path = stat_path
        self.meminfo_path = meminfo_path
        self.diskstats_path = diskstats_path
        self.block_dir = block_dir
        self.psi_root = psi_root
        self.zram_dir = zram_dir
        # Tests and embedders can inject a cgroup; production discovery is
        # dynamic and never assumes a particular systemd user id.
        self.cgroup_path = cgroup_path
        self.cores, self.threads = _cpu_shape(cpu_root)
        self._prev_cpu: tuple[float, int, int] | None = None
        self._prev_disk: tuple[float, int, int] | None = None
        self._prev_cores: dict[str, tuple[int, int]] = {}

    def _psi(self) -> dict[str, float | None]:
        """Read some/full PSI avg10/avg60/avg300 as fractions.

        A proc-pressure line starts with ``some`` or ``full``; the following
        tokens are named ``avg10=...`` etc.  Parsing by token name avoids the
        old some/full-versus-window mix-up and ignores malformed lines.
        """
        out: dict[str, float | None] = {}
        for resource in ("cpu", "memory", "io"):
            text = _read(os.path.join(self.psi_root, resource))
            if not text:
                continue
            for line in text.splitlines():
                parts = line.split()
                if not parts or parts[0] not in ("some", "full"):
                    continue
                values: dict[str, float] = {}
                for token in parts[1:]:
                    key, separator, raw = token.partition("=")
                    if not separator or key not in ("avg10", "avg60", "avg300"):
                        continue
                    try:
                        # The kernel reports percent, while HostSample's
                        # public contract is a fraction.
                        values[key] = float(raw) / 100.0
                    except ValueError:
                        continue
                for window, key in (("10", "avg10"), ("60", "avg60"), ("300", "avg300")):
                    if key not in values:
                        continue
                    if parts[0] == "some":
                        out[f"{resource}_psi{window}"] = values[key]
                    elif resource == "memory":
                        out[f"memory_full_psi{window}"] = values[key]
        return out

    def _zram(self) -> tuple[int | None, int | None, int | None]:
        uncompressed = _read_int(os.path.join(self.zram_dir, "data"))
        total = _read_int(os.path.join(self.zram_dir, "disksize"))
        compressed = _read_int(os.path.join(self.zram_dir, "mem_used"))
        if total == 0:
            return None, None, None
        # Keep the legacy fields for callers that used them; the panel uses
        # compressed explicitly when the kernel provides mem_used.
        return uncompressed, total, compressed

    def _disks(self) -> set[str]:
        try:
            return set(os.listdir(self.block_dir))
        except OSError:
            return set()

    def _load(self) -> float | None:
        try:
            return os.getloadavg()[0]
        except OSError:
            return None

    def read(self, t: float | None = None) -> HostSample:
        now = time.monotonic() if t is None else t
        sample = HostSample(t=now, cores=self.cores, threads=self.threads)

        cpu, per_cpu = _cpu_counters(self.stat_path)
        if per_cpu:
            if self._prev_cores:
                order = sorted(per_cpu, key=lambda name: int(name[3:]))
                sample.core_pcts = [
                    _pct(per_cpu[name], self._prev_cores[name])
                    if name in self._prev_cores
                    else None
                    for name in order
                ]
            self._prev_cores = per_cpu
        if cpu is not None:
            if self._prev_cpu is not None:
                prev_t, prev_busy, prev_total = self._prev_cpu
                busy_delta = cpu[0] - prev_busy
                total_delta = cpu[1] - prev_total
                elapsed = now - prev_t
                if total_delta > 0 and elapsed > 0:
                    sample.cpu_pct = max(
                        0.0, min(100.0, busy_delta / total_delta * 100.0)
                    )
            self._prev_cpu = (now, cpu[0], cpu[1])
        sample.load1 = self._load()

        memory = _meminfo(self.meminfo_path)
        if memory:
            total = memory.get("MemTotal")
            available = memory.get("MemAvailable")
            if total is not None and available is not None:
                sample.ram_total = total
                sample.ram_used = max(0, total - available)
            cache_parts = [
                memory.get(key) for key in ("Cached", "Buffers", "SReclaimable")
            ]
            if any(part is not None for part in cache_parts):
                # Shmem sits inside Cached but cannot be dropped: leave it out.
                cache = sum(part or 0 for part in cache_parts)
                cache -= memory.get("Shmem", 0)
                sample.ram_cache = max(0, cache)
            swap_total = memory.get("SwapTotal")
            swap_free = memory.get("SwapFree")
            if swap_total is not None and swap_free is not None:
                sample.swap_total = swap_total
                sample.swap_used = max(0, swap_total - swap_free)

        for key, value in self._psi().items():
            setattr(sample, key, value)
        sample.zram_used, sample.zram_total, sample.zram_compressed = self._zram()
        try:
            from pathlib import Path

            from .gatelock import engine_ram

            eng = engine_ram(cgroup=Path(self.cgroup_path)) if self.cgroup_path else engine_ram()
            if eng.present:
                sample.engine_name = eng.name
                sample.engine_own = eng.own
                sample.engine_cache = eng.cache
                sample.engine_cap = eng.cap
                sample.cgroup_used = eng.current
                sample.cgroup_max = eng.cap or None
                sample.cgroup_anon = eng.own
                sample.cgroup_file = eng.cache
        except Exception:
            pass

        disk = _disk_fields(self.diskstats_path, self._disks())
        if disk is not None:
            if self._prev_disk is not None:
                prev_t, prev_read, prev_written = self._prev_disk
                elapsed = now - prev_t
                if elapsed > 0:
                    sample.disk_read_bps = max(
                        0.0,
                        (disk[0] - prev_read) * SECTOR_BYTES / elapsed,
                    )
                    sample.disk_write_bps = max(
                        0.0,
                        (disk[1] - prev_written) * SECTOR_BYTES / elapsed,
                    )
            self._prev_disk = (now, disk[0], disk[1])

        return sample

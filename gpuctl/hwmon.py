"""Discovery and reading of the amdgpu hwmon sysfs interface.

No writing happens in this module -- privileged writes to pwm1 / pwm1_enable
live in privileged.py, since they need a sudo password.
"""

from __future__ import annotations

import asyncio
import glob
import os
import time
from dataclasses import dataclass, field


class HwmonNotFoundError(RuntimeError):
    """Raised when no amdgpu hwmon directory can be found on this machine."""


def _read_text(path: str) -> str | None:
    try:
        with open(path, "r") as f:
            return f.read().strip()
    except OSError:
        return None


def _read_int(path: str) -> int | None:
    raw = _read_text(path)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


@dataclass
class Sample:
    """One point-in-time reading of everything the UI cares about."""

    t: float

    edge_c: float | None = None
    junction_c: float | None = None
    mem_c: float | None = None

    fan_rpm: int | None = None
    # NVML can expose several fans; keep all values, not just fan 0.
    fan_speed_pct: tuple[int | None, ...] = ()
    fan_rpms: tuple[int | None, ...] = ()
    pwm: int | None = None
    pwm_enable: int | None = None

    gpu_busy_pct: int | None = None
    mem_busy_pct: int | None = None

    power_w: float | None = None

    vram_used: int | None = None
    vram_total: int | None = None
    gtt_used: int | None = None
    gtt_total: int | None = None

    sclk_mhz: int | None = None
    mclk_mhz: int | None = None

    # NVML-only telemetry; AMD hwmon leaves these unset.
    vram_reserved: int | None = None
    pcie_rx_gbs: float | None = None
    pcie_tx_gbs: float | None = None
    throttle_reasons: tuple[str, ...] = ()
    # AMD binary gpu_metrics fields.  The fixed hwmon files remain the
    # fallback when a table revision is unknown or malformed.
    throttle_status: int | None = None
    indep_throttle_status: int | None = None
    soc_c: float | None = None
    apu_power_w: float | None = None
    gfx_power_w: float | None = None
    dram_read_mbps: int | None = None
    dram_write_mbps: int | None = None
    ttm_pages_limit: int | None = None


PCIE_GENERATIONS: tuple[tuple[float, int], ...] = (
    (2.5, 1),
    (5.0, 2),
    (8.0, 3),
    (16.0, 4),
    (32.0, 5),
    (64.0, 6),
)


def _parse_link_rate(raw: str | None) -> float | None:
    """"16.0 GT/s PCIe" -> 16.0. None when the file is missing or odd."""
    if not raw:
        return None
    token = raw.strip().split(" ", 1)[0]
    try:
        return float(token)
    except ValueError:
        return None


@dataclass(frozen=True)
class PcieLink:
    """The card's current and maximum PCIe link, as the kernel reports it."""

    speed_gt: float | None = None
    width: int | None = None
    max_speed_gt: float | None = None
    max_width: int | None = None

    @property
    def generation(self) -> int | None:
        if self.speed_gt is None:
            return None
        for rate, generation in PCIE_GENERATIONS:
            if abs(self.speed_gt - rate) < 0.25:
                return generation
        return None

    @property
    def max_generation(self) -> int | None:
        if self.max_speed_gt is None:
            return None
        for rate, generation in PCIE_GENERATIONS:
            if abs(self.max_speed_gt - rate) < 0.25:
                return generation
        return None

    @property
    def bandwidth_gbs(self) -> float | None:
        """One-direction payload rate of the negotiated link, in GB/s."""
        if self.speed_gt is None or self.width is None:
            return None
        return self.speed_gt * self.width / 8.0

    @property
    def downgraded(self) -> bool:
        """True when PCIe power management dropped the link below max generation."""
        if self.generation is None or self.max_generation is None:
            return False
        return self.generation < self.max_generation

    @property
    def narrow_slot(self) -> bool:
        """True when running at max generation in a narrower slot (e.g. x4 eGPU)."""
        if self.width is None or self.max_width is None:
            return False
        return not self.downgraded and self.width < self.max_width


@dataclass
class GpuLimits:
    """Static bounds/labels discovered once at startup."""

    pwm_min: int
    pwm_max: int
    fan_min: int
    fan_max: int

    temp_labels: dict[str, str] = field(default_factory=dict)  # e.g. temp1 -> "edge"
    temp_crit: dict[str, float] = field(default_factory=dict)  # in C, keyed by "edge"/"junction"/"mem"
    temp_emergency: dict[str, float] = field(default_factory=dict)

    power_cap: float | None = None  # watts
    power_cap_default: float | None = None  # watts; None means unknown
    power_cap_min: float | None = None
    power_cap_max: float | None = None


class HwmonSource:
    """Finds the amdgpu hwmon + device sysfs directories and reads samples."""

    is_nvidia: bool = False

    def __init__(self, hwmon_dir: str, device_dir: str) -> None:
        self.hwmon_dir = hwmon_dir
        self.device_dir = device_dir
        self._limits = self._discover_limits()

    def limits(self) -> GpuLimits:
        return self._limits

    def processes(self) -> list:
        """AMD process attribution is handled by GpuProcessMonitor."""
        return []

    @classmethod
    def discover(cls) -> "HwmonSource":
        for hwmon_path in sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*")):
            name = _read_text(f"{hwmon_path}/name")
            if name == "amdgpu":
                device_dir = f"{hwmon_path}/../.."
                device_dir = os.path.normpath(device_dir)
                return cls(hwmon_path, device_dir)
        nv = NvidiaHwmonSource.try_discover()
        if nv is not None:
            return nv
        raise HwmonNotFoundError(
            "No supported GPU found (checked amdgpu hwmon and nvidia-smi)."
        )

    @property
    def gpu_name(self) -> str:
        """Human-readable GPU model name when available, else empty string."""
        return _read_text(f"{self.device_dir}/product_name") or ""

    @property
    def pci_slot(self) -> str:
        """PCI slot string (e.g. '0000:09:00.0') for this GPU.

        Used to attribute /proc/<pid>/fdinfo DRM entries to this card
        specifically (see gpu_processes.py), in case the machine ever has
        more than one GPU.
        """
        if not self.device_dir:
            return ""
        return os.path.basename(os.path.realpath(self.device_dir))

    @property
    def card_index(self) -> int:
        """The N in /dev/dri/cardN, derived from device_dir (.../cardN/device)."""
        card_dir_name = os.path.basename(os.path.dirname(self.device_dir))
        try:
            return int(card_dir_name.removeprefix("card"))
        except ValueError:
            return 0

    def _hw(self, key: str) -> str:
        return f"{self.hwmon_dir}/{key}"

    def _dev(self, key: str) -> str:
        return f"{self.device_dir}/{key}"

    def read_link(self) -> PcieLink:
        """Read the negotiated PCIe link now (current and maximum)."""
        device = getattr(self, "device_dir", "")
        return PcieLink(
            speed_gt=_parse_link_rate(_read_text(f"{device}/current_link_speed")),
            width=_read_int(f"{device}/current_link_width"),
            max_speed_gt=_parse_link_rate(_read_text(f"{device}/max_link_speed")),
            max_width=_read_int(f"{device}/max_link_width"),
        )

    @property
    def link(self) -> PcieLink:
        """The negotiated PCIe link, cached for cheap reads.

        The cache is a presentation convenience; ``read_link`` always hits
        sysfs so power-management link changes are visible on the next poll.
        """
        cached = getattr(self, "_link", None)
        if cached is not None:
            return cached
        self._link = self.read_link()
        return self._link

    def refresh_link(self) -> PcieLink:
        """Re-read and cache the PCIe link (called from the poll worker)."""
        self._link = self.read_link()
        return self._link

    @property
    def pwm1_path(self) -> str:
        return self._hw("pwm1")

    @property
    def pwm1_enable_path(self) -> str:
        return self._hw("pwm1_enable")

    @property
    def power_cap_path(self) -> str:
        return self._hw("power1_cap")

    def _discover_limits(self) -> GpuLimits:
        pwm_min = _read_int(self._hw("pwm1_min")) or 0
        pwm_max = _read_int(self._hw("pwm1_max")) or 255
        fan_min = _read_int(self._hw("fan1_min")) or 0
        fan_max = _read_int(self._hw("fan1_max")) or 0

        temp_labels: dict[str, str] = {}
        temp_crit: dict[str, float] = {}
        temp_emergency: dict[str, float] = {}
        for n in (1, 2, 3):
            label = _read_text(self._hw(f"temp{n}_label"))
            if label is None:
                continue
            temp_labels[f"temp{n}"] = label
            crit = _read_int(self._hw(f"temp{n}_crit"))
            if crit is not None:
                temp_crit[label] = crit / 1000
            emer = _read_int(self._hw(f"temp{n}_emergency"))
            if emer is not None:
                temp_emergency[label] = emer / 1000

        cap = _read_int(self._hw("power1_cap"))
        cap_min = _read_int(self._hw("power1_cap_min"))
        cap_max = _read_int(self._hw("power1_cap_max"))

        return GpuLimits(
            pwm_min=pwm_min,
            pwm_max=pwm_max,
            fan_min=fan_min,
            fan_max=fan_max,
            temp_labels=temp_labels,
            temp_crit=temp_crit,
            temp_emergency=temp_emergency,
            power_cap=(cap / 1_000_000 if cap is not None else None),
            power_cap_min=(cap_min / 1_000_000 if cap_min is not None else None),
            power_cap_max=(cap_max / 1_000_000 if cap_max is not None else None),
        )

    def _temp_by_label(self, label: str) -> float | None:
        for n, lbl in self.limits().temp_labels.items():
            if lbl == label:
                raw = _read_int(self._hw(f"{n}_input"))
                return raw / 1000 if raw is not None else None
        return None

    @staticmethod
    def _parse_active_clock(raw: str | None) -> int | None:
        """Parse pp_dpm_sclk / pp_dpm_mclk text, return the active clock in MHz."""
        if not raw:
            return None
        for line in raw.splitlines():
            line = line.strip()
            if line.endswith("*"):
                # e.g. "1: 2510Mhz *"
                part = line.split(":", 1)[1].strip().rstrip("*").strip()
                digits = "".join(c for c in part if c.isdigit())
                if digits:
                    return int(digits)
        return None

    def read_sample(self) -> Sample:
        pwm = _read_int(self._hw("pwm1"))
        pwm_enable = _read_int(self._hw("pwm1_enable"))
        fan_rpm = _read_int(self._hw("fan1_input"))

        power_raw = _read_int(self._hw("power1_average"))
        if power_raw is None:
            power_raw = _read_int(self._hw("power1_input"))
        power_w = power_raw / 1_000_000 if power_raw is not None else None

        sclk = self._parse_active_clock(_read_text(self._dev("pp_dpm_sclk")))
        mclk = self._parse_active_clock(_read_text(self._dev("pp_dpm_mclk")))

        return Sample(
            t=time.monotonic(),
            edge_c=self._temp_by_label("edge"),
            junction_c=self._temp_by_label("junction"),
            mem_c=self._temp_by_label("mem"),
            fan_rpm=fan_rpm,
            pwm=pwm,
            pwm_enable=pwm_enable,
            gpu_busy_pct=_read_int(self._dev("gpu_busy_percent")),
            mem_busy_pct=_read_int(self._dev("mem_busy_percent")),
            power_w=power_w,
            vram_used=_read_int(self._dev("mem_info_vram_used")),
            vram_total=_read_int(self._dev("mem_info_vram_total")),
            gtt_used=_read_int(self._dev("mem_info_gtt_used")),
            gtt_total=_read_int(self._dev("mem_info_gtt_total")),
            sclk_mhz=sclk,
            mclk_mhz=mclk,
        )

    async def read_sample_async(self) -> Sample:
        """Read one sample off the event loop.

        ``NvidiaHwmonSource.read_sample`` runs ``nvidia-smi`` as a
        subprocess, and the AMD path reads many sysfs files. Running
        either in a thread pool keeps the Textual event loop free.
        The poll timers use worker threads; async callers (the fan
        curve tick) use this instead of the blocking call.
        """
        return await asyncio.to_thread(self.read_sample)

    def pct_to_pwm(self, pct: float) -> int:
        pct = max(0.0, min(100.0, pct))
        lo, hi = self.limits().pwm_min, self.limits().pwm_max
        return round(lo + (hi - lo) * pct / 100)

    def pwm_to_pct(self, pwm: int) -> float:
        lo, hi = self.limits().pwm_min, self.limits().pwm_max
        if hi == lo:
            return 0.0
        return max(0.0, min(100.0, (pwm - lo) / (hi - lo) * 100))


class NvidiaHwmonSource(HwmonSource):
    """NVIDIA fallback backed by nvidia-smi when no amdgpu hwmon exists."""

    _QUERY = (
        "temperature.gpu,fan.speed,utilization.gpu,utilization.memory,"
        "power.draw,memory.used,memory.total,clocks.gr,clocks.mem,"
        "power.limit,power.min_limit,power.max_limit,pci.bus_id"
    )

    is_nvidia: bool = True

    def __init__(self, device_dir: str, gpu_index: int = 0, name: str = "") -> None:
        self.hwmon_dir = ""
        self.device_dir = device_dir
        self.gpu_index = gpu_index
        self._gpu_name = name
        self._pwm_enable = 2
        self._limits = self._discover_limits()

    @property
    def gpu_name(self) -> str:
        return self._gpu_name or "NVIDIA GPU"

    @classmethod
    def discover_all(cls) -> list["NvidiaHwmonSource"]:
        """Discover every card with one nvidia-smi query.

        This is only the no-NVML fallback.  The normal NVIDIA backend uses
        persistent ctypes calls and never invokes nvidia-smi per poll.
        """
        import csv
        import shutil
        import subprocess
        if not shutil.which("nvidia-smi"):
            return []
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,pci.bus_id,name",
                    "--format=csv,noheader",
                ],
                text=True,
                timeout=2.0,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        sources: list[NvidiaHwmonSource] = []
        for row in csv.reader(output.splitlines()):
            if len(row) < 3:
                continue
            try:
                index = int(row[0].strip())
            except ValueError:
                continue
            bus_id = row[1].strip().lower()
            name = row[2].strip()
            # nvidia-smi prints 00000000:2e:00.0; sysfs uses 0000:2e:00.0.
            if len(bus_id) == 16 and bus_id.startswith("0000"):
                bus_id = bus_id[4:]
            elif ":" in bus_id and not bus_id.startswith("0000:"):
                bus_id = f"0000:{bus_id}"
            dev_dir = f"/sys/bus/pci/devices/{bus_id}"
            sources.append(cls(dev_dir if os.path.isdir(dev_dir) else "", gpu_index=index, name=name))
        return sources

    @classmethod
    def try_discover(cls) -> "NvidiaHwmonSource | None":
        sources = cls.discover_all()
        return sources[0] if sources else None

    def _query_raw(self) -> list[str] | None:
        import subprocess
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"-i", str(self.gpu_index),
                    f"--query-gpu={self._QUERY}",
                    "--format=csv,noheader,nounits",
                ],
                text=True, timeout=1.5, stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            return None
        if not out:
            return None
        return [p.strip() for p in out.splitlines()[0].split(",")]

    @staticmethod
    def _f(val: str) -> float | None:
        try:
            return float(val)
        except ValueError:
            return None

    @staticmethod
    def _i(val: str) -> int | None:
        f = NvidiaHwmonSource._f(val)
        return round(f) if f is not None else None

    def _discover_limits(self) -> GpuLimits:
        row = self._query_raw() or []
        p_cap = self._f(row[9]) if len(row) > 9 else None
        p_min = self._f(row[10]) if len(row) > 10 else None
        p_max = self._f(row[11]) if len(row) > 11 else None
        return GpuLimits(
            pwm_min=0,
            pwm_max=255,
            fan_min=0,
            fan_max=3500,
            temp_labels={"temp1": "edge"},
            temp_crit={"edge": 94.0},
            temp_emergency={"edge": 100.0},
            power_cap=p_cap,
            power_cap_min=p_min,
            power_cap_max=p_max,
        )

    @property
    def card_index(self) -> int:
        return self.gpu_index

    def read_sample(self) -> Sample:
        row = self._query_raw()
        if not row or len(row) < 9:
            return Sample(t=time.monotonic())
        fan_pct = self._f(row[1])
        pwm = round(fan_pct * 255.0 / 100.0) if fan_pct is not None else None
        vram_used_mib = self._f(row[5])
        vram_tot_mib = self._f(row[6])
        return Sample(
            t=time.monotonic(),
            edge_c=self._f(row[0]),
            junction_c=None,
            mem_c=None,
            fan_rpm=None,
            pwm=pwm,
            pwm_enable=self._pwm_enable,
            gpu_busy_pct=self._i(row[2]),
            mem_busy_pct=self._i(row[3]),
            power_w=self._f(row[4]),
            vram_used=int(vram_used_mib * 1024 * 1024) if vram_used_mib is not None else None,
            vram_total=int(vram_tot_mib * 1024 * 1024) if vram_tot_mib is not None else None,
            gtt_used=None,
            gtt_total=None,
            sclk_mhz=self._i(row[7]),
            mclk_mhz=self._i(row[8]),
        )

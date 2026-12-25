"""Temperature-driven fan curves with hysteresis and a fail-safe emergency.

The controller is pure logic.  Configuration is stored in ``config.toml`` under
the XDG config directory; v1's root-level JSON file is migrated on first run.
No sysfs or NVIDIA library is touched here.
"""

from __future__ import annotations

import copy
import json
import re
import tomllib
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config

CONFIG_FILE = config.CONFIG_FILE
LEGACY_CONFIG_FILE = Path(".gpuctl_fancurve.json")

PROFILE_ORDER = ("quiet", "balanced", "cool", "precool")
SLOPE_WINDOW_S = 6.0
MAX_LOOKAHEAD_C = 8.0


@dataclass
class CurveProfile:
    curves: dict[str, list[list[float]]]
    min_spin_pct: float
    hysteresis_c: float
    spin_down_delay_s: float
    ramp_down_pct_per_s: float
    ramp_up_pct_per_s: float
    smoothing_s: float
    lookahead_s: float
    # The sensor used for the primary emergency decision.  The app selects a
    # capabilities-supported sensor (NVIDIA commonly selects edge).
    primary_sensor: str = "junction"
    # Optional hardware power cap and inference pre-cooling settings.
    power_cap_w: float | None = None
    prefill_boost_pct: float = 0.0
    prefill_min_tokens: int = 0


_EDGE_QUIET = [[50, 0], [58, 22], [68, 30], [78, 45], [88, 68], [98, 100]]
_EDGE_BALANCED = [[45, 0], [50, 25], [62, 38], [76, 60], [88, 82], [96, 100]]
_EDGE_COOL = [[0, 30], [48, 35], [62, 50], [73, 70], [83, 90], [90, 100]]
_EDGE_PRECOOL = [[0, 45], [45, 55], [60, 70], [72, 85], [82, 100]]

DEFAULT_PROFILES: dict[str, CurveProfile] = {
    "quiet": CurveProfile(
        curves={
            "edge": _EDGE_QUIET,
            "junction": [[55, 0], [60, 22], [70, 30], [80, 45], [90, 68], [100, 100]],
            "mem": [[75, 0], [80, 25], [88, 50], [94, 100]],
        },
        min_spin_pct=20, hysteresis_c=5, spin_down_delay_s=15,
        ramp_down_pct_per_s=1.5, ramp_up_pct_per_s=15, smoothing_s=6, lookahead_s=0,
    ),
    "balanced": CurveProfile(
        curves={
            "edge": _EDGE_BALANCED,
            "junction": [[48, 0], [50, 25], [65, 38], [80, 60], [90, 82], [98, 100]],
            "mem": [[70, 0], [72, 28], [85, 55], [92, 100]],
        },
        min_spin_pct=22, hysteresis_c=4, spin_down_delay_s=8,
        ramp_down_pct_per_s=3, ramp_up_pct_per_s=25, smoothing_s=4, lookahead_s=3,
    ),
    "cool": CurveProfile(
        curves={
            "edge": _EDGE_COOL,
            "junction": [[0, 30], [50, 35], [65, 50], [75, 70], [85, 90], [92, 100]],
            "mem": [[0, 30], [70, 40], [82, 70], [90, 100]],
        },
        min_spin_pct=25, hysteresis_c=3, spin_down_delay_s=5,
        ramp_down_pct_per_s=4, ramp_up_pct_per_s=50, smoothing_s=2, lookahead_s=6,
    ),
    "precool": CurveProfile(
        curves={
            "edge": _EDGE_PRECOOL,
            "junction": [[0, 45], [48, 55], [62, 70], [74, 85], [84, 100]],
            "mem": [[0, 40], [65, 55], [78, 75], [88, 100]],
        },
        min_spin_pct=30, hysteresis_c=2, spin_down_delay_s=2,
        ramp_down_pct_per_s=5, ramp_up_pct_per_s=60, smoothing_s=1, lookahead_s=4,
        primary_sensor="edge",
    ),
}


@dataclass
class CurveConfig:
    active: str = "quiet"
    autostart: bool = True
    emergency_margin_c: float = 10
    profiles: dict[str, CurveProfile] = field(default_factory=lambda: copy.deepcopy(DEFAULT_PROFILES))
    probe_interval_ms: int = 2000
    theme: str = "obsidian"
    glyph_mode: str = "block"
    layout: str = "focus"
    precool_seconds: int = 120
    history: bool = True

    @property
    def profile(self) -> CurveProfile:
        return self.profiles[self.active]

    def next_profile(self) -> str:
        names = [n for n in PROFILE_ORDER if n in self.profiles]
        names += [n for n in self.profiles if n not in names]
        idx = names.index(self.active) if self.active in names else -1
        return names[(idx + 1) % len(names)]


def _validate_profile(name: str, raw: dict) -> CurveProfile:
    # Accept the old shape as well as the new primary_sensor field.
    profile = CurveProfile(**raw)
    if not profile.curves:
        raise ValueError(f"profile '{name}': no curves")
    for sensor, points in profile.curves.items():
        if not points:
            raise ValueError(f"profile '{name}': curve '{sensor}' is empty")
        for point in points:
            if len(point) != 2:
                raise ValueError(f"profile '{name}': bad point {point}")
        temps = [float(p[0]) for p in points]
        if temps != sorted(temps):
            raise ValueError(f"profile '{name}': curve '{sensor}' temps not ascending")
        for point in points:
            if not 0 <= float(point[1]) <= 100:
                raise ValueError(f"profile '{name}': curve '{sensor}' has a bad point {point}")
    if profile.primary_sensor not in profile.curves:
        raise ValueError(f"profile '{name}': primary_sensor is not a curve")
    if profile.power_cap_w is not None and profile.power_cap_w < 0:
        raise ValueError(f"profile '{name}': power_cap_w must be non-negative")
    if not 0 <= profile.prefill_boost_pct <= 100:
        raise ValueError(f"profile '{name}': prefill_boost_pct must be 0..100")
    if profile.prefill_min_tokens < 0:
        raise ValueError(f"profile '{name}': prefill_min_tokens must be non-negative")
    return profile


def _read_legacy() -> dict | None:
    # The migration copy and the original repository-root file are both
    # accepted.  TOML always wins once it exists.
    paths = (LEGACY_CONFIG_FILE, config.FAN_CURVE_FILE)
    if CONFIG_FILE.exists():
        return None
    for path in paths:
        if not path.is_file():
            continue
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            continue
    return None


def _from_raw(raw: dict) -> CurveConfig:
    profiles = {name: _validate_profile(name, p) for name, p in raw["profiles"].items()}
    active = raw.get("active", "quiet")
    if active not in profiles:
        active = next(iter(profiles))
    theme = str(raw.get("theme", "obsidian"))
    if theme == "dark":
        theme = "obsidian"
    return CurveConfig(
        active=active,
        autostart=bool(raw.get("autostart", True)),
        emergency_margin_c=float(raw.get("emergency_margin_c", 10)),
        profiles=profiles,
        probe_interval_ms=int(raw.get("probe_interval_ms", 2000)),
        theme=theme,
        glyph_mode=str(raw.get("glyph_mode", "block")),
        layout=str(raw.get("layout", "focus")),
        precool_seconds=int(raw.get("precool_seconds", 120)),
        history=bool(raw.get("history", True)),
    )


def _config_path(path: str | Path | None = None) -> Path:
    return Path(path) if path is not None else CONFIG_FILE


def load_config(config_path: str | Path | None = None) -> tuple[CurveConfig, str | None]:
    """Load TOML, falling back to the v1 JSON file; return (config, error)."""
    config_file = _config_path(config_path)
    try:
        config.ensure_dirs()
        if config_file.exists():
            raw = tomllib.loads(config_file.read_text())
        else:
            raw = _read_legacy() if config_file == CONFIG_FILE else None
            if raw is None:
                result = CurveConfig()
                save_config(result, config_file)
                return result, None
        result = _from_raw(raw)
        # A legacy JSON file is read once and rewritten in the canonical
        # TOML location; the old file is deliberately left untouched.
        if not config_file.exists():
            save_config(result, config_file)
        return result, None
    except (OSError, ValueError, KeyError, TypeError, tomllib.TOMLDecodeError) as exc:
        return CurveConfig(), f"{config_file.name}: {exc}"


def _toml_config(config_value: CurveConfig) -> str:
    lines = [
        f"active = {json.dumps(config_value.active)}",
        f"autostart = {str(config_value.autostart).lower()}",
        f"emergency_margin_c = {float(config_value.emergency_margin_c)}",
        f"probe_interval_ms = {int(config_value.probe_interval_ms)}",
        f"theme = {json.dumps(config_value.theme)}",
        f"glyph_mode = {json.dumps(config_value.glyph_mode)}",
        f"layout = {json.dumps(config_value.layout)}",
        f"precool_seconds = {int(config_value.precool_seconds)}",
        f"history = {str(config_value.history).lower()}",
        "",
    ]
    for name, profile in config_value.profiles.items():
        lines.append(f"[profiles.{name}]")
        for key, value in asdict(profile).items():
            if key == "curves" or value is None:
                continue
            lines.append(f"{key} = {json.dumps(value) if isinstance(value, str) else value}")
        lines.append(f"[profiles.{name}.curves]")
        for sensor, points in profile.curves.items():
            rendered = "[" + ", ".join(
                "[" + ", ".join(str(float(v)) for v in point) + "]" for point in points
            ) + "]"
            lines.append(f"{sensor} = {rendered}")
        lines.append("")
    return "\n".join(lines)


def save_config(config_value: CurveConfig, config_path: str | Path | None = None) -> None:
    config_file = _config_path(config_path)
    try:
        config.ensure_dirs()
        config_file.parent.mkdir(parents=True, exist_ok=True)
        config_file.write_text(_toml_config(config_value))
    except OSError:
        pass


def interpolate(points: list[list[float]], temp: float) -> float:
    """Piecewise-linear lookup, flat beyond the first and last point."""
    if temp <= points[0][0]:
        return float(points[0][1])
    for (t0, p0), (t1, p1) in zip(points, points[1:]):
        if temp <= t1:
            if t1 == t0:
                return float(p1)
            return p0 + (p1 - p0) * (temp - t0) / (t1 - t0)
    return float(points[-1][1])


def native_curve_points(
    profile: CurveProfile, sensor: str, pwm_min: int = 0, pwm_max: int = 255
) -> list[tuple[int, int, int]]:
    """Convert a configured percentage curve to AMD's native point format.

    The kernel expects ascending ``index temperature pwm`` triples.  Invalid
    temperatures or PWM ranges are rejected rather than written to sysfs.
    """
    if pwm_max < pwm_min or not 0 <= pwm_min <= 255 or not 0 <= pwm_max <= 255:
        raise ValueError("invalid PWM range")
    points = profile.curves.get(sensor, [])
    if not points:
        raise ValueError(f"no native curve for sensor {sensor!r}")
    result = []
    for index, (temperature, percent) in enumerate(points):
        temperature = round(float(temperature))
        percent = float(percent)
        if temperature < 0 or not 0 <= percent <= 100:
            raise ValueError("invalid native curve point")
        pwm = round(pwm_min + percent / 100.0 * (pwm_max - pwm_min))
        result.append((index, temperature, pwm))
    return result


class FanCurveController:
    """Stateful curve evaluator. Feed it readings, get back a target %."""

    def __init__(
        self, profile: CurveProfile, crit: dict[str, float],
        emergency_margin_c: float, start_pct: float,
        primary_sensor: str | None = None,
    ) -> None:
        self.profile = profile
        self.crit = crit
        self.emergency_margin_c = emergency_margin_c
        self.pct = start_pct
        self.emergency = False
        self.primary_sensor = primary_sensor or profile.primary_sensor
        self._smoothed: dict[str, float] = {}
        self._history: dict[str, deque[tuple[float, float]]] = {}
        self._last_t: float | None = None
        self._down_since: float | None = None

    def set_profile(
        self, profile: CurveProfile, emergency_margin_c: float,
        primary_sensor: str | None = None,
    ) -> None:
        self.profile = profile
        self.emergency_margin_c = emergency_margin_c
        self.primary_sensor = primary_sensor or profile.primary_sensor
        self._down_since = None

    def _effective_temp(self, sensor: str, now: float, raw: float, dt: float) -> float:
        prev = self._smoothed.get(sensor)
        if prev is None or self.profile.smoothing_s <= 0:
            smoothed = raw
        else:
            alpha = min(1.0, dt / self.profile.smoothing_s)
            smoothed = prev + alpha * (raw - prev)
        self._smoothed[sensor] = smoothed
        hist = self._history.setdefault(sensor, deque())
        hist.append((now, smoothed))
        while hist and now - hist[0][0] > SLOPE_WINDOW_S:
            hist.popleft()
        slope = 0.0
        if len(hist) >= 2 and hist[-1][0] - hist[0][0] >= 2.0:
            slope = (hist[-1][1] - hist[0][1]) / (hist[-1][0] - hist[0][0])
        return smoothed + min(MAX_LOOKAHEAD_C, max(0.0, slope) * self.profile.lookahead_s)

    def _demand(self, temps: dict[str, float], offset: float) -> float:
        demand = 0.0
        for sensor, points in self.profile.curves.items():
            if sensor in temps:
                demand = max(demand, interpolate(points, temps[sensor] + offset))
        if 0 < demand < self.profile.min_spin_pct:
            demand = self.profile.min_spin_pct
        return demand

    def step(
        self, now: float, readings: dict[str, float | None],
        prefill_active: bool = False, prefill_tokens: int = 0,
    ) -> float:
        dt = 0.0 if self._last_t is None else max(0.0, now - self._last_t)
        self._last_t = now
        present = {sensor: value for sensor, value in readings.items() if value is not None}
        primary = self.primary_sensor
        near_critical = any(
            sensor in self.crit and value >= self.crit[sensor] - self.emergency_margin_c
            for sensor, value in present.items()
        )
        # A missing selected primary sensor is unsafe.  In particular, an
        # NVIDIA edge-only card must select edge at startup rather than
        # interpreting a missing junction sensor as an emergency.
        self.emergency = primary not in present or near_critical
        temps = {
            sensor: self._effective_temp(sensor, now, value, dt)
            for sensor, value in present.items()
        }
        if self.emergency:
            self.pct = 100.0
            self._down_since = None
            return self.pct
        up = self._demand(temps, 0.0)
        down = self._demand(temps, self.profile.hysteresis_c)
        if (
            prefill_active
            and self.profile.prefill_boost_pct > 0
            and prefill_tokens >= self.profile.prefill_min_tokens
        ):
            up = min(100.0, up + self.profile.prefill_boost_pct)
            # Keep the hysteresis target boosted while prefill is active;
            # removing it lets the normal spin-down path relax the fan.
            down = max(down, up)
        if up > self.pct:
            self._down_since = None
            if dt == 0:
                self.pct = up
            else:
                self.pct = min(up, self.pct + self.profile.ramp_up_pct_per_s * dt)
        elif down < self.pct:
            if self._down_since is None:
                self._down_since = now
            if now - self._down_since >= self.profile.spin_down_delay_s:
                self.pct = max(down, self.pct - self.profile.ramp_down_pct_per_s * dt)
                if down == 0 and self.pct < self.profile.min_spin_pct:
                    self.pct = 0.0
        else:
            self._down_since = None
        return self.pct

"""Shared application constants, graph helpers, toolbar widgets, and messages."""

from __future__ import annotations

import asyncio
import copy
import math
import os
import signal
import time
from dataclasses import asdict
from bisect import bisect_left
from collections import deque
from pathlib import Path

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.reactive import reactive
from textual.widgets import Button, Footer, Header, Static

from .dashboard import (
    ChartPanel,
    CommandRibbon,
    ControlDock,
    CurvePreview,
    HeroBand,
    HostPanel,
    HintFooter,
    Meters,
    RequestTable,
    StatusStrip,
    TileGrid,
)
from .dashboard_common import THEME_CYCLE, register_dashboard_themes, signal_palette
from .energy import integrate_power
from .fancurve import (
    DEFAULT_PROFILES,
    FanCurveController,
    load_config,
    native_curve_points,
    save_config,
)
from .gate_clients import fetch_gate_rows
from .gpu_processes import GpuProcessMonitor
from .graphs import ChartView, EventMarker, Series, Threshold
from .host import HostSample, HostSource
from .hwmon import HwmonNotFoundError, HwmonSource, Sample
from .llama import InferenceSnapshot, LlamaMonitor
from .privileged import RootFanHelper, sudo_nvidia_fan, sudo_write
from .screens import (
    CurveEditorModal,
    GateModal,
    HelpModal,
    HwmonMissingApp,
    PasswordModal,
    PowerCapModal,
    RequestFilterModal,
    SetSpeedModal,
)
from .widgets import ProcessPanel

TIMEFRAMES: list[tuple[str, int]] = [
    ("1m", 60),
    ("5m", 300),
    ("15m", 900),
    ("1h", 3600),
]

PROBE_INTERVAL_DEFAULT_MS = 2000
PROBE_INTERVAL_MIN_MS = 500
PROBE_INTERVAL_MAX_MS = 10000
PROBE_INTERVAL_STEP_MS = 500

# The probe rate drives every data source: GPU sensors, host stats (CPU,
# RAM, swap, disk) and the inference server's counters. The inference poll
# runs in a worker thread, so it never competes with rendering.
# Sized for the fastest probe rate over the longest "1h" window.
HOST_HISTORY = int(3600 / (PROBE_INTERVAL_MIN_MS / 1000)) + 10

# The fan curve runs on its own timer so it stays responsive whatever probe
# rate the graph uses.
CURVE_INTERVAL_S = 1.0
# The driver may round pwm1 on read-back. Rewrite only when it drifts by
# more than this (e.g. the firmware took the fan back).
PWM_DRIFT_TOLERANCE = 3

# Sized for the fastest possible probe rate so the sample buffer can hold a
# full "1h" window's worth of history no matter what rate is picked later.
MAX_SAMPLES = int(TIMEFRAMES[-1][1] / (PROBE_INTERVAL_MIN_MS / 1000)) + 10

from . import config as _config

_config.migrate_legacy()
STATE_FILE = _config.STATE_FILE
PROBE_STATE_FILE = _config.PROBE_STATE_FILE
LAYOUT_STATE_FILE = _config.LAYOUT_STATE_FILE

# Screen layouts, cycled with `t`. The first is the default. Each name maps to
# a `layout-<name>` class on the screen; styles.tcss holds the rules.
LAYOUTS = (
    ("focus", "1 Focus"),
    ("classic", "2 Classic"),
    ("compact", "3 Compact"),
    ("thermal", "4 Thermal"),
    ("quad", "5 Quad"),
)

# Truecolor so the gradient bodies blend the same in every terminal theme.
TEMP_COLORS = {"edge": "#38d6f5", "junction": "#ff9a3c", "mem": "#e070ff"}
# Deep tints the bodies fade into under each bright edge.
TEMP_FILL_COLORS = {
    "edge": (6, 38, 52),
    "junction": (56, 26, 6),
    "mem": (40, 12, 54),
}
CRIT_COLOR = "#ff4d5e"
CHART_MODES = ("temps", "temps_fan", "power", "vram", "inference")
CHART_LABELS = {
    "temps": "Temps",
    "temps_fan": "Temps + fan",
    "power": "Power + clocks",
    "vram": "VRAM + busy",
    "inference": "Inference tok/s",
}
METRIC_COLORS = {
    "edge": (TEMP_COLORS["edge"], TEMP_FILL_COLORS["edge"]),
    "junction": (TEMP_COLORS["junction"], TEMP_FILL_COLORS["junction"]),
    "mem": (TEMP_COLORS["mem"], TEMP_FILL_COLORS["mem"]),
    "fan": ("#f5c56b", (52, 40, 0)),
    "power": ("#ff8c42", (52, 20, 0)),
    "sclk": ("#4fd1c5", (0, 40, 40)),
    "mclk": ("#5fafff", (0, 28, 52)),
    "vram": ("#e070ff", (40, 12, 54)),
    "gpu_busy": ("#34d399", (0, 40, 28)),
    "mem_busy": ("#f5c56b", (52, 40, 0)),
    "gen": ("#34d399", (0, 40, 28)),
    "prefill": ("#5fafff", (0, 28, 52)),
}
METRIC_LABELS = {
    "edge": "edge", "junction": "junction", "mem": "mem", "fan": "fan",
    "power": "power W", "sclk": "sclk MHz", "mclk": "mclk MHz",
    "vram": "VRAM GiB", "gpu_busy": "gpu %", "mem_busy": "mem %",
    "gen": "decode", "prefill": "prefill",
}
# Time-axis tick steps, in seconds; the graph picks the smallest that fits.
TIME_TICK_STEPS = (5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600)


# Spans a young history steps through, in seconds.
SPAN_STEPS = (15, 30, 60, 120, 180, 300, 600, 900, 1800, 3600, 7200, 14400)


def _graph_span(now: float, window: float, oldest: float | None) -> float:
    """Visible span: the selected timeframe, or the history there is.

    A five-minute window with ten seconds of samples is a nearly empty graph,
    so a young history is spread across the width. The span grows in steps
    (15s, 30s, 1m, 2m, ...) and not on every tick: a span that changes every
    tick changes every bar's time bucket, so old bars change value.
    """
    if oldest is None:
        return window
    age = now - oldest
    for step in SPAN_STEPS:
        if step >= age:
            return min(window, float(step))
    return window


def _graph_range(
    low: float, high: float, crits: tuple[float, ...] = ()
) -> tuple[float, float]:
    """Y-axis range that hugs the data so the curves use the whole plot.

    Both ends get a little headroom and are rounded out to multiples of 5,
    so the axis reads cleanly and does not twitch on every probe tick. A
    critical limit within 10 degrees of the peak pulls the top up to show
    it, so the danger line is on screen exactly when it matters.
    """
    pad = max(2.0, (high - low) * 0.12)
    y_min = math.floor((low - pad) / 5.0) * 5.0
    y_max = math.ceil((high + pad) / 5.0) * 5.0
    while y_max - y_min < 20.0:
        y_min -= 5.0
        if y_max - y_min < 20.0:
            y_max += 5.0
    for crit in crits:
        if high >= crit - 10.0:
            y_max = max(y_max, math.ceil((crit + 2.0) / 5.0) * 5.0)
    return max(y_min, 0.0), y_max


def _time_ticks(
    x_range: tuple[float, float], columns: int
) -> list[tuple[float, str]]:
    """Round time labels counted back from the right edge ("now")."""
    left, right = x_range
    span = right - left
    if span <= 0 or columns <= 0:
        return [(right, "now")]
    # Keep at least ~16 columns between labels so they never crowd.
    most = max(1, columns // 16)
    step = next(
        (step for step in TIME_TICK_STEPS if span / step <= most),
        TIME_TICK_STEPS[-1],
    )
    ticks: list[tuple[float, str]] = []
    k = 0
    while right - k * step >= left - 1e-6:
        ticks.append(
            (right - k * step, "now" if k == 0 else f"-{_short_duration(k * step)}")
        )
        k += 1
    return ticks[::-1]


def _short_duration(seconds: int) -> str:
    """300 -> 5m, 90 -> 1m30s, 3600 -> 1h."""
    if seconds < 60:
        return f"{seconds}s"
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    minutes, rest = divmod(seconds, 60)
    return f"{minutes}m" if rest == 0 else f"{minutes}m{rest}s"


class TimeframeBar(Horizontal):
    """Row of buttons to pick how much graph history is shown."""

    DEFAULT_CSS = """
    TimeframeBar {
        height: 3;
        align: center middle;
    }
    TimeframeBar Button {
        min-width: 8;
        margin: 0 1;
    }
    TimeframeBar Button.tf-selected {
        text-style: bold;
        background: $success;
        color: $text;
        border-top: tall $success;
        border-bottom: tall $success;
    }
    """

    def compose(self) -> ComposeResult:
        for label, seconds in TIMEFRAMES:
            button = Button(label, id=f"tf-{seconds}")
            # Keyboard access is via [ / ] bindings; keep these mouse-only so
            # a stray keyboard focus ring can't be mistaken for the
            # "currently selected timeframe" highlight below.
            button.can_focus = False
            yield button

    def set_active(self, seconds: int) -> None:
        for _, s in TIMEFRAMES:
            self.query_one(f"#tf-{s}", Button).remove_class("tf-selected")
        self.query_one(f"#tf-{seconds}", Button).add_class("tf-selected")


class ProbeRateBar(Horizontal):
    """"- 2000ms +" style control for how often hwmon is polled."""

    DEFAULT_CSS = """
    ProbeRateBar {
        height: 3;
        align: center middle;
    }
    ProbeRateBar Button {
        min-width: 5;
        margin: 0 1;
    }
    ProbeRateBar #probe-rate-label {
        width: auto;
        min-width: 10;
        content-align: center middle;
    }
    """

    def compose(self) -> ComposeResult:
        dec = Button("-", id="probe-dec")
        dec.can_focus = False
        yield dec
        yield Static(f"{PROBE_INTERVAL_DEFAULT_MS}ms", id="probe-rate-label")
        inc = Button("+", id="probe-inc")
        inc.can_focus = False
        yield inc

    def set_value(self, ms: int) -> None:
        self.query_one("#probe-rate-label", Static).update(f"{ms}ms")


class InferenceUpdated(Message):
    """One inference snapshot, posted from the poll worker thread.

    Workers use ``post_message`` rather than ``call_from_thread``: posting is
    thread-safe and never blocks, so a worker that happens to finish while
    the app is closing cannot wedge shutdown waiting for a loop that stopped.
    """

    def __init__(self, snapshot: InferenceSnapshot) -> None:
        super().__init__()
        self.snapshot = snapshot


class PollUpdated(Message):
    """One GPU and/or host sample, posted from a poll worker thread.

    GPU and host polls run on separate timers but share this message so
    the handler can append both kinds and coalesce the repaint that
    follows them into a single dashboard refresh.
    """

    def __init__(
        self,
        sample: Sample | None = None,
        host: HostSample | None = None,
        compact: list | None = None,
    ) -> None:
        super().__init__()
        self.sample = sample
        self.host = host
        self.compact = compact


class GpuProcessesScanned(Message):
    """Result of one /proc scan, posted from the scan worker thread."""

    def __init__(self, processes: list, gate_rows: list | None = None, gate_error: str | None = None) -> None:
        super().__init__()
        self.processes = processes
        self.gate_rows = gate_rows or []
        self.gate_error = gate_error

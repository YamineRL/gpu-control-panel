"""GPU Control Panel main application.

A Textual TUI for monitoring and controlling the fan of an AMD GPU via the
amdgpu driver's hwmon sysfs interface (pwm1 / pwm1_enable / fan1_input /
temp*_input / power1_average / gpu_busy_percent / mem_info_*).

Run via ./run.sh from the project root (sets up/uses the local .venv), or
manually:

    .venv/bin/python main.py
"""

from __future__ import annotations

import asyncio
import math
import time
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

from .dashboard import HostPanel, Meters, RequestTable, StatusStrip, TileGrid
from .fancurve import FanCurveController, load_config, save_config
from .gate_clients import fetch_gate_rows
from .gpu_processes import GpuProcessMonitor
from .graphs import ChartView, Series, Threshold
from .host import HostSample, HostSource
from .hwmon import HwmonNotFoundError, HwmonSource, Sample
from .llama import InferenceSnapshot, LlamaMonitor
from .privileged import RootFanHelper, sudo_nvidia_fan, sudo_write
from .screens import GateModal, HwmonMissingApp, PasswordModal, SetSpeedModal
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

STATE_FILE = Path(__file__).resolve().parent.parent / ".gpuctl_state"
PROBE_STATE_FILE = Path(__file__).resolve().parent.parent / ".gpuctl_probe_interval"
LAYOUT_STATE_FILE = Path(__file__).resolve().parent.parent / ".gpuctl_layout"

# Screen layouts, cycled with `t`. The first is the default. Each name maps to
# a `layout-<name>` class on the screen; styles.tcss holds the rules.
LAYOUTS = (("focus", "1 Focus"), ("classic", "2 Classic"))

# Truecolor so the gradient bodies blend the same in every terminal theme.
TEMP_COLORS = {"edge": "#38d6f5", "junction": "#ff9a3c", "mem": "#e070ff"}
# Deep tints the bodies fade into under each bright edge.
TEMP_FILL_COLORS = {
    "edge": (6, 38, 52),
    "junction": (56, 26, 6),
    "mem": (40, 12, 54),
}
CRIT_COLOR = "#ff4d5e"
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
        self, sample: Sample | None = None, host: HostSample | None = None
    ) -> None:
        super().__init__()
        self.sample = sample
        self.host = host


class GpuProcessesScanned(Message):
    """Result of one /proc scan, posted from the scan worker thread."""

    def __init__(self, processes: list, gate_rows: list | None = None, gate_error: str | None = None) -> None:
        super().__init__()
        self.processes = processes
        self.gate_rows = gate_rows or []
        self.gate_error = gate_error


class GpuCtlApp(App):
    """The main GPU Control Panel application."""

    TITLE = "GPU Control Panel"
    SUB_TITLE = "AMD GPU fan control"
    CSS_PATH = "styles.tcss"
    # Textual's built-in command palette (ctrl+p) is unrelated to fan control
    # and its theme picker crashes with ScreenStackError on rapid double-select
    # in this Textual version. Disable it rather than carry that crash risk.
    ENABLE_COMMAND_PALETTE = False

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("ctrl+c", "quit", "Quit", show=False),
        Binding("c", "toggle_curve", "Curve"),
        Binding("p", "cycle_profile", "Profile"),
        Binding("R", "reload_curve", "Reload curve", show=False),
        Binding("r", "toggle_request_detail", "Request detail"),
        Binding("a", "set_auto", "Firmware auto"),
        Binding("m", "set_manual", "Manual"),
        Binding("plus", "fan_increase", "Fan +5%"),
        Binding("equals_sign", "fan_increase", "Fan +5%", show=False),
        Binding("minus", "fan_decrease", "Fan -5%"),
        Binding("underscore", "fan_decrease", "Fan -5%", show=False),
        Binding("s", "set_speed", "Set %"),
        Binding("left_square_bracket", "timeframe_prev", "Timeframe -"),
        Binding("right_square_bracket", "timeframe_next", "Timeframe +"),
        Binding("v", "toggle_processes", "Processes"),
        Binding("i", "toggle_inference", "Tiles"),
        Binding("t", "cycle_layout", "Layout"),
        Binding("g", "gate", "Gate lock"),
        Binding("0", "jump_pct(0)", "0%", show=False),
        Binding("1", "jump_pct(10)", "10%", show=False),
        Binding("2", "jump_pct(20)", "20%", show=False),
        Binding("3", "jump_pct(30)", "30%", show=False),
        Binding("4", "jump_pct(40)", "40%", show=False),
        Binding("5", "jump_pct(50)", "50%", show=False),
        Binding("6", "jump_pct(60)", "60%", show=False),
        Binding("7", "jump_pct(70)", "70%", show=False),
        Binding("8", "jump_pct(80)", "80%", show=False),
        Binding("9", "jump_pct(90)", "90%", show=False),
    ]

    timeframe_seconds: reactive[int] = reactive(TIMEFRAMES[1][1])  # default 5m
    probe_interval_ms: reactive[int] = reactive(PROBE_INTERVAL_DEFAULT_MS)
    show_processes: reactive[bool] = reactive(False)
    show_inference: reactive[bool] = reactive(True)
    layout_name: reactive[str] = reactive(LAYOUTS[0][0])

    def __init__(self, hwmon: HwmonSource, debug: bool = False) -> None:
        super().__init__()
        self.hwmon = hwmon
        if getattr(hwmon, "gpu_name", ""):
            self.sub_title = hwmon.gpu_name
        self.debug_mode = debug
        self.samples: deque[Sample] = deque(maxlen=MAX_SAMPLES)
        self.sudo_password: str | None = None
        self._poll_timer = None
        self._gpu_poll_busy = False
        self._host_poll_busy = False
        self._refresh_pending = False
        self._refresh_graph_pending = False
        self.timeframe_seconds = self._load_last_timeframe()
        self.probe_interval_ms = self._load_probe_interval()
        self.layout_name = self._load_layout()
        self.gpu_process_monitor = GpuProcessMonitor()
        self._scanning_processes = False
        self.inference = LlamaMonitor()
        self._inference_busy = False
        self._inference_seen = False
        self._inference_timer = None
        self.curve_config, self._curve_config_error = load_config()
        self.fan_helper: RootFanHelper | None = None
        self.curve: FanCurveController | None = None
        self._curve_timer = None
        self._curve_busy = False
        self._last_pwm_written: int | None = None
        self.host = HostSource()
        self.host_samples: deque[HostSample] = deque(maxlen=HOST_HISTORY)
        self._host_timer = None
        self._snapshot = InferenceSnapshot()

    # ------------------------------------------------------------------ UI

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield StatusStrip(id="status-strip")
        yield TileGrid(id="tiles")
        with Horizontal(id="body"):
            with Vertical(id="graph-panel"):
                yield HostPanel(id="host-panel")
                with Horizontal(id="graph-toolbar"):
                    yield TimeframeBar(id="timeframe-bar")
                    yield ProbeRateBar(id="probe-rate-bar")
                yield ChartView(id="graph")
            with Vertical(id="sidebar"):
                yield Meters(id="meters")
                yield RequestTable(id="requests")
        yield ProcessPanel(id="process-panel")
        with Vertical(id="control-bar"):
            yield Static(
                "c = fan curve on/off  |  p = curve profile  |  a = firmware auto  |  "
                "0-9 / s = manual %  |  [ / ] = timeframe  |  v = processes  |  "
                "i = tiles  |  t = layout  |  g = gate lock / who loads models",
                id="control-hint",
            )
        yield Footer()

    NARROW_BELOW = 100
    MEDIUM_BELOW = 130
    TINY_BELOW = 70

    def on_resize(self, event) -> None:
        """Switch to the one-column phone layout on a narrow terminal.

        Between NARROW_BELOW and MEDIUM_BELOW the two columns stay (so the
        request feed stays on screen) and split the width evenly.
        """
        width = event.size.width
        self.screen.set_class(width < self.NARROW_BELOW, "narrow")
        self.screen.set_class(self.NARROW_BELOW <= width < self.MEDIUM_BELOW, "medium")
        self.screen.set_class(width < self.TINY_BELOW, "tiny")

    def on_mount(self) -> None:
        self.watch_layout_name(self.layout_name)
        self.query_one(TimeframeBar).set_active(self.timeframe_seconds)
        self.query_one(ProbeRateBar).set_value(self.probe_interval_ms)
        self.query_one(ProcessPanel).display = self.show_processes
        self.query_one(Meters).set_profile(self.curve_config.active)
        self.query_one(TileGrid).display = self.show_inference
        if self._curve_config_error:
            self.notify(
                f"Fan curve config not loaded, using defaults: {self._curve_config_error}",
                severity="error",
                timeout=10,
            )
        # Lazy sudo: launching never prompts for a password, even when a
        # fan-curve config exists. The fan stays on firmware auto until
        # the user explicitly toggles the curve or changes a fan option;
        # _ensure_password then prompts once and caches the password.
        if self.debug_mode:
            self.notify(f"hwmon: {self.hwmon.hwmon_dir}", timeout=5)
        self._poll_once()
        self._poll_host()
        self._schedule_inference()
        self._restart_poll_timer()

    # -------------------------------------------------------------- polling

    def _restart_poll_timer(self) -> None:
        """(Re)start the GPU, host and inference timers at the probe rate."""
        for timer in (self._poll_timer, self._host_timer, self._inference_timer):
            if timer is not None:
                timer.stop()
        interval = self.probe_interval_ms / 1000
        self._poll_timer = self.set_interval(interval, self._poll_once)
        self._host_timer = self.set_interval(interval, self._poll_host)
        self._inference_timer = self.set_interval(interval, self._schedule_inference)

    def _poll_once(self) -> None:
        """Schedule one GPU sample in a worker thread.

        ``read_sample`` may run ``nvidia-smi`` (up to ~1.5 s) on NVIDIA
        cards, so it must not run on the Textual event loop. The result
        arrives through ``PollUpdated`` and the repaint is coalesced.
        """
        if self._gpu_poll_busy:
            return
        self._gpu_poll_busy = True
        try:
            self.run_worker(
                self._gpu_poll_worker, name="gpu-poll", group="poll", thread=True
            )
        except Exception:
            # Worker submission can fail while shutting down; do not
            # leave the guard set forever.
            self._gpu_poll_busy = False

    def _gpu_poll_worker(self) -> None:
        try:
            sample = self.hwmon.read_sample()
        except OSError:
            sample = None
        self._gpu_poll_busy = False
        self.post_message(PollUpdated(sample=sample))

    def _poll_host(self) -> None:
        """Schedule one host sample in a worker thread."""
        if self._host_poll_busy:
            return
        self._host_poll_busy = True
        try:
            self.run_worker(
                self._host_poll_worker, name="host-poll", group="poll", thread=True
            )
        except Exception:
            self._host_poll_busy = False

    def _host_poll_worker(self) -> None:
        try:
            host = self.host.read()
        except Exception:
            host = None
        self._host_poll_busy = False
        self.post_message(PollUpdated(host=host))

    def on_poll_updated(self, message: PollUpdated) -> None:
        if message.sample is not None:
            self.samples.append(message.sample)
            if self.show_processes:
                self._scan_processes()
        if message.host is not None:
            self.host_samples.append(message.host)
        if message.sample is not None or message.host is not None:
            self._request_refresh(update_graph=message.sample is not None)

    def _request_refresh(self, *, update_graph: bool = False) -> None:
        """Coalesce repaints arriving in the same event-loop turn.

        GPU, host and inference results are posted as separate messages.
        A pending flush absorbs later requests (merging the graph flag)
        instead of repainting the whole dashboard once per source.
        """
        if self._refresh_pending:
            self._refresh_graph_pending = self._refresh_graph_pending or update_graph
            return
        self._refresh_pending = True
        self._refresh_graph_pending = update_graph
        if not self.call_later(self._flush_refresh):
            # Not running (or shutting down): paint synchronously instead
            # of leaving the pending flag stuck.
            self._flush_refresh()

    def _flush_refresh(self) -> None:
        self._refresh_pending = False
        update_graph = self._refresh_graph_pending
        self._refresh_graph_pending = False
        self._refresh_dashboard()
        if update_graph:
            self._update_graph()

    def _refresh_dashboard(self) -> None:
        """Paint the tiles, meters and request table from the latest data."""
        try:
            grid = self.query_one(TileGrid)
            meters = self.query_one(Meters)
            table = self.query_one(RequestTable)
            strip = self.query_one(StatusStrip)
        except Exception:
            return  # not mounted yet
        now = time.monotonic()
        latest_host = self.host_samples[-1] if self.host_samples else None
        latest_gpu = self.samples[-1] if self.samples else Sample(t=now)
        grid.update_tiles(
            samples=self.samples,
            hosts=self.host_samples,
            limits=self.hwmon.limits,
            link=self.hwmon.link,
            now=now,
        )
        meters.update_meters(
            latest_gpu,
            latest_host or HostSample(t=now),
            self._snapshot,
            self.hwmon.pwm_to_pct(latest_gpu.pwm or 0),
            curve_target=self.curve.pct if self.curve else None,
            curve_emergency=self.curve.emergency if self.curve else False,
        )
        table.update_records(self._snapshot.history)
        strip.update_status(self._snapshot, latest_host)
        if latest_host is not None:
            self.query_one(HostPanel).update_host(latest_host)

    def _update_graph(self) -> None:
        try:
            graph = self.query_one("#graph", ChartView)
        except Exception:
            return  # a timer fired while the screen is being torn down

        now = time.monotonic()
        window = self.timeframe_seconds
        pts = [s for s in self.samples if now - s.t <= window]

        series: list[Series] = []
        if len(pts) >= 2:
            for name, pick in (
                ("edge", lambda p: p.edge_c),
                ("junction", lambda p: p.junction_c),
                ("mem", lambda p: p.mem_c),
            ):
                points = [
                    (p.t, value) for p in pts if (value := pick(p)) is not None
                ]
                if len(points) >= 2:
                    series.append(
                        Series(points, TEMP_COLORS[name], TEMP_FILL_COLORS[name])
                    )

        values = [value for item in series for _, value in item.points]
        crit_limits = self.hwmon.limits.temp_crit
        crits = tuple(
            crit_limits[name] for name in ("edge", "junction", "mem") if name in crit_limits
        )
        if values:
            y_range = _graph_range(min(values), max(values), crits)
        else:
            y_range = (30.0, 60.0)

        title = Text("GPU Temperatures", style="bold")
        title.append("   ")
        for name in ("edge", "junction", "mem"):
            title.append("\u2501\u2501 ", style=TEMP_COLORS[name])
            title.append(f"{name}   ", style="grey66")
        title_right = Text()
        if values:
            title_right.append("min ", style="grey50")
            title_right.append(f"{min(values):.0f}\u00b0", style="bold grey82")
            title_right.append("   ")
            title_right.append("max ", style="grey50")
            title_right.append(f"{max(values):.0f}\u00b0", style="bold grey82")
            title_right.append(" ")

        # The chart snaps this window to its own plot columns (snap=True):
        # that is what makes the history scroll left instead of being
        # re-sampled from scratch on every probe tick.
        span = _graph_span(
            now, window, self.samples[0].t if self.samples else None
        )
        graph.set_series(
            series,
            x_range=(now - span, now),
            snap=True,
            y_range=y_range,
            title=title,
            title_right=title_right,
            x_labels=_time_ticks,
            y_fmt=lambda value: f"{value:.0f}\u00b0",
            end_labels=True,
            thresholds=[Threshold(crit, CRIT_COLOR) for crit in sorted(set(crits))],
        )

    # ------------------------------------------------------------- inference

    def _schedule_inference(self) -> None:
        """Ask for one slot snapshot, in a thread so the UI never waits."""
        if self._inference_busy:
            return
        self._inference_busy = True
        try:
            self.run_worker(
                self._inference_worker, name="llama-poll", group="llama", thread=True
            )
        except Exception:
            # Worker submission can fail while the app is shutting down; do
            # not leave the guard set forever.
            self._inference_busy = False

    def _inference_worker(self) -> None:
        try:
            snapshot = self.inference.poll()
        except Exception as exc:  # a broken endpoint must not stop the poller
            snapshot = InferenceSnapshot(ok=False, error=str(exc))
        self._inference_busy = False
        # Thread-safe and non-blocking; a no-op if the app already closed.
        self.post_message(InferenceUpdated(snapshot))

    def on_inference_updated(self, message: InferenceUpdated) -> None:
        self._apply_inference(message.snapshot)

    def _apply_inference(self, snapshot: InferenceSnapshot) -> None:
        try:
            grid = self.query_one(TileGrid)
        except Exception:
            return  # not mounted yet
        self._snapshot = snapshot
        if not snapshot.ok and not self._inference_seen:
            # No server yet: the hardware tiles still fill in from hwmon.
            self._request_refresh()
            return
        self._inference_seen = True
        now = time.monotonic()
        if snapshot.new_session:
            # A fresh session starts its own min/max instead of carrying the
            # previous one's numbers into the tiles.
            grid.start_session(now)
        grid.push_inference(snapshot, now)
        self._request_refresh()

    def _apply_inference_visibility(self) -> None:
        try:
            grid = self.query_one(TileGrid)
        except Exception:
            return
        grid.display = self.show_inference

    def action_toggle_inference(self) -> None:
        self.show_inference = not self.show_inference
        if self.show_inference and not self._inference_seen:
            # Discovery does network and /proc work; the poller runs it in a
            # worker, so only nudge it instead of probing from here.
            self.notify("Looking for an inference server...", timeout=3)
            self._schedule_inference()
        self._apply_inference_visibility()

    # ------------------------------------------------------------ timeframe

    def watch_timeframe_seconds(self, seconds: int) -> None:
        try:
            self.query_one(TimeframeBar).set_active(seconds)
        except Exception:
            pass  # widget not mounted yet
        self._save_last_timeframe(seconds)

    def action_timeframe_next(self) -> None:
        self._cycle_timeframe(1)

    def action_timeframe_prev(self) -> None:
        self._cycle_timeframe(-1)

    def _cycle_timeframe(self, direction: int) -> None:
        seconds_list = [s for _, s in TIMEFRAMES]
        idx = seconds_list.index(self.timeframe_seconds)
        idx = (idx + direction) % len(seconds_list)
        self.timeframe_seconds = seconds_list[idx]
        self._update_graph()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id and event.button.id.startswith("tf-"):
            self.timeframe_seconds = int(event.button.id.removeprefix("tf-"))
            self._update_graph()
        elif event.button.id and event.button.id.startswith("profile-"):
            self._select_profile_explicit(event.button.id.removeprefix("profile-"))
        elif event.button.id == "open-log":
            self._copy_log_dir()
        elif event.button.id == "probe-inc":
            self._adjust_probe_interval(PROBE_INTERVAL_STEP_MS)
        elif event.button.id == "probe-dec":
            self._adjust_probe_interval(-PROBE_INTERVAL_STEP_MS)

    def _copy_log_dir(self) -> None:
        """Copy the request-log folder to the clipboard (OSC 52, works over ssh)."""
        path = self.inference.log_path
        if path is None:
            self.notify("no log folder", severity="warning")
            return
        self.inference.save_log()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        folder = str(path.parent)
        self.copy_to_clipboard(folder)
        self.notify(f"copied: {folder}", title="Request logs")

    @staticmethod
    def _load_last_timeframe() -> int:
        try:
            seconds = int(STATE_FILE.read_text().strip())
            if seconds in [s for _, s in TIMEFRAMES]:
                return seconds
        except (OSError, ValueError):
            pass
        return TIMEFRAMES[1][1]

    @staticmethod
    def _save_last_timeframe(seconds: int) -> None:
        try:
            STATE_FILE.write_text(str(seconds))
        except OSError:
            pass

    # ------------------------------------------------------------ probe rate

    def watch_probe_interval_ms(self, ms: int) -> None:
        try:
            self.query_one(ProbeRateBar).set_value(ms)
        except Exception:
            pass  # widget not mounted yet
        if self._poll_timer is not None:
            self._restart_poll_timer()
        self._save_probe_interval(ms)

    def _adjust_probe_interval(self, delta_ms: int) -> None:
        new_ms = self.probe_interval_ms + delta_ms
        new_ms = max(PROBE_INTERVAL_MIN_MS, min(PROBE_INTERVAL_MAX_MS, new_ms))
        self.probe_interval_ms = new_ms

    @staticmethod
    def _load_probe_interval() -> int:
        try:
            ms = int(PROBE_STATE_FILE.read_text().strip())
            if PROBE_INTERVAL_MIN_MS <= ms <= PROBE_INTERVAL_MAX_MS:
                return ms
        except (OSError, ValueError):
            pass
        return PROBE_INTERVAL_DEFAULT_MS

    @staticmethod
    def _save_probe_interval(ms: int) -> None:
        try:
            PROBE_STATE_FILE.write_text(str(ms))
        except OSError:
            pass

    # ---------------------------------------------------------------- layout

    def watch_layout_name(self, name: str) -> None:
        try:
            screen = self.screen
        except Exception:
            return  # no screen yet: on_mount applies it
        for other, _ in LAYOUTS:
            screen.set_class(other == name, f"layout-{other}")

    def action_cycle_layout(self) -> None:
        names = [name for name, _ in LAYOUTS]
        index = names.index(self.layout_name) if self.layout_name in names else -1
        self.layout_name = names[(index + 1) % len(names)]
        try:
            LAYOUT_STATE_FILE.write_text(self.layout_name)
        except OSError:
            pass
        label = dict(LAYOUTS)[self.layout_name]
        self.notify(f"Layout {label}", timeout=2)

    @staticmethod
    def _load_layout() -> str:
        try:
            name = LAYOUT_STATE_FILE.read_text().strip()
        except OSError:
            return LAYOUTS[0][0]
        return name if name in dict(LAYOUTS) else LAYOUTS[0][0]

    # -------------------------------------------------------------- processes

    def action_gate(self) -> None:
        self.push_screen(GateModal())

    def action_toggle_processes(self) -> None:
        self.show_processes = not self.show_processes

    def watch_show_processes(self, visible: bool) -> None:
        try:
            self.query_one(ProcessPanel).display = visible
        except Exception:
            pass  # widget not mounted yet
        if visible:
            self._scan_processes()

    def _scan_processes(self) -> None:
        # One pass over /proc takes ~25ms here. That is short but it is still
        # the UI thread, so it runs in a worker and the result is handed
        # back through the event loop.
        if self._scanning_processes:
            return
        self._scanning_processes = True
        try:
            self.run_worker(
                self._scan_processes_worker, name="proc-scan", group="proc", thread=True
            )
        except Exception:
            self._scanning_processes = False

    def _scan_processes_worker(self) -> None:
        try:
            processes = self.gpu_process_monitor.scan(
                self.hwmon.pci_slot, self.hwmon.card_index
            )
        except Exception:
            processes = []
        try:
            gate_rows, gate_error = fetch_gate_rows()
        except Exception as exc:  # the panel must not die on a gate quirk
            gate_rows, gate_error = [], str(exc)
        self._scanning_processes = False
        self.post_message(GpuProcessesScanned(processes, gate_rows, gate_error))

    def on_gpu_processes_scanned(self, message: GpuProcessesScanned) -> None:
        self._apply_processes(message.processes)
        try:
            self.query_one(ProcessPanel).update_gate(message.gate_rows, message.gate_error)
        except Exception:
            pass  # widget not mounted / not visible yet

    def _apply_processes(self, processes: list) -> None:
        try:
            self.query_one(ProcessPanel).update_processes(processes)
        except Exception:
            pass  # widget not mounted / not visible yet

    # ------------------------------------------------------------- fan control

    def _current_pwm_enable(self) -> int | None:
        return self.samples[-1].pwm_enable if self.samples else None

    def _current_pct(self) -> float:
        if not self.samples:
            return 0.0
        return self.hwmon.pwm_to_pct(self.samples[-1].pwm or 0)

    @work
    async def action_set_auto(self) -> None:
        if self.fan_helper is not None:
            # Stopping the helper is what restores firmware auto.
            await self._stop_curve("Switched to firmware auto")
            return
        await self._set_pwm_enable(2, "Switched to firmware auto")

    @work
    async def action_set_manual(self) -> None:
        await self._leave_curve()
        await self._set_pwm_enable(1, "Switched to manual")

    async def _set_pwm_enable(self, mode: int, description: str) -> bool:
        if getattr(self.hwmon, "is_nvidia", False):
            if mode == 2:
                ok = await self._privileged_nvidia("auto", description)
                if ok:
                    self.hwmon._pwm_enable = 2
                return ok
            # On NVIDIA NVML, manual mode is entered by setting a fan %.
            pct = max(30.0, self._current_pct())
            ok = await self._privileged_nvidia("pct", f"{description} ({round(pct)}%)", pct=round(pct))
            if ok:
                self.hwmon._pwm_enable = 1
            return ok
        return await self._privileged_write(
            self.hwmon.pwm1_enable_path, str(mode), description
        )

    @work
    async def action_fan_increase(self) -> None:
        await self._adjust_fan(5)

    @work
    async def action_fan_decrease(self) -> None:
        await self._adjust_fan(-5)

    async def _adjust_fan(self, delta_pct: float) -> None:
        await self._leave_curve()
        if self._current_pwm_enable() != 1:
            if not await self._set_pwm_enable(1, "Switched to manual"):
                return
        new_pct = max(0.0, min(100.0, self._current_pct() + delta_pct))
        await self._set_fan_pct(new_pct)

    @work
    async def action_jump_pct(self, pct: int) -> None:
        await self._leave_curve()
        if self._current_pwm_enable() != 1:
            if not await self._set_pwm_enable(1, "Switched to manual"):
                return
        await self._set_fan_pct(float(pct))

    @work
    async def action_set_speed(self) -> None:
        pct = await self.push_screen_wait(SetSpeedModal())
        if pct is None:
            return
        await self._leave_curve()
        if self._current_pwm_enable() != 1:
            if not await self._set_pwm_enable(1, "Switched to manual"):
                return
        await self._set_fan_pct(float(pct))

    async def _set_fan_pct(self, pct: float) -> bool:
        if getattr(self.hwmon, "is_nvidia", False):
            ok = await self._privileged_nvidia("pct", f"Fan set to {round(pct)}%", pct=round(pct))
            if ok:
                self.hwmon._pwm_enable = 1
            return ok
        pwm_val = self.hwmon.pct_to_pwm(pct)
        return await self._privileged_write(
            self.hwmon.pwm1_path, str(pwm_val), f"Fan set to {round(pct)}%"
        )

    async def _privileged_nvidia(
        self, action: str, description: str, pct: int | None = None
    ) -> bool:
        if not await self._ensure_password():
            return False
        result = await sudo_nvidia_fan(
            self.hwmon.card_index, action, self.sudo_password, pct=pct
        )
        if not result.ok:
            if "password" in (result.message or "").lower():
                self.sudo_password = None
            self.notify(f"{description} failed: {result.message}", severity="error", timeout=6)
            return False
        self.notify(description, timeout=2)
        self._poll_once()
        return True

    async def _ensure_password(
        self,
        cancel_message: str = "Cancelled - sudo password needed to change fan settings.",
    ) -> bool:
        # Lazy sudo: this is the only prompt site, and callers are only
        # explicit fan actions (curve toggle, profile change, manual %,
        # firmware auto). Launching never calls it. A cached password
        # makes every later fan change prompt-free.
        if self.sudo_password is None:
            password = await self.push_screen_wait(PasswordModal())
            if password is None:
                self.notify(cancel_message, severity="warning", timeout=6)
                return False
            self.sudo_password = password
        return True

    async def _privileged_write(self, path: str, value: str, description: str) -> bool:
        if not await self._ensure_password():
            return False

        result = await sudo_write(path, value, self.sudo_password)
        if not result.ok:
            if "password" in (result.message or "").lower():
                self.sudo_password = None
            self.notify(f"{description} failed: {result.message}", severity="error", timeout=6)
            return False

        self.notify(description, timeout=2)
        self._poll_once()  # refresh immediately so the UI reflects the change
        return True

    # --------------------------------------------------------------- fan curve

    @work
    async def action_toggle_curve(self) -> None:
        if self.fan_helper is not None:
            await self._stop_curve("Fan curve off, back on firmware auto")
        else:
            await self._start_curve()

    def action_cycle_profile(self) -> None:
        self._select_profile_explicit(self.curve_config.next_profile())

    @work
    async def _select_profile_explicit(self, name: str) -> None:
        """User-initiated profile change: apply it, then prime the password.

        Selecting a profile is a cooling change, so the first one
        prompts once (via _ensure_password); later changes reuse the
        cached password. Internal reloads use _select_profile directly
        and never prompt. If the curve is already running the
        password is cached from its start, so this is a no-op there.
        """
        if name not in self.curve_config.profiles:
            return
        self._select_profile(name)
        await self._ensure_password()

    def _select_profile(self, name: str) -> None:
        if name not in self.curve_config.profiles:
            return
        self.curve_config.active = name
        save_config(self.curve_config)
        self.query_one(Meters).set_profile(name)
        if self.curve is not None:
            self.curve.set_profile(
                self.curve_config.profile, self.curve_config.emergency_margin_c
            )
            self.notify(f"Fan curve profile: {name}", timeout=2)
        else:
            self.notify(f"Fan curve profile: {name} (press c to run it)", timeout=3)

    def action_toggle_request_detail(self) -> None:
        tables = self.query(RequestTable)
        if tables:
            tables.first().toggle_detail()

    def action_reload_curve(self) -> None:
        config, error = load_config()
        if error:
            self.notify(f"Fan curve config not reloaded: {error}", severity="error", timeout=10)
            return
        self.curve_config = config
        self._select_profile(config.active)

    async def _start_curve(self) -> bool:
        if self.fan_helper is not None:
            return True
        if not await self._ensure_password():
            return False
        if getattr(self.hwmon, "is_nvidia", False):
            helper, result = await RootFanHelper.start_nvidia(
                self.hwmon.card_index, self.sudo_password
            )
            if helper is not None:
                self.hwmon._pwm_enable = 1
        else:
            helper, result = await RootFanHelper.start(
                self.hwmon.pwm1_enable_path, self.hwmon.pwm1_path, self.sudo_password
            )
        if helper is None:
            if "password" in (result.message or "").lower():
                self.sudo_password = None
            self.notify(f"Fan curve failed to start: {result.message}", severity="error", timeout=6)
            return False

        self.fan_helper = helper
        self.curve = FanCurveController(
            self.curve_config.profile,
            crit=self.hwmon.limits.temp_crit,
            emergency_margin_c=self.curve_config.emergency_margin_c,
            start_pct=self._current_pct(),
        )
        self._last_pwm_written = None
        self._curve_timer = self.set_interval(CURVE_INTERVAL_S, self._curve_tick)
        await self._curve_tick()
        self.notify(f"Fan curve on ({self.curve_config.active})", timeout=2)
        return True

    async def _stop_curve(self, message: str | None, severity: str = "information") -> None:
        helper, self.fan_helper = self.fan_helper, None
        self.curve = None
        if self._curve_timer is not None:
            self._curve_timer.stop()
            self._curve_timer = None
        if helper is not None:
            await helper.stop()
            if getattr(self.hwmon, "is_nvidia", False):
                self.hwmon._pwm_enable = 2
        if message:
            self.notify(message, severity=severity, timeout=4 if severity == "information" else 8)
        self._poll_once()

    async def _leave_curve(self) -> None:
        """Manual fan actions take over from the curve."""
        if self.fan_helper is not None:
            await self._stop_curve(None)

    async def _curve_tick(self) -> None:
        helper, curve = self.fan_helper, self.curve
        if helper is None or curve is None or self._curve_busy:
            return
        self._curve_busy = True
        try:
            if not helper.alive:
                await self._stop_curve(
                    "Fan curve helper exited. The fan is on firmware auto.", "error"
                )
                return
            try:
                # Off the event loop: read_sample may run nvidia-smi.
                sample = await asyncio.to_thread(self.hwmon.read_sample)
            except OSError:
                sample = None
            if sample is not None and sample.pwm_enable != 1:
                await self._stop_curve(
                    "Fan mode was changed outside GPU Control Panel. Fan curve stopped.", "warning"
                )
                return

            readings = {
                "edge": sample.edge_c if sample else None,
                "junction": sample.junction_c if sample else None,
                "mem": sample.mem_c if sample else None,
            }
            pct = curve.step(time.monotonic(), readings)
            pwm = self.hwmon.pct_to_pwm(pct)
            drifted = (
                sample is not None
                and sample.pwm is not None
                and abs(sample.pwm - pwm) > PWM_DRIFT_TOLERANCE
            )
            if pwm != self._last_pwm_written or drifted:
                if await helper.write_pwm(pwm):
                    self._last_pwm_written = pwm
        finally:
            self._curve_busy = False

    async def action_quit(self) -> None:
        if self.fan_helper is not None:
            await self._stop_curve(None)
        self.inference.save_log()
        self.exit()


def main(debug: bool = False) -> None:
    try:
        hwmon = HwmonSource.discover()
    except HwmonNotFoundError as exc:
        HwmonMissingApp(str(exc)).run()
        return

    GpuCtlApp(hwmon, debug=debug).run()


if __name__ == "__main__":
    import sys

    main(debug="--debug" in sys.argv)

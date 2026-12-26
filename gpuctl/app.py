"""GPU Control Panel main application.

A Textual TUI for monitoring and controlling GPU fan, telemetry, requests,
and optional inference providers. The implementation is split into shared
 definitions, monitoring, controls, and curve mixins; this module keeps the
original public imports and launcher compatibility.

Run via ./run.sh from the project root (sets up/uses the local .venv), or
manually:

    .venv/bin/python main.py
"""

from __future__ import annotations

from .app_common import *
from .app_common import _config, _graph_range, _graph_span, _short_duration, _time_ticks
from .app_controls import ControlsMixin
from .app_curves import CurvesMixin
from .app_monitor import MonitorMixin


class GpuCtlApp(MonitorMixin, ControlsMixin, CurvesMixin, App):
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
        Binding("r", "toggle_request_detail", "Request view"),
        Binding("a", "set_auto", "Firmware auto"),
        Binding("m", "set_manual", "Manual"),
        Binding("plus", "fan_increase", "Fan +5%"),
        Binding("equals_sign", "fan_increase", "Fan +5%", show=False),
        Binding("minus", "fan_decrease", "Fan -5%"),
        Binding("underscore", "fan_decrease", "Fan -5%", show=False),
        Binding("s", "set_speed", "Set %"),
        Binding("w", "set_power_cap", "Power cap"),
        Binding("W", "reset_power_cap", "Stock cap"),
        Binding("left_square_bracket", "timeframe_prev", "Timeframe -"),
        Binding("right_square_bracket", "timeframe_next", "Timeframe +"),
        Binding("v", "toggle_processes", "Processes"),
        Binding("i", "toggle_inference", "Tiles"),
        Binding("t", "cycle_layout", "Layout"),
        Binding("g", "gate", "Gate lock"),
        Binding("question_mark", "help", "Help"),
        Binding("h", "help", "Help", show=False),
        Binding("f1", "help", "Help", show=False),
        Binding("space", "toggle_freeze", "Freeze"),
        Binding("x", "cycle_chart", "Chart"),
        Binding("e", "edit_curve", "Edit curve"),
        Binding("slash", "filter_requests", "Filter requests"),
        Binding("enter", "request_detail", "Request detail"),
        Binding("o", "request_or_process_sort", "Copy log / sort processes"),
        Binding("ctrl+o", "copy_log", "Copy request log", show=False),
        Binding("M", "cycle_chart", "Chart"),
        Binding("u", "process_tree", "Process tree"),
        Binding("k", "kill_process", "Kill process"),
        Binding("K", "kill_process_double", "Double-confirm terminate", show=False),
        Binding("ctrl+k", "kill_process_force", "Force kill process"),
        Binding("T", "cycle_theme", "Theme"),
        Binding("G", "cycle_glyphs", "Glyphs"),
        Binding("tab", "cycle_gpu", "Next GPU"),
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

    def __init__(
        self,
        hwmon: HwmonSource,
        debug: bool = False,
        *,
        inference_provider=None,
        metrics_port: int | None = None,
        history=None,
    ) -> None:
        super().__init__()
        register_dashboard_themes(self)
        self.hwmon = hwmon
        if getattr(hwmon, "gpu_name", ""):
            self.sub_title = hwmon.gpu_name
        self.debug_mode = debug
        self.samples: deque[Sample] = deque(maxlen=MAX_SAMPLES)
        self._compact_rows: list[dict] = []
        self._emergency_events: deque[tuple[float, str, str]] = deque(maxlen=1000)
        self._graph_fingerprint: tuple | None = None
        self._graph_times: dict[str, list[float]] = {}
        self._graph_points: dict[str, list[tuple[float, float]]] = {}
        self._graph_series: list[Series] = []
        self._graph_values: list[float] = []
        self._graph_starts: dict[str, int] | None = None
        self._graph_mode = "temps"
        self.chart_mode = "temps"
        self._inference_history: deque[tuple[float, float | None, float | None]] = deque(
            maxlen=MAX_SAMPLES
        )
        self.sudo_password: str | None = None
        self._poll_timer = None
        self._gpu_poll_busy = False
        self._host_poll_busy = False
        self._refresh_pending = False
        self._refresh_graph_pending = False
        self.timeframe_seconds = self._load_last_timeframe()
        self.probe_interval_ms = self._load_probe_interval()
        self.gpu_process_monitor = GpuProcessMonitor()
        self._scanning_processes = False
        self._frozen = False
        self._gpu_devices: list = []
        self.inference = inference_provider or LlamaMonitor()
        self.history = history
        self.metrics_port = metrics_port
        self.exporter = None
        self._metrics_server = None
        self.control_client = None
        self._daemon_curve = False
        self._curve_edit_previous_profile = None
        if metrics_port is not None:
            from .prometheus import PrometheusExporter
            self.exporter = PrometheusExporter()
        if _config.SOCKET_FILE.exists():
            from .rpc import ControlClient
            self.control_client = ControlClient()
        self._inference_busy = False
        self._inference_seen = False
        self._inference_timer = None
        self.curve_config, self._curve_config_error = load_config()
        raw_theme = self.curve_config.theme
        raw_layout = self.curve_config.layout
        original_theme = raw_theme
        original_layout = raw_layout
        if original_theme == "dark":
            original_theme = "obsidian"
        if original_theme not in THEME_CYCLE:
            original_theme = "obsidian"
        if original_layout not in dict(LAYOUTS):
            original_layout = LAYOUTS[0][0]
        self.curve_config.theme = original_theme
        self.curve_config.layout = original_layout
        self.theme = original_theme
        self.layout_name = original_layout
        if raw_theme != self.curve_config.theme or raw_layout != self.curve_config.layout:
            save_config(self.curve_config)
        self.fan_helper: RootFanHelper | None = None
        self.curve: FanCurveController | None = None
        self._curve_timer = None
        self._curve_busy = False
        self._last_pwm_written: int | None = None
        self.host = HostSource()
        self.host_samples: deque[HostSample] = deque(maxlen=HOST_HISTORY)
        self._host_timer = None
        self._psi_full_since: float | None = None
        self._psi_alert_sent = False
        self._snapshot = InferenceSnapshot()
        self._ui_widgets: dict = {}

    # ------------------------------------------------------------------ UI

    def compose(self) -> ComposeResult:
        yield CommandRibbon(id="command-ribbon")
        yield HeroBand(id="hero-band")
        yield StatusStrip(id="status-strip")
        yield TileGrid(id="tiles")
        with Horizontal(id="body"):
            yield ChartPanel(id="chart-panel")
            yield RequestTable(id="requests")
        with Horizontal(id="bottom-dock"):
            yield HostPanel(id="host-panel")
            yield ControlDock(id="control-dock")
            yield CurvePreview(id="curve-preview")
        yield ProcessPanel(id="process-panel")
        yield HintFooter(id="hint-footer")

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
        size = (event.size.width, event.size.height)
        if self.is_mounted and getattr(self, "_last_resize", None) != size:
            self._last_resize = size
            self._request_refresh(update_graph=True)

    def on_mount(self) -> None:
        self.watch_layout_name(self.layout_name)
        chart_panel = self.query_one(ChartPanel)
        chart_panel.set_active_metric(self.chart_mode)
        chart_panel.set_timeframe(self.timeframe_seconds)
        chart_panel.set_probe(self.probe_interval_ms)
        self.query_one(CommandRibbon).set_layout(self.layout_name)
        self.query_one(ProcessPanel).display = self.show_processes
        self.query_one(Meters).set_profile(self.curve_config.active)
        self.query_one(TileGrid).display = (
            self.show_inference and self.layout_name not in ("focus", "quad")
        )
        if self._curve_config_error:
            self.notify(
                f"Fan curve config not loaded, using defaults: {self._curve_config_error}",
                severity="error",
                timeout=10,
            )
        # Lazy sudo: launching never prompts for a password, even when a
        # fan-curve config exists. The fan stays on firmware auto until
        # the user explicitly toggles the curve or changes a fan option;
        # _ensure_password prompts only for an explicit privileged action.
        if self.debug_mode:
            self.notify(f"hwmon: {self.hwmon.hwmon_dir}", timeout=5)
        if self.metrics_port is not None and self._metrics_server is None:
            from .prometheus import start_metrics_server
            self._metrics_server, _ = start_metrics_server(self.metrics_port, self.exporter)
        self._poll_once()
        self._poll_host()
        self._schedule_inference()
        self._restart_poll_timer()


    async def _privileged_write(self, path: str, value: str, description: str) -> bool:
        password = await self._ensure_password()
        if password is None:
            return False
        result = await sudo_write(path, value, password)
        if not result.ok:
            if "password" in (result.message or "").lower():
                self.sudo_password = None
            self.notify(f"{description} failed: {result.message}", severity="error", timeout=6)
            return False

        self.notify(description, timeout=2)
        self._poll_once()  # refresh immediately so the UI reflects the change
        return True


def main(
    debug: bool = False,
    gpu: str | None = None,
    *,
    metrics_port: int | None = None,
    inference_provider: str = "auto",
    inference_url: str | None = None,
) -> None:
    from .backends import discover_all, select_default
    from .backends.null import NullBackend
    from .history import MetricStore
    from .inference import create_provider

    devices = discover_all()
    provider = create_provider(inference_provider, inference_url)
    history = MetricStore()

    def build_app(backend):
        # Keep the original constructor call for the default path. Besides
        # preserving compatibility with embedders, this avoids making the
        # optional services mandatory for the standalone launcher.
        if metrics_port is None and inference_provider == "auto" and inference_url is None:
            app = GpuCtlApp(backend, debug=debug)
            app.inference = provider
            app.history = history
            return app
        return GpuCtlApp(
            backend, debug=debug, inference_provider=provider,
            metrics_port=metrics_port, history=history,
        )

    try:
        if not devices:
            if gpu is not None:
                raise SystemExit(f"--gpu {gpu!r} matches no discovered GPU")
            # Monitor-only: host tiles, inference and requests still work.
            build_app(NullBackend()).run()
            return
        device = select_default(devices, gpu)
        if device is None:
            raise SystemExit(f"--gpu {gpu!r} matches no discovered GPU")
        app = build_app(device.backend)
        app._gpu_devices = devices
        app.run()
    finally:
        close_history = getattr(history, "close", None)
        if close_history is not None:
            close_history()


if __name__ == "__main__":
    import sys

    argv = sys.argv[1:]
    gpu = None
    if "--gpu" in argv:
        i = argv.index("--gpu")
        if i + 1 >= len(argv):
            raise SystemExit("--gpu requires an index or PCI-slot substring")
        gpu = argv[i + 1]
        del argv[i : i + 2]
    main(debug="--debug" in argv, gpu=gpu)

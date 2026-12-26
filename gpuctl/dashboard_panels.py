"""System meters, inference status, and the focus-layout control surfaces."""

from __future__ import annotations

import time

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Grid, Horizontal, Vertical
from textual.widgets import Button, Digits, Sparkline, Static

from .dashboard_common import (
    GIB,
    THEME_CYCLE,
    _bar,
    _fmt_gb,
    _share_pct,
    _short_model,
    signal_palette,
    widget_palette,
)
from .fancurve import PROFILE_ORDER
from .graphs import ChartView, Series
from .host import HostSample
from .hwmon import Sample
from .llama import InferenceSnapshot, format_tokens


class Meters(Vertical):
    """The bars plus the fan control: context, fan, profiles. RAM and swap live in HostPanel."""

    DEFAULT_CSS = """
    Meters {
        height: 5;
        border: round $primary;
        padding: 0 1;
        margin-bottom: 1;
    }
    Meters > Static {
        height: 1;
        width: 100%;
    }
    Meters #fan-profiles {
        height: 1;
        width: 100%;
        margin-top: 0;
    }
    Meters #fan-profiles Button {
        width: 1fr;
        min-width: 0;
        height: 1;
        margin: 0 1 0 0;
        border: none;
        padding: 0 1;
        background: $panel;
    }
    Meters #fan-profiles Button.profile-selected {
        background: $success;
        text-style: bold;
    }
    """

    MODE_LABELS = {0: "FULL SPEED", 1: "MANUAL", 2: "AUTO (firmware)"}
    MODE_STYLES = {0: "bold red", 1: "bold yellow", 2: "cyan"}

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.border_title = "System"
        self._widgets_cache = None

    def compose(self) -> ComposeResult:
        yield Static(id="meter-context", markup=False, classes="layout-classic-only")
        yield Static(id="meter-fan", markup=False)
        yield Static(id="fan-mode", markup=False)
        with Horizontal(id="fan-profiles"):
            for name in PROFILE_ORDER:
                button = Button(name, id=f"profile-{name}", compact=True)
                # Keyboard access is via the `p` binding (same reason as the
                # timeframe buttons: no focus ring that looks like a choice).
                button.can_focus = False
                yield button

    def set_profile(self, active: str) -> None:
        for name in PROFILE_ORDER:
            self.query_one(f"#profile-{name}", Button).set_class(
                name == active, "profile-selected"
            )

    def _row(
        self,
        label: str,
        pct: float | None,
        detail: str,
        *,
        style: str = "green",
    ) -> Text:
        palette = widget_palette(self)
        style = {
            "green": palette["sig_speed"],
            "red": palette["border_crit"],
            "cyan": palette["sig_fan"],
            "bold green": "bold " + palette["sig_speed"],
            "bold red": "bold " + palette["border_crit"],
        }.get(style, style)
        row = Text()
        row.append(f"{label:<8}", style=palette["text_dim"])
        row.append(" ")
        row += _bar(pct, style=style)
        row.append(" ")
        row.append(f"{pct:3.0f}%" if pct is not None else " --", style="bold " + palette["text_primary"])
        row.append("  ")
        row.append(detail, style=palette["text_dim"])
        return row

    def _widget_handles(self) -> tuple[Static, Static, Static]:
        if self._widgets_cache is None:
            self._widgets_cache = (
                self.query_one("#meter-context", Static),
                self.query_one("#meter-fan", Static),
                self.query_one("#fan-mode", Static),
            )
        return self._widgets_cache

    def update_meters(
        self,
        sample: Sample,
        host: HostSample,
        snapshot: InferenceSnapshot,
        pct: float = 0.0,
        *,
        curve_target: float | None = None,
        curve_emergency: bool = False,
    ) -> None:
        context_pct = (
            snapshot.ctx_used / snapshot.ctx_total * 100
            if snapshot.ctx_total
            else None
        )
        context_detail = (
            f"{format_tokens(snapshot.ctx_used)}/{format_tokens(snapshot.ctx_total)}"
            if snapshot.ctx_total
            else "no server"
        )
        context_widget, fan_widget, mode_widget = self._widget_handles()
        context_widget.update(
            self._row(
                "CONTEXT",
                context_pct,
                context_detail,
                style="green" if (context_pct or 0) < 90 else "red",
            )
        )

        rpm = f"{sample.fan_rpm} RPM" if sample.fan_rpm is not None else "no tach"
        fan_widget.update(self._row("FAN", pct, rpm, style="cyan"))
        mode_widget.update(
            self._mode_line(sample, pct, curve_target, curve_emergency)
        )

    def _mode_line(
        self,
        sample: Sample,
        pct: float,
        curve_target: float | None,
        curve_emergency: bool,
    ) -> Text:
        mode = sample.pwm_enable
        if curve_target is not None and mode == 1:
            label, style = "CURVE", "bold green"
        else:
            label = self.MODE_LABELS.get(mode, f"unknown ({mode})")
            style = self.MODE_STYLES.get(mode, "white")
        palette = widget_palette(self)
        style = {
            "bold red": "bold " + palette["border_crit"],
            "bold yellow": "bold " + palette["border_warn"],
            "cyan": palette["sig_fan"],
            "bold green": "bold " + palette["sig_speed"],
            "white": palette["text_primary"],
        }.get(style, style)
        line = Text()
        line.append("MODE ", style=palette["text_dim"])
        line.append(label, style=style)
        line.append("  ")
        line.append(f"{pct:.0f}%", style="bold " + palette["text_primary"])
        if curve_target is not None:
            line.append(" ")
            line.append(f"to {curve_target:.0f}%", style=palette["text_dim"])
            if curve_emergency:
                line.append(" ")
                line.append("HOT", style="bold " + palette["border_crit"])
        line.append("  ")
        line.append("p = profile", style=palette["text_dim"])
        return line


class StatusStrip(Static):
    """One line over the tiles: what the model is doing, and from where."""

    DEFAULT_CSS = """
    StatusStrip {
        height: 1;
        width: 100%;
        padding: 0 2;
    }
    """

    STATE_STYLES = {
        "generate": ("spring_green2", "generating"),
        "prefill": ("#5fafff", "reading prompt"),
        "idle": ("grey62", "idle"),
        "offline": ("indian_red", "offline"),
    }

    def update_status(
        self,
        snapshot: InferenceSnapshot,
        host: HostSample | None = None,
        frozen: bool = False,
    ) -> None:
        color, label = self.STATE_STYLES.get(snapshot.state, ("white", snapshot.state))
        palette = widget_palette(self)
        color = {
            "spring_green2": palette["sig_speed"],
            "#5fafff": palette["sig_edge"],
            "grey62": palette["text_dim"],
            "indian_red": palette["border_crit"],
            "white": palette["text_primary"],
        }.get(color, color)
        line = Text()
        line.append("● ", style=color)
        line.append(label, style=color)
        if snapshot.model:
            line.append("   ", style=palette["text_dim"])
            line.append(_short_model(snapshot.model), style="bold " + palette["text_primary"])
        if snapshot.ctx_total:
            line.append("   ", style=palette["text_dim"])
            line.append(
                f"{format_tokens(snapshot.ctx_used)}/{format_tokens(snapshot.ctx_total)} ctx",
                style=palette["text_dim"],
            )
        if snapshot.requests:
            line.append("   ", style=palette["text_dim"])
            line.append(f"{snapshot.requests} req", style=palette["text_dim"])
        moe_parts = []
        if snapshot.moe_hit_rate is not None:
            moe_parts.append(f"hit {_share_pct(snapshot.moe_hit_rate):.0f}%")
        if snapshot.pcie_share is not None:
            moe_parts.append(f"PCIe {_share_pct(snapshot.pcie_share):.0f}%")
        if snapshot.ram_blobs is not None:
            moe_parts.append(f"RAM blobs {snapshot.ram_blobs}")
        if snapshot.file_blobs is not None:
            moe_parts.append(f"file blobs {snapshot.file_blobs}")
        if snapshot.file_mb is not None:
            moe_parts.append(f"file {snapshot.file_mb:g} MB")
        if snapshot.nvme_read_mbps is not None:
            moe_parts.append(f"NVMe {snapshot.nvme_read_mbps:g} MB/s")
        if snapshot.mb_per_token is not None:
            moe_parts.append(f"{snapshot.mb_per_token:g} MB/token")
        if moe_parts:
            line.append("   ")
            line.append("MOE ", style=palette["text_dim"])
            line.append(" · ".join(moe_parts), style=palette["sig_fan"])
        if snapshot.origin:
            line.append("   ", style=palette["text_dim"])
            line.append(snapshot.origin, style=palette["text_dim"])
        if frozen:
            line.append("   ")
            line.append("❄ ", style="bold")
            line.append("FROZEN", style="bold")
        if not snapshot.ok and snapshot.error:
            line.append("   ", style=palette["text_dim"])
            line.append(snapshot.error, style=palette["border_crit"])
        if host is not None and host.ram_total:
            line.append("   ", style=palette["text_dim"])
            cpu = f"{host.cpu_pct:.0f}% · " if host.cpu_pct is not None else ""
            line.append(
                f"host {cpu}"
                f"{_fmt_gb((host.ram_used or 0) / GIB)}/{_fmt_gb(host.ram_total / GIB)} GB",
                style=palette["text_dim"],
            )
        self.update(line)


class CommandRibbon(Horizontal):
    """Compact state, GPU, layout, clock, and help controls."""

    DEFAULT_CSS = """
    CommandRibbon {
        height: 1;
        width: 100%;
        padding: 0 1;
        background: $panel;
    }
    CommandRibbon #ribbon-top {
        width: 1fr;
        height: 1;
    }
    CommandRibbon #ribbon-layouts {
        width: auto;
        height: 1;
    }
    CommandRibbon #ribbon-state {
        width: 1fr;
        height: 1;
    }
    CommandRibbon #ribbon-clock {
        width: auto;
        height: 1;
        padding: 0 1;
        color: $text-muted;
    }
    CommandRibbon Button {
        height: 1;
        width: auto;
        min-width: 0;
        margin: 0;
        padding: 0 1;
        border: none;
        background: $panel;
    }
    CommandRibbon Button.layout-selected {
        background: $panel;
        color: $accent;
        text-style: bold;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.can_focus = False

    def compose(self) -> ComposeResult:
        with Horizontal(id="ribbon-top"):
            yield Static("", id="ribbon-state", markup=False)
            yield Button("GPU", id="gpu-select", compact=True)
            yield Static("", id="ribbon-clock", markup=False)
            yield Button("? Help", id="help", compact=True)
        with Horizontal(id="ribbon-layouts"):
            for name, label in (("focus", "1 Focus"), ("classic", "2 Classic"),
                                ("compact", "3 Compact"), ("thermal", "4 Thermal"),
                                ("quad", "5 Quad")):
                button = Button(label, id=f"layout-{name}", classes="ribbon-layout", compact=True)
                button.can_focus = False
                yield button

    def set_layout(self, layout_name: str) -> None:
        for name, _label in (
            ("focus", "1 Focus"), ("classic", "2 Classic"),
            ("compact", "3 Compact"), ("thermal", "4 Thermal"),
            ("quad", "5 Quad"),
        ):
            self.query_one(f"#layout-{name}", Button).set_class(
                name == layout_name, "layout-selected"
            )

    def update_ribbon(
        self,
        snapshot: InferenceSnapshot,
        host: HostSample | None,
        *,
        frozen: bool = False,
        gpu_name: str = "GPU0",
        layout_name: str = "focus",
        psi_full: float = 0.0,
        emergency: bool = False,
    ) -> None:
        palette = widget_palette(self)
        state = "generating" if snapshot.state == "generate" else snapshot.state
        line = Text(no_wrap=True, overflow="ellipsis")
        line.append("● ", style=palette["sig_speed"] if snapshot.ok else palette["border_crit"])
        line.append(state, style="bold")
        if snapshot.model:
            line.append(f"  {_short_model(snapshot.model)}", style=palette["text_muted"])
        if frozen:
            line.append("  ❚❚ FROZEN", style=palette["border_warn"])
        if psi_full > 0.20:
            line.append(f"  ▲ PSI {psi_full:.0%} full", style=palette["border_crit"])
        elif psi_full > 0.05:
            line.append(f"  ▲ PSI {psi_full:.0%} full", style=palette["border_warn"])
        if emergency:
            line.append("  HOT fan override", style=palette["border_crit"])
        if host is not None and host.cpu_pct is not None:
            line.append(f"  CPU {host.cpu_pct:.0f}%", style=palette["text_dim"])
        self.query_one("#ribbon-state", Static).update(line)
        self.query_one("#gpu-select", Button).label = gpu_name
        self.query_one("#ribbon-clock", Static).update(time.strftime("%H:%M:%S"))
        self.set_layout(layout_name)
        self.set_class(psi_full > 0.20 or emergency, "alert-crit")
        self.set_class(0.05 < psi_full <= 0.20 and not emergency, "alert-warn")


class ChartPanel(Vertical):
    """Chart with all metric, timeframe, and probe controls in its header."""

    DEFAULT_CSS = """
    ChartPanel {
        height: 1fr;
        width: 1fr;
        border: round $border-blurred;
        padding: 0;
    }
    ChartPanel #chart-header {
        height: 2;
        width: 100%;
        padding: 0 1;
        background: $panel;
    }
    ChartPanel #metric-controls,
    ChartPanel #time-controls {
        height: 1;
        width: 100%;
    }
    ChartPanel #chart-header Button {
        height: 1;
        min-width: 0;
        margin: 0;
        padding: 0 1;
        border: none;
        background: $panel;
    }
    ChartPanel #chart-header Button.chart-selected,
    ChartPanel #chart-header Button.tf-selected {
        background: $panel;
        color: $accent;
        text-style: bold;
    }
    ChartPanel #chart-range,
    ChartPanel #probe-label {
        width: auto;
        padding: 0 1;
        color: $text-muted;
    }
    ChartPanel #graph {
        height: 1fr;
        width: 100%;
    }
    ChartPanel #chart-legend {
        height: 1;
        width: 100%;
        padding: 0 1;
        color: $text-muted;
    }
    ChartPanel #quad-grid {
        display: none;
        grid-size: 2 2;
        grid-gutter: 0 1;
        height: 1fr;
        width: 100%;
    }
    ChartPanel .quad-cell {
        height: 1fr;
        width: 1fr;
        border: round $border-blurred;
        padding: 0;
    }
    ChartPanel .quad-title {
        height: 1;
        width: 100%;
        padding: 0 1;
        background: $panel;
        color: $text-muted;
    }
    ChartPanel .quad-cell ChartView {
        height: 1fr;
        width: 100%;
    }
    """

    METRICS = (
        ("temps", "Temps", "metric-temps"),
        ("power", "Power", "metric-power"),
        ("vram", "VRAM", "metric-vram"),
        ("inference", "Speed", "metric-speed"),
    )

    def compose(self) -> ComposeResult:
        with Vertical(id="chart-header"):
            with Horizontal(id="metric-controls"):
                for _mode, label, button_id in self.METRICS:
                    button = Button(label, id=button_id, compact=True)
                    button.can_focus = False
                    yield button
            with Horizontal(id="time-controls"):
                yield Static("", id="chart-range", markup=False)
                for label, seconds in (("1m", 60), ("5m", 300), ("15m", 900), ("1h", 3600)):
                    button = Button(label, id=f"tf-{seconds}", compact=True)
                    button.can_focus = False
                    yield button
                yield Button("−", id="probe-dec", compact=True)
                yield Static("2000ms", id="probe-label", markup=False)
                yield Button("+", id="probe-inc", compact=True)
        yield ChartView(id="graph")
        yield Static("", id="chart-legend", markup=False)
        with Grid(id="quad-grid"):
            for mode, label, _button_id in self.METRICS:
                with Vertical(id=f"quad-{mode}", classes="quad-cell"):
                    yield Static(label, id=f"quad-title-{mode}", classes="quad-title", markup=False)
                    yield ChartView(id=f"graph-{mode}")

    def set_active_metric(self, mode: str) -> None:
        active = "temps" if mode == "temps_fan" else mode
        for name, _label, button_id in self.METRICS:
            self.query_one(f"#{button_id}", Button).set_class(
                name == active, "chart-selected"
            )

    def set_timeframe(self, seconds: int) -> None:
        for value in (60, 300, 900, 3600):
            self.query_one(f"#tf-{value}", Button).set_class(
                value == seconds, "tf-selected"
            )

    def set_probe(self, milliseconds: int) -> None:
        self.query_one("#probe-label", Static).update(f"{milliseconds}ms")

    def set_summary(self, text: Text | str) -> None:
        self.query_one("#chart-range", Static).update(text)

    def set_legend(self, text: Text | str) -> None:
        self.query_one("#chart-legend", Static).update(text)

    def set_quad_summary(self, mode: str, text: Text | str) -> None:
        self.query_one(f"#quad-title-{mode}", Static).update(text)


class ControlDock(Meters):
    """Flat fan/profile dock; Meters remains a compatible base class."""

    DEFAULT_CSS = """
    ControlDock {
        height: 4;
        width: 1fr;
        border: round $border-blurred;
        padding: 0 1;
        margin-bottom: 0;
        background: $panel;
    }
    ControlDock > Static {
        height: 1;
        width: 100%;
    }
    ControlDock #fan-profiles {
        height: 1;
        width: 100%;
        margin-top: 0;
    }
    ControlDock #fan-profiles Button {
        width: 1fr;
        min-width: 0;
        height: 1;
        margin: 0;
        padding: 0;
        border: none;
        background: $panel;
        text-overflow: ellipsis;
    }
    ControlDock #fan-profiles Button.profile-selected {
        background: $panel;
        color: $accent;
        text-style: bold;
    }
    ControlDock #fan-mode {
        height: 1;
        width: 100%;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.border_title = "Fan & Power Control"
        self.border_subtitle = "c curve · e edit · w cap · a auto"

    def compose(self) -> ComposeResult:
        yield Static("", id="fan-mode", markup=False)
        with Horizontal(id="fan-profiles"):
            for name in PROFILE_ORDER:
                button = Button(name, id=f"profile-{name}", compact=True)
                button.can_focus = False
                yield button

    def update_meters(
        self,
        sample: Sample,
        host: HostSample,
        snapshot: InferenceSnapshot,
        pct: float = 0.0,
        *,
        curve_target: float | None = None,
        curve_emergency: bool = False,
    ) -> None:
        palette = widget_palette(self)
        try:
            cap = self.app.hwmon.limits().power_cap
        except (AttributeError, OSError):
            cap = None
        mode = self._mode_line(sample, pct, curve_target, curve_emergency)
        dock_w = self.content_size.width or 60
        cap_str = f"CAP {cap:.0f} W" if cap is not None else "CAP --"
        if dock_w < mode.cell_len + len(cap_str) + 2:
            # Drop the "  p = profile" hint before clipping the power cap.
            plain = mode.plain
            idx = plain.find("  p = profile")
            if idx != -1:
                mode.truncate(idx)
        mode.append("  ", style=palette["text_dim"])
        mode.append(cap_str, style=palette["text_muted"])
        mode.no_wrap = True
        mode.overflow = "crop"
        self.query_one("#fan-mode", Static).update(mode)
        self.set_class(curve_emergency, "alert-crit")
        self.set_class(False, "alert-warn")


class HintFooter(Static):
    """One-line keyboard legend replacing Textual's large default Footer."""

    DEFAULT_CSS = """
    HintFooter {
        height: 1;
        width: 100%;
        padding: 0 1;
        color: $text-secondary;
        background: $panel;
    }
    """

    WIDE_TEXT = (
        "T theme · t layout · i tiles · M metric · 1–4 fan · "
        "h help · o log · v processes · ? filters"
    )
    NARROW_TEXT = (
        "T theme · t layout · M chart · 1–4 fan · h help · o log · v procs · ? filter"
    )
    TINY_TEXT = "T theme · t layout · M chart · h help · v procs · q quit"

    def __init__(self, **kwargs) -> None:
        super().__init__(self.WIDE_TEXT, **kwargs)

    @classmethod
    def _text_for_width(cls, width: int) -> str:
        if width >= len(cls.WIDE_TEXT):
            return cls.WIDE_TEXT
        if width >= len(cls.NARROW_TEXT):
            return cls.NARROW_TEXT
        return cls.TINY_TEXT

    def _sync_width(self) -> None:
        width = self.content_size.width or self.size.width or 120
        self.update(Text(self._text_for_width(width), no_wrap=True, overflow="crop"))

    def on_mount(self) -> None:
        self._sync_width()

    def on_resize(self) -> None:
        self._sync_width()

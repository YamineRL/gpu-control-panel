"""Live GPU/inference tiles and the tile grid."""

from __future__ import annotations

import math
from collections.abc import Sequence

from rich.cells import cell_len
from rich.color import Color as RichColor
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Grid, Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Digits, Static

from .dashboard_common import *
from .dashboard_common import (
    _bar,
    _clamp,
    _fmt_gb,
    _fmt_rate,
    _pick,
    _pick_host,
    _series,
    _share_pct,
    _short_model,
    _temp_style,
    _window_range,
)
from .graphs import ChartView, EventMarker, Series, Sparkline, Threshold
from .host import HostSample
from .hwmon import GpuLimits, PcieLink, Sample
from .llama import InferenceSnapshot, format_rate, format_tokens


class Tile(Vertical):
    """Value, context line, sparkline, session min/max."""

    DEFAULT_CSS = """
    Tile {
        width: 1fr;
        min-width: 0;
        height: 8;
        border: round $primary;
        padding: 0 1;
        margin: 0 1 0 0;
    }
    Tile .tile-value {
        height: 1;
        width: 100%;
        text-overflow: ellipsis;
    }
    Tile .tile-sub {
        height: 1;
        width: 100%;
        color: $text-muted;
        text-overflow: ellipsis;
    }
    Tile Sparkline {
        height: 3;
        width: 100%;
    }
    Tile.with-bar Sparkline {
        height: 2;
    }
    Tile .tile-bar {
        height: 1;
        width: 100%;
    }
    Tile .tile-range {
        height: 1;
        width: 100%;
        color: $text-muted;
        text-overflow: ellipsis;
    }
    """

    def __init__(self, title: str, bar: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.border_title = title
        self._bar = bar
        if bar:
            # One sparkline row becomes a bar line; the tile keeps its height.
            self.add_class("with-bar")
        self._low: float | None = None
        self._high: float | None = None
        self._value = self._sub = self._spark = self._range = self._bar_widget = None
        self._range_text: str | None = None

    def compose(self) -> ComposeResult:
        yield Static("--", classes="tile-value", markup=False)
        yield Static("", classes="tile-sub", markup=False)
        yield Sparkline()
        if self._bar:
            yield Static("", classes="tile-bar", markup=False)
        yield Static("", classes="tile-range", markup=False)

    def _widgets(self) -> tuple[Static, Static, Sparkline, Static, Static | None]:
        if self._value is None:
            self._value = self.query_one(".tile-value", Static)
            self._sub = self.query_one(".tile-sub", Static)
            self._spark = self.query_one(Sparkline)
            self._range = self.query_one(".tile-range", Static)
            self._bar_widget = (
                self.query_one(".tile-bar", Static) if self._bar else None
            )
        return self._value, self._sub, self._spark, self._range, self._bar_widget

    def line_width(self) -> int:
        return max(self.content_region.width, 10)

    def reset_extremes(self) -> None:
        self._low = None
        self._high = None

    @property
    def extremes(self) -> tuple[float | None, float | None]:
        return self._low, self._high

    def update_tile(
        self,
        *,
        value: Text | str,
        sub: Text | str = "",
        series: Sequence[Series] = (),
        y_range: tuple[float, float] | None = None,
        now: float,
        extremes: Sequence[float | None] = (),
        range_unit: str = "",
        range_digits: int = 1,
        span: float = SPARK_SPAN,
        bar: Text | None = None,
    ) -> None:
        if isinstance(value, str):
            value = Text(value, style="bold")
        value_widget, sub_widget, spark, range_widget, bar_widget = self._widgets()
        value_widget.update(value)
        sub_widget.update(sub if isinstance(sub, Text) else Text(sub))
        spark.set_series(series, now, span, y_range)
        if bar_widget is not None and bar is not None:
            bar_widget.update(bar)

        for item in extremes:
            if item is None or not math.isfinite(item):
                continue
            self._low = item if self._low is None else min(self._low, item)
            self._high = item if self._high is None else max(self._high, item)

        if self._low is None or self._high is None:
            range_text = "min --  max --"
        else:
            range_text = (
                f"min {self._low:,.{range_digits}f}  "
                f"max {self._high:,.{range_digits}f}{range_unit}"
            )
        if range_text != self._range_text:
            range_widget.update(Text(range_text))
            self._range_text = range_text


def _level_style(pct: float | None, palette: dict[str, str] | None = None) -> str:
    """Green, then yellow from 75 %, red from 90 %: for how full something is."""
    palette = palette or signal_palette("obsidian")
    if pct is None:
        return palette["text_dim"]
    if pct >= 90:
        return palette["border_crit"]
    if pct >= 75:
        return palette["border_warn"]
    return palette["sig_speed"]


def _fill_bar(
    pct: float | None, width: int, style: str, track_style: str = "grey30"
) -> Text:
    """A full-width bar: filled cells, then a dim track."""
    width = max(width, 1)
    filled = 0 if pct is None else round(_clamp(pct) / 100 * width)
    bar = Text()
    bar.append("█" * filled, style=style)
    bar.append("░" * (width - filled), style=track_style)
    return bar


def _prompt_progress(
    snapshot: InferenceSnapshot, palette: dict[str, str]
) -> tuple[float | None, Text] | None:
    """Return prompt percentage and detail while a prompt is being read.

    A missing or explicitly unknown total cannot provide a percentage or ETA.
    Cached tokens count towards a known total, but an unknown-total count is
    the engine's processed count rather than an invented total.
    """
    if snapshot.state != "prefill":
        return None
    total = max(snapshot.prompt_total, 0)
    known = snapshot.prompt_total_known and total > 0
    processed = max(snapshot.prompt_processed, 0)
    cached = max(snapshot.prompt_cached, 0)
    done = min(processed + cached, total) if known else processed
    rate = (
        snapshot.prefill_tps
        if snapshot.prefill_tps is not None
        else snapshot.last_prefill_tps
    )
    pct = done / total * 100 if known else None
    detail = Text()
    detail.append("reading ", style="bold " + palette["prefill"])
    if known:
        detail.append(
            f"{format_tokens(done)} / {format_tokens(total)}",
            style="bold " + palette["prefill"],
        )
    else:
        detail.append(format_tokens(processed), style="bold " + palette["prefill"])
    if rate is not None:
        detail.append("  ", style=palette["text_muted"])
        detail.append(f"{format_rate(rate)} tok/s", style=palette["text_muted"])
        if known and rate > 0:
            remaining = max(total - done, 0)
            detail.append(
                f"  ~{remaining / rate:.0f}s left", style=palette["text_muted"]
            )
    return pct, detail


def range_marker(
    value: float | None,
    low: float | None,
    high: float | None,
    width: int,
    palette: dict[str, str] | None = None,
) -> Text:
    """Mark the current value between the session minimum and maximum."""
    palette = palette or signal_palette("obsidian")
    line = Text()
    if value is None or low is None or high is None:
        line.append("min --  max --", style=palette["text_dim"])
        return line
    left, right = f"min {low:.1f} ", f" {high:.1f} max"
    # The cat emoji faces left: ball first, so the cat looks at it.
    marker = "🧶🐈"
    marker_cells = cell_len(marker)
    track = max(width - len(left) - len(right) - 2, marker_cells + 1)
    share = 1.0 if high <= low else (value - low) / (high - low)
    share = min(max(share, 0.0), 1.0)
    room = track - marker_cells
    spot = round(share * room)
    trail = palette["sig_speed"] if share >= 0.66 else palette["border_warn"]
    line.append(left, style=palette["text_muted"])
    line.append("├", style=palette["text_dim"])
    line.append("━" * spot, style=trail)
    line.append(marker, style=trail)
    line.append("─" * (room - spot), style=palette["text_dim"])
    line.append("┤", style=palette["text_dim"])
    line.append(right, style=palette["text_muted"])
    return line


class HeroCard(Vertical):
    """A big number (3-row digits) with two lines of detail under it."""

    DEFAULT_CSS = """
    HeroCard {
        width: 1fr;
        min-width: 0;
        height: 7;
        border: round $primary;
        padding: 0 1;
        margin: 0 1 0 0;
    }
    HeroCard #hero-top { height: 3; width: 100%; }
    HeroCard Digits { width: auto; margin-right: 1; text-style: bold; }
    HeroCard .hero-unit { width: auto; height: 3; content-align: left bottom; color: $text-muted; }
    HeroCard Sparkline { width: 1fr; height: 3; margin-left: 1; }
    HeroCard .hero-line { height: 1; width: 100%; text-overflow: ellipsis; }
    """

    def __init__(self, title: str, unit: str = "", spark: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.border_title = title
        self._unit = unit
        self._spark = spark
        self._low: float | None = None
        self._high: float | None = None
        self._handles = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="hero-top"):
            yield Digits("--")
            yield Static(self._unit, classes="hero-unit", markup=False)
            if self._spark:
                yield Sparkline()
        yield Static("", classes="hero-line hero-a", markup=False)
        yield Static("", classes="hero-line hero-b", markup=False)

    # Session min/max: the same contract the tiles keep.
    def reset_extremes(self) -> None:
        self._low = None
        self._high = None

    @property
    def extremes(self) -> tuple[float | None, float | None]:
        return self._low, self._high

    def note(self, values: Sequence[float | None]) -> None:
        for item in values:
            if item is None or not math.isfinite(item):
                continue
            self._low = item if self._low is None else min(self._low, item)
            self._high = item if self._high is None else max(self._high, item)

    def line_width(self) -> int:
        return max(self.content_region.width, 10)

    def _widget_handles(self) -> tuple[Digits, Static, Static, Sparkline | None]:
        if self._handles is None:
            self._handles = (
                self.query_one(Digits),
                self.query_one(".hero-a", Static),
                self.query_one(".hero-b", Static),
                self.query_one(Sparkline) if self._spark else None,
            )
        return self._handles

    def sparkline(self) -> Sparkline | None:
        return self._widget_handles()[3]

    def paint_card(self, number: str, style: str, a: Text, b: Text) -> None:
        digits, a_widget, b_widget, _spark = self._widget_handles()
        digits.update(number)
        # Textual CSS takes hex, not Rich's colour names.
        digits.styles.color = RichColor.parse(style).get_truecolor().hex
        a_widget.update(a)
        b_widget.update(b)


class HeroStrip(Horizontal):
    """The numbers that matter most, big: speed, then context with the prompt."""

    DEFAULT_CSS = """
    HeroStrip { height: 7; width: 100%; }
    HeroStrip HeroCard#tile-speed { width: 1fr; }
    HeroStrip HeroCard#hero-context { width: 1fr; margin-right: 0; }
    """

    def compose(self) -> ComposeResult:
        yield HeroCard("SPEED", "tok/s", spark=True, id="tile-speed")
        yield HeroCard("CONTEXT", "used", id="hero-context")

    def update_hero(
        self,
        snapshot: InferenceSnapshot,
        decode: list[tuple[float, float]],
        session_started: float,
        now: float,
    ) -> None:
        self._draw_speed(snapshot, decode, session_started, now)
        self._draw_context(snapshot)

    def _draw_speed(self, snapshot, decode, session_started, now) -> None:
        card = self._speed_card()
        palette = widget_palette(self)
        live, last = snapshot.gen_tps, snapshot.last_gen_tps
        value = live if live is not None else last
        card.note([y for at, y in decode if at >= session_started])
        low, high = card.extremes
        if snapshot.state == "generate" and live is not None:
            style = palette["sig_speed"]
        elif value is not None:
            style = palette["text_muted"]  # the last request's speed: dimmer than live
        else:
            style = palette["text_dim"]
        if decode:
            top = max(y for _, y in decode)
            spark = card.sparkline()
            if spark is not None:
                spark.set_series(
                    [Series(decode, palette["sig_speed"], palette["bg_pill_active"])], now, SPARK_SPAN,
                    (0.0, max(top * 1.15, 1.0)),
                )
        a = range_marker(value, low, high, card.line_width(), palette)
        b = Text()
        if snapshot.state == "generate" and live is not None:
            b.append("live", style="bold " + palette["sig_speed"])
        elif value is not None:
            b.append("last request", style=palette["text_muted"])
        else:
            b.append("no request yet", style=palette["text_dim"])
        if snapshot.state == "generate" and snapshot.decoded_tokens:
            b.append("   ")
            b.append(f"{snapshot.decoded_tokens:,} out", style=palette["text_muted"])
        card.paint_card(f"{value:.1f}" if value is not None else "--", style, a, b)

    def _speed_card(self) -> HeroCard:
        cached = getattr(self, "_speed_widget", None)
        if cached is None:
            cached = self.query_one("#tile-speed", HeroCard)
            self._speed_widget = cached
        return cached

    def _context_card(self) -> HeroCard:
        cached = getattr(self, "_context_widget", None)
        if cached is None:
            cached = self.query_one("#hero-context", HeroCard)
            self._context_widget = cached
        return cached

    def _draw_context(self, snapshot) -> None:
        """Context fill, big; the detail line carries the prompt.

        While a prompt is read, the bar shows the read progress instead.
        """
        card = self._context_card()
        palette = widget_palette(self)
        width = card.line_width()
        total = snapshot.prompt_total
        rate = snapshot.prefill_tps if snapshot.prefill_tps is not None else snapshot.last_prefill_tps
        progress = _prompt_progress(snapshot, palette)

        b = Text()
        if snapshot.ctx_total:
            pct: float | None = snapshot.ctx_used / snapshot.ctx_total * 100
            style = _level_style(pct, palette)
            number = f"{pct:.0f}%"
            b.append(f"{format_tokens(snapshot.ctx_used)} / {format_tokens(snapshot.ctx_total)}", style="bold")
        else:
            pct, style, number = None, palette["text_dim"], "--"
            b.append("no server", style=palette["text_dim"])
        bar = _fill_bar(pct, width, style, palette["text_dim"])
        card.border_title = "CONTEXT"

        b.append("   ")
        if progress is not None:
            read_pct, detail = progress
            card.border_title = "CONTEXT · reading prompt"
            if read_pct is not None:
                card.border_title += f" {read_pct:.0f}%"
            b.append_text(detail)
            bar = _fill_bar(read_pct, width, palette["prefill"], palette["text_dim"])
        elif total:
            b.append(f"last prompt {format_tokens(total)}", style=palette["text_muted"])
            if rate:
                b.append(" ")
                b.append("at ", style=palette["text_muted"])
                b.append(f"{format_rate(rate)} tok/s", style=palette["prefill"])
        else:
            b.append("no prompt yet", style=palette["text_dim"])
        card.paint_card(number, style, bar, b)


def _context_bar(
    snapshot: InferenceSnapshot, width: int, palette: dict[str, str] | None = None
) -> Text:
    """`ctx 27.2K/128K 21% ████░░░░`: context used, then a fill bar."""
    palette = palette or signal_palette("obsidian")
    line = Text()
    line.append("ctx ", style=palette["text_muted"])
    if not snapshot.ctx_total:
        line.append("--", style=palette["text_dim"])
        return line
    pct = snapshot.ctx_used / snapshot.ctx_total * 100
    style = _level_style(pct, palette)
    line.append(
        f"{format_tokens(snapshot.ctx_used)}/{format_tokens(snapshot.ctx_total)}",
        style="bold",
    )
    line.append(" ")
    line.append(f"{pct:.0f}% ", style=style)
    line.append_text(_fill_bar(pct, width - line.cell_len, style, palette["text_dim"]))
    return line


class CompactGpuStrip(Static):
    """One SMI-style line per GPU for the compact multi-GPU preset."""

    DEFAULT_CSS = """
    CompactGpuStrip {
        height: auto;
        width: 100%;
        padding: 0 1;
        border: round $primary;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__("waiting for GPU telemetry…", **kwargs)
        self.border_title = "GPU SMI"

    def update_gpus(self, rows) -> None:
        if not self.display:
            return
        if not rows:
            self.update("no GPU telemetry")
            return
        lines = []
        for row in rows:
            sample = row["sample"]
            temp = next(
                (value for value in (sample.edge_c, sample.junction_c, sample.mem_c)
                 if value is not None),
                None,
            )
            fan = row.get("fan_pct")
            fields = [
                str(row.get("name") or row.get("pci_slot") or "gpu"),
                f"{temp:.0f}C" if temp is not None else "--C",
                f"{sample.power_w:.0f}W" if sample.power_w is not None else "--W",
                f"{sample.gpu_busy_pct}%" if sample.gpu_busy_pct is not None else "--%",
                f"{sample.vram_used / 1024**3:.1f}GiB"
                if sample.vram_used is not None else "--GiB",
                f"fan {fan:.0f}%" if fan is not None else "fan --",
            ]
            lines.append(" | ".join(fields))
        self.update(Text("\n".join(lines)))


class CurvePreview(ChartView):
    """A small, live fan-curve chart used by the Thermal/Fan preset."""

    def set_curve(
        self,
        profile,
        sensor: str = "edge",
        *,
        emergency_temp: float | None = None,
        current_temp: float | None = None,
        current_pct: float | None = None,
    ) -> None:
        palette = widget_palette(self)
        points = [
            (float(temp), float(pct))
            for temp, pct in profile.curves.get(sensor, [])
        ]
        overlay_temps = [temp for temp in (emergency_temp, current_temp) if temp is not None]
        if points:
            all_temps = [temp for temp, _pct in points] + overlay_temps
            x_range = (min(all_temps) - 1, max(all_temps) + 1)
        else:
            x_range = (0.0, 100.0)
        events = []
        labels = []
        if points:
            low, high = x_range
            labels.extend(
                (low + (high - low) * index / 4, f"{low + (high - low) * index / 4:.0f}°")
                for index in range(5)
            )
        if points and profile.hysteresis_c:
            temp = points[0][0] + profile.hysteresis_c
            events.append(EventMarker(temp, "hysteresis", palette["memory"]))
            labels.append((temp, "hyst"))
        if emergency_temp is not None:
            events.append(EventMarker(emergency_temp, "emergency", palette["border_crit"]))
            labels.append((emergency_temp, "emerg"))
        if current_temp is not None:
            events.append(EventMarker(current_temp, "now", palette["text_primary"]))
            labels.append((current_temp, "now"))
        thresholds = []
        if profile.min_spin_pct > 0:
            thresholds.append(Threshold(profile.min_spin_pct, palette["border_warn"]))
        if current_pct is not None:
            thresholds.append(Threshold(current_pct, palette["text_primary"]))
        self._empty_text = f"no {sensor} breakpoints"
        self.set_series(
            [Series(points, palette["edge"], palette["bg_pill_active"])] if points else [],
            x_range=x_range,
            y_range=(0.0, 100.0),
            title=Text(f"{sensor} fan curve"),
            x_labels=labels,
            y_fmt=lambda value: f"{value:.0f}%",
            thresholds=thresholds,
            events=events,
            presorted=True,
        )


class TileGrid(Vertical):
    """Two rows of four tiles: inference on top, hardware below."""

    DEFAULT_CSS = """
    TileGrid {
        height: 23;
        width: 100%;
        padding: 0 1;
    }
    TileGrid #tile-cells {
        grid-size: 4 2;
        grid-rows: 8;
        height: 16;
        width: 100%;
    }
    TileGrid #tile-cells Tile {
        width: 100%;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._snapshot = InferenceSnapshot()
        self._decode: list[tuple[float, float]] = []
        self._compact_rows = []
        # When the current session started. Session min/max ignore anything
        # older, so a new conversation does not inherit the last one's range.
        self._session_started = 0.0

    def compose(self) -> ComposeResult:
        yield CompactGpuStrip(id="compact-gpus")
        yield HeroStrip(id="hero", classes="layout-focus-only")
        with Grid(id="tile-cells"):
            # Layout 1 shows FAN here (speed is big, in the hero strip);
            # layout 2 shows the classic SPEED tile instead.
            yield Tile("FAN", id="tile-fan", classes="layout-focus-only")
            yield Tile("SPEED tok/s", bar=True, id="tile-speed-classic", classes="layout-classic-only")
            yield Tile("GPU TEMP", id="tile-temp")
            yield Tile("VRAM", id="tile-vram")
            yield Tile("POWER", id="tile-power")
            yield Tile("GPU LOAD", id="tile-busy")
            yield Tile("PCIe", id="tile-pcie")
            yield Tile("CPU", id="tile-cpu")
            yield Tile("DISK", id="tile-disk")

    def tile(self, name: str) -> Widget:
        """A tile by name. "speed" is the big SPEED card in the hero strip."""
        cached = getattr(self, "_tiles", None)
        if cached is None:
            cached = self._tiles = {}
        if name not in cached:
            cached[name] = self.query_one(f"#tile-{name}")
        return cached[name]

    def _compact(self) -> CompactGpuStrip:
        cached = getattr(self, "_compact_widget", None)
        if cached is None:
            cached = self._compact_widget = self.query_one("#compact-gpus", CompactGpuStrip)
        return cached

    def update_compact(self, rows) -> None:
        self._compact_rows = list(rows)
        compact = self._compact()
        if compact.display:
            compact.update_gpus(self._compact_rows)

    def set_layout(self, name: str) -> None:
        """Show only the tiles belonging to a layout preset.

        The caller refreshes after changing layouts; hidden tiles are not
        repainted, while newly visible tiles are painted on that refresh.
        """
        common = {"temp": True, "power": True, "busy": True}
        presets = {
            "focus": {**common, "fan": True, "speed-classic": False, "vram": True,
                      "pcie": True, "cpu": True, "disk": True},
            "quad": {**common, "fan": True, "speed-classic": False, "vram": True,
                     "pcie": True, "cpu": True, "disk": True},
            "classic": {**common, "fan": False, "speed-classic": True, "vram": True,
                        "pcie": True, "cpu": True, "disk": True},
            "compact": {**common, "fan": False, "speed-classic": True, "vram": False,
                        "pcie": False, "cpu": False, "disk": False},
            "thermal": {"temp": True, "power": True, "busy": False, "fan": True,
                        "speed-classic": True, "vram": False,
                        "pcie": False, "cpu": False, "disk": False},
        }
        self._hero_widget = self.query_one("#hero")
        self._hero_widget.display = name in ("focus", "quad")
        compact = self._compact()
        compact.display = name == "compact"
        if compact.display:
            compact.update_gpus(self._compact_rows)
        for tile_name, visible in presets.get(name, presets["focus"]).items():
            self.tile(tile_name).display = visible

    def start_session(self, now: float) -> None:
        """Start a fresh decode/prefill min/max, keeping the sparkline."""
        self._session_started = now
        self.tile("speed").reset_extremes()
        self.tile("speed-classic").reset_extremes()

    def push_inference(self, snapshot: InferenceSnapshot, now: float) -> None:
        """Keep the decode sparkline fed even when the screen is not redrawn."""
        if snapshot.gen_tps is not None:
            self._decode.append((now, snapshot.gen_tps))
        while self._decode and now - self._decode[0][0] > SPARK_SPAN * 1.5:
            self._decode.pop(0)
        self._snapshot = snapshot

    # ------------------------------------------------------------- drawing

    def update_tiles(
        self,
        *,
        samples: Sequence[Sample],
        hosts: Sequence[HostSample],
        limits: GpuLimits,
        link: PcieLink,
        now: float,
    ) -> None:
        if not self.display:
            return
        # The caller already sliced both sequences to the visible window;
        # rescanning here would be O(history) on every refresh.
        window = samples
        host_window = hosts
        hero = self._hero()
        if hero.display:
            hero.update_hero(
                self._snapshot, _series(self._decode), self._session_started, now
            )
        compact = self._compact()
        if compact.display:
            compact.update_gpus(self._compact_rows)
        if self.tile("speed-classic").display:
            self._update_speed_classic(now)
        if self.tile("fan").display:
            self._update_fan(window, now)
        if self.tile("temp").display:
            self._update_temp(window, limits, now)
        if self.tile("vram").display:
            self._update_vram(window, now)
        if self.tile("power").display:
            self._update_power(window, limits, now)
        if self.tile("busy").display:
            self._update_busy(window, now)
        if self.tile("pcie").display:
            self._update_pcie(window, link, now)
        if self.tile("cpu").display:
            self._update_cpu(host_window, now)
        if self.tile("disk").display:
            self._update_disk(host_window, now)

    def _hero(self) -> HeroStrip:
        cached = getattr(self, "_hero_widget", None)
        if cached is None:
            cached = self.query_one(HeroStrip)
            self._hero_widget = cached
        return cached

    def _update_speed_classic(self, now: float) -> None:
        """Layout 2: speed as a regular tile."""
        snapshot = self._snapshot
        palette = widget_palette(self)
        live, last = snapshot.gen_tps, snapshot.last_gen_tps
        decode = live if live is not None else last
        if snapshot.state == "generate" and live is not None:
            style = "bold " + palette["sig_speed"]
        elif decode is not None:
            style = palette["sig_speed"]
        else:
            style = palette["text_dim"]

        value = Text()
        value.append(format_rate(decode) + " ", style=style)
        value.append("tok/s", style="dim")

        progress = _prompt_progress(snapshot, palette)
        sub = Text()
        if progress is not None:
            _, sub = progress
        else:
            prefill = snapshot.prefill_tps
            if prefill is None:
                prefill = snapshot.last_prefill_tps
            sub.append("prefill ", style="grey62")
            sub.append(format_rate(prefill), style="bold " + palette["prefill"])
            sub.append(" ")
            sub.append("tok/s", style="dim")

        points = _series(self._decode)
        # The y scale follows the data: a fixed 120 ceiling drew a 34 tok/s
        # session as a line along the bottom of the tile.
        if points:
            top = max(y for _, y in points)
            y_range = (0.0, max(top * 1.15, 1.0))
        else:
            y_range = (0.0, 1.0)
        session = [y for at, y in points if at >= self._session_started]
        tile = self.tile("speed-classic")
        bar = (
            _fill_bar(
                progress[0], tile.line_width(), palette["prefill"], palette["text_dim"]
            )
            if progress is not None
            else _context_bar(snapshot, tile.line_width(), palette)
        )
        tile.update_tile(
            value=value,
            sub=sub,
            series=[Series(points, palette["sig_speed"], palette["bg_pill_active"])],
            y_range=y_range,
            now=now,
            extremes=session,
            range_unit=" tok/s",
            bar=bar,
        )

    def _update_fan(self, window: Sequence[Sample], now: float) -> None:
        palette = widget_palette(self)
        latest = window[-1].fan_rpm if window else None
        pwm = window[-1].pwm if window else None
        value = Text()
        if latest is not None:
            value.append(f"{latest:,}", style="bold " + palette["sig_fan"])
            value.append(" ")
            value.append("RPM", style="dim")
            sub = Text(f"pwm {pwm / 255 * 100:.0f}%" if pwm is not None else "no pwm", style="grey62")
            points = _series(_pick(window, "fan_rpm"))
            values = [y for _, y in points]
            top = max(values) if values else 1.0
            self.tile("fan").update_tile(
                value=value,
                sub=sub,
                series=[Series(points, palette["sig_fan"], palette["bg_pill_active"])],
                y_range=(0.0, max(top * 1.15, 1.0)),
                now=now,
                extremes=values,
                range_unit=" RPM",
                range_digits=0,
            )
            return

        if pwm is not None:
            pct = pwm / 255 * 100
            value.append(f"{pct:.0f}", style="bold " + palette["sig_fan"])
            value.append("%", style="dim")
            sub = Text("zero-RPM" if pct < 0.5 else "fan speed (no tach)", style="grey62")
            points = _series(
                [(s.t, s.pwm / 255 * 100 if s.pwm is not None else None) for s in window]
            )
            values = [y for _, y in points]
            self.tile("fan").update_tile(
                value=value,
                sub=sub,
                series=[Series(points, palette["sig_fan"], palette["bg_pill_active"])],
                y_range=(0.0, 100.0),
                now=now,
                extremes=values,
                range_unit="%",
                range_digits=0,
            )
            return

        value.append("--", style="dim")
        self.tile("fan").update_tile(
            value=value,
            sub=Text("no pwm", style="grey62"),
            series=[],
            y_range=(0.0, 1.0),
            now=now,
            extremes=[],
            range_unit=" RPM",
            range_digits=0,
        )

    def _temp_number(
        self, value: float | None, crit: float | None
    ) -> Text:
        palette = widget_palette(self)
        chunk = Text()
        if value is None:
            chunk.append("--", style="dim")
        else:
            chunk.append(f"{value:.0f}", style=_temp_style(value, crit, palette))
            chunk.append("°", style=_temp_style(value, crit, palette))
        return chunk

    def _update_temp(
        self, window: Sequence[Sample], limits: GpuLimits, now: float
    ) -> None:
        palette = widget_palette(self)
        latest = window[-1] if window else Sample(t=now)
        value = Text()
        if latest.edge_c is None and latest.junction_c is None and latest.mem_c is None:
            value = Text("--", style="dim")
        elif latest.junction_c is None and latest.mem_c is None:
            value.append("gpu ", style="grey62")
            value += self._temp_number(latest.edge_c, limits.temp_crit.get("edge"))
        else:
            for index, (label, key, reading) in enumerate(
                (
                    ("edge", "edge", latest.edge_c),
                    ("jct", "junction", latest.junction_c),
                    ("mem", "mem", latest.mem_c),
                )
            ):
                if index:
                    value.append("  ")
                value.append(f"{label} ", style="grey62")
                value += self._temp_number(reading, limits.temp_crit.get(key))

        crit = limits.temp_crit
        sub = Text()
        sub.append(
            "crit "
            + " / ".join(
                f"{crit[key]:.0f}" for key in ("edge", "junction", "mem") if key in crit
            )
            + " °C",
            style="grey62",
        )
        if not crit:
            sub = Text("no critical limit reported", style="dim")

        edges = _series(_pick(window, "edge_c"))
        junctions = _series(_pick(window, "junction_c"))
        mems = _series(_pick(window, "mem_c"))
        values = [y for _, y in edges + junctions + mems]
        # One curve, not three: at three rows tall, three filled ridges read
        # as noise. The junction is the sensor the fan curve follows, so the
        # shape is that one, while the min/max under it covers all three.
        shape = junctions or edges or mems
        y_range = _window_range(values, pad=2.0) if values else (0.0, 100.0)
        self.tile("temp").update_tile(
            value=value,
            sub=sub,
            series=[Series(shape, palette["sig_junction"], palette["bg_pill_active"])],
            y_range=y_range,
            now=now,
            extremes=values,
            range_unit=" °C",
            range_digits=0,
        )

    def _update_vram(self, window: Sequence[Sample], now: float) -> None:
        palette = widget_palette(self)
        latest = window[-1] if window else Sample(t=now)
        used = latest.vram_used / GIB if latest.vram_used is not None else None
        total = latest.vram_total / GIB if latest.vram_total is not None else None
        # Small-VRAM APUs expose their useful memory through GTT.  Keep the
        # discrete-card VRAM bar unchanged, but make GTT the primary bar on
        # those APUs instead of presenting a misleading tiny VRAM bar.
        gtt_primary = (
            latest.vram_total is not None
            and latest.vram_total < 2 * GIB
            and latest.gtt_total is not None
            and latest.gtt_total > latest.vram_total
        )
        if gtt_primary:
            used = latest.gtt_used / GIB if latest.gtt_used is not None else None
            total = latest.gtt_total / GIB if latest.gtt_total is not None else None
        value = Text()
        value.append(_fmt_gb(used) + " ", style="bold " + palette["memory"])
        value.append("/ ", style="dim")
        value.append(_fmt_gb(total) + " ", style="")
        value.append("GB", style="dim")

        sub = Text()
        if gtt_primary:
            if latest.vram_used is not None and latest.vram_total is not None:
                sub.append(
                    f"VRAM {_fmt_gb(latest.vram_used / GIB)}/{_fmt_gb(latest.vram_total / GIB)} GB",
                    style="grey62",
                )
            if latest.ttm_pages_limit is not None:
                sub.append(f"  ·  TTM pages {latest.ttm_pages_limit:,}", style="grey62")
        elif latest.gtt_used is not None:
            sub.append(f"GTT {_fmt_gb(latest.gtt_used / GIB)} GB", style="grey62")
        if latest.mclk_mhz:
            sub.append("  ·  " if sub.plain else "")
            sub.append(f"mclk {latest.mclk_mhz / 1000:.2f} GHz", style="grey62")

        points = _series(
            [(s.t, s.vram_used / GIB if s.vram_used is not None else None) for s in window]
        )
        values = [y for _, y in points]
        # A card has a hard ceiling, so the tile is drawn against the whole
        # VRAM, not against the last two minutes of drift.
        ceiling = latest.vram_total / GIB if latest.vram_total else 1.0
        self.tile("vram").update_tile(
            value=value,
            sub=sub,
            series=[Series(points, palette["memory"], palette["bg_pill_active"])],
            y_range=(0.0, ceiling),
            now=now,
            extremes=values,
            range_unit=" GB",
        )

    def _update_power(
        self, window: Sequence[Sample], limits: GpuLimits, now: float
    ) -> None:
        palette = widget_palette(self)
        latest = window[-1] if window else Sample(t=now)
        value = Text()
        value.append(
            (f"{latest.power_w:.0f}" if latest.power_w is not None else "--") + " ",
            style="bold " + palette["power"],
        )
        value.append("W", style="dim")

        sub = Text()
        cap = limits.power_cap
        if cap:
            sub.append(f"of {cap:.0f} W limit", style="grey62")
        if latest.apu_power_w is not None:
            if sub.plain:
                sub.append("  ·  ")
            sub.append(f"APU {latest.apu_power_w:.0f} W", style="grey62")
        if latest.soc_c is not None:
            if sub.plain:
                sub.append("  ·  ")
            sub.append(f"soc {latest.soc_c:.0f}°C", style="grey62")
        if latest.throttle_reasons:
            if sub.plain:
                sub.append("  ·  ")
            sub.append(" / ".join(latest.throttle_reasons), style=palette["border_warn"])
        if latest.sclk_mhz:
            if sub.plain:
                sub.append("  ·  ")
            sub.append(f"sclk {latest.sclk_mhz / 1000:.2f} GHz", style="grey62")
        if not sub.plain:
            sub = Text("no power limit reported", style="dim")

        points = _series(_pick(window, "power_w"))
        values = [y for _, y in points]
        if cap:
            y_range = (0.0, cap)
        else:
            y_range = (0.0, max(values) * 1.15) if values else (0.0, 1.0)
        self.tile("power").update_tile(
            value=value,
            sub=sub,
            series=[Series(points, palette["power"], palette["bg_pill"])],
            y_range=y_range,
            now=now,
            extremes=values,
            range_unit=" W",
            range_digits=0,
        )

    def _update_busy(self, window: Sequence[Sample], now: float) -> None:
        palette = widget_palette(self)
        latest = window[-1] if window else Sample(t=now)
        busy = latest.gpu_busy_pct
        value = Text()
        value.append((f"{busy}" if busy is not None else "--") + " ", style="bold " + palette["busy"])
        value.append("%", style="dim")

        sub = Text()
        if latest.mem_busy_pct is not None:
            sub.append(f"mem {latest.mem_busy_pct}%", style="grey62")
        if latest.sclk_mhz:
            if sub.plain:
                sub.append("  ·  ")
            sub.append(f"sclk {latest.sclk_mhz / 1000:.2f} GHz", style="grey62")

        points = _series(
            [(s.t, float(s.gpu_busy_pct) if s.gpu_busy_pct is not None else None) for s in window]
        )
        values = [y for _, y in points]
        self.tile("busy").update_tile(
            value=value,
            sub=sub,
            series=[Series(points, palette["busy"], palette["bg_pill_active"])],
            y_range=(0.0, 100.0),
            now=now,
            extremes=values,
            range_unit=" %",
            range_digits=0,
        )

    def _update_pcie(
        self, window: Sequence[Sample], link: PcieLink, now: float
    ) -> None:
        palette = widget_palette(self)
        generation = link.generation
        value = Text()
        if generation is not None and link.width:
            value.append(f"Gen{generation} ", style="bold " + palette["link"])
            value.append(f"x{link.width}", style="")
        else:
            value.append("link --", style="dim")

        bandwidth = link.bandwidth_gbs
        sub = Text()
        if bandwidth is not None:
            sub.append(f"{bandwidth:,.1f} GB/s one way", style="grey62")
        if link.downgraded:
            sub.append("  ·  idle link", style="grey62")
        elif link.narrow_slot:
            sub.append(f"  ·  x{link.width} slot (x{link.max_width} card)", style="grey62")
        if not sub.plain:
            sub = Text("the kernel reports no PCIe link", style="dim")

        # No driver counter exposes traffic over the link, so the graph is the
        # memory controller: when it is busy, data is moving. Never a dead
        # graph with a "--" beside it.
        points = _series(
            [(s.t, float(s.mem_busy_pct) if s.mem_busy_pct is not None else None) for s in window]
        )
        values = [y for _, y in points]
        self.tile("pcie").update_tile(
            value=value,
            sub=sub,
            series=[Series(points, palette["link"], palette["bg_pill_active"])],
            y_range=(0.0, 100.0),
            now=now,
            extremes=values,
            range_unit=" % mem",
            range_digits=0,
        )

    def _update_cpu(self, window: Sequence[HostSample], now: float) -> None:
        palette = widget_palette(self)
        latest = window[-1] if window else HostSample(t=now)
        value = Text()
        value.append(
            (f"{latest.cpu_pct:.0f}" if latest.cpu_pct is not None else "--") + " ",
            style="bold " + palette["cpu"],
        )
        value.append("%", style="dim")

        sub = Text()
        if latest.cores:
            sub.append(
                f"{latest.cores} cores · {latest.threads} threads", style="grey62"
            )
        if latest.load1 is not None:
            if sub.plain:
                sub.append("  ·  ")
            sub.append(f"load {latest.load1:.2f}", style="grey62")

        points = _series(_pick_host(window, "cpu_pct"))
        values = [y for _, y in points]
        self.tile("cpu").update_tile(
            value=value,
            sub=sub,
            series=[Series(points, palette["cpu"], palette["bg_pill_active"])],
            y_range=(0.0, 100.0),
            now=now,
            extremes=values,
            range_unit=" %",
            range_digits=0,
        )

    def _update_disk(self, window: Sequence[HostSample], now: float) -> None:
        palette = widget_palette(self)
        latest = window[-1] if window else HostSample(t=now)
        value = Text()
        value.append(_fmt_rate(latest.disk_read_bps), style="bold " + palette["disk"])
        sub = Text()
        sub.append("write ", style="grey62")
        sub.append(_fmt_rate(latest.disk_write_bps), style="grey62")

        points = _series(_pick_host(window, "disk_read_bps"))
        values = [v / MIB for _, v in points]
        scaled = [(t, v / MIB) for t, v in points]
        self.tile("disk").update_tile(
            value=value,
            sub=sub,
            series=[Series(scaled, palette["disk"], palette["bg_pill"])],
            y_range=(0.0, max(values) * 1.15) if values else (0.0, 1.0),
            now=now,
            extremes=values,
            range_unit=" MB/s",
        )


class HeroBand(Horizontal):
    """The focus layout's three large, non-duplicated metric columns."""

    DEFAULT_CSS = """
    HeroBand {
        height: 6;
        width: 100%;
        border: none;
        border-bottom: solid $border-blurred;
        padding: 0 1;
        background: $surface;
    }
    HeroBand > Vertical {
        width: 1fr;
        height: 5;
        padding: 0 1;
        border: none;
    }
    HeroBand #hero-memory,
    HeroBand #hero-thermal {
        margin-left: 1;
    }
    HeroBand #hero-decode-prefill {
        display: none;
    }
    HeroBand Static {
        height: 1;
        width: 100%;
    }
    HeroBand .hero-compact {
        display: none;
    }
    HeroBand #hero-decode-value {
        height: 3;
        width: 100%;
    }
    HeroBand #hero-decode-visual {
        height: 3;
        width: 1fr;
    }
    HeroBand #hero-digits {
        height: 3;
        width: auto;
        color: $success;
    }
    HeroBand #hero-spark {
        height: 2;
        width: 100%;
    }
    HeroBand #hero-decode-session {
        height: 1;
        width: 100%;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.can_focus = False

    def compose(self) -> ComposeResult:
        with Vertical(id="hero-decode"):
            yield Static("DECODE", id="hero-decode-title", markup=False)
            with Horizontal(id="hero-decode-value"):
                yield Digits("--", id="hero-digits")
                with Vertical(id="hero-decode-visual"):
                    yield Sparkline(id="hero-spark")
                    yield Static("", id="hero-decode-session", markup=False)
            yield Static("", id="hero-decode-detail", markup=False)
            yield Static("", id="hero-decode-prefill", markup=False)
            yield Static("", id="hero-decode-compact", classes="hero-compact", markup=False)
        with Vertical(id="hero-memory"):
            yield Static("CONTEXT / MEMORY", id="hero-memory-title", markup=False)
            yield Static("", id="hero-memory-value", markup=False)
            yield Static("", id="hero-memory-vram", markup=False)
            yield Static("", id="hero-memory-ram", markup=False)
            yield Static("", id="hero-memory-psi", markup=False)
            yield Static("", id="hero-memory-compact", classes="hero-compact", markup=False)
        with Vertical(id="hero-thermal"):
            yield Static("THERMAL / POWER", id="hero-thermal-title", markup=False)
            yield Static("", id="hero-thermal-temps", markup=False)
            yield Static("", id="hero-thermal-power", markup=False)
            yield Static("", id="hero-thermal-fan", markup=False)
            yield Static("", id="hero-thermal-link", markup=False)
            yield Static("", id="hero-thermal-compact", classes="hero-compact", markup=False)

    @staticmethod
    def _micro_sparkline(values: Sequence[float], width: int, style: str) -> Text:
        """A compact one-row power or throughput history."""
        values = [value for value in values if value is not None]
        if not values:
            return Text("░" * width, style=style)
        values = values[-width:]
        low, high = min(values), max(values)
        glyphs = "▁▂▃▄▅▆▇█"
        if high <= low:
            return Text(glyphs[3] * len(values), style=style)
        return Text(
            "".join(glyphs[round((value - low) / (high - low) * 7)] for value in values),
            style=style,
        )

    @staticmethod
    def _ram_bar(host: HostSample, width: int, palette: dict[str, str]) -> tuple[Text, str]:
        """Segment engine anonymous/cache, other used, page cache and free RAM."""
        total = host.ram_total
        used_total = host.ram_used or 0
        cache_total = min(host.ram_cache or 0, max(0, total - used_total))
        engine_own = min(
            host.engine_own if host.engine_own is not None else host.cgroup_anon or 0,
            used_total,
        )
        engine_cache = min(
            host.engine_cache if host.engine_cache is not None else host.cgroup_file or 0,
            cache_total,
        )
        used = max(0, used_total - engine_own - engine_cache)
        cache = max(0, cache_total - engine_cache)
        free = max(0, total - engine_own - engine_cache - used - cache)
        parts = (
            (engine_own, palette["engine_own"]),
            (engine_cache, palette["engine_cache"]),
            (used, palette["ram_used"]),
            (cache, palette["ram_cache"]),
            (free, palette["text_dim"]),
        )
        bar = Text()
        left = width
        cumulative = 0
        for index, (amount, style) in enumerate(parts):
            cumulative += amount
            right = width if index == len(parts) - 1 else round(width * cumulative / total)
            count = max(0, min(left, right - (width - left)))
            bar.append("█" * count, style=style)
            left -= count
        bar.append("░" * left, style=palette["text_dim"])
        detail = (
            f"engine {_fmt_gb((engine_own + engine_cache) / GIB)}"
            f"  used {_fmt_gb(used / GIB)}"
            f"  cache {_fmt_gb(cache / GIB)}"
            f"  free {_fmt_gb(free / GIB)}"
        )
        return bar, detail

    def update_band(
        self,
        sample: Sample,
        host: HostSample | None,
        snapshot: InferenceSnapshot,
        *,
        limits: GpuLimits | None = None,
        rates: Sequence[float] = (),
        session_rates: Sequence[float] = (),
        power_rates: Sequence[float] = (),
        curve_target: float | None = None,
        profile_name: str = "",
        frozen: bool = False,
    ) -> None:
        palette = widget_palette(self)
        progress = _prompt_progress(snapshot, palette)
        decode = snapshot.gen_tps if snapshot.gen_tps is not None else snapshot.last_gen_tps
        prefill_rate = (
            snapshot.prefill_tps
            if snapshot.prefill_tps is not None
            else snapshot.last_prefill_tps
        )
        primary = prefill_rate if progress is not None else decode
        if frozen:
            title = Text("DECODE · frozen", style=palette["border_warn"])
        elif progress is not None:
            title = Text("PREFILL · reading", style=palette["prefill"])
        else:
            title = Text(
                f"DECODE · {snapshot.state}", style=palette["sig_speed"]
            )
        self.query_one("#hero-decode-title", Static).update(title)
        digits = self.query_one("#hero-digits", Digits)
        digits.update(f"{primary:.1f}" if primary is not None else "--")
        values = list(rates) or ([primary] if primary is not None else [])
        points = [(index, value) for index, value in enumerate(values)]
        spark_style = palette["prefill"] if progress is not None else palette["sig_speed"]
        spark = self.query_one("#hero-spark", Sparkline)
        spark.set_series(
            [Series(points, spark_style, palette["bg_pill_active"])],
            now=max(len(points) - 1, 1), span=max(len(points) - 1, 1),
            y_range=(0.0, max(values) * 1.15 if values else 1.0),
        )
        if progress is not None:
            footer = progress[1]
            footer_text = footer.plain
        elif snapshot.state == "generate":
            footer_text = (
                f"live {format_tokens(snapshot.decoded_tokens)} out  ·  "
                f"prefill {format_rate(prefill_rate)} tok/s"
            )
            footer = footer_text
        else:
            footer_text = f"idle  ·  last {format_rate(snapshot.last_gen_tps)} tok/s"
            footer = footer_text
        self.query_one("#hero-decode-detail", Static).update(footer)
        session_values = list(session_rates) or values
        session_widget = self.query_one("#hero-decode-session", Static)
        session_widget.update(
            range_marker(
                primary,
                min(session_values) if session_values else None,
                max(session_values) if session_values else None,
                max(20, session_widget.content_size.width or 40),
                palette,
            )
        )
        self.query_one("#hero-decode-prefill", Static).update(
            f"prefill {format_rate(prefill_rate)} tok/s"
        )
        compact_decode = Text(no_wrap=True, overflow="ellipsis")
        if progress is not None:
            compact_decode.append("PREFILL", style="bold " + palette["prefill"])
            compact_decode.append(f"  ·  {footer_text}", style=palette["text_primary"])
        elif snapshot.state == "generate" and decode is not None:
            compact_decode.append("DECODE", style="bold " + palette["sig_speed"])
            compact_decode.append(f"  {decode:.1f} tok/s", style="bold " + palette["text_primary"])
            compact_decode.append(
                f"  ·  {format_tokens(snapshot.decoded_tokens)} out",
                style=palette["text_muted"],
            )
            if prefill_rate is not None:
                compact_decode.append(
                    f"  ·  pre {format_rate(prefill_rate)} t/s",
                    style=palette["text_dim"],
                )
        elif decode is not None:
            compact_decode.append("DECODE", style=palette["text_dim"])
            compact_decode.append(f"  idle  ·  last {decode:.1f} tok/s", style=palette["text_muted"])
        else:
            compact_decode.append("DECODE  --", style=palette["text_dim"])
        self.query_one("#hero-decode-compact", Static).update(compact_decode)

        ctx = (f"{format_tokens(snapshot.ctx_used)}/{format_tokens(snapshot.ctx_total)}"
               if snapshot.ctx_total else "context unavailable")
        ctx_pct = snapshot.ctx_used / snapshot.ctx_total * 100 if snapshot.ctx_total else None
        ctx_style = (
            palette["border_crit"] if (ctx_pct or 0) >= 90
            else palette["border_warn"] if (ctx_pct or 0) >= 75
            else palette["sig_memory"]
        )
        if progress is not None:
            prompt_pct, _detail = progress
            memory_text = _fill_bar(
                prompt_pct, width=12, style=palette["prefill"], track_style=palette["text_dim"]
            )
            memory_text.append(
                Text(
                    f"  PROMPT {prompt_pct:.0f}%"
                    if prompt_pct is not None
                    else "  PROMPT reading",
                    style=palette["prefill"],
                )
            )
        else:
            memory_text = _bar(ctx_pct, width=12, style=ctx_style) + Text(
                f"  CTX {ctx} {ctx_pct:.0f}%"
                if ctx_pct is not None
                else f"  CTX {ctx}"
            )
        self.query_one("#hero-memory-value", Static).update(memory_text)
        vram_used = sample.vram_used
        vram_total = sample.vram_total
        if (
            vram_total is not None and vram_total < 2 * GIB
            and sample.gtt_total is not None and sample.gtt_total > vram_total
        ):
            vram_used, vram_total = sample.gtt_used, sample.gtt_total
        vram_pct = vram_used / vram_total * 100 if vram_used is not None and vram_total else None
        vram = (
            f"VRAM {vram_used / GIB:.1f}/{vram_total / GIB:.1f}G"
            if vram_pct is not None else "VRAM --"
        )
        self.query_one("#hero-memory-vram", Static).update(
            _bar(vram_pct, width=12, style=palette["sig_mem"])
            + Text(f"  {vram} {vram_pct:.0f}%" if vram_pct is not None else f"  {vram}")
        )
        if host is not None and host.ram_total:
            ram_used = host.ram_used or 0
            ram_pct = ram_used / host.ram_total * 100
            ram_bar, ram_detail = self._ram_bar(host, 12, palette)
            ram_text = ram_bar + Text(
                f"  RAM {_fmt_gb(ram_used / GIB)}/{_fmt_gb(host.ram_total / GIB)}G"
                f"  {ram_pct:.0f}%  {ram_detail}"
            )
        else:
            ram_text = Text("RAM --")
        self.query_one("#hero-memory-ram", Static).update(ram_text)
        psi = host.memory_full_psi10 if host is not None else None
        psi_style = (
            palette["border_crit"] if (psi or 0) > 0.20
            else palette["border_warn"] if (psi or 0) > 0.05
            else palette["text_muted"]
        )
        swap = (
            f"  swap {_fmt_gb((host.swap_used or 0) / GIB)}G"
            if host is not None and host.swap_total else ""
        )
        gtt = f"  GTT {_fmt_gb((sample.gtt_used or 0) / GIB)}G" if sample.gtt_used is not None else ""
        self.query_one("#hero-memory-psi", Static).update(
            Text(
                f"PSI {psi:.1%} full{swap}{gtt}" if psi is not None else f"PSI --{swap}{gtt}",
                style=psi_style,
            )
        )
        band_w = self.size.width or 80
        ram_short = (
            (
                f"RAM {(host.ram_used or 0) / GIB:.0f}/{host.ram_total / GIB:.0f}G"
                if band_w < 68
                else f"RAM {_fmt_gb((host.ram_used or 0) / GIB)}/{_fmt_gb(host.ram_total / GIB)}G"
            )
            if host is not None and host.ram_total
            else "RAM --"
        )
        vram_compact = (
            f"VRAM {vram_used / GIB:.0f}/{vram_total / GIB:.0f}G"
            if band_w < 68 and vram_pct is not None
            else vram
        )
        compact_mem = Text(no_wrap=True, overflow="ellipsis")
        if progress is not None:
            prompt_pct, _detail = progress
            compact_mem.append_text(
                _fill_bar(prompt_pct, width=8, style=palette["prefill"], track_style=palette["text_dim"])
            )
            compact_mem.append(
                f" {prompt_pct:.0f}%" if prompt_pct is not None else " reading",
                style="bold " + palette["prefill"],
            )
            compact_mem.append("  ·  ", style=palette["text_dim"])
            compact_mem.append(vram_compact, style=palette["sig_mem"])
            compact_mem.append("  ·  ", style=palette["text_dim"])
            compact_mem.append(ram_short, style=palette["text_muted"])
        else:
            ctx_label = (
                f"CTX {ctx}" if band_w < 68 or ctx_pct is None else f"CTX {ctx} {ctx_pct:.0f}%"
            )
            compact_mem.append(ctx_label, style=ctx_style)
            compact_mem.append("  ·  ", style=palette["text_dim"])
            compact_mem.append(vram_compact, style=palette["sig_mem"])
            compact_mem.append("  ·  ", style=palette["text_dim"])
            compact_mem.append(ram_short, style=palette["text_muted"])
        self.query_one("#hero-memory-compact", Static).update(compact_mem)

        temps = Text()
        temp_parts = []
        for label, key, value, color_key in (
            ("EDG", "edge", sample.edge_c, "edge"),
            ("JCT", "junction", sample.junction_c, "junction"),
            ("MEM", "mem", sample.mem_c, "mem"),
        ):
            if value is None:
                continue
            crit = limits.temp_crit.get(key) if limits is not None else None
            style = palette[color_key]
            if crit and value / crit >= 0.95:
                style = palette["border_crit"]
            elif crit and value / crit >= 0.80:
                style = palette["border_warn"]
            temp_parts.append(f"{label} {value:.0f}°")
            temps.append(temp_parts[-1], style=style)
            temps.append("  ", style=palette["text_dim"])
        thermal_w = self.query_one("#hero-thermal", Vertical).content_size.width or 48
        if limits is not None and limits.temp_crit and thermal_w >= 44:
            crit_text = " / ".join(
                f"{limits.temp_crit[key]:.0f}°" for key in ("edge", "junction", "mem")
                if key in limits.temp_crit
            )
            temps.append(f"crit {crit_text}", style=palette["text_muted"])
        if not temp_parts:
            temps.append("temperatures --", style=palette["text_dim"])
        self.query_one("#hero-thermal-temps", Static).update(temps)
        power = f"{sample.power_w:.1f} W" if sample.power_w is not None else "-- W"
        cap = (
            f" / {limits.power_cap:.0f} W"
            if limits is not None and limits.power_cap is not None else ""
        )
        power_text = Text(f"POWER {power}{cap}  ", style=palette["text_primary"])
        power_values = list(power_rates) or ([sample.power_w] if sample.power_w is not None else [])
        power_text.append_text(self._micro_sparkline(power_values, 6, palette["power"]))
        if sample.sclk_mhz is not None and thermal_w >= 42:
            power_text.append(f"  {sample.sclk_mhz / 1000:.2f} GHz", style=palette["text_muted"])
        if sample.gpu_busy_pct is not None and thermal_w >= 52:
            power_text.append(f"  {sample.gpu_busy_pct}% busy", style=palette["text_muted"])
        if sample.throttle_reasons or (
            limits is not None and limits.power_cap is not None
            and sample.power_w is not None and sample.power_w >= limits.power_cap
        ):
            power_text.append("  ⚡ CAP", style=palette["border_warn"])
        self.query_one("#hero-thermal-power", Static).update(power_text)
        fan_pct = next((value for value in sample.fan_speed_pct if value is not None), None)
        if fan_pct is None and sample.pwm is not None:
            fan_pct = round(sample.pwm / 255 * 100)
        fan = f"{fan_pct:.0f}%" if fan_pct is not None else "--"
        fan_text = Text(f"FAN {fan}", style=palette["sig_fan"])
        if sample.fan_rpm is not None:
            fan_text.append(f"  ·  {sample.fan_rpm:,} RPM", style=palette["text_muted"])
        if curve_target is not None:
            fan_text.append(f"  CURVE → {curve_target:.0f}%", style=palette["sig_fan"])
        if profile_name:
            fan_text.append(f"  [{profile_name}]", style=palette["text_muted"])
        self.query_one("#hero-thermal-fan", Static).update(fan_text)
        link = (f"PCIe {sample.pcie_rx_gbs:.1f}/{sample.pcie_tx_gbs:.1f} GB/s"
                if sample.pcie_rx_gbs is not None and sample.pcie_tx_gbs is not None
                else "PCIe --")
        disk = (f"disk {host.disk_read_bps / 1e6:.1f} MB/s"
                if host is not None and host.disk_read_bps is not None else "disk --")
        self.query_one("#hero-thermal-link", Static).update(f"{link}  ·  {disk}")
        compact_thermal = Text(no_wrap=True, overflow="ellipsis")
        if temp_parts:
            for idx, (label, key, value, color_key) in enumerate((
                ("EDG", "edge", sample.edge_c, "edge"),
                ("JCT", "junction", sample.junction_c, "junction"),
                ("MEM", "mem", sample.mem_c, "mem"),
            )):
                if value is None:
                    continue
                crit = limits.temp_crit.get(key) if limits is not None else None
                style = palette[color_key]
                if crit and value / crit >= 0.95:
                    style = palette["border_crit"]
                elif crit and value / crit >= 0.80:
                    style = palette["border_warn"]
                if compact_thermal.cell_len:
                    compact_thermal.append("  ", style=palette["text_dim"])
                compact_thermal.append(f"{label} {value:.0f}°", style=style)
        else:
            compact_thermal.append("TEMP --", style=palette["text_dim"])
        compact_thermal.append("  ·  ", style=palette["text_dim"])
        power_short = f"{sample.power_w:.0f}W" if sample.power_w is not None else "--W"
        compact_thermal.append(power_short, style=palette["power"])
        compact_thermal.append("  ·  ", style=palette["text_dim"])
        compact_thermal.append(f"FAN {fan}", style=palette["sig_fan"])
        self.query_one("#hero-thermal-compact", Static).update(compact_thermal)

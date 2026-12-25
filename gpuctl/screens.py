"""Modal screens: sudo password prompt, typed fan-percentage entry, and the
fallback screen shown when no amdgpu hwmon device can be found."""

from __future__ import annotations

import asyncio
import math
import signal

from textual import on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from rich.text import Text
from textual.widgets import Button, Input, Label, Static

from .privileged import verify_password
from .graphs import ChartView, EventMarker, Series, Threshold
from .dashboard_common import widget_palette


class PasswordModal(ModalScreen[str | None]):
    """Ask for the sudo password, verify it, and dismiss with it on success.

    Dismisses with `None` if the user cancels. The password returned has
    already been confirmed valid via `sudo -v`, so callers can use it
    immediately for a privileged write without re-checking.
    """

    DEFAULT_CSS = """
    PasswordModal {
        align: center middle;
    }

    #pw-dialog {
        width: 52;
        height: auto;
        border: round $warning;
        background: $panel;
        padding: 1 2;
    }

    #pw-title {
        text-style: bold;
        width: 100%;
        content-align: center middle;
        padding-bottom: 1;
    }

    #pw-error {
        color: $error;
        height: 1;
        padding-top: 1;
    }

    #pw-buttons {
        padding-top: 1;
        align: right middle;
        height: auto;
    }

    #pw-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS = [("escape", "cancel", "Cancel")]

    def action_cancel(self) -> None:
        self.dismiss(None)

    def compose(self) -> ComposeResult:
        with Vertical(id="pw-dialog"):
            yield Label("Sudo password required to change fan settings", id="pw-title")
            yield Input(placeholder="password", password=True, id="pw-input")
            yield Label("", id="pw-error")
            with Horizontal(id="pw-buttons"):
                yield Button("Cancel", id="pw-cancel")
                yield Button("OK", id="pw-ok", variant="warning")

    def on_mount(self) -> None:
        self.query_one("#pw-input", Input).focus()

    @on(Input.Submitted, "#pw-input")
    async def _submitted(self, event: Input.Submitted) -> None:
        await self._try_submit()

    @on(Button.Pressed, "#pw-ok")
    async def _ok(self, event: Button.Pressed) -> None:
        await self._try_submit()

    @on(Button.Pressed, "#pw-cancel")
    def _cancel(self, event: Button.Pressed) -> None:
        self.dismiss(None)

    async def _try_submit(self) -> None:
        pw_input = self.query_one("#pw-input", Input)
        error = self.query_one("#pw-error", Label)
        password = pw_input.value
        if not password:
            error.update("Password can't be empty.")
            return

        ok_btn = self.query_one("#pw-ok", Button)
        cancel_btn = self.query_one("#pw-cancel", Button)
        ok_btn.disabled = True
        cancel_btn.disabled = True
        error.update("Checking...")

        result = await verify_password(password)

        if result.ok:
            self.dismiss(password)
            return

        error.update(result.message or "Authentication failed.")
        pw_input.value = ""
        pw_input.focus()
        ok_btn.disabled = False
        cancel_btn.disabled = False


class SetSpeedModal(ModalScreen[int | None]):
    """Ask for an exact fan speed percentage (0-100)."""

    DEFAULT_CSS = """
    SetSpeedModal {
        align: center middle;
    }

    #speed-dialog {
        width: 44;
        height: auto;
        border: round $accent;
        background: $panel;
        padding: 1 2;
    }

    #speed-title {
        text-style: bold;
        width: 100%;
        content-align: center middle;
        padding-bottom: 1;
    }

    #speed-error {
        color: $error;
        height: 1;
        padding-top: 1;
    }

    #speed-buttons {
        padding-top: 1;
        align: right middle;
        height: auto;
    }

    #speed-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS = [("escape", "cancel", "Cancel")]

    def action_cancel(self) -> None:
        self.dismiss(None)

    def compose(self) -> ComposeResult:
        with Vertical(id="speed-dialog"):
            yield Label("Set fan speed (0-100%)", id="speed-title")
            yield Input(placeholder="e.g. 65", id="speed-input", type="integer")
            yield Label("", id="speed-error")
            with Horizontal(id="speed-buttons"):
                yield Button("Cancel", id="speed-cancel")
                yield Button("Set", id="speed-ok", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#speed-input", Input).focus()

    @on(Input.Submitted, "#speed-input")
    def _submitted(self, event: Input.Submitted) -> None:
        self._try_submit()

    @on(Button.Pressed, "#speed-ok")
    def _ok(self, event: Button.Pressed) -> None:
        self._try_submit()

    @on(Button.Pressed, "#speed-cancel")
    def _cancel(self, event: Button.Pressed) -> None:
        self.dismiss(None)

    def _try_submit(self) -> None:
        raw = self.query_one("#speed-input", Input).value.strip()
        error = self.query_one("#speed-error", Label)
        try:
            pct = int(raw)
        except ValueError:
            error.update("Enter a whole number between 0 and 100.")
            return
        if not (0 <= pct <= 100):
            error.update("Must be between 0 and 100.")
            return
        self.dismiss(pct)


class PowerCapModal(ModalScreen[float | None]):
    """Ask for a hardware-bounded power cap in watts."""

    DEFAULT_CSS = """
    PowerCapModal { align: center middle; }
    #power-dialog {
        width: 48; height: auto; border: round $accent;
        background: $panel; padding: 1 2;
    }
    #power-title { text-style: bold; padding-bottom: 1; }
    #power-error { color: $error; height: 1; padding-top: 1; }
    #power-buttons { padding-top: 1; align: right middle; height: auto; }
    #power-buttons Button { margin-left: 1; }
    """

    BINDINGS = [("escape", "cancel", "Cancel")]

    def action_cancel(self) -> None:
        self.dismiss(None)

    def compose(self) -> ComposeResult:
        with Vertical(id="power-dialog"):
            yield Label("Set power cap (watts)", id="power-title")
            yield Input(placeholder="e.g. 220", id="power-input", type="number")
            yield Label("", id="power-error")
            with Horizontal(id="power-buttons"):
                yield Button("Cancel", id="power-cancel")
                yield Button("Set", id="power-ok", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#power-input", Input).focus()

    @on(Input.Submitted, "#power-input")
    def _submitted(self, event: Input.Submitted) -> None:
        self._try_submit()

    @on(Button.Pressed, "#power-ok")
    def _ok(self, event: Button.Pressed) -> None:
        self._try_submit()

    @on(Button.Pressed, "#power-cancel")
    def _cancel(self, event: Button.Pressed) -> None:
        self.dismiss(None)

    def _try_submit(self) -> None:
        raw = self.query_one("#power-input", Input).value.strip()
        error = self.query_one("#power-error", Label)
        try:
            watts = float(raw)
        except ValueError:
            error.update("Enter a power cap in watts.")
            return
        if not math.isfinite(watts) or watts <= 0:
            error.update("Power cap must be a finite positive number.")
            return
        self.dismiss(watts)


class HwmonMissingApp(App):
    """Minimal fallback app shown when no amdgpu hwmon device is found."""

    CSS = """
    Screen {
        align: center middle;
    }
    #box {
        width: 70;
        border: round $error;
        padding: 1 2;
    }
    #title {
        text-style: bold;
        color: $error;
        padding-bottom: 1;
    }
    """
    BINDINGS = [("q", "quit", "Quit"), ("ctrl+c", "quit", "Quit")]

    def __init__(self, message: str) -> None:
        super().__init__()
        self._message = message

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Static("GPU Control Panel: no amdgpu GPU found", id="title")
            yield Static(self._message)
            yield Static("\nPress q to quit.")


class GateModal(ModalScreen[None]):
    """Gate lock and audit: who asked for a model, block or unload it."""

    DEFAULT_CSS = """
    GateModal { align: center middle; }
    #gate-dialog {
        width: 100; max-width: 98%; height: auto; max-height: 90%;
        border: round $accent; background: $panel; padding: 1 2;
    }
    #gate-title { text-style: bold; }
    #gate-events { height: auto; max-height: 20; padding-top: 1; }
    #gate-msg { height: 1; padding-top: 1; color: $warning; }
    """

    BINDINGS = [
        ("escape", "close", "Close"),
        ("g", "close", "Close"),
        ("n", "lock_none", "Lock all loads"),
        ("m", "lock_model", "Lock to loaded model"),
        ("r", "release", "Release lock"),
        ("u", "unload", "Unload model"),
        ("x", "restart_now", "Restart model now"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._confirm_unload = False
        self._confirm_restart = False

    def compose(self) -> ComposeResult:
        with Vertical(id="gate-dialog"):
            yield Label("Gate: who loads models", id="gate-title")
            yield Static("", id="gate-state")
            yield Static("", id="gate-events")
            yield Label(
                "n = lock all loads  m = lock to loaded model  r = release\n"
                "u = unload now (press twice)  x = restart now (press twice)  esc = close",
                id="gate-help",
            )
            yield Label("", id="gate-msg")

    def on_mount(self) -> None:
        self.refresh_info()
        self.set_interval(2.0, self.refresh_info)

    def refresh_info(self) -> None:
        """Fetch gate state off the UI thread and apply the result back."""
        self.run_worker(self._refresh_info_async, thread=True, group="gate-info", exclusive=True)

    async def _refresh_info_async(self) -> None:
        from . import gatelock

        try:
            info = await asyncio.to_thread(gatelock.fetch_gate)
        except Exception as exc:  # pragma: no cover - defensive
            info = None
            self.app.call_from_thread(self._say, f"Gate fetch failed: {exc}")
        if info is None:
            return
        lock = info.lock if info.reachable else gatelock.read_lock()
        lines = [f"Lock file: {gatelock.lock_label(lock)}"]
        if not info.reachable:
            lines.append(f"Gate unreachable: {info.error}")
        else:
            lines.append(f"Loaded model: {info.loaded_model or 'none'}")
            if not info.has_events:
                lines.append("This gate runs old code: restart strata-gate to enforce the lock.")
        events = [gatelock.format_event(e) for e in info.events[:15]]
        body = "\n".join(events) if events else "No swap, load or blocked events recorded."
        self.app.call_from_thread(self._apply_info, info, "\n".join(lines), body)

    def _apply_info(self, info, state_text: str, events_text: str) -> None:
        self.query_one("#gate-state", Static).update(state_text)
        self.query_one("#gate-events", Static).update(events_text)
        self._info = info

    def _say(self, text: str) -> None:
        self.query_one("#gate-msg", Label).update(text)

    def action_close(self) -> None:
        self.dismiss(None)

    def action_lock_none(self) -> None:
        self._lock_value = "none"
        self.run_worker(self._lock_async, thread=True, group="gate-lock", exclusive=True)

    def action_lock_model(self) -> None:
        model = getattr(self, "_info", None) and self._info.loaded_model
        if not model:
            self._say("No model is loaded: use n to block every load.")
            return
        self._lock_value = model
        self.run_worker(self._lock_async, thread=True, group="gate-lock", exclusive=True)

    def action_release(self) -> None:
        self._lock_value = None
        self.run_worker(self._lock_async, thread=True, group="gate-lock", exclusive=True)

    async def _lock_async(self) -> None:
        from . import gatelock

        value = getattr(self, "_lock_value", "none")
        await asyncio.to_thread(gatelock.write_lock, value)
        self._confirm_unload = False
        if value == "none":
            self.app.call_from_thread(self._say, "Locked: no client can load or swap a model.")
        elif value is None:
            self.app.call_from_thread(self._say, "Lock released.")
        else:
            self.app.call_from_thread(self._say, f"Locked to {value}.")
        self.app.call_from_thread(self.refresh_info)

    def action_unload(self) -> None:
        if not self._confirm_unload:
            self._confirm_unload = True
            self._say("This stops the loaded model and any running request. Press u again.")
            return
        self._confirm_unload = False
        self.run_worker(self._unload_async, thread=True, group="gate-unload", exclusive=True)

    async def _unload_async(self) -> None:
        from . import gatelock

        error = await asyncio.to_thread(gatelock.unload_models)
        self.app.call_from_thread(self._say, f"Unload failed: {error}" if error else "Unload requested.")
        self.app.call_from_thread(self.refresh_info)

    def action_restart_now(self) -> None:
        self._confirm_unload = False
        if not self._confirm_restart:
            self._confirm_restart = True
            self._say("This cuts any running request, then loads the model again. Press x again.")
            return
        self._confirm_restart = False
        self.run_worker(self._restart_async, thread=True, group="gate-restart", exclusive=True)

    async def _restart_async(self) -> None:
        from . import gatelock

        error = await asyncio.to_thread(gatelock.restart_now)
        self.app.call_from_thread(
            self._say,
            f"Restart failed: {error}" if error else f"Restart started (log {gatelock.RESTART_LOG}).",
        )
        self.app.call_from_thread(self.refresh_info)


class HelpModal(ModalScreen[None]):
    """Keyboard reference and jargon glossary (? / F1)."""

    DEFAULT_CSS = """
    HelpModal {
        align: center middle;
    }

    #help-dialog {
        width: 76;
        height: auto;
        max-height: 90%;
        border: round $primary-lighten-1;
        background: $panel;
        padding: 1 2;
    }

    #help-title {
        text-style: bold;
        padding-bottom: 1;
    }

    #help-body {
        height: auto;
        max-height: 100%;
        overflow-y: auto;
    }
    """

    BINDINGS = [("escape", "close", "Close"), ("question_mark", "close", "Close")]

    KEYS = [
        ("q", "quit"),
        ("?", "this help"),
        ("c", "fan curve on/off"),
        ("p", "cycle curve profile"),
        ("R", "reload curve config"),
        ("a", "firmware auto fan"),
        ("m", "manual fan mode"),
        ("+ / -", "fan ±5%"),
        ("s", "set fan %"),
        ("[ / ]", "timeframe -/+"),
        ("v", "process panel"),
        ("i", "inference tiles"),
        ("t", "cycle layout"),
        ("x", "cycle main chart"),
        ("e", "edit fan curve"),
        ("/", "filter requests / processes"),
        ("Enter", "request detail"),
        ("o / u", "sort / tree processes"),
        ("k", "terminate GPU process"),
        ("g", "gate lock panel"),
        ("Space", "freeze live view"),
        ("Tab", "next GPU (multi-GPU)"),
        ("0-9", "fan % quick set"),
    ]

    GLOSSARY = [
        ("Tdie / junction", "hottest sensor on the die; what the fan curve guards."),
        ("Edge", "generic GPU temperature reported by many drivers."),
        ("P-state", "firmware performance level (P0 max … P8 idle)."),
        ("PWM", "fan power signal, 0-255 here; 255 = full speed."),
        ("PSI", "Pressure Stall Information: CPU/RAM/IO pressure, not just usage."),
        ("GTT", "GPU memory carved from system RAM (APUs mostly)."),
        ("MoE", "Mixture-of-Experts: only some expert weights are read per token."),
        ("Prefill / decode", "prompt ingestion phase vs. token-by-token generation."),
        ("Toks/s", "tokens per second; PP = prefill, TG = text generation."),
        ("Gate lock", "gatelock: keeps model weights resident and pinned in RAM."),
    ]

    def compose(self) -> ComposeResult:
        with Vertical(id="help-dialog"):
            yield Static("gpuctl keys & terms", id="help-title")
            lines = Text()
            for key, desc in self.KEYS:
                lines.append(f"  {key:<12}", style="bold")
                lines.append(f"{desc}\n")
            lines.append("\n")
            for term, desc in self.GLOSSARY:
                lines.append(f"  {term:<16}", style="bold")
                lines.append(f"{desc}\n")
            yield Static(lines, id="help-body")

    def action_close(self) -> None:
        self.app.pop_screen()


class RequestDetailModal(ModalScreen[None]):
    """Read-only metadata and timing for one request."""

    DEFAULT_CSS = """
    RequestDetailModal { align: center middle; }
    #request-dialog {
        width: 64; height: auto; border: round $primary;
        background: $panel; padding: 1 2;
    }
    """

    def __init__(self, record) -> None:
        super().__init__()
        self.record = record

    def compose(self) -> ComposeResult:
        r = self.record
        lines = Text()
        fields = (
            ("Model", r.model), ("Client", r.client), ("Session", r.session),
            ("Kind", r.kind), ("Status", r.status), ("Started", str(r.at)),
            ("Duration", f"{r.duration_s or 0:.2f} s"),
            ("Read", f"{r.read_s or 0:.2f} s"),
            ("Decode", f"{r.decode_s or 0:.2f} s"),
            ("New tokens", str(r.output_tokens)),
            ("Reused tokens", str(r.reused_tokens)),
            ("Energy", f"{r.energy_j:.2f} J" if r.energy_j is not None else "unknown"),
            ("Mixture of experts", f"hit {r.moe_hit_rate:.1%}" if r.moe_hit_rate is not None else "unknown"),
        )
        for label, value in fields:
            lines.append(f"{label:<18}", style="bold grey62")
            lines.append(f"{value}\n")
        with Vertical(id="request-dialog"):
            yield Static("Request detail", id="request-title")
            yield Static(lines, id="request-body")
            yield Horizontal(Button("Close", id="close", variant="primary"))

    @on(Button.Pressed, "#close")
    def close(self) -> None:
        self.dismiss(None)


class RequestFilterModal(ModalScreen[str | None]):
    """Filter by model, client, session, status, or request kind."""

    DEFAULT_CSS = """
    RequestFilterModal { align: center middle; }
    #filter-dialog {
        width: 58; height: auto; border: round $accent;
        background: $panel; padding: 1 2;
    }
    """

    def __init__(
        self,
        current: str = "",
        *,
        label: str = "Request filter",
        placeholder: str = "model, client, session, status, kind",
    ) -> None:
        super().__init__()
        self.current = current
        self.label = label
        self.placeholder = placeholder

    def compose(self) -> ComposeResult:
        with Vertical(id="filter-dialog"):
            yield Label(self.label)
            yield Input(value=self.current, id="filter-input", placeholder=self.placeholder)
            yield Horizontal(
                Button("Apply", id="apply", variant="primary"),
                Button("Clear", id="clear"),
                Button("Cancel", id="cancel"),
            )

    @on(Button.Pressed, "#apply")
    def apply(self) -> None:
        self.dismiss(self.query_one("#filter-input", Input).value)

    @on(Button.Pressed, "#clear")
    def clear(self) -> None:
        self.dismiss("")

    @on(Button.Pressed, "#cancel")
    def cancel(self) -> None:
        self.dismiss(None)


class CurveCanvas(ChartView):
    """A focusable chart used by the curve editor's keyboard controls."""

    can_focus = True


class CurveEditorModal(ModalScreen[tuple[str, ...] | None]):
    """Edit breakpoints on a live chart; no hardware write happens here."""

    DEFAULT_CSS = """
    CurveEditorModal { align: center middle; }
    #curve-dialog {
        width: 62; height: auto; border: round $warning;
        background: $panel; padding: 1 2;
    }
    #curve-canvas { height: 10; width: 100%; }
    #curve-selected { height: auto; color: $text-muted; }
    #curve-help { height: auto; color: $text-muted; }
    """

    BINDINGS = [
        ("tab", "next_sensor", "Next sensor"),
        ("up", "pct_up", "Fan +1%"),
        ("down", "pct_down", "Fan -1%"),
        ("left", "temperature_down", "Temperature -1 C"),
        ("right", "temperature_up", "Temperature +1 C"),
        ("a", "add_point", "Add breakpoint"),
        ("d", "delete_point", "Delete breakpoint"),
        ("s", "save_point", "Save and reload"),
        ("enter", "save_point", "Save and reload"),
        ("escape", "close_editor", "Discard"),
    ]

    def __init__(
        self,
        sensor: str,
        points: list[list[float]],
        *,
        curves: dict[str, list[list[float]]] | None = None,
        hysteresis_c: float = 0.0,
        emergency_temp: float | None = None,
        min_spin_pct: float = 0.0,
        current_temp: float | None = None,
        current_pct: float | None = None,
    ) -> None:
        super().__init__()
        self.sensor = sensor
        self.curves = curves if curves is not None else {sensor: [list(point) for point in points]}
        self._original_curves = {
            name: [list(point) for point in curve]
            for name, curve in self.curves.items()
        }
        self.points = self.curves.setdefault(sensor, [])
        self.selected = 0
        self.hysteresis_c = float(hysteresis_c)
        self.emergency_temp = emergency_temp
        self.min_spin_pct = float(min_spin_pct)
        self.live_temp = current_temp
        self.live_pct = current_pct
        self._syncing = False
        self._saved = False

    def compose(self) -> ComposeResult:
        initial = self.points[0] if self.points else [0, 0]
        with Vertical(id="curve-dialog"):
            yield Label(f"Fan curve: {self.sensor}")
            yield CurveCanvas(id="curve-canvas")
            yield Static("", id="curve-selected")
            yield Input(value=self.sensor, id="curve-sensor", placeholder="sensor")
            yield Input(value=str(initial[0]), id="curve-temperature",
                        placeholder="temperature C")
            yield Input(value=str(initial[1]), id="curve-pwm",
                        placeholder="fan percent 0-100")
            yield Input(value="0", id="curve-index", placeholder="point index")
            yield Static(
                "Tab sensor · ↑/↓ fan % · ←/→ temperature · a/d add/delete · s save · Esc discard",
                id="curve-help",
            )
            yield Horizontal(
                Button("Save point", id="save", variant="primary"),
                Button("Reset curve", id="reset"),
                Button("Close", id="close"),
            )

    def on_mount(self) -> None:
        self._syncing = True
        try:
            self._update_canvas()
            self._update_selected()
        finally:
            self._syncing = False
        self.query_one("#curve-canvas", CurveCanvas).focus()

    def _update_selected(self) -> None:
        emergency = (
            "emergency >= " + f"{self.emergency_temp:.1f} C"
            if self.emergency_temp is not None else "emergency threshold unknown"
        )
        live = "live crosshair unavailable"
        if self.live_temp is not None and self.live_pct is not None:
            live = f"live {self.live_temp:.1f} C -> {self.live_pct:.1f}%"
        if not self.points:
            text = (
                f"{self.sensor}: no breakpoints  hysteresis +{self.hysteresis_c:.1f} C  "
                f"min spin {self.min_spin_pct:.1f}%  {live}  {emergency}"
            )
        else:
            temp, pct = self.points[self.selected]
            text = (
                f"point {self.selected + 1}/{len(self.points)}  "
                f"{float(temp):.1f} C -> {float(pct):.1f}%  "
                f"hysteresis +{self.hysteresis_c:.1f} C  "
                f"min spin {self.min_spin_pct:.1f}%  {live}  {emergency}"
            )
        self.query_one("#curve-selected", Static).update(text)

    def _update_canvas(self) -> None:
        palette = widget_palette(self)
        points = [(float(temp), float(pct)) for temp, pct in self.points]
        selected_temp = (
            points[self.selected][0]
            if points else (self.live_temp if self.live_temp is not None else 0.0)
        )
        overlay_temps = [selected_temp]
        if self.hysteresis_c:
            overlay_temps.append(selected_temp + self.hysteresis_c)
        if self.emergency_temp is not None:
            overlay_temps.append(self.emergency_temp)
        if self.live_temp is not None:
            overlay_temps.append(self.live_temp)
        all_points = points + [(temp, 0) for temp in overlay_temps]
        x_min = min(temp for temp, _ in all_points) - 1
        x_max = max(temp for temp, _ in all_points) + 1
        events = []
        labels = []
        if points:
            events.append(EventMarker(selected_temp, "selected", palette["border_warn"]))
            labels.append((selected_temp, "selected"))
        if self.hysteresis_c:
            temp = selected_temp + self.hysteresis_c
            events.append(EventMarker(temp, "hysteresis", palette["sig_edge"]))
            labels.append((temp, "hyst"))
        if self.emergency_temp is not None:
            events.append(EventMarker(self.emergency_temp, "emergency", palette["border_crit"]))
            labels.append((self.emergency_temp, "emerg"))
        if self.live_temp is not None:
            events.append(EventMarker(self.live_temp, "now", palette["text_primary"]))
            labels.append((self.live_temp, "now"))
        thresholds = [Threshold(100, palette["border_crit"])]
        if self.min_spin_pct > 0:
            thresholds.append(Threshold(self.min_spin_pct, palette["border_warn"]))
        if self.live_pct is not None:
            thresholds.append(Threshold(self.live_pct, palette["text_primary"]))
        self.query_one("#curve-canvas", CurveCanvas).set_series(
            [Series(points, palette["sig_edge"], palette["bg_pill"])],
            x_range=(x_min, x_max),
            y_range=(0, 100),
            title=Text(f"{self.sensor}: {len(points)} breakpoints"),
            x_labels=labels,
            y_fmt=lambda value: f"{value:.0f}%",
            thresholds=thresholds,
            events=events,
        )

    def _sync_inputs(self) -> None:
        self._syncing = True
        try:
            if self.points:
                temp, pct = self.points[self.selected]
                values = (str(temp), str(pct), str(self.selected))
            else:
                values = ("0", "0", "0")
            self.query_one("#curve-temperature", Input).value = values[0]
            self.query_one("#curve-pwm", Input).value = values[1]
            self.query_one("#curve-index", Input).value = values[2]
        finally:
            self._syncing = False

    def _change_selection(self, delta: int) -> None:
        if not self.points:
            return
        self.selected = (self.selected + delta) % len(self.points)
        self._sync_inputs()
        self._update_canvas()
        self._update_selected()

    def _adjust(self, temp_delta: int = 0, pct_delta: int = 0) -> None:
        if not self.points:
            return
        temp, pct = self.points[self.selected]
        self.points[self.selected] = [
            float(temp) + temp_delta,
            max(0.0, min(100.0, float(pct) + pct_delta)),
        ]
        self._sync_inputs()
        self._update_canvas()
        self._update_selected()

    def action_temperature_down(self) -> None:
        self._adjust(temp_delta=-1)

    def action_temperature_up(self) -> None:
        self._adjust(temp_delta=1)

    def action_pct_down(self) -> None:
        self._adjust(pct_delta=-1)

    def action_pct_up(self) -> None:
        self._adjust(pct_delta=1)

    def _set_sensor(self, sensor: str) -> None:
        self.sensor = sensor
        self.points = self.curves.setdefault(sensor, [])
        self.selected = 0
        self._syncing = True
        try:
            self.query_one("#curve-sensor", Input).value = sensor
        finally:
            self._syncing = False
        self._sync_inputs()
        self._update_canvas()
        self._update_selected()

    def action_next_sensor(self) -> None:
        order = ("junction", "mem", "edge")
        try:
            index = order.index(self.sensor)
        except ValueError:
            index = 0
        self._set_sensor(order[(index + 1) % len(order)])

    def action_add_point(self) -> None:
        if not self.points:
            temp = self.live_temp if self.live_temp is not None else 0.0
            pct = self.live_pct if self.live_pct is not None else self.min_spin_pct
            self.points.append([float(temp), float(pct)])
            self.selected = 0
        else:
            temp, pct = self.points[self.selected]
            if self.selected + 1 < len(self.points):
                next_temp = float(self.points[self.selected + 1][0])
                new_temp = (float(temp) + next_temp) / 2
            else:
                new_temp = float(temp) + 1
            self.points.insert(self.selected + 1, [new_temp, float(pct)])
            self.selected += 1
        self._sync_inputs()
        self._update_canvas()
        self._update_selected()

    def action_delete_point(self) -> None:
        if not self.points:
            return
        del self.points[self.selected]
        self.selected = min(self.selected, len(self.points) - 1) if self.points else 0
        self._sync_inputs()
        self._update_canvas()
        self._update_selected()

    def update_live(self, temp: float | None, pct: float | None) -> None:
        self.live_temp = temp
        self.live_pct = pct
        self._update_canvas()
        self._update_selected()

    def action_save_point(self) -> None:
        self.save()

    def action_close_editor(self) -> None:
        self.close()

    @on(Input.Changed, "#curve-sensor")
    def sensor_changed(self, event: Input.Changed) -> None:
        sensor = event.value.strip()
        if self._syncing or sensor == self.sensor or sensor not in ("junction", "mem", "edge"):
            return
        self._set_sensor(sensor)

    @on(Input.Changed, "#curve-temperature")
    @on(Input.Changed, "#curve-pwm")
    @on(Input.Changed, "#curve-index")
    def input_changed(self, _event: Input.Changed) -> None:
        if self._syncing or not self.points:
            return
        try:
            index = int(self.query_one("#curve-index", Input).value)
            temp = float(self.query_one("#curve-temperature", Input).value)
            pct = float(self.query_one("#curve-pwm", Input).value)
        except (ValueError, TypeError):
            return
        if not 0 <= index < len(self.points) or not math.isfinite(temp) or not math.isfinite(pct):
            return
        if not 0 <= pct <= 100:
            return
        self.selected = index
        self.points[index] = [temp, pct]
        self._update_canvas()
        self._update_selected()

    @on(Button.Pressed, "#save")
    def save(self) -> None:
        try:
            temp = float(self.query_one("#curve-temperature", Input).value)
            pct = float(self.query_one("#curve-pwm", Input).value)
            index = int(self.query_one("#curve-index", Input).value)
        except (ValueError, TypeError):
            self.app.notify("Enter a numeric temperature, percentage, and index.", severity="error")
            return
        if not math.isfinite(temp) or not math.isfinite(pct) or not 0 <= pct <= 100:
            self.app.notify("Temperature must be finite and fan percent must be 0-100.", severity="error")
            return
        if not self.points or index < 0 or index >= len(self.points):
            self.app.notify("Point index is outside this curve.", severity="error")
            return
        self.points[index] = [temp, pct]
        for name, curve in self.curves.items():
            if not curve:
                self.app.notify(f"{name} needs at least one breakpoint.", severity="error")
                return
            previous_temp = None
            for point_temp, point_pct in curve:
                if not math.isfinite(point_temp) or not math.isfinite(point_pct) or not 0 <= point_pct <= 100:
                    self.app.notify(f"{name} contains an invalid breakpoint.", severity="error")
                    return
                if previous_temp is not None and point_temp <= previous_temp:
                    self.app.notify(f"{name} temperatures must remain ascending.", severity="error")
                    return
                previous_temp = point_temp
        self._saved = True
        self.dismiss((self.sensor, "save", "0", "0"))

    @on(Button.Pressed, "#reset")
    def reset(self) -> None:
        self.dismiss((self.sensor, "reset", "0", "0"))

    @on(Button.Pressed, "#close")
    def close(self) -> None:
        if not self._saved:
            self.curves.clear()
            self.curves.update({
                name: [list(point) for point in curve]
                for name, curve in self._original_curves.items()
            })
        self.dismiss(None)


class KillProcessModal(ModalScreen[bool]):
    """Confirm the explicitly selected signal before signalling a PID."""

    DEFAULT_CSS = """
    KillProcessModal { align: center middle; }
    #kill-dialog {
        width: 58; height: auto; border: round $error;
        background: $panel; padding: 1 2;
    }
    """

    def __init__(
        self, pid: int, command: str, sig: int = signal.SIGTERM, final: bool = True
    ) -> None:
        super().__init__()
        self.pid = pid
        self.command = command
        self.sig = sig
        self.final = final

    @property
    def signal_name(self) -> str:
        if self.sig == signal.SIGKILL:
            return "SIGKILL"
        if self.sig == signal.SIGTERM:
            return "SIGTERM"
        return str(self.sig)

    def compose(self) -> ComposeResult:
        with Vertical(id="kill-dialog"):
            yield Label(
                f"{'Confirm again' if not self.final else 'Terminate'} GPU process {self.pid}?"
            )
            yield Static(self.command, id="kill-command")
            yield Label(
                f"This sends {self.signal_name}. The process may handle or ignore it."
            )
            yield Horizontal(
                Button("Confirm", id="terminate", variant="error"),
                Button("Cancel", id="cancel"),
            )

    @on(Button.Pressed, "#terminate")
    def terminate(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#cancel")
    def cancel(self) -> None:
        self.dismiss(False)

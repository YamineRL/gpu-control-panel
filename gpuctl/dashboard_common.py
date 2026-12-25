"""Shared constants and text helpers for dashboard widgets."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

from rich.text import Text
from textual.theme import BUILTIN_THEMES, Theme

from .host import HostSample
from .hwmon import Sample

# Semantic design tokens shared by the widgets and the stylesheet.  Keeping
# these in one place is what lets a theme change without scattering RGB values
# through the dashboard.
OBSIDIAN_TOKENS = {
    "bg_canvas": "#0d1117",
    "bg_surface": "#131922",
    "bg_pill": "#1c2330",
    "bg_pill_active": "#23354d",
    "border_muted": "#2b3340",
    "border_focus": "#58a6ff",
    "border_warn": "#ff9a3c",
    "border_crit": "#ff4d5e",
    "text_primary": "#e6edf3",
    "text_muted": "#8b949e",
    "text_dim": "#6e7681",
    "sig_speed": "#3fb950",
    "sig_edge": "#38d6f5",
    "sig_junction": "#ff9a3c",
    "sig_mem": "#e070ff",
    "sig_memory": "#58a6ff",
    "sig_power": "#e3b341",
    "sig_fan": "#39c5cf",
}
THEME_CYCLE = (
    "obsidian",
    "textual-dark",
    "nord",
    "dracula",
    "high-contrast",
    "colorblind-safe",
    "textual-light",
)


def _tokens(**changes: str) -> dict[str, str]:
    tokens = dict(OBSIDIAN_TOKENS)
    tokens.update(changes)
    return tokens


# Each entry contains the same keys, so CSS and Rich rendering never depend on
# a dark-only fallback.  The built-in themes retain their own Textual colors;
# these variables are the semantic dashboard palette layered on top.
THEME_PALETTES = {
    "obsidian": OBSIDIAN_TOKENS,
    "textual-dark": _tokens(
        bg_canvas="#000000", bg_surface="#101014", bg_pill="#18181d",
        bg_pill_active="#292934", border_muted="#2b2b33",
        text_primary="#e8e8ef", text_muted="#a0a0aa", text_dim="#70707a",
        sig_speed="#7ee787", sig_edge="#79c0ff", sig_junction="#ffa657",
        sig_mem="#d2a8ff", sig_memory="#79c0ff", sig_power="#e3b341",
        sig_fan="#56d4dd",
    ),
    "nord": _tokens(
        bg_canvas="#2e3440", bg_surface="#3b4252", bg_pill="#434c5e",
        bg_pill_active="#4c566a", border_muted="#4c566a",
        border_focus="#88c0d0", border_warn="#ebcb8b", border_crit="#bf616a",
        text_primary="#eceff4", text_muted="#d8dee9", text_dim="#a5adbd",
        sig_speed="#a3be8c", sig_edge="#88c0d0", sig_junction="#ebcb8b",
        sig_mem="#b48ead", sig_memory="#81a1c1", sig_power="#ebcb8b",
        sig_fan="#8fbcbb",
    ),
    "dracula": _tokens(
        bg_canvas="#282a36", bg_surface="#343746", bg_pill="#44475a",
        bg_pill_active="#50555f", border_muted="#44475a",
        border_focus="#bd93f9", border_warn="#ffb86c", border_crit="#ff5555",
        text_primary="#f8f8f2", text_muted="#bfbfbf", text_dim="#6272a4",
        sig_speed="#50fa7b", sig_edge="#8be9fd", sig_junction="#ffb86c",
        sig_mem="#bd93f9", sig_memory="#8be9fd", sig_power="#f1f1f0",
        sig_fan="#8be9fd",
    ),
    "high-contrast": _tokens(
        bg_canvas="#000000", bg_surface="#101010", bg_pill="#181818",
        bg_pill_active="#303030", border_muted="#606060",
        border_focus="#ffff00", border_warn="#ffff00", border_crit="#ff0000",
        text_primary="#ffffff", text_muted="#ffffff", text_dim="#c0c0c0",
        sig_speed="#00ff00", sig_edge="#00ffff", sig_junction="#ffff00",
        sig_mem="#ff00ff", sig_memory="#00ffff", sig_power="#ffff00",
        sig_fan="#00ffff",
    ),
    "colorblind-safe": _tokens(
        bg_canvas="#111827", bg_surface="#1f2937", bg_pill="#374151",
        bg_pill_active="#4b5563", border_muted="#4b5563",
        border_focus="#56b4e9", border_warn="#e69f00", border_crit="#d55e00",
        text_primary="#f3f4f6", text_muted="#d1d5db", text_dim="#9ca3af",
        sig_speed="#009e73", sig_edge="#56b4e9", sig_junction="#e69f00",
        sig_mem="#cc79a7", sig_memory="#0072b2", sig_power="#f0e442",
        sig_fan="#56b4e9",
    ),
    "textual-light": _tokens(
        bg_canvas="#ffffff", bg_surface="#f3f4f6", bg_pill="#e5e7eb",
        bg_pill_active="#dbeafe", border_muted="#d1d5db",
        border_focus="#2563eb", border_warn="#b45309", border_crit="#b91c1c",
        text_primary="#111827", text_muted="#4b5563", text_dim="#6b7280",
        sig_speed="#15803d", sig_edge="#0369a1", sig_junction="#b45309",
        sig_mem="#7e22ce", sig_memory="#1d4ed8", sig_power="#92400e",
        sig_fan="#0f766e",
    ),
}


def _with_signal_aliases(tokens: dict[str, str]) -> dict[str, str]:
    """Add widget-friendly names without duplicating the semantic tokens."""
    return {
        **tokens,
        "edge": tokens["sig_edge"],
        "junction": tokens["sig_junction"],
        "mem": tokens["sig_mem"],
        "fan": tokens["sig_fan"],
        "power": tokens["sig_power"],
        "memory": tokens["sig_memory"],
        "speed": tokens["sig_speed"],
        "prefill": tokens["sig_memory"],
        "busy": tokens["sig_speed"],
        "link": tokens["sig_fan"],
        "cpu": tokens["sig_junction"],
        "disk": tokens["text_muted"],
        "crit": tokens["border_crit"],
        "warn": tokens["border_warn"],
        "ram_used": tokens["sig_mem"],
        "ram_cache": tokens["sig_memory"],
        "swap": tokens["sig_power"],
        "engine_own": tokens["sig_junction"],
        "engine_cache": tokens["sig_fan"],
    }


THEME_PALETTES = {
    name: _with_signal_aliases(tokens) for name, tokens in THEME_PALETTES.items()
}


def signal_palette(theme_name: str) -> dict[str, str]:
    """Return the active theme's chart, signal, and alert colors."""
    return THEME_PALETTES.get(theme_name, THEME_PALETTES["obsidian"])


def widget_palette(widget) -> dict[str, str]:
    """Resolve a widget palette, including standalone widget unit tests."""
    try:
        theme_name = widget.app.theme
    except Exception:
        theme_name = "obsidian"
    return signal_palette(theme_name)


# A descriptive alias for callers that prefer to make the resolution explicit.
theme_palette = signal_palette


CUSTOM_THEMES = {
    "obsidian": Theme(
        name="obsidian", primary=OBSIDIAN_TOKENS["sig_edge"],
        secondary=OBSIDIAN_TOKENS["sig_memory"], warning=OBSIDIAN_TOKENS["border_warn"],
        error=OBSIDIAN_TOKENS["border_crit"], success=OBSIDIAN_TOKENS["sig_speed"],
        accent=OBSIDIAN_TOKENS["border_focus"], foreground=OBSIDIAN_TOKENS["text_primary"],
        background=OBSIDIAN_TOKENS["bg_canvas"], surface=OBSIDIAN_TOKENS["bg_surface"],
        panel=OBSIDIAN_TOKENS["bg_pill"], boost=OBSIDIAN_TOKENS["bg_pill_active"],
        dark=True, variables=OBSIDIAN_TOKENS,
    ),
    "high-contrast": Theme(
        name="high-contrast", primary="#ffff00", secondary="#00ffff",
        warning="#ffff00", error="#ff0000", success="#00ff00", accent="#ffff00",
        foreground="#ffffff", background="#000000", surface="#101010", panel="#181818",
        boost="#303030", dark=True, variables=THEME_PALETTES["high-contrast"],
    ),
    "colorblind-safe": Theme(
        name="colorblind-safe", primary="#56b4e9", secondary="#0072b2",
        warning="#e69f00", error="#d55e00", success="#009e73", accent="#56b4e9",
        foreground="#f3f4f6", background="#111827", surface="#1f2937", panel="#374151",
        boost="#4b5563", dark=True, variables=THEME_PALETTES["colorblind-safe"],
    ),
}


def register_dashboard_themes(app) -> None:
    """Register custom themes and add semantic variables to built-in themes.

    Textual overrides a same-named registration, so copying a built-in Theme
    preserves its colors while making the dashboard variables available in
    every layout.  No theme is a CSS-only approximation.
    """
    for name, base in BUILTIN_THEMES.items():
        palette = THEME_PALETTES.get(name)
        if palette is None:
            palette = _with_signal_aliases(_tokens(
                bg_canvas=base.background or OBSIDIAN_TOKENS["bg_canvas"],
                bg_surface=base.surface or OBSIDIAN_TOKENS["bg_surface"],
                bg_pill=base.panel or OBSIDIAN_TOKENS["bg_pill"],
                bg_pill_active=base.boost or OBSIDIAN_TOKENS["bg_pill_active"],
                border_focus=base.primary,
                text_primary=base.foreground or OBSIDIAN_TOKENS["text_primary"],
                text_muted=base.foreground or OBSIDIAN_TOKENS["text_muted"],
                sig_speed=base.success or base.primary,
                sig_edge=base.primary,
                sig_junction=base.warning or base.primary,
                sig_mem=base.secondary or base.primary,
                sig_memory=base.accent or base.primary,
                sig_power=base.warning or base.primary,
                sig_fan=base.secondary or base.primary,
            ))
        app.register_theme(replace(base, variables={**base.variables, **palette}))
    for theme in CUSTOM_THEMES.values():
        app.register_theme(theme)

GIB = 1024 ** 3
MIB = 1024 ** 2
# Sparklines show the last two minutes, the same window the tiles always had.
SPARK_SPAN = 120.0
BAR_WIDTH = 12

SPEED_LINE = "spring_green2"
SPEED_FILL = (0, 60, 40)
TEMP_LINE = "#ff9a3c"
TEMP_FILL = (56, 26, 8)
PREFILL_COLOR = "#5fafff"
POWER_LINE = "#f5c56b"
POWER_FILL = (52, 40, 8)
BUSY_LINE = "#5aa9ff"
BUSY_FILL = (0, 34, 60)
VRAM_LINE = "#b48cff"
VRAM_FILL = (40, 22, 66)
LINK_LINE = "#7fd6c8"
LINK_FILL = (0, 44, 40)
CPU_LINE = "#f28b82"
CPU_FILL = (56, 16, 14)
DISK_LINE = "#c0cad4"
DISK_FILL = (34, 40, 46)
FAN_LINE = "#56c8e8"
FAN_FILL = (0, 40, 52)


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _fmt_gb(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "--"
    return f"{value:,.{digits}f}"


def _fmt_rate(value: float | None, unit: str = "/s") -> str:
    """Bytes per second as KB/s, MB/s or GB/s."""
    if value is None:
        return "--"
    if value >= GIB:
        return f"{value / GIB:,.1f} GB{unit}"
    if value >= MIB:
        return f"{value / MIB:,.1f} MB{unit}"
    return f"{value / 1024:,.0f} KB{unit}"


def _temp_style(
    value: float | None, crit: float | None, palette: dict[str, str] | None = None
) -> str:
    palette = palette or signal_palette("obsidian")
    if value is None:
        return palette["text_dim"]
    if crit:
        ratio = value / crit
        if ratio >= 0.95:
            return "bold " + palette["border_crit"]
        if ratio >= 0.80:
            return "bold " + palette["border_warn"]
    return "bold " + palette["sig_speed"]


def _bar(
    pct: float | None, width: int = BAR_WIDTH, style: str = "", track_style: str = "grey30"
) -> Text:
    """A block bar. No percentage, no fill: the caller says what it means."""
    text = Text()
    if pct is None:
        text.append("░" * width, style=track_style)
        return text
    filled = round(width * _clamp(pct) / 100.0)
    text.append("█" * filled, style=style or "green")
    if filled < width:
        text.append("░" * (width - filled), style=track_style)
    return text


def _series(
    points: Sequence[tuple[float, float | None]],
) -> list[tuple[float, float]]:
    return [(t, v) for t, v in points if v is not None]


def _pick(samples: Sequence[Sample], attr: str) -> list[tuple[float, float | None]]:
    return [(sample.t, getattr(sample, attr, None)) for sample in samples]


def _pick_host(
    samples: Sequence[HostSample], attr: str
) -> list[tuple[float, float | None]]:
    return [(sample.t, getattr(sample, attr, None)) for sample in samples]


def _window_range(values: Sequence[float], pad: float) -> tuple[float, float]:
    """Visible low/high plus a little air, or a sane band when there is none."""
    usable = [v for v in values if math.isfinite(v)]
    if not usable:
        return 0.0, 1.0
    low, high = min(usable), max(usable)
    if high - low < pad:
        mid = (high + low) / 2
        return mid - pad, mid + pad
    return low - pad, high + pad


def _share_pct(value: float) -> float:
    """Accept either a fraction or an already-percentage API field."""
    return value * 100 if 0 <= value <= 1 else value


def _short_model(name: str) -> str:
    base = name.rsplit("/", 1)[-1]
    if base.lower().endswith(".gguf"):
        base = base[: -len(".gguf")]
    return base if len(base) <= 40 else base[:39] + "…"

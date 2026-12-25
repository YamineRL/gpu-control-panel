"""CPU load and host memory panel."""

from __future__ import annotations

import math

from rich.text import Text
from textual.widgets import Static

from .dashboard_common import GIB, _bar, _fmt_gb, widget_palette
from .host import HostSample

class HostPanel(Static):
    """One-row grouped CPU equalizer plus a compact memory/swap line."""

    DEFAULT_CSS = """
    HostPanel {
        height: 4;
        width: 1fr;
        border: round $border-blurred;
        padding: 0 1;
        background: $panel;
    }
    HostPanel.alert-warn {
        border: round $warning;
    }
    HostPanel.alert-crit {
        border: round $error;
    }
    """

    CELL_MIN = 22  # "11 ████████████  100%" plus a gap

    def __init__(self, **kwargs) -> None:
        super().__init__(markup=False, **kwargs)
        self.border_title = "CPU · memory"
        self._host = HostSample()

    def update_host(self, host: HostSample) -> None:
        self._host = host
        self.border_title = self._title(host)
        full = host.memory_full_psi10
        if full is None:
            full = host.memory_full_psi60
        self.set_class(full is not None and full > 0.20, "alert-crit")
        self.set_class(full is not None and 0.05 < full <= 0.20, "alert-warn")
        self.update(self._body(self.content_size.width or 80))

    def on_resize(self) -> None:
        self.update(self._body(self.content_size.width or 80))

    @staticmethod
    def _title(host: HostSample) -> str:
        parts = ["CPU"]
        if host.cpu_pct is not None:
            parts.append(f"{host.cpu_pct:.0f}%")
        if host.cores:
            parts.append(f"{host.cores}c/{host.threads}t")
        if host.load1 is not None:
            parts.append(f"load {host.load1:.2f}")
        return " · ".join(parts)

    def _body(self, width: int) -> Text:
        host = self._host
        out = Text(no_wrap=True, overflow="crop")
        out += self._equalizer(host.core_pcts or [], max(1, width))
        out.append("\n")
        out += self._compact_memory_line()
        return out

    def _equalizer(self, cores: list[float | None], width: int) -> Text:
        """Scale 4..64+ threads into one row, averaging when necessary."""
        palette = widget_palette(self)
        if not cores:
            return Text("CPU --", style=palette["text_dim"])
        count = max(1, min(width, len(cores)))
        group = max(1, math.ceil(len(cores) / count))
        values = []
        for start in range(0, len(cores), group):
            chunk = cores[start:start + group]
            present = [value for value in chunk if value is not None]
            values.append(sum(present) / len(present) if present else None)
        glyphs = "▁▂▃▄▅▆▇█"
        out = Text(no_wrap=True, overflow="crop")
        for index, value in enumerate(values):
            if value is None:
                glyph = " "
                style = palette["text_dim"]
            else:
                glyph = glyphs[max(0, min(7, round(value / 100 * 7)))]
                style = palette["border_crit"] if value >= 85 else palette["border_warn"] if value >= 50 else palette["sig_speed"]
            out.append(glyph, style=style)
            # When there is room, mark each four-core group without adding a row.
            if index % 4 == 0 and len(values) <= width // 4:
                out.append(f"{index * group:02d}", style=palette["text_muted"])
        return out

    def _compact_memory_line(self) -> Text:
        host = self._host
        palette = widget_palette(self)
        line = Text(no_wrap=True, overflow="crop")
        line.append("RAM ", style=palette["text_dim"])
        if host.ram_total and host.ram_used is not None:
            line.append(f"{_fmt_gb(host.ram_used / GIB)}/{_fmt_gb(host.ram_total / GIB)} GiB",
                        style=palette["ram_used"])
            if host.ram_cache:
                line.append(f"  cache {_fmt_gb(host.ram_cache / GIB)}", style=palette["ram_cache"])
        else:
            line.append("n/a", style=palette["text_dim"])
        if host.swap_total:
            line.append(f"  SWAP {_fmt_gb((host.swap_used or 0) / GIB)}/{_fmt_gb(host.swap_total / GIB)}",
                        style=palette["swap"])
        full = host.memory_full_psi10 if host.memory_full_psi10 is not None else host.memory_full_psi60
        if full is not None:
            style = palette["border_crit"] if full > 0.20 else palette["border_warn"] if full > 0.05 else palette["sig_speed"]
            line.append(f"  PSI {full:.1%}", style=style)
        if host.disk_read_bps is not None:
            line.append(f"  disk {host.disk_read_bps / 1e6:.1f} MB/s", style=palette["disk"])
        return line

    def _ram_line(self, width: int) -> Text:
        host = self._host
        palette = widget_palette(self)
        line = Text()
        line.append("RAM  ", style="grey62")
        total = host.ram_total
        if not total or host.ram_used is None:
            line.append("n/a", style="grey30")
            return line
        used = host.ram_used
        cache = min(host.ram_cache or 0, max(0, total - used))
        # HostSource collects the engine's cgroup counters on its worker. Do
        # not walk /proc or cgroups again while painting the dashboard.
        e_own = min(host.engine_own if host.engine_own is not None else host.cgroup_anon or 0, used)
        e_cache = min(host.engine_cache if host.engine_cache is not None else host.cgroup_file or 0, cache)
        used -= e_own
        cache -= e_cache
        free = max(0, total - used - cache - e_own - e_cache)
        legend = Text()
        name = host.engine_name
        cap = host.engine_cap or host.cgroup_max or 0
        if name:
            legend.append(f" {name} {_fmt_gb((e_own + e_cache) / GIB)}", style=palette["engine_cache"])
            legend.append(f" (own {_fmt_gb(e_own / GIB)}", style=palette["engine_own"])
            legend.append(f" experts {_fmt_gb(e_cache / GIB)}", style=palette["engine_cache"])
            legend.append(f", cap {_fmt_gb(cap / GIB, 0)})" if cap else ")", style="grey62")
        legend.append(f"  used {_fmt_gb(used / GIB)}", style=palette["ram_used"])
        legend.append(f"  cache {_fmt_gb(cache / GIB)}", style=palette["ram_cache"])
        legend.append(f"  free {_fmt_gb(free / GIB)}", style="grey62")
        legend.append(f" / {_fmt_gb(total / GIB, 0)} GB", style="grey62")
        bar_width = max(8, width - 5 - len(legend.plain))
        cells = []
        left = bar_width
        for part, style in (
            (e_own, palette["engine_own"]), (e_cache, palette["engine_cache"]),
            (used, palette["ram_used"]), (cache, palette["ram_cache"]),
        ):
            n = min(left, round(bar_width * part / total))
            cells.append((n, style))
            left -= n
        for n, style in cells:
            line.append("█" * n, style=style)
        line.append("░" * left, style="grey30")
        line += legend
        return line

    def _psi_line(self, width: int) -> Text:
        """Pressure, zram compression, and the engine cgroup in one panel."""
        host = self._host
        palette = widget_palette(self)
        out = Text(no_wrap=True, overflow="crop")
        some = host.memory_psi10
        full = host.memory_full_psi10
        if some is None:
            some = host.memory_psi60
        if full is None:
            full = host.memory_full_psi60
        if some is not None or full is not None:
            out.append("PSI  ", style="grey62")
            if some is not None:
                out.append(f"some {some * 100:4.1f}%/10s", style="grey74")
            if full is not None:
                style = (
                    "bold " + palette["border_crit"] if full > 0.20
                    else "bold " + palette["border_warn"] if full > 0.05
                    else palette["sig_speed"]
                )
                out.append("  ")
                out.append(f"full {full * 100:.1f}%/10s", style=style)
            out.append("\n")
        if host.zram_compressed is not None and host.zram_total:
            out.append("zram ", style="grey62")
            out.append(
                f"{_fmt_gb(host.zram_compressed / GIB)}/{_fmt_gb(host.zram_total / GIB)} GB compressed",
                style=palette["swap"],
            )
            if host.zram_used:
                out.append(f"  {host.zram_compressed / host.zram_used:.2f}x data", style="grey62")
            out.append("\n")
        if host.cgroup_used is not None or host.cgroup_anon is not None or host.cgroup_file is not None:
            out.append("cgroup ", style="grey62")
            if host.cgroup_used is not None:
                out.append(_fmt_gb(host.cgroup_used / GIB), style="white")
            if host.cgroup_max:
                out.append(f"/{_fmt_gb(host.cgroup_max / GIB)} GB", style="grey62")
            if host.cgroup_anon is not None:
                out.append(f"  anon {_fmt_gb(host.cgroup_anon / GIB)}", style=palette["engine_own"])
            if host.cgroup_file is not None:
                out.append(f"  file {_fmt_gb(host.cgroup_file / GIB)}", style=palette["engine_cache"])
        return out

    def _swap_line(self, width: int) -> Text:
        host = self._host
        palette = widget_palette(self)
        line = Text()
        line.append("SWAP ", style="grey62")
        if not host.swap_total:
            line.append("no swap", style="grey30")
            return line
        used = host.swap_used or 0
        legend = Text()
        legend.append(
            f" {_fmt_gb(used / GIB)} / {_fmt_gb(host.swap_total / GIB)} GB",
            style=palette["swap"] if used else palette["text_muted"],
        )
        bar_width = max(8, width - 5 - len(legend.plain))
        line += _bar(host.swap_pct, width=bar_width, style=palette["swap"], track_style=palette["text_dim"])
        line += legend
        return line

"""Request history, phase detail, and Gantt table widgets."""

from __future__ import annotations

import time
from collections.abc import Sequence

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Button, Static

from .dashboard_common import _share_pct, widget_palette
from .llama import (
    RequestRecord,
    format_rate,
    format_seconds,
    format_tokens,
    gap_before,
    new_tokens,
    read_rate,
    status_word,
)


def _request_phase_seconds(
    record: RequestRecord,
) -> tuple[float | None, float | None]:
    """Return effective read and decode durations for a request.

    A running request with no generated tokens is still reading its prompt.
    Its elapsed duration therefore belongs to the read phase, not to an
    invented decode phase. Otherwise decode is derived only when both the
    read duration and total duration are known.
    """
    read_s = record.read_s
    decode_s = record.decode_s
    duration_s = record.duration_s
    if record.status == "running" and record.output_tokens == 0:
        if duration_s is not None:
            read_s = duration_s
        decode_s = None
    elif decode_s is None and read_s is not None and duration_s is not None:
        decode_s = max(duration_s - read_s, 0.0)
    return read_s, decode_s


class RequestTable(Vertical):
    """Every request since launch, newest on top; the body scrolls."""

    can_focus = True
    BINDINGS = [
        ("up", "cursor_up", "Previous request"),
        ("down", "cursor_down", "Next request"),
        ("enter", "show_detail", "Request detail"),
    ]

    DEFAULT_CSS = """
    RequestTable {
        height: 1fr;
        min-height: 5;
        border: round $border-blurred;
        padding: 0 1;
        background: $panel;
    }
    RequestTable #req-head {
        height: 1;
        width: 100%;
    }
    RequestTable #req-scroll {
        height: 1fr;
        scrollbar-size-vertical: 1;
    }
    RequestTable #req-body {
        width: 100%;
        height: auto;
    }
    RequestTable #req-footer {
        height: 1;
        width: 100%;
        padding: 0 1;
        color: $text-secondary;
    }
    """

    # key, header, width, justify. Dropped right to left of PRIORITY when the
    # panel is narrow, so a row never wraps (a wrapped row breaks the table).
    COLUMNS = (
        ("time", "STARTED", 8, "left"),
        ("state", "STATUS", 7, "left"),
        ("prompt", "PROMPT", 6, "right"),
        ("reuse", "CACHED", 6, "right"),
        ("out", "OUTPUT", 6, "right"),
        ("rate", "TOK/S", 5, "right"),
        ("read", "READ", 5, "right"),
        ("rrate", "RD/S", 4, "right"),
        ("gap", "GAP", 5, "right"),
        ("dur", "TOTAL", 5, "right"),
    )
    EXTRA_COLUMNS = (
        ("energy", "J/1K", 7, "right"),
        ("eff", "TOK/S W", 8, "right"),
        ("moe", "MOE", 5, "right"),
    )
    DROP_ORDER = (
        "energy", "eff", "moe", "gap", "reuse", "read", "state", "dur", "prompt", "rrate"
    )

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.border_title = "Recent requests"
        self._all_records: tuple[RequestRecord, ...] = ()
        self._records: tuple[RequestRecord, ...] = ()
        self._columns = self.COLUMNS
        self.detail = False  # r: one line per phase instead of per request
        self.gantt = False
        self.filter_text = ""
        self.cursor_index = 0
        self._row_cache: dict[tuple, tuple[RequestRecord, RequestRecord | None, Text]] = {}

    def _set_mode(self, *, detail: bool, gantt: bool) -> None:
        self.detail = detail
        self.gantt = gantt
        self.cursor_index = 0
        self.border_title = (
            "Recent requests (Gantt)" if gantt
            else "Recent requests (phases)" if detail
            else "Recent requests"
        )
        self.refresh_table()

    def toggle_detail(self) -> None:
        # Keep the original one-key phase view as the first r press.
        self._set_mode(detail=not self.detail, gantt=False)

    def cycle_mode(self) -> None:
        """Cycle table -> phases -> Gantt -> table."""
        if not self.detail and not self.gantt:
            self._set_mode(detail=True, gantt=False)
        elif self.detail:
            self._set_mode(detail=False, gantt=True)
        else:
            self._set_mode(detail=False, gantt=False)

    def set_filter(self, value: str) -> None:
        self.filter_text = value.strip().lower()
        self._apply_filter()
        self.cursor_index = 0
        self.border_title = (
            f"Recent requests / {self.filter_text}" if self.filter_text
            else "Recent requests (Gantt)" if self.gantt
            else "Recent requests (phases)" if self.detail
            else "Recent requests"
        )
        self.refresh_table()

    def _apply_filter(self) -> None:
        records = self._all_records
        if self.filter_text:
            records = tuple(
                record for record in records
                if self.filter_text in " ".join(
                    (record.model, record.client, record.session, record.status, record.kind)
                ).lower()
            )
        self._records = records
        self.cursor_index = min(self.cursor_index, max(0, len(records) - 1))

    def selected_record(self) -> RequestRecord | None:
        if not self._records:
            return None
        return self._records[min(self.cursor_index, len(self._records) - 1)]

    def action_cursor_up(self) -> None:
        self.cursor_index = max(0, self.cursor_index - 1)
        self.refresh_table()

    def action_cursor_down(self) -> None:
        self.cursor_index = min(max(0, len(self._records) - 1), self.cursor_index + 1)
        self.refresh_table()

    def show_detail(self) -> None:
        record = self.selected_record()
        if record is None:
            return
        from .screens import RequestDetailModal
        self.app.push_screen(RequestDetailModal(record))

    def action_show_detail(self) -> None:
        self.show_detail()

    def on_mount(self) -> None:
        # A widget can be remounted by a test harness or another app; do not
        # retain child references from its previous mount.
        self._table_widgets = None

    def on_resize(self) -> None:
        if self._records:
            self.refresh_table()

    def _fit_columns(self) -> tuple:
        """The columns that fit one line, leaving room for the scrollbar."""
        room = self.query_one("#req-head").size.width - 1
        columns = list(self.COLUMNS)
        has_energy = any(
            record.joules_per_1k is not None or record.tok_s_per_watt is not None
            for record in self._records
        )
        has_moe = any(
            record.moe_hit_rate is not None or record.pcie_share is not None
            for record in self._records
        )
        extras = [
            column for column in self.EXTRA_COLUMNS
            if (column[0] in ("energy", "eff") and has_energy)
            or (column[0] == "moe" and has_moe)
        ]
        columns = columns[:6] + extras + columns[6:]
        for key in self.DROP_ORDER:
            if sum(c[2] for c in columns) + len(columns) - 1 <= room:
                break
            columns = [c for c in columns if c[0] != key]
        return tuple(columns)

    def compose(self) -> ComposeResult:
        yield Static("", id="req-head", markup=False)
        with VerticalScroll(id="req-scroll"):
            yield Static("waiting for a server", id="req-body", markup=False)
        yield Static("↵ detail · r phases/gantt · o copy log", id="req-footer", markup=False)

    def on_click(self, event) -> None:
        if getattr(event.widget, "id", None) == "req-footer":
            self.app.action_copy_log()

    def update_records(self, records: Sequence[RequestRecord]) -> None:
        old = self._records
        self._all_records = tuple(records)
        self._apply_filter()
        new = self._records
        if new == old:
            # Idle polls change nothing; rebuilding the whole table each time
            # is the expensive part of an idle UI.
            return
        self._records = new
        # Rows arrive on top. A reader scrolled down keeps the same rows in
        # view; one at the top keeps seeing the newest.
        added = 0
        if old and self._records:
            try:
                added = self._records.index(old[0]) if old[0].status != "running" else 0
            except ValueError:
                added = 0
        self.refresh_table()
        _head, _body, scroll = self._widgets()
        if added and scroll.scroll_y > 0:
            scroll.scroll_to(y=scroll.scroll_y + added, animate=False)

    def _widgets(self) -> tuple[Static, Static, VerticalScroll]:
        cached = getattr(self, "_table_widgets", None)
        if cached is None:
            cached = (
                self.query_one("#req-head", Static),
                self.query_one("#req-body", Static),
                self.query_one("#req-scroll", VerticalScroll),
            )
            self._table_widgets = cached
        return cached

    def refresh_table(self) -> None:
        head, body, _scroll = self._widgets()
        palette = widget_palette(self)
        mode = "Gantt" if self.gantt else "phases" if self.detail else "compact"
        suffix = f" / {self.filter_text}" if self.filter_text else ""
        self.border_title = f"Recent requests ({len(self._records)}) · {mode}{suffix}"
        if not self._records:
            head.update("")
            body.update(Text("no requests yet", style=palette["text_muted"]))
            return
        if self.gantt:
            head.update(Text("GANTT  read ▒  decode █", style="bold " + palette["text_muted"]))
            body.update(self._gantt_lines())
            return
        if self.detail:
            head.update(Text(f"{'STARTED':<8} {'PHASE':<8} {'TOKENS':>6} {'TIME':>5} {'TOK/S':>5}",
                             style="bold " + palette["text_muted"]))
            body.update(self._detail_lines())
            return
        room = max(self.query_one("#req-head").size.width - 1, 0)
        head.update(self._compact_header(room, palette))
        table = Text()
        for index, record in enumerate(self._records):
            if index:
                table.append("\n")
            row = self._compact_row(record, room)
            if room > 0:
                row = self._crop_row(row, room)
            if index == self.cursor_index:
                row = row.copy()
                row.stylize("reverse", 0, row.cell_len)
            table.append_text(row)
        body.update(table)

    @staticmethod
    def _compact_columns(room: int) -> tuple[int, int, int, int]:
        """Return (tokens_w, rate_w, cache_w, gap) spanning full panel width."""
        # Fixed left columns: TIME(5) + ' '(1) + glyph(1) + ' '(1) + label(6) = 14
        left_w = 14
        if room <= 42:
            return (11, 8, max(room - left_w - 23, 0), 1)
        tokens_w = 13
        rate_w = 9
        base = left_w + tokens_w + rate_w + 4  # minimum 1-2 spaces between cols
        extra = max(room - base, 0)
        # Distribute extra space: keep CACHED cleanly right-aligned at full width
        cache_w = max(12, extra)
        gap = 2 if room >= 52 else 1
        cache_w = max(room - left_w - tokens_w - rate_w - gap * 3, 0)
        return (tokens_w, rate_w, cache_w, gap)

    def _compact_header(self, room: int, palette: dict[str, str]) -> Text:
        tokens_w, rate_w, cache_w, gap = self._compact_columns(room)
        sp = " " * gap
        line = f"{'TIME':<5} {'STATE':<8}{sp}{'TOKENS':>{tokens_w}}{sp}{'RATE':>{rate_w}}"
        if cache_w >= 6:
            line += f"{sp}{'CACHED':>{cache_w}}"
        return Text(line, style="bold " + palette["text_dim"], no_wrap=True, overflow="crop")

    @staticmethod
    def _crop_row(row: Text, width: int) -> Text:
        """Crop each visual row without discarding running-request progress."""
        lines = row.split("\n")
        for line in lines:
            line.truncate(width, overflow="crop")
        return Text("\n").join(lines)

    def _compact_row(self, record: RequestRecord, room: int = 0) -> Text:
        """One line per completed request; a running request gets a progress line."""
        if record.status == "swap":
            return self._divider(record)
        palette = widget_palette(self)
        tokens_w, rate_w, cache_w, gap = self._compact_columns(room)
        sp = " " * gap
        stamp = time.strftime("%H:%M", time.localtime(record.at)) if record.at > 0 else "--:--"
        glyphs = {"running": "●", "done": "✓", "stop": "✓", "length": "▲",
                  "cancelled": "✕", "error": "✕", "swap": "◆"}
        glyph = glyphs.get(record.status, "·")
        label = "compact" if record.kind == "compaction" else status_word(record.status)[:6]
        style = palette["border_crit"] if label in ("cancel", "failed") else palette["sig_speed"] if label in ("active", "done", "stop") else palette["border_warn"]
        tok_str = f"{format_tokens(record.prompt_tokens)}→{format_tokens(record.output_tokens)}"
        rate_str = f"{format_rate(record.tok_s)} t/s"
        out = Text(no_wrap=True, overflow="crop")
        out.append(f"{stamp} ", style=palette["text_dim"])
        out.append(glyph, style=style)
        out.append(f" {label:<6}", style=style)
        out.append(sp)
        out.append(f"{tok_str:>{tokens_w}}", style=palette["text_primary"])
        out.append(sp)
        out.append(f"{rate_str:>{rate_w}}", style=palette["sig_speed"])
        if cache_w >= 6:
            if record.reused_tokens:
                tok = format_tokens(record.reused_tokens)
                cache_str = f"cached {tok}" if cache_w >= len(tok) + 7 else tok
            else:
                cache_str = ""
            out.append(sp)
            out.append(f"{cache_str:>{cache_w}}", style=palette["text_muted"])
        if record.status == "running":
            read_s, decode_s = _request_phase_seconds(record)
            if read_s is None and decode_s is None:
                out.append("\n  read -- · gen --", style=palette["text_muted"])
            else:
                total = (read_s or 0.0) + (decode_s or 0.0)
                fraction = min(1.0, (decode_s or 0.0) / total) if total else 0.0
                filled = round(fraction * 12)
                out.append("\n  ", style=palette["text_dim"])
                out.append(f"read {format_seconds(read_s)} · gen {format_seconds(decode_s)}  ",
                           style=palette["text_muted"])
                out.append("█" * filled + "░" * (12 - filled), style=palette["sig_edge"])
        return out

    def _gantt_lines(self) -> Text:
        """One timeline row per request: prompt read then decode."""
        records = self._records
        palette = widget_palette(self)
        if not records:
            return Text("no requests yet", style=palette["text_muted"])
        now = time.time()
        starts = [record.at for record in records if record.at > 0]
        starts.append(now)
        start = min(starts)
        ends = [now]
        for record in records:
            read_s, decode_s = _request_phase_seconds(record)
            if record.status == "running":
                end = now
            else:
                end = record.at + (read_s or 0.0) + (decode_s or 0.0)
            ends.append(end)
        end = max(ends)
        if end <= start:
            end = start + 1.0
        width = max(8, self.size.width - 25)
        out = Text()
        for record in records:
            if record.status == "swap":
                out.append_text(self._divider(record))
                continue
            stamp = time.strftime("%H:%M:%S", time.localtime(record.at)) if record.at > 0 else "--"
            label = status_word(record.status)[:7]
            if out.plain:
                out.append("\n")
            out.append(f"{stamp} {label:<7} ", style=palette["text_muted"])
            out.append(" ")
            read_s, decode_s = _request_phase_seconds(record)
            read_end = record.at + (read_s or 0.0)
            decode_end = now if record.status == "running" else read_end + (decode_s or 0.0)
            segments = []
            if read_s and read_s > 0:
                segments.append((record.at, read_end, "▒", palette["edge"]))
            if decode_s is not None and decode_end > read_end:
                segments.append((read_end, decode_end, "█", palette["speed"]))
            cursor = 0
            for segment_start, segment_end, glyph, style in segments:
                left = max(0, min(width, round((segment_start - start) / (end - start) * width)))
                right = max(left, min(width, round((segment_end - start) / (end - start) * width)))
                if left > cursor:
                    out.append(" " * (left - cursor))
                if right > left:
                    out.append(glyph * (right - left), style=style)
                cursor = max(cursor, right)
            if cursor < width:
                out.append(" " * (width - cursor), style=palette["text_dim"])
        return out

    def _row(self, record: RequestRecord, older: RequestRecord | None = None) -> Text:
        if record.status == "swap":
            return self._divider(record)
        palette = widget_palette(self)
        stamp = (
            time.strftime("%H:%M:%S", time.localtime(record.at))
            if record.at > 0
            else "   --   "
        )
        label = status_word(record.status)[:7]
        style = {
            "active": palette["sig_speed"],
            "limit": palette["border_warn"],
            "cancel": palette["border_crit"],
            "failed": palette["border_crit"],
        }.get(label, palette["text_muted"])
        if record.kind == "compaction" and label in ("active", "done"):
            # A summary request: label it so its time stands apart.
            style = palette["sig_speed"] if label == "active" else palette["sig_mem"]
            label = "compact"
        duration = format_seconds(record.duration_s)
        read_s, _decode_s = _request_phase_seconds(record)
        read = format_seconds(read_s)
        # Speeds get one color each: prompt read cyan, output green.
        # A compaction row shows both in its own orchid.
        compaction = record.kind == "compaction"
        read_style = palette["sig_mem"] if compaction else palette["sig_edge"]
        out_style = palette["sig_mem"] if compaction else palette["sig_speed"]
        cells = {
            "time": (f"{stamp:<8}", "grey62"),
            "state": (f"{label:<7}", style),
            "prompt": (f"{format_tokens(record.prompt_tokens):>6}", ""),
            "reuse": (
                f"{format_tokens(record.reused_tokens):>6}"
                if record.reused_tokens
                else f"{'--':>6}",
                "grey62",
            ),
            "out": (f"{format_tokens(record.output_tokens):>6}", ""),
            "rate": (f"{format_rate(record.tok_s):>5}", out_style),
            "energy": (
                f"{record.joules_per_1k:7.1f}"
                if record.joules_per_1k is not None else f"{'--':>7}",
                "grey62",
            ),
            "eff": (
                f"{record.tok_s_per_watt:8.2f}"
                if record.tok_s_per_watt is not None else f"{'--':>8}",
                "grey62",
            ),
            "moe": (
                f"{_share_pct(record.moe_hit_rate):5.0f}%"
                if record.moe_hit_rate is not None else f"{'--':>5}",
                "cyan",
            ),
            "read": (f"{read:>5}", "grey62"),
            "rrate": (f"{format_rate(read_rate(record), compact=True):>4}", read_style),
            "gap": (f"{format_seconds(gap_before(record, older)):>5}", "grey50"),
            "dur": (f"{duration:>5}", "grey62"),
        }
        row = Text()
        for index, column in enumerate(self._columns):
            if index:
                row.append(" ")
            text, cell_style = cells[column[0]]
            row.append(text, style=cell_style)
        return row


    def _detail_lines(self) -> Text:
        """Newest first. Per request: gen, then read, then the gap before it.

        A compaction request uses the memory signal color.
        """
        out = Text()
        palette = widget_palette(self)

        def line(stamp: str, phase: str, tokens: str, secs: str, rate: str, style: str) -> None:
            if out.plain:
                out.append("\n")
            out.append(f"{stamp:<8} ", style=palette["text_muted"])
            out.append(f"{phase:<8} ", style=style)
            out.append(f"{tokens:>6} {secs:>5} ", style=palette["text_muted"])
            out.append(f"{rate:>5}", style=style)

        records = self._records
        for index, record in enumerate(records):
            if record.status == "swap":
                if out.plain:
                    out.append("\n")
                out.append(self._divider(record))
                continue
            older = records[index + 1] if index + 1 < len(records) else None
            compaction = record.kind == "compaction"
            stamp = time.strftime("%H:%M:%S", time.localtime(record.at)) if record.at > 0 else "--"
            read_s, gen_s = _request_phase_seconds(record)
            running = record.status == "running"
            line(stamp, ("c-gen" if compaction else "gen") + ("*" if running else ""),
                 format_tokens(record.output_tokens), format_seconds(gen_s),
                 format_rate(record.tok_s), palette["sig_mem"] if compaction else palette["sig_speed"])
            new = new_tokens(record)
            line("", "c-read" if compaction else "read",
                 format_tokens(new), format_seconds(read_s),
                 format_rate(read_rate(record), compact=True),
                 palette["sig_mem"] if compaction else palette["sig_edge"])
            gap = gap_before(record, older)
            if gap is not None:
                line("", "gap", "", format_seconds(gap), "", palette["text_dim"])
            metadata = []
            if record.energy_j is not None:
                metadata.append(f"energy {record.energy_j:.1f} J")
            if record.joules_per_1k is not None:
                metadata.append(f"{record.joules_per_1k:.1f} J/1K")
            if record.tok_s_per_watt is not None:
                metadata.append(f"{record.tok_s_per_watt:.2f} tok/s/W")
            if record.moe_hit_rate is not None:
                metadata.append(f"MOE hit {_share_pct(record.moe_hit_rate):.0f}%")
            if record.pcie_share is not None:
                metadata.append(f"PCIe {_share_pct(record.pcie_share):.0f}%")
            if record.client:
                metadata.append(f"client {record.client}")
            if record.session:
                metadata.append(f"session {record.session}")
            if metadata:
                out.append("\n")
                out.append("  " + " · ".join(metadata), style=palette["text_muted"])
        return out

    def _divider(self, record: RequestRecord) -> Text:
        """A rule across the table where the model was swapped."""
        palette = widget_palette(self)
        width = sum(c[2] for c in self._columns) + len(self._columns) - 1
        stamp = time.strftime("%H:%M", time.localtime(record.at))
        label = f" {stamp} swap -> {record.model} "
        if len(label) > width - 4:
            label = label[: width - 5] + "… "
        left = 2
        right = max(width - left - len(label), 0)
        return Text("─" * left + label + "─" * right, style="bold " + palette["border_warn"])

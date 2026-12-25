"""The GPU process table: the one full-width panel that is not a tile."""

from __future__ import annotations

import signal

from textual.containers import Vertical
from textual.widgets import DataTable, Static

from .gpu_processes import GpuProcess


def _fmt_kib(n: int) -> str:
    if n <= 0:
        return "0MiB"
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f}GiB"
    return f"{n / 1024:.0f}MiB"


def _fmt_engines(process: GpuProcess) -> str:
    if not process.engine_pct:
        return "-"
    return ", ".join(
        f"{name} {pct:.0f}%" for name, pct in sorted(process.engine_pct.items())
    )


class ProcessPanel(Vertical):
    """Full-width nvtop-style table of processes currently using the GPU."""

    BINDINGS = [
        ("o", "sort", "Sort processes"),
        ("u", "tree", "Process tree"),
        ("k", "kill", "Terminate process"),
        ("/", "filter_processes", "Filter processes"),
    ]
    SORT_MODES = ("vram", "gpu", "cpu", "pid")

    DEFAULT_CSS = """
    ProcessPanel {
        border: round $primary;
        padding: 0 1;
    }
    ProcessPanel #process-table {
        height: 7;
    }
    ProcessPanel #gate-title {
        height: 1;
        color: $text-muted;
    }
    ProcessPanel #gate-table {
        height: 1fr;
    }
    ProcessPanel DataTable > .datatable--cursor {
        background: $primary;
        color: $text;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.border_title = "GPU Processes"
        self.sort_mode = "vram"
        self.tree_mode = False
        self.filter_text = ""
        self._processes: list[GpuProcess] = []

    def compose(self):
        yield DataTable(id="process-table", cursor_type="row", zebra_stripes=True)
        # Which client sent each engine request (strata-gate /gate/status).
        yield Static("Requests via strata-gate (newest first)", id="gate-title", markup=False)
        yield DataTable(id="gate-table", cursor_type="row", zebra_stripes=True)

    def on_mount(self) -> None:
        table = self.query_one("#process-table", DataTable)
        table.add_columns(
            "PID", "USER", "DEV", "TYPE", "GPU%", "GPU MEM", "CPU%", "HOST MEM", "Command", "ENGINES"
        )
        gate = self.query_one("#gate-table", DataTable)
        gate.add_columns("STARTED", "STATE", "CLIENT", "CLASS", "KIND", "MODEL", "TIME")

    def _process_table(self) -> DataTable:
        cached = getattr(self, "_process_widget", None)
        if cached is None:
            cached = self.query_one("#process-table", DataTable)
            self._process_widget = cached
        return cached

    def _ordered_processes(self) -> list[GpuProcess]:
        needle = self.filter_text.casefold()
        processes = [
            p for p in self._processes
            if not needle or needle in " ".join(
                (str(p.pid), p.user, str(p.dev), p.type_label, p.command, _fmt_engines(p))
            ).casefold()
        ]
        if self.tree_mode:
            ordered: list[GpuProcess] = []
            # Keep the existing user group rows, but order each group by
            # parent/child ancestry instead of just command name.
            for user in sorted({p.user for p in processes}):
                group = [p for p in processes if p.user == user]
                by_pid = {p.pid: p for p in group}
                children: dict[int, list[GpuProcess]] = {}
                for p in group:
                    children.setdefault(p.ppid, []).append(p)
                for descendants in children.values():
                    descendants.sort(key=lambda p: (p.command, p.pid))
                visited: set[int] = set()

                def visit(p: GpuProcess) -> None:
                    if p.pid in visited:
                        return
                    visited.add(p.pid)
                    ordered.append(p)
                    for child in children.get(p.pid, []):
                        visit(child)

                roots = [p for p in group if p.ppid not in by_pid]
                for root in sorted(roots, key=lambda p: (p.command, p.pid)):
                    visit(root)
                # Malformed/cyclic proc metadata must not hide a process.
                for p in sorted(group, key=lambda p: (p.command, p.pid)):
                    visit(p)
            return ordered
        if self.sort_mode == "gpu":
            key = lambda p: (-p.gpu_pct, -p.vram_kib, p.pid)
        elif self.sort_mode == "cpu":
            key = lambda p: (-p.cpu_pct, -p.host_mem_kib, p.pid)
        elif self.sort_mode == "pid":
            key = lambda p: (p.pid,)
        else:
            key = lambda p: (-p.vram_kib, -p.gpu_pct, p.pid)
        return sorted(processes, key=key)

    def _tree_depth(self, process: GpuProcess, processes: list[GpuProcess]) -> int:
        by_pid = {p.pid: p for p in processes}
        depth = 0
        current = process
        seen = {process.pid}
        while current.ppid in by_pid and current.ppid not in seen:
            current = by_pid[current.ppid]
            seen.add(current.pid)
            depth += 1
        return depth

    def set_filter(self, value: str) -> None:
        self.filter_text = value.strip()
        self._rebuild_processes()

    def action_filter(self) -> None:
        from .screens import RequestFilterModal
        self.app.push_screen(
            RequestFilterModal(
                self.filter_text,
                label="Process filter",
                placeholder="pid, user, command, engine",
            ),
            lambda value: self.set_filter(value) if value is not None else None,
        )

    def action_filter_processes(self) -> None:
        self.action_filter()

    def _rebuild_processes(self) -> None:
        self.update_processes(self._processes)

    def action_sort(self) -> None:
        index = self.SORT_MODES.index(self.sort_mode)
        self.sort_mode = self.SORT_MODES[(index + 1) % len(self.SORT_MODES)]
        self._rebuild_processes()
        self.notify(f"Process sort: {self.sort_mode}", timeout=2)

    def action_tree(self) -> None:
        self.tree_mode = not self.tree_mode
        self._rebuild_processes()
        self.notify(f"Process tree: {'on' if self.tree_mode else 'off'}", timeout=2)

    def action_kill(self) -> None:
        self.kill_selected()

    def action_kill_double(self) -> None:
        self.kill_selected(signal.SIGTERM, confirmations=2)

    def action_kill_force(self) -> None:
        self.kill_selected(signal.SIGKILL)

    def kill_selected(self, sig: int = signal.SIGTERM, confirmations: int = 1) -> None:
        table = self._process_table()
        try:
            row = table.cursor_coordinate.row
            key = list(table.rows)[row]
        except Exception:
            return
        key_value = getattr(key, "value", key)
        process = next((p for p in self._processes if str(p.pid) == str(key_value)), None)
        if process is None:
            return
        from .screens import KillProcessModal

        def finish(confirmed: bool) -> None:
            if confirmed:
                self.app.terminate_gpu_process(process, sig)

        def first_confirmation(confirmed: bool) -> None:
            if not confirmed:
                return
            if confirmations > 1:
                self.app.push_screen(
                    KillProcessModal(process.pid, process.command, sig=sig, final=True),
                    finish,
                )
            else:
                finish(True)

        self.app.push_screen(
            KillProcessModal(
                process.pid,
                process.command,
                sig=sig,
                final=confirmations == 1,
            ),
            first_confirmation,
        )

    def update_processes(self, processes: list[GpuProcess]) -> None:
        self._processes = list(processes)
        table = self._process_table()
        ordered = self._ordered_processes()
        wanted = {str(p.pid): p for p in ordered}
        existing = {str(getattr(row_key, "value", row_key)) for row_key in table.rows}
        if not self.tree_mode and existing == set(wanted) and wanted:
            # Same rows: update cells in place, keeping the cursor and scroll.
            # add_columns() creates anonymous ColumnKey objects, so use the
            # canonical keys rather than looking up display labels.
            row_keys = {
                str(getattr(key, "value", key)): key for key in table.rows
            }
            columns = list(table.columns)
            for pid, p in wanted.items():
                row_key = row_keys[pid]
                table.update_cell(row_key, columns[4], f"{p.gpu_pct:.0f}%")
                table.update_cell(row_key, columns[5], _fmt_kib(p.vram_kib))
                table.update_cell(row_key, columns[6], f"{p.cpu_pct:.0f}%")
                table.update_cell(row_key, columns[7], _fmt_kib(p.host_mem_kib))
                table.update_cell(row_key, columns[9], _fmt_engines(p))
            return
        # Row set/order changed: rebuild, then restore cursor/scroll by key.
        cursor_key = None
        try:
            cursor_row = table.cursor_coordinate.row if table.cursor_coordinate else None
            if cursor_row is not None:
                cursor_key = list(table.rows)[cursor_row]
        except Exception:
            pass
        scroll_y = table.scroll_y
        table.clear()
        previous_user = None
        for p in ordered:
            if self.tree_mode and p.user != previous_user:
                table.add_row(
                    "", p.user, "", "", "", "", "", "",
                    f"{p.user} ({sum(q.user == p.user for q in ordered)})", "",
                    key=f"group:{p.user}",
                )
                previous_user = p.user
            table.add_row(
                str(p.pid),
                p.user,
                str(p.dev),
                p.type_label,
                f"{p.gpu_pct:.0f}%",
                _fmt_kib(p.vram_kib),
                f"{p.cpu_pct:.0f}%",
                _fmt_kib(p.host_mem_kib),
                ("  " * self._tree_depth(p, ordered) if self.tree_mode else "") + p.command,
                _fmt_engines(p),
                key=str(p.pid),
            )
        if not ordered:
            table.add_row("", "", "", "", "", "", "", "", "(no processes found using the GPU)", "")
        if cursor_key is not None:
            cursor_value = getattr(cursor_key, "value", cursor_key)
            for index, key in enumerate(table.rows):
                if getattr(key, "value", key) == cursor_value:
                    table.move_cursor(row=index)
                    table.scroll_y = scroll_y
                    break

    def update_gate(self, rows: list[tuple[str, ...]], error: str | None = None) -> None:
        """Rows from ``gate_clients.gate_rows``; an error shows as one line."""
        table = self.query_one("#gate-table", DataTable)
        table.clear()
        for row in rows:
            table.add_row(*row)
        if not rows:
            table.add_row("", "", "", "", "", f"({error or 'no requests yet'})", "")

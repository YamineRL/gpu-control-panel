"""The GPU process table: the one full-width panel that is not a tile."""

from __future__ import annotations

from textual.containers import Vertical
from textual.widgets import DataTable, Static

from .gpu_processes import GpuProcess


def _fmt_kib(n: int) -> str:
    if n <= 0:
        return "0MiB"
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f}GiB"
    return f"{n / 1024:.0f}MiB"


class ProcessPanel(Vertical):
    """Full-width nvtop-style table of processes currently using the GPU."""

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

    def compose(self):
        yield DataTable(id="process-table", cursor_type="row", zebra_stripes=True)
        # Which client sent each engine request (strata-gate /gate/status).
        yield Static("Requests via strata-gate (newest first)", id="gate-title", markup=False)
        yield DataTable(id="gate-table", cursor_type="row", zebra_stripes=True)

    def on_mount(self) -> None:
        table = self.query_one("#process-table", DataTable)
        table.add_columns(
            "PID", "USER", "DEV", "TYPE", "GPU%", "GPU MEM", "CPU%", "HOST MEM", "Command"
        )
        gate = self.query_one("#gate-table", DataTable)
        gate.add_columns("STARTED", "STATE", "CLIENT", "CLASS", "KIND", "MODEL", "TIME")

    def update_processes(self, processes: list[GpuProcess]) -> None:
        table = self.query_one("#process-table", DataTable)
        table.clear()
        for p in processes:
            table.add_row(
                str(p.pid),
                p.user,
                str(p.dev),
                p.type_label,
                f"{p.gpu_pct:.0f}%",
                _fmt_kib(p.vram_kib),
                f"{p.cpu_pct:.0f}%",
                _fmt_kib(p.host_mem_kib),
                p.command,
                key=str(p.pid),
            )
        if not processes:
            table.add_row("", "", "", "", "", "", "", "", "(no processes found using the GPU)")

    def update_gate(self, rows: list[tuple[str, ...]], error: str | None = None) -> None:
        """Rows from ``gate_clients.gate_rows``; an error shows as one line."""
        table = self.query_one("#gate-table", DataTable)
        table.clear()
        for row in rows:
            table.add_row(*row)
        if not rows:
            table.add_row("", "", "", "", "", f"({error or 'no requests yet'})", "")

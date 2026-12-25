"""Headless regression coverage for the Phase 2 interactive controls."""

from __future__ import annotations

import asyncio
import threading
import time
from copy import deepcopy

import pytest
from rich.console import Console
from textual.app import App

import gpuctl.app as app_module
from gpuctl.app import GpuCtlApp, InferenceUpdated, PollUpdated
from gpuctl.backends.null import NullBackend
from gpuctl.dashboard import Meters, RequestTable
from gpuctl.fancurve import CurveConfig
from gpuctl.graphs import ChartView, Series
from gpuctl.host import HostSample
from gpuctl.gpu_processes import GpuProcess, GpuProcessMonitor
from gpuctl.hwmon import Sample
from gpuctl.llama import InferenceSnapshot, RequestRecord
from gpuctl.rpc import RPCError
from gpuctl.screens import (
    CurveEditorModal,
    KillProcessModal,
    RequestDetailModal,
    RequestFilterModal,
)
from gpuctl.widgets import ProcessPanel


@pytest.fixture
def app_factory(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "load_config", lambda: (CurveConfig(autostart=False), None))
    monkeypatch.setattr(app_module, "save_config", lambda _config: None)
    monkeypatch.setattr(app_module, "STATE_FILE", tmp_path / "state")
    monkeypatch.setattr(app_module, "PROBE_STATE_FILE", tmp_path / "probe")
    monkeypatch.setattr(app_module, "LAYOUT_STATE_FILE", tmp_path / "layout")

    def make(**kwargs) -> GpuCtlApp:
        app = GpuCtlApp(NullBackend(), **kwargs)
        # Keep the test deterministic: no host/GPU/network worker is needed.
        app._poll_once = lambda: None
        app._poll_host = lambda: None
        app._schedule_inference = lambda: None
        return app

    return make


def _record(model: str, client: str, at: float) -> RequestRecord:
    return RequestRecord(
        at=at,
        status="done",
        model=model,
        client=client,
        session="session-" + client,
        kind="test",
        output_tokens=8,
        read_s=1.0,
        decode_s=2.0,
        duration_s=3.0,
    )


def test_request_footer_labels_are_distinct() -> None:
    bindings = {binding.key: binding for binding in GpuCtlApp.BINDINGS}
    assert bindings["r"].description != bindings["enter"].description


def test_curve_config_uses_obsidian_default_theme() -> None:
    assert CurveConfig().theme == "obsidian"
    assert CurveConfig().layout == "focus"


def test_theme_cycle_follows_the_prd_order(app_factory) -> None:
    async def run() -> None:
        app = app_factory()
        async with app.run_test(size=(140, 44)) as pilot:
            await pilot.pause()
            expected = (
                "textual-dark", "nord", "dracula", "high-contrast",
                "colorblind-safe", "textual-light", "obsidian",
            )
            for theme in expected:
                app.action_cycle_theme()
                assert app.theme == theme
                assert app.curve_config.theme == theme

    asyncio.run(run())


def test_mode_line_whitespace_survives_svg_export() -> None:
    line = Meters()._mode_line(Sample(t=1.0, pwm_enable=1), 62.0, 52.0, False)
    console = Console(record=True, width=80, color_system="truecolor")
    console.print(line)
    svg = console.export_svg()
    assert ">CURVE</text>" in svg
    assert ">62%</text>" in svg
    assert ">&#160;&#160;62%</text>" not in svg


def test_request_filter_gantt_and_detail(app_factory) -> None:
    async def run() -> None:
        app = app_factory()
        async with app.run_test(size=(140, 44)) as pilot:
            await pilot.pause()
            table = app.query_one(RequestTable)
            now = time.time()
            table.update_records([_record("alpha", "one", now - 10), _record("beta", "two", now - 5)])
            table.set_filter("alpha")
            assert [record.model for record in table._records] == ["alpha"]

            table.cycle_mode()
            assert table.detail
            table.cycle_mode()
            assert table.gantt
            assert "▒" in table._gantt_lines().plain
            assert "█" in table._gantt_lines().plain
            table.cycle_mode()
            assert not table.detail and not table.gantt

            table.set_filter("")
            app.action_filter_requests()
            await pilot.pause()
            assert isinstance(app.screen, RequestFilterModal)
            app.screen.query_one("#filter-input").value = "beta"
            await pilot.click("#apply")
            await pilot.pause()
            assert table.filter_text == "beta"
            assert [record.model for record in table._records] == ["beta"]

            table.set_filter("")
            app.action_request_detail()
            await pilot.pause()
            assert isinstance(app.screen, RequestDetailModal)
            await pilot.click("#close")
            await pilot.pause()

    asyncio.run(run())


def test_curve_editor_and_chart_cycle(app_factory) -> None:
    async def run() -> None:
        app = app_factory()
        async with app.run_test(size=(140, 44)) as pilot:
            await pilot.pause()
            app.samples.extend(
                [
                    Sample(t=100.0, edge_c=50.0, junction_c=55.0, mem_c=45.0, power_w=100.0),
                    Sample(t=101.0, edge_c=60.0, junction_c=65.0, mem_c=50.0, power_w=120.0),
                ]
            )
            app._update_graph()
            assert app._graph_mode == "temps"
            app.action_cycle_chart()
            assert app.chart_mode == "temps_fan"
            app.action_cycle_chart()
            assert app.chart_mode == "power"

            app.action_edit_curve()
            await pilot.pause()
            assert isinstance(app.screen, CurveEditorModal)
            modal = app.screen
            modal.query_one("#curve-temperature").value = "52"
            modal.query_one("#curve-pwm").value = "20"
            modal.query_one("#curve-index").value = "0"
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            assert app.curve_config.profile.curves["edge"][0] == [52.0, 20.0]

            app.action_toggle_freeze()
            assert app._frozen
            app.action_toggle_freeze()
            assert not app._frozen

    asyncio.run(run())


def test_curve_editor_keyboard_edits_and_discards(app_factory) -> None:
    async def run() -> None:
        app = app_factory()
        async with app.run_test(size=(140, 44)) as pilot:
            await pilot.pause()
            original = deepcopy(app.curve_config.profile.curves)
            app.action_edit_curve()
            await pilot.pause()
            modal = app.screen
            assert isinstance(modal, CurveEditorModal)
            before = modal.points[0][1]
            await pilot.press("up")
            await pilot.pause()
            assert modal.points[0][1] == before + 1
            await pilot.press("a")
            await pilot.pause()
            assert len(modal.points) == len(original["edge"]) + 1
            await pilot.press("tab")
            await pilot.pause()
            assert modal.sensor == "junction"
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, CurveEditorModal)
            assert app.curve_config.profile.curves == original

    asyncio.run(run())


def test_process_metadata_honors_proc_root(tmp_path) -> None:
    slot = "0000:03:00.0"
    for pid, ppid, command in ((10, 0, "parent"), (11, 10, "child")):
        process = tmp_path / str(pid)
        fdinfo = process / "fdinfo"
        fdinfo.mkdir(parents=True)
        (process / "status").write_text("Uid:\t1000\t1000\t1000\t1000\nVmRSS:\t100 kB\n")
        fields = " ".join(["S", str(ppid)] + ["0"] * 11)
        (process / "stat").write_text(f"{pid} ({command}) {fields}\n")
        (process / "cmdline").write_bytes(command.encode() + b"\x00")
        (process / "comm").write_text(command + "\n")
        (fdinfo / "5").write_text(
            f"drm-driver:\tamdgpu\ndrm-pdev:\t{slot}\ndrm-client-id:\t7\n"
            "drm-memory-vram:\t1000 KiB\ndrm-engine-gfx:\t0 ns\n"
        )
    rows = {row.pid: row for row in GpuProcessMonitor(proc_root=str(tmp_path)).scan(slot)}
    assert rows[10].ppid == 0 and rows[10].command == "parent"
    assert rows[11].ppid == 10 and rows[11].command == "child"


def test_chart_events_include_swaps_throttles_and_emergency(app_factory) -> None:
    app = app_factory()
    now = time.time()
    app._snapshot.history = [
        RequestRecord(at=now - 1, status="swap", model="new-model")
    ]
    app.samples.extend(
        [
            Sample(t=1, throttle_reasons=("thermal",)),
            Sample(t=2, throttle_reasons=("thermal", "power")),
            Sample(t=3, throttle_reasons=()),
        ]
    )
    app._emergency_events.append((2.5, "emergency fan", "#ff4d5e"))
    labels = [event.label for event in app._chart_events(10)]
    assert "new-model" in labels
    assert "throttle: thermal" in labels
    assert "throttle: thermal, power" in labels
    assert "emergency fan" in labels


def test_process_sort_tree_cursor_and_kill_confirmation(app_factory) -> None:
    async def run() -> None:
        app = app_factory()
        async with app.run_test(size=(140, 44)) as pilot:
            await pilot.pause()
            panel = app.query_one(ProcessPanel)
            table = panel.query_one("#process-table")
            processes = [
                GpuProcess(1, "alice", 0, "compute", 10, 100, 0, 5, 100, "llama-swap", ppid=0, engine_pct={"gfx": 10}),
                GpuProcess(2, "alice", 0, "compute", 80, 200, 0, 20, 200, "strata", ppid=1, engine_pct={"compute": 80}),
                GpuProcess(3, "bob", 0, "compute", 40, 150, 0, 10, 150, "gamma"),
            ]
            panel.update_processes(processes)
            assert [getattr(key, "value", key) for key in table.rows] == ["2", "3", "1"]
            table.move_cursor(row=2)
            panel.update_processes(processes)
            cursor_row = table.cursor_coordinate.row
            assert getattr(list(table.rows)[cursor_row], "value", None) == "1"
            panel.set_filter("strata")
            assert [getattr(key, "value", key) for key in table.rows] == ["2"]
            panel.set_filter("")
            panel.action_tree()
            assert "group:alice" in {getattr(key, "value", key) for key in table.rows}
            alice_rows = [key for key in table.rows if getattr(key, "value", key) in ("1", "2")]
            assert [getattr(key, "value", key) for key in alice_rows] == ["1", "2"]
            table.move_cursor(row=2)
            panel.kill_selected()
            await pilot.pause()
            assert isinstance(app.screen, KillProcessModal)
            await pilot.click("#cancel")
            await pilot.pause()

    asyncio.run(run())


def test_graph_history_detects_intermediate_mutation(app_factory) -> None:
    app = app_factory()
    app.samples.extend([Sample(t=1.0, edge_c=50.0), Sample(t=2.0, edge_c=60.0)])
    app._update_graph_history()
    assert app._graph_points["edge"][1] == (2.0, 60.0)
    app.samples[1].edge_c = 70.0
    app._update_graph_history()
    assert app._graph_points["edge"][1] == (2.0, 70.0)


def test_daemon_curve_edit_rpc_success_and_rejection(app_factory) -> None:
    class Client:
        def __init__(self, fail=False):
            self.fail = fail
            self.requests = []

        def call(self, method, params):
            self.requests.append((method, params))
            if self.fail:
                raise RPCError("denied")
            return {"ok": True}

    async def run_case(fail: bool) -> None:
        app = app_factory()
        app._daemon_curve = True
        client = Client(fail)
        app.control_client = client
        original = deepcopy(app.curve_config.profile)
        workers = []
        original_run_worker = app.run_worker

        def capture_worker(work, *args, **kwargs):
            worker = original_run_worker(work, *args, **kwargs)
            workers.append(worker)
            return worker

        app.run_worker = capture_worker
        async with app.run_test(size=(140, 44)) as pilot:
            await pilot.pause()
            app.action_edit_curve()
            await pilot.pause()
            modal = app.screen
            modal.query_one("#curve-temperature").value = "52"
            modal.query_one("#curve-pwm").value = "20"
            await pilot.press("s")
            await pilot.pause()
            assert workers, "curve save did not schedule the daemon worker"
            await workers[-1].wait()
            await pilot.pause()
            assert client.requests[0][0] == "set_curve"
            if fail:
                assert app.curve_config.profile == original
            else:
                assert app.curve_config.profile.curves["edge"][0] == [52.0, 20.0]

    async def run() -> None:
        await run_case(False)
        await run_case(True)

    asyncio.run(run())


def test_compact_rows_skip_unavailable_gpu(app_factory) -> None:
    from types import SimpleNamespace

    class Backend:
        def __init__(self, name, sample=None, fail=False):
            self.name = name
            self.sample = sample
            self.fail = fail
            self.pci_slot = name + "-slot"

        @property
        def gpu_name(self):
            return self.name

        def read_sample(self):
            if self.fail:
                raise OSError("card unavailable")
            return self.sample

        def pwm_to_pct(self, pwm):
            return pwm / 255 * 100

        def refresh_link(self):
            return None

    first_sample = Sample(t=1, pwm=128, edge_c=55, power_w=120, gpu_busy_pct=70, vram_used=1024**3)
    second_sample = Sample(t=1, fan_speed_pct=(35,), edge_c=60, power_w=80, gpu_busy_pct=40, vram_used=2 * 1024**3)
    first = Backend("GPU0", first_sample)
    broken = Backend("GPU1", fail=True)
    third = Backend("GPU2", second_sample)
    app = app_factory()
    app.hwmon = first
    app._gpu_devices = [
        SimpleNamespace(name=backend.name, pci_slot=backend.pci_slot, backend=backend)
        for backend in (first, broken, third)
    ]
    rows = app._compact_gpu_rows(first_sample)
    assert [row["name"] for row in rows] == ["GPU0", "GPU2"]
    assert rows[0]["fan_pct"] == 128 / 255 * 100
    assert rows[1]["fan_pct"] == 35


def test_compact_strip_thermal_preview_and_frozen_refresh(app_factory) -> None:
    from gpuctl.dashboard import CompactGpuStrip, CurvePreview, TileGrid

    def row(name: str, temp: float) -> dict:
        return {
            "name": name,
            "pci_slot": name + "-slot",
            "sample": Sample(t=1, edge_c=temp, power_w=100, gpu_busy_pct=50, vram_used=1024**3),
            "fan_pct": 40.0,
        }

    async def run() -> None:
        app = app_factory()
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            app.layout_name = "compact"
            await pilot.pause()
            grid = app.query_one(TileGrid)
            strip = app.query_one(CompactGpuStrip)
            grid.update_compact([row("GPU0", 55), row("GPU1", 62)])
            await pilot.pause()
            assert strip.display
            rendered = strip.render().plain
            assert "GPU0" in rendered and "GPU1" in rendered
            assert len(rendered.splitlines()) == 2, rendered
            assert grid.tile("temp").region.height >= 8
            assert not app.query_one(CurvePreview).display

            app.layout_name = "thermal"
            await pilot.pause()
            preview = app.query_one(CurvePreview)
            assert preview.display and not strip.display
            assert grid.tile("temp").region.height >= 8
            app._update_curve_preview()
            await pilot.pause()
            assert "no edge breakpoints" not in preview.render().plain

            app.layout_name = "classic"
            await pilot.pause()
            assert not preview.display and not strip.display

            app.layout_name = "compact"
            await pilot.pause()
            grid.update_compact([row("GPU0", 55)])
            before = strip.render().plain
            app._frozen = True
            app.on_poll_updated(PollUpdated(compact=[row("GPU2", 70)]))
            await pilot.pause()
            assert app._compact_rows[0]["name"] == "GPU2"
            assert strip.render().plain == before

    asyncio.run(run())


def test_kill_signal_variants_require_confirmation(app_factory, monkeypatch) -> None:
    import os
    import signal
    from pathlib import Path

    pid = os.getpid()
    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode().strip()
    executable = cmdline.split(" ", 1)[0]
    process = GpuProcess(
        pid, "test", 0, "compute", 10, 100, 0, 0, 100, executable,
    )
    calls = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: calls.append((pid, sig)))

    async def run() -> None:
        app = app_factory()
        async with app.run_test(size=(140, 44)) as pilot:
            await pilot.pause()
            panel = app.query_one(ProcessPanel)
            panel.update_processes([process])
            panel.query_one("#process-table").move_cursor(row=0)

            await pilot.press("K")
            await pilot.pause()
            assert isinstance(app.screen, KillProcessModal)
            assert app.screen.signal_name == "SIGTERM"
            assert not calls
            await pilot.click("#terminate")
            await pilot.pause()
            assert isinstance(app.screen, KillProcessModal)
            assert app.screen.final
            assert not calls, "the first confirmation must not signal the process"
            await pilot.click("#terminate")
            await pilot.pause()
            assert calls == [(pid, 0), (pid, signal.SIGTERM)]

            await pilot.press("ctrl+k")
            await pilot.pause()
            assert isinstance(app.screen, KillProcessModal)
            assert app.screen.signal_name == "SIGKILL"
            assert len(calls) == 2
            await pilot.click("#terminate")
            await pilot.pause()
            assert calls == [
                (pid, 0), (pid, signal.SIGTERM),
                (pid, 0), (pid, signal.SIGKILL),
            ]

    asyncio.run(run())


def test_frozen_updates_still_persist_and_export(app_factory) -> None:
    class History:
        def __init__(self):
            self.gpu = []
            self.host = []
            self.inference = []

        def record_gpu(self, sample):
            self.gpu.append(sample)

        def record_host(self, sample):
            self.host.append(sample)

        def record_inference(self, snapshot):
            self.inference.append(snapshot)

    class Exporter:
        def __init__(self):
            self.gpu = []
            self.host = []
            self.inference = []

        def update_gpu(self, sample, _name, _slot):
            self.gpu.append(sample)

        def update_host(self, sample):
            self.host.append(sample)

        def update_inference(self, snapshot):
            self.inference.append(snapshot)

    async def run() -> None:
        app = app_factory()
        app.history = History()
        app.exporter = Exporter()
        app._frozen = True
        sample = Sample(t=1.0, edge_c=60.0)
        host = HostSample(t=1.0, cpu_pct=25.0)
        snapshot = InferenceSnapshot(ok=True, gen_tps=12.5)
        async with app.run_test(size=(100, 30)):
            app.on_poll_updated(PollUpdated(sample=sample, host=host))
            app.on_inference_updated(InferenceUpdated(snapshot))
            assert app.samples[-1] is sample and app.host_samples[-1] is host
            assert app.history.gpu == [sample] and app.history.host == [host]
            assert app.history.inference == [snapshot]
            assert app.exporter.gpu == [sample] and app.exporter.host == [host]
            assert app.exporter.inference == [snapshot]

    asyncio.run(run())


def test_rpc_call_runs_client_off_event_loop(app_factory) -> None:
    class Client:
        def __init__(self):
            self.release = threading.Event()

        def call(self, _method, _params):
            self.release.wait(2)
            return {"ok": True}

    async def run() -> None:
        app = app_factory()
        client = Client()
        app.control_client = client
        task = asyncio.create_task(app._rpc_call("get_status", {}))
        try:
            await asyncio.sleep(0.05)
            assert not task.done(), "synchronous socket call blocked the event loop"
        finally:
            client.release.set()
        assert await asyncio.wait_for(task, timeout=1) == {"ok": True}

    asyncio.run(run())


def test_metrics_server_starts_and_stops_with_app(app_factory) -> None:
    async def run() -> None:
        app = app_factory(metrics_port=0)
        app.inference.save_log = lambda: None
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert app._metrics_server is not None
            await app.action_quit()
            assert app._metrics_server is None

    asyncio.run(run())


def test_app_quit_closes_history_when_available(app_factory) -> None:
    class History:
        closed = False

        def close(self):
            self.closed = True

    async def run() -> None:
        app = app_factory()
        app.history = History()
        app.inference.save_log = lambda: None
        async with app.run_test(size=(100, 30)):
            await app.action_quit()
            assert app.history.closed

    asyncio.run(run())


def test_snapped_chart_reuses_idle_render() -> None:
    class Harness(App):
        def compose(self):
            yield ChartView(id="chart")

    async def run() -> None:
        async with Harness().run_test(size=(80, 20)) as pilot:
            await pilot.pause()
            chart = pilot.app.query_one(ChartView)
            chart.set_series(
                [Series([(1.0, 20.0), (2.0, 30.0), (3.0, 25.0)], "cyan", (0, 50, 50))],
                x_range=(0.0, 4.0),
                y_range=(0.0, 40.0),
                snap=True,
            )
            first = chart.render()
            second = chart.render()
            assert first is second

    asyncio.run(run())

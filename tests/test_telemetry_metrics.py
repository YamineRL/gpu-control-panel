from __future__ import annotations

import pytest

from gpuctl.app import GpuCtlApp
from gpuctl.dashboard import HostPanel
from gpuctl.dashboard_common import signal_palette
from gpuctl.energy import integrate_power
from gpuctl.host import HostSample
from gpuctl.hwmon import Sample
from gpuctl.llama import (
    InferenceSnapshot,
    LlamaMonitor,
    LlamaTarget,
    RequestRecord,
    _history_from_metrics,
)


def test_host_panel_shows_pressure_and_distinct_zram_values():
    panel = HostPanel()
    panel._host = HostSample(
        t=1.0,
        memory_psi10=0.01,
        memory_psi60=0.02,
        memory_full_psi10=0.21,
        memory_full_psi60=0.30,
        zram_used=256 * 1024**3,
        zram_compressed=64 * 1024**3,
        zram_total=1024 * 1024**3,
        cgroup_used=1000 * 1024**3,
        cgroup_max=4000 * 1024**3,
        cgroup_anon=600 * 1024**3,
        cgroup_file=400 * 1024**3,
    )
    body = panel._body(120).plain
    assert "PSI 21.0%" in body
    details = panel._psi_line(120)
    assert "full 21.0%/10s" in details.plain
    assert "some  1.0%/10s" in details.plain
    assert "64.0/1,024.0 GB compressed" in details.plain
    assert "0.25x data" in details.plain
    assert "anon 600.0" in details.plain
    assert "file 400.0" in details.plain
    assert any(
        span.style == "bold " + signal_palette("obsidian")["border_crit"]
        for span in details.spans
    )


def test_psi_alert_requires_ten_seconds_and_notifies_once():
    app = object.__new__(GpuCtlApp)
    app._psi_full_since = None
    app._psi_alert_sent = False
    messages = []
    app.notify = lambda message, **kwargs: messages.append(message)

    app._check_psi_alert(HostSample(t=100.0, memory_full_psi10=0.21))
    app._check_psi_alert(HostSample(t=109.0, memory_full_psi10=0.21))
    assert messages == []
    app._check_psi_alert(HostSample(t=110.0, memory_full_psi10=0.21))
    app._check_psi_alert(HostSample(t=120.0, memory_full_psi10=0.21))
    assert len(messages) == 1
    app._check_psi_alert(HostSample(t=121.0, memory_full_psi10=0.05))
    app._check_psi_alert(HostSample(t=131.0, memory_full_psi10=0.21))
    app._check_psi_alert(HostSample(t=141.0, memory_full_psi10=0.21))
    assert len(messages) == 2


def test_strata_request_moe_fields_preserve_zero_and_missing_values():
    records = _history_from_metrics(
        [
            {
                "time": 10.0,
                "finish": "done",
                "output_tokens": 100,
                "hit_rate": 0,
                "pcie_share": 0.25,
                "ram_blobs": 0,
                "file_blobs": 2,
                "file_mb": 12.5,
                "client": "c1",
                "session": "s1",
            },
            {"time": 11.0, "finish": "done"},
        ],
        "idle",
        {},
        0,
        0,
    )
    assert records[0].moe_hit_rate == 0
    assert records[0].ram_blobs == 0
    assert records[0].pcie_share == 0.25
    assert records[0].file_mb == 12.5
    assert records[0].client == "c1"
    assert records[1].moe_hit_rate is None


def test_power_integration_uses_trapezoids_and_rejects_unknown_windows():
    points = [(100.0, 100.0), (102.0, 200.0), (104.0, 100.0)]
    assert integrate_power(points, 100.0, 104.0) == 600.0
    assert integrate_power(points, 101.0, 103.0) == 350.0
    assert integrate_power(points, 110.0, 112.0) is None
    assert integrate_power([], 100.0, 104.0) is None


def test_app_energy_metrics_use_retained_power_samples(monkeypatch):
    import gpuctl.app as app_module

    app = object.__new__(GpuCtlApp)
    app.samples = [Sample(t=990.0, power_w=100.0), Sample(t=992.0, power_w=200.0)]
    record = RequestRecord(
        at=190.0, status="done", output_tokens=100, read_s=0.0, decode_s=2.0
    )
    monkeypatch.setattr(app_module.time, "time", lambda: 200.0)
    monkeypatch.setattr(app_module.time, "monotonic", lambda: 1000.0)

    app._update_energy_metrics(InferenceSnapshot(history=(record,)))
    assert record.energy_j == 300.0
    assert record.joules_per_1k == 3000.0
    assert record.tok_s_per_watt == pytest.approx(100.0 / 300.0)


def test_app_energy_metrics_stay_unset_without_power_or_decode_window():
    app = object.__new__(GpuCtlApp)
    app.samples = [Sample(t=990.0, power_w=None)]
    record = RequestRecord(
        at=190.0, status="done", output_tokens=100, read_s=0.0, decode_s=2.0
    )
    app._update_energy_metrics(InferenceSnapshot(history=(record,)))
    assert record.energy_j is None
    assert record.joules_per_1k is None
    assert record.tok_s_per_watt is None


def test_strata_live_moe_snapshot_preserves_zero_and_derives_mb_per_token():
    monitor = LlamaMonitor()
    monitor._target = LlamaTarget("http://127.0.0.1:8095", engine="strata")
    monitor._model = "model-a"
    snapshot = monitor._strata_snapshot(
        {
            "live": {
                "state": "generating",
                "prompt_tokens": 100,
                "prompt_read": 100,
                "prompt_total": 100,
                "generated": 10,
                "tok_s": 12.5,
                "hit_rate": 0,
                "pcie_share": 0.25,
                "ram_blobs": 0,
                "file_blobs": 2,
                "file_mb": 12.5,
                "nvme_read_mbps": 3.5,
            },
            "engine": {"model": "model-a", "max_context": 1000},
            "requests": [],
        }
    )
    assert snapshot.moe_hit_rate == 0
    assert snapshot.pcie_share == 0.25
    assert snapshot.ram_blobs == 0
    assert snapshot.file_blobs == 2
    assert snapshot.nvme_read_mbps == 3.5
    assert snapshot.mb_per_token == 1.25


def test_decode_window_uses_engine_decode_time_not_total_duration():
    record = RequestRecord(
        at=100.0,
        status="done",
        output_tokens=100,
        read_s=2.0,
        decode_s=5.0,
        duration_s=20.0,
    )
    assert GpuCtlApp._decode_window(record, 200.0) == (102.0, 107.0)

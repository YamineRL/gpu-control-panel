"""Hardware-free contracts for the optional v2 services."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from dataclasses import asdict

import pytest

from gpuctl.daemon import ControlError, GpuDaemon
from gpuctl.fancurve import CurveConfig
from gpuctl.history import RETENTION_S, MetricStore
from gpuctl.host import HostSample
from gpuctl.hwmon import GpuLimits, Sample
from gpuctl.llama import InferenceSnapshot
from gpuctl.prometheus import PrometheusExporter, start_metrics_server, stop_metrics_server
from gpuctl.rpc import ControlClient, RPCError


def _rpc_server(path, responses):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(path))
    sock.listen()

    def serve():
        for response in responses:
            connection, _ = sock.accept()
            with connection:
                stream = connection.makefile("rb")
                request = json.loads(stream.readline())
                assert request["method"] == "get_status"
                connection.sendall((json.dumps(response) + "\n").encode())
                stream.close()
        sock.close()

    thread = threading.Thread(target=serve)
    thread.start()
    return thread


def test_rpc_client_uses_ndjson_and_surfaces_daemon_errors(tmp_path):
    path = tmp_path / "control.sock"
    server = _rpc_server(path, [{"result": {"ok": True}}, {"error": "denied"}])
    client = ControlClient(path)
    assert client.call("get_status") == {"ok": True}
    with pytest.raises(RPCError, match="denied"):
        client.call("get_status")
    server.join(timeout=2)
    assert not server.is_alive()


class _Backend:
    is_nvidia = False
    card_index = 0
    gpu_name = "fake"
    pci_slot = "0000:00:01.0"

    def __init__(self):
        from gpuctl.backends.base import GpuCapabilities
        self.capabilities = GpuCapabilities(fan_mode="pwm", sensors=frozenset({"edge"}))
        self._limits = GpuLimits(
            pwm_min=0, pwm_max=255, fan_min=0, fan_max=100,
            temp_crit={"edge": 100}, power_cap=200, power_cap_default=220,
            power_cap_min=100, power_cap_max=300,
        )

    def limits(self):
        return self._limits

    def read_sample(self):
        return Sample(t=1.0, edge_c=50, pwm=128, power_w=150)

    def pct_to_pwm(self, pct):
        return round(pct * 255 / 100)

    def pwm_to_pct(self, pwm):
        return pwm * 100 / 255

    def refresh_link(self):
        return None


class _Hardware:
    def __init__(self, fail=False):
        self.fail = fail
        self.fan_calls = []
        self.auto_calls = 0

    def set_fan_pct(self, backend, pct):
        if self.fail:
            raise ControlError("write denied")
        self.fan_calls.append(pct)

    def set_auto(self, backend):
        self.auto_calls += 1

    def set_power_cap(self, backend, watts):
        return 220 if watts is None else watts

    def set_native_curve(self, backend, profile):
        raise AssertionError("PWM fixture must not use native curve writes")


def _device():
    from gpuctl.backends.base import GpuDevice
    return GpuDevice(backend=_Backend(), name="fake", pci_slot="0000:00:01.0")


def test_daemon_validates_controls_and_rolls_back_failed_profile(monkeypatch):
    monkeypatch.setattr("gpuctl.daemon.save_config", lambda _config: None)
    hardware = _Hardware(fail=True)
    daemon = GpuDaemon(
        devices=[_device()], curve_config=CurveConfig(), hardware=hardware, persist=False
    )
    with pytest.raises(ControlError):
        daemon.set_fan_pct({"pct": 40})
    assert daemon.modes["0000:00:01.0"] == "auto"
    with pytest.raises(ControlError):
        daemon.set_profile({"name": "cool"})
    assert daemon.config.active == "quiet"
    assert daemon.modes["0000:00:01.0"] == "auto"
    assert hardware.auto_calls >= 1


def test_sqlite_history_round_trips_and_retention(tmp_path, monkeypatch):
    store = MetricStore(tmp_path / "metrics.db")
    sample = Sample(t=10, edge_c=55, fan_speed_pct=(20, None), throttle_reasons=("power",))
    store.record_gpu(sample)
    restored = store.gpu_history()[0]
    assert restored.edge_c == 55
    assert restored.fan_speed_pct == (20, None)
    assert restored.throttle_reasons == ("power",)

    now = time.time()
    monkeypatch.setattr("gpuctl.history.time.time", lambda: now - RETENTION_S - 1)
    store.record_host(HostSample(t=1, cpu_pct=10))
    monkeypatch.setattr("gpuctl.history.time.time", lambda: now)
    store.record_host(HostSample(t=2, cpu_pct=20))
    assert [item.cpu_pct for item in store.host_history(window_s=RETENTION_S * 2)] == [20]


def test_prometheus_http_endpoint_exports_latest_samples():
    exporter = PrometheusExporter()
    exporter.update_gpu(Sample(t=1, edge_c=60, power_w=175), "fake", "pci")
    exporter.update_host(HostSample(cpu_pct=25, memory_full_psi10=0.1))
    exporter.update_inference(InferenceSnapshot(ok=True, gen_tps=12.5))
    server, _ = start_metrics_server(0, exporter)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/metrics"
        with urllib.request.urlopen(url, timeout=2) as response:
            text = response.read().decode()
        assert 'gpuctl_gpu_temperature_edge_c{gpu="fake",pci_slot="pci"} 60.000000' in text
        assert "gpuctl_inference_decode_tokens_per_second 12.500000" in text
    finally:
        stop_metrics_server(server)


def test_http_inference_providers_parse_public_payloads():
    from gpuctl.inference.ollama import OllamaProvider
    from gpuctl.inference.vllm import VllmProvider

    vllm = VllmProvider("http://vllm")
    vllm._get = lambda _path: (
        b'vllm:model_info{model_name="model-a"} 1\n'
        b'vllm:num_requests_running 2\n'
        b'vllm:request_decode_tokens 100\n'
        b'vllm:request_decode_latency_seconds 10\n'
    )
    snapshot = vllm.poll()
    assert snapshot.ok and snapshot.model == "model-a"
    assert snapshot.gen_tps == 10 and snapshot.requests == 2

    ollama = OllamaProvider("http://ollama")
    ollama._get_json = lambda _path: [{"model": "model-b", "running": True}]
    snapshot = ollama.poll()
    assert snapshot.ok and snapshot.model == "model-b" and snapshot.requests == 1


def test_profile_dictionary_uses_curve_validation(monkeypatch):
    # The daemon accepts the same profile dictionary shape as the editor.
    monkeypatch.setattr("gpuctl.daemon.save_config", lambda _config: None)
    daemon = GpuDaemon(
        devices=[_device()], curve_config=CurveConfig(), hardware=_Hardware(), persist=False
    )
    raw = asdict(daemon.config.profiles["quiet"])
    raw["curves"]["edge"][0] = [0, 10]
    result = daemon.set_curve({"name": "quiet", "profile": raw})
    assert result["ok"] is True
    assert daemon.config.profiles["quiet"].curves["edge"][0] == [0, 10]


def test_local_software_profile_is_not_saved_without_daemon(monkeypatch):
    import gpuctl.cli as cli

    device = _device()
    curve_config = CurveConfig()
    saved = []
    monkeypatch.setattr(cli, "_devices", lambda _gpu: (device, device.backend))
    monkeypatch.setattr(cli, "DirectHardware", lambda: _Hardware())
    monkeypatch.setattr(cli, "load_config", lambda: (curve_config, None))
    monkeypatch.setattr(cli, "save_config", lambda config: saved.append(config))
    with pytest.raises(ControlError, match="profile not changed"):
        cli._local_control("set_profile", {"name": "cool"})
    assert saved == []
    assert curve_config.active == "quiet"


def test_local_native_profile_rolls_back_when_config_save_fails(monkeypatch):
    import gpuctl.cli as cli
    from gpuctl.backends.base import GpuCapabilities

    device = _device()
    device.backend.capabilities = GpuCapabilities(fan_mode="od_curve", sensors=frozenset({"edge"}))
    curve_config = CurveConfig()
    hardware = _Hardware()
    hardware.native_calls = []
    hardware.set_native_curve = lambda _backend, profile: hardware.native_calls.append(profile)
    monkeypatch.setattr(cli, "_devices", lambda _gpu: (device, device.backend))
    monkeypatch.setattr(cli, "DirectHardware", lambda: hardware)
    monkeypatch.setattr(cli, "load_config", lambda: (curve_config, None))

    def fail_save(_config):
        raise OSError("disk full")

    monkeypatch.setattr(cli, "save_config", fail_save)
    with pytest.raises(OSError, match="disk full"):
        cli._local_control("set_profile", {"name": "cool"})
    assert curve_config.active == "quiet"
    assert hardware.native_calls == [curve_config.profiles["cool"], curve_config.profiles["quiet"]]


def test_local_native_rollback_failure_is_reported(monkeypatch):
    import gpuctl.cli as cli
    from gpuctl.backends.base import GpuCapabilities

    device = _device()
    device.backend.capabilities = GpuCapabilities(fan_mode="od_curve", sensors=frozenset({"edge"}))
    curve_config = CurveConfig()

    class FailingRollback:
        def __init__(self):
            self.calls = 0

        def set_native_curve(self, _backend, _profile):
            self.calls += 1
            if self.calls == 2:
                raise ControlError("rollback denied")

    hardware = FailingRollback()
    monkeypatch.setattr(cli, "_devices", lambda _gpu: (device, device.backend))
    monkeypatch.setattr(cli, "DirectHardware", lambda: hardware)
    monkeypatch.setattr(cli, "load_config", lambda: (curve_config, None))

    def fail_save(_config):
        raise OSError("disk full")

    monkeypatch.setattr(cli, "save_config", fail_save)
    with pytest.raises(ControlError, match="native curve rollback failed"):
        cli._local_control("set_profile", {"name": "cool"})


def test_daemon_explicit_config_path_is_used_for_load_and_save(tmp_path, monkeypatch):
    path = tmp_path / "shared.toml"
    calls = []
    monkeypatch.setattr(
        "gpuctl.daemon.load_config",
        lambda config_path=None: calls.append(("load", config_path)) or (CurveConfig(), None),
    )
    monkeypatch.setattr(
        "gpuctl.daemon.save_config",
        lambda config_value, config_path=None: calls.append(("save", config_path)),
    )
    daemon = GpuDaemon(
        devices=[_device()], config_path=path, hardware=_Hardware(), persist=False
    )
    daemon.set_profile({"name": "cool"})
    assert calls == [("load", path), ("save", path)]


def test_slow_telemetry_subscriber_is_removed_when_queue_is_full():
    import queue

    daemon = GpuDaemon(devices=[], curve_config=CurveConfig(), persist=False)
    subscriber = queue.Queue(maxsize=1)
    subscriber.put({"old": True})
    daemon.subscribers.add(subscriber)

    daemon._publish({"new": True})
    assert not daemon.subscribers
    assert subscriber.get_nowait() == {"old": True}


def test_daemon_stop_closes_owned_store() -> None:
    class Store:
        closed = False

        def close(self):
            self.closed = True

    store = Store()
    daemon = GpuDaemon(
        devices=[], curve_config=CurveConfig(), store=store, persist=False
    )
    daemon.stop()
    assert store.closed


def test_sqlite_connection_is_reused(tmp_path, monkeypatch):
    import sqlite3

    real_connect = sqlite3.connect
    connections = []

    def counting_connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr("gpuctl.history.sqlite3.connect", counting_connect)
    store = MetricStore(tmp_path / "metrics.db")
    store.record_gpu(Sample(t=1, edge_c=50))
    store.record_host(HostSample(t=1, cpu_pct=10))
    store.gpu_history()
    assert len(connections) == 1


def test_inference_history_stores_summary_and_history_count(tmp_path):
    import sqlite3

    from gpuctl.llama import RequestRecord

    store = MetricStore(tmp_path / "metrics.db")
    snapshot = InferenceSnapshot(
        ok=True,
        model="model-a",
        history=(RequestRecord(at=1), RequestRecord(at=2)),
    )
    store.record_inference(snapshot)
    with sqlite3.connect(store.path) as connection:
        payload = json.loads(
            connection.execute("SELECT payload FROM metrics WHERE kind = 'inference'").fetchone()[0]
        )
    assert "history" not in payload
    assert payload["history_count"] == 2
    restored = store.inference_history()[0]
    assert restored.model == "model-a"
    assert restored.history == ()

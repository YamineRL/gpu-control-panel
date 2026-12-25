"""Tiny stdlib Prometheus endpoint for the latest gpuctl samples."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .host import HostSample
from .hwmon import Sample
from .llama import InferenceSnapshot


def _number(value) -> str | None:
    if value is None:
        return None
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return None


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class PrometheusExporter:
    """Thread-safe latest-value exporter; stale samples are not invented."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gpu: Sample | None = None
        self._host: HostSample | None = None
        self._inference: InferenceSnapshot | None = None
        self._gpu_name = "gpu"
        self._pci_slot = ""

    def update_gpu(self, sample: Sample, name: str = "gpu", pci_slot: str = "") -> None:
        with self._lock:
            self._gpu = sample
            self._gpu_name = name
            self._pci_slot = pci_slot

    def update_host(self, sample: HostSample) -> None:
        with self._lock:
            self._host = sample

    def update_inference(self, snapshot: InferenceSnapshot) -> None:
        with self._lock:
            self._inference = snapshot

    def render(self) -> str:
        lines = [
            "# HELP gpuctl_gpu_temperature_edge_c Edge temperature in degrees Celsius.",
            "# TYPE gpuctl_gpu_temperature_edge_c gauge",
            "# HELP gpuctl_gpu_power_watts GPU power draw in watts.",
            "# TYPE gpuctl_gpu_power_watts gauge",
            "# HELP gpuctl_gpu_vram_used_bytes GPU memory used in bytes.",
            "# TYPE gpuctl_gpu_vram_used_bytes gauge",
            "# HELP gpuctl_inference_decode_tokens_per_second Decode throughput.",
            "# TYPE gpuctl_inference_decode_tokens_per_second gauge",
            "# HELP gpuctl_host_memory_psi_full_fraction Full memory pressure fraction.",
            "# TYPE gpuctl_host_memory_psi_full_fraction gauge",
        ]
        with self._lock:
            gpu, host, inference = self._gpu, self._host, self._inference
            name, pci = self._gpu_name, self._pci_slot
        labels = f'gpu="{_label(name)}",pci_slot="{_label(pci)}"'
        if gpu is not None:
            for suffix, value in (
                ("gpuctl_gpu_temperature_edge_c", gpu.edge_c),
                ("gpuctl_gpu_temperature_junction_c", gpu.junction_c),
                ("gpuctl_gpu_power_watts", gpu.power_w),
                ("gpuctl_gpu_vram_used_bytes", gpu.vram_used),
                ("gpuctl_gpu_utilization_percent", gpu.gpu_busy_pct),
                ("gpuctl_gpu_fan_percent", gpu.fan_speed_pct[0] if gpu.fan_speed_pct else None),
            ):
                number = _number(value)
                if number is not None:
                    lines.append(f"{suffix}{{{labels}}} {number}")
        if host is not None:
            for suffix, value in (
                ("gpuctl_host_cpu_percent", host.cpu_pct),
                ("gpuctl_host_memory_used_bytes", host.ram_used),
                ("gpuctl_host_memory_full_psi10", host.memory_full_psi10),
                ("gpuctl_host_memory_full_psi60", host.memory_full_psi60),
            ):
                number = _number(value)
                if number is not None:
                    lines.append(f"{suffix} {number}")
        if inference is not None:
            for suffix, value in (
                ("gpuctl_inference_decode_tokens_per_second", inference.gen_tps),
                ("gpuctl_inference_prefill_tokens_per_second", inference.prefill_tps),
                ("gpuctl_inference_context_used_tokens", inference.ctx_used),
                ("gpuctl_inference_moe_hit_rate", inference.moe_hit_rate),
            ):
                number = _number(value)
                if number is not None:
                    lines.append(f"{suffix} {number}")
        return "\n".join(lines) + "\n"


class _MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        if self.path.split("?", 1)[0] != "/metrics":
            self.send_error(404)
            return
        body = self.server.exporter.render().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format, *args) -> None:
        return


def start_metrics_server(port: int, exporter: PrometheusExporter | None = None, host: str = "127.0.0.1"):
    exporter = exporter or PrometheusExporter()
    server = ThreadingHTTPServer((host, port), _MetricsHandler)
    server.exporter = exporter
    thread = threading.Thread(target=server.serve_forever, name="gpuctl-metrics", daemon=True)
    thread.start()
    return server, thread


def stop_metrics_server(server) -> None:
    if server is None:
        return
    server.shutdown()
    server.server_close()

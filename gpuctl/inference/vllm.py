"""vLLM Prometheus telemetry adapter."""

from __future__ import annotations

import time

from ..llama import InferenceSnapshot
from .base import HttpProvider


def parse_prometheus(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    """Parse the subset of Prometheus text needed by the provider.

    Labels are unescaped only for the simple quoted forms emitted by vLLM;
    malformed lines are ignored rather than making telemetry fatal.
    """
    result: dict[str, list[tuple[dict[str, str], float]]] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, separator, rest = line.partition(" ")
        if not separator:
            continue
        labels: dict[str, str] = {}
        if "{" in name:
            metric_name, label_text = name.split("{", 1)
            label_text = label_text.split("}", 1)[0]
            for item in label_text.split(","):
                key, equal, value = item.partition("=")
                if equal:
                    labels[key] = value.strip().strip('"')
            name = metric_name
        try:
            value = float(rest.split()[0])
        except (ValueError, IndexError):
            continue
        result.setdefault(name, []).append((labels, value))
    return result


def _sum(metrics: dict, name: str) -> float | None:
    values = metrics.get(name)
    return sum(value for _, value in values) if values else None


def _model(metrics: dict) -> str:
    for name in ("vllm:model_info", "vllm:model", "vllm:model_name"):
        for labels, _ in metrics.get(name, []):
            for key in ("model_name", "model", "name"):
                if labels.get(key):
                    return labels[key]
    return ""


class VllmProvider(HttpProvider):
    def poll(self) -> InferenceSnapshot:
        try:
            metrics = parse_prometheus(self._get("/metrics").decode(errors="replace"))
        except Exception as exc:
            return self._error(exc)
        running = _sum(metrics, "vllm:num_requests_running") or 0
        waiting = _sum(metrics, "vllm:num_requests_waiting") or 0
        decode_tokens = _sum(metrics, "vllm:request_decode_tokens")
        decode_seconds = _sum(metrics, "vllm:request_decode_latency_seconds")
        prefill_tokens = _sum(metrics, "vllm:request_prefill_tokens")
        prefill_seconds = _sum(metrics, "vllm:request_prefill_latency_seconds")
        gen_tps = decode_tokens / decode_seconds if decode_tokens is not None and decode_seconds else None
        prefill_tps = prefill_tokens / prefill_seconds if prefill_tokens is not None and prefill_seconds else None
        state = "prefill" if prefill_tps and not gen_tps else ("generate" if gen_tps else "idle")
        return InferenceSnapshot(
            ok=True,
            origin=self.origin,
            model=_model(metrics),
            state=state,
            gen_tps=gen_tps,
            prefill_tps=prefill_tps,
            last_gen_tps=gen_tps,
            last_prefill_tps=prefill_tps,
            requests=int(running + waiting),
            decoded_tokens=int(decode_tokens or 0),
        )

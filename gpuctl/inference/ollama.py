"""Ollama process telemetry from ``/api/ps``."""

from __future__ import annotations

from ..llama import InferenceSnapshot
from .base import HttpProvider


class OllamaProvider(HttpProvider):
    def poll(self) -> InferenceSnapshot:
        try:
            payload = self._get_json("/api/ps")
            processes = payload if isinstance(payload, list) else payload.get("models", [])
            if not isinstance(processes, list):
                raise ValueError("Ollama /api/ps returned an invalid process list")
            first = processes[0] if processes else {}
            model = str(first.get("model") or first.get("name") or "") if isinstance(first, dict) else ""
            running = sum(
                1 for item in processes
                if isinstance(item, dict) and item.get("running", True)
            )
            return InferenceSnapshot(
                ok=True,
                origin=self.origin,
                model=model,
                state="idle",
                requests=running,
            )
        except Exception as exc:
            return self._error(exc)

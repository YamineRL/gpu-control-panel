"""Common provider interface and small HTTP helpers."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Protocol

from ..llama import InferenceSnapshot, LlamaMonitor, LlamaTarget


class InferenceProvider(Protocol):
    def poll(self) -> InferenceSnapshot: ...
    def save_log(self) -> None: ...


class HttpProvider:
    log_path = None

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 1.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.origin = self.base_url

    def _get(self, path: str) -> bytes:
        url = self.base_url + path
        request = urllib.request.Request(url)
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return response.read()

    def _get_json(self, path: str):
        return json.loads(self._get(path))

    def _error(self, exc: Exception) -> InferenceSnapshot:
        return InferenceSnapshot(ok=False, error=str(exc), origin=self.origin)


class LlamaProvider(HttpProvider):
    """Adapter for the existing llama.cpp/Strata discovery and rate logic."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None, engine: str = "llama") -> None:
        self.engine = engine
        self.monitor = LlamaMonitor()
        if base_url:
            super().__init__(base_url, api_key)
            self.origin = base_url
            self.monitor._target = LlamaTarget(base_url=base_url, api_key=api_key, engine=engine)
        else:
            self.origin = ""

    def poll(self) -> InferenceSnapshot:
        return self.monitor.poll()

    def save_log(self) -> None:
        self.monitor.save_log()

    @property
    def log_path(self):
        return self.monitor.log_path


def create_provider(name: str = "auto", base_url: str | None = None, api_key: str | None = None):
    """Create a provider by name; ``auto`` preserves legacy discovery."""
    normalized = name.lower()
    if normalized in ("auto", "llama", "llama.cpp", "strata"):
        engine = "strata" if normalized == "strata" else "llama"
        return LlamaProvider(base_url, api_key, engine=engine)
    if normalized == "vllm":
        if not base_url:
            base_url = "http://127.0.0.1:8000"
        return VllmProvider(base_url, api_key)
    if normalized == "ollama":
        if not base_url:
            base_url = "http://127.0.0.1:11434"
        return OllamaProvider(base_url, api_key)
    raise ValueError(f"unknown inference provider {name!r}")


# Imported at the end to avoid a cycle while the package exports are built.
from .ollama import OllamaProvider
from .vllm import VllmProvider

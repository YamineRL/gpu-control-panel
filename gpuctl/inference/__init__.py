"""Pluggable inference telemetry providers.

The default remains the existing llama.cpp/Strata auto-discovery monitor.  The
factory also supports explicit vLLM and Ollama HTTP endpoints without adding a
web or numerical dependency.
"""

from .base import InferenceProvider, create_provider
from .ollama import OllamaProvider
from .vllm import VllmProvider

__all__ = ["InferenceProvider", "create_provider", "OllamaProvider", "VllmProvider"]

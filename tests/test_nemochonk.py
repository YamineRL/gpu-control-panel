"""gpuctl finds the standalone strata-nemochonk engine and reads its /metrics.

Run: PYTHONPATH=. .venv/bin/python tests/test_nemochonk.py
"""

from __future__ import annotations

import json
import shlex
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpuctl import llama

METRICS = {
    "engine": {"model": "nemochonk-nano-95b", "max_context": 131072,
               "context": 131072, "error": None},
    "live": {"state": "reading", "prompt_tokens": 13817, "reused": 1000,
             "generated": 0, "elapsed_s": 100.0,
             "prompt_total": 12817, "prompt_read": 4096},
    "requests": [],
}


class _Engine(BaseHTTPRequestHandler):
    """Serves only what the real engine serves: /metrics, and no /slots."""

    def do_GET(self) -> None:
        found = self.path == "/metrics"
        body = json.dumps(METRICS if found else {"error": "not found"}).encode()
        self.send_response(200 if found else 404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def test_nemochonk_command_line_is_polled_as_strata() -> None:
    server = HTTPServer(("127.0.0.1", 0), _Engine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        target = llama._target_from_argv(
            shlex.split(
                "/opt/build-hip/strata-nemochonk --model /m/Nemo-IQ2_XXS.gguf --mtp 0 "
                f"--host 127.0.0.1 --port {server.server_port}"
            ),
            origin="strata",
        )
        assert target is not None
        original = llama.discover_targets
        llama.discover_targets = lambda: [target]
        try:
            snap = llama.LlamaMonitor().poll()
        finally:
            llama.discover_targets = original
    finally:
        server.shutdown()
    assert snap.ok, snap.error
    assert snap.model == "nemochonk-nano-95b", snap.model
    assert snap.state == "prefill", snap.state
    assert snap.prompt_processed == 4096, snap.prompt_processed
    assert abs(snap.prefill_tps - 40.96) < 0.01, snap.prefill_tps
    assert snap.ctx_total == 131072, snap.ctx_total


if __name__ == "__main__":
    test_nemochonk_command_line_is_polled_as_strata()
    print("all checks passed")

"""Small newline-delimited JSON client for the optional gpuctld socket.

The client is synchronous by design.  Textual callers must invoke it with
``asyncio.to_thread`` (or another worker); CLI one-shot commands can call it
directly.  No passwords are sent over the socket.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Iterator

from . import config


class RPCError(RuntimeError):
    """A daemon reported an error or returned an invalid response."""


def _encode(message: dict) -> bytes:
    return (json.dumps(message, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _read_line(stream) -> dict:
    line = stream.readline(1024 * 1024)
    if not line:
        raise RPCError("gpuctld closed the connection")
    try:
        message = json.loads(line)
    except (UnicodeDecodeError, ValueError) as exc:
        raise RPCError(f"invalid gpuctld response: {exc}") from exc
    if not isinstance(message, dict):
        raise RPCError("gpuctld returned a non-object response")
    return message


class ControlClient:
    """One-shot RPC client; each call uses a short-lived Unix connection."""

    def __init__(self, socket_path: str | Path | None = None, timeout: float = 3.0) -> None:
        self.socket_path = Path(socket_path or config.SOCKET_FILE)
        self.timeout = timeout

    def call(self, method: str, params: dict | None = None) -> dict:
        request = {"method": method, "params": params or {}}
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(self.timeout)
                sock.connect(str(self.socket_path))
                sock.sendall(_encode(request))
                with sock.makefile("rb") as stream:
                    response = _read_line(stream)
        except (OSError, ValueError) as exc:
            raise RPCError(f"cannot reach gpuctld at {self.socket_path}: {exc}") from exc
        if response.get("error"):
            raise RPCError(str(response["error"]))
        result = response.get("result")
        return result if isinstance(result, dict) else {}

    def telemetry(self, gpu: str | None = None) -> Iterator[dict]:
        """Yield telemetry events until the daemon or local connection ends."""
        params = {"gpu": gpu} if gpu is not None else {}
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stream = None
        try:
            sock.settimeout(self.timeout)
            sock.connect(str(self.socket_path))
            sock.sendall(_encode({"method": "subscribe_telemetry", "params": params}))
            stream = sock.makefile("rb")
        except (OSError, ValueError) as exc:
            sock.close()
            raise RPCError(f"cannot subscribe to gpuctld: {exc}") from exc
        try:
            while True:
                message = _read_line(stream)
                if message.get("error"):
                    raise RPCError(str(message["error"]))
                if message.get("event") == "telemetry":
                    yield message.get("result") or {}
        finally:
            if stream is not None:
                stream.close()
            sock.close()

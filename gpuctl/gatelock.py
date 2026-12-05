"""Gate lock and audit: who asked for a model, and a way to stop loads.

The strata-gate (stack/strata-gate/gate.mjs) reads a lock file on every
request. The file holds nothing (no lock), ``none`` (no model change at all:
only the loaded model is served) or a model id (only that model is served).
A blocked request gets HTTP 409. The gate also lists the last 50 swap, load
and blocked events with the caller in ``/gate/status`` under ``events``.
"""

from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .llama import GATE_STATUS_URL, _http_json

LOCK_FILE = Path(
    os.environ.get("GATE_LOCK_FILE")
    or Path.home() / ".config" / "strata-gate" / "lock"
)
UNLOAD_URL = os.environ.get("GPUCTL_UNLOAD_URL", "http://127.0.0.1:8091/unload")


@dataclass
class GateInfo:
    reachable: bool = False
    has_events: bool = False  # False: the running gate is older than the lock code
    lock: str | None = None
    loaded_model: str | None = None
    events: list[dict] = field(default_factory=list)
    error: str | None = None


def read_lock(path: Path | None = None) -> str | None:
    try:
        return (path or LOCK_FILE).read_text().strip() or None
    except OSError:
        return None


def write_lock(value: str | None, path: Path | None = None) -> None:
    """``None`` releases the lock; anything else is written as the lock."""
    target = path or LOCK_FILE
    if value is None:
        try:
            target.unlink()
        except FileNotFoundError:
            pass
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(value.strip() + "\n")
    os.replace(tmp, target)


def fetch_gate(url: str | None = None) -> GateInfo:
    url = url or GATE_STATUS_URL
    if url.lower() in ("", "off", "0", "none"):
        return GateInfo(error="gate polling is off")
    data, error = _http_json(url, None, timeout=0.5)
    if not isinstance(data, dict):
        return GateInfo(error=error or "no data")
    events = data.get("events")
    return GateInfo(
        reachable=True,
        has_events=isinstance(events, list),
        lock=data.get("lock") if "lock" in data else read_lock(),
        loaded_model=data.get("loaded_model"),
        events=events if isinstance(events, list) else [],
    )


def unload_models(url: str | None = None) -> str | None:
    """Ask llama-swap to stop its loaded model. Returns an error text or None."""
    try:
        with urllib.request.urlopen(url or UNLOAD_URL, timeout=15):
            return None
    except urllib.error.HTTPError as exc:
        return f"HTTP {exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return str(getattr(exc, "reason", exc))


SWAP_CGROUP = Path(
    os.environ.get("GPUCTL_SWAP_CGROUP")
    or "/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/llama-swap.service"
)
RESTART_SCRIPT = Path(
    os.environ.get("GPUCTL_RESTART_SCRIPT")
    or Path.home() / "Documents/AI/models/strata-ops/restart-now.sh"
)
RESTART_LOG = Path(os.environ.get("GPUCTL_RESTART_LOG") or "/tmp/gpuctl-restart-now.log")


def _kv(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in path.read_text().splitlines():
            parts = line.replace(":", " ").split()
            if len(parts) >= 2 and parts[1].isdigit():
                out[parts[0]] = int(parts[1])
    except OSError:
        pass
    return out


def _read_int(path: Path) -> int:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return 0


@dataclass
class EngineRam:
    name: str = ""   # engine processes in the llama-swap cgroup, "" = none
    own: int = 0     # anon bytes (the engine's own memory)
    cache: int = 0   # page cache bytes charged to llama-swap (expert files)
    cap: int = 0     # MemoryMax, 0 = none


def engine_ram(cgroup: Path | None = None, proc: Path = Path("/proc")) -> EngineRam:
    """RAM the model engine holds, from the llama-swap cgroup."""
    cg = cgroup or SWAP_CGROUP
    stat = _kv(cg / "memory.stat")
    names = []
    try:
        pids = (cg / "cgroup.procs").read_text().split()
    except OSError:
        pids = []
    for pid in pids:
        try:
            name = (proc / pid / "comm").read_text().strip()
        except OSError:
            continue
        if name != "llama-swap" and _kv(proc / pid / "status").get("VmRSS", 0) * 1024 >= 2**28:
            names.append(name)
    return EngineRam("+".join(names), stat.get("anon", 0), stat.get("file", 0),
                     _read_int(cg / "memory.max"))


def restart_now(script: Path | None = None, log: Path | None = None) -> str | None:
    """Start restart-now.sh in the background. It cuts a running request.
    Returns an error text or None."""
    import subprocess

    s = script or RESTART_SCRIPT
    if not os.access(s, os.X_OK):
        return f"{s} not found or not executable"
    with open(log or RESTART_LOG, "w") as out:
        subprocess.Popen([str(s)], stdout=out, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    return None


def lock_label(lock: str | None) -> str:
    if not lock:
        return "OFF (any client may load or swap a model)"
    if lock == "none":
        return "ON: no model change allowed"
    return f"ON: only {lock} allowed"


def format_event(event: dict, now: float | None = None) -> str:
    now = now if now is not None else time.time()
    t = float(event.get("t") or 0) / 1000.0
    clock = time.strftime("%H:%M:%S", time.localtime(t)) if t else "--:--:--"
    kind = str(event.get("kind", "?")).upper()
    who = event.get("who") or event.get("cls") or "?"
    model = event.get("model") or "?"
    extra = f" (from {event['from']})" if event.get("from") else ""
    if event.get("idle_s"):
        extra += f" (no bytes for {event['idle_s']}s, slot freed)"
    return f"{clock}  {kind:<7} {who}  ->  {model}{extra}"

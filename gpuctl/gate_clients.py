"""Which client sent each engine request, read from strata-gate.

The gate (stack/strata-gate/gate.mjs) puts every model request through one
queue. ``/gate/status`` lists the queue and the last 50 requests, each with
``who``: the X-Strata-Client header, else the User-Agent (``omp/19.4.2``,
``OpenAI/Python 1.99.0``), or ``<agent> ses_...`` for an opencode session.
The process panel (``v``) shows these rows under the GPU processes.
"""

from __future__ import annotations

import re
import time

from .llama import GATE_STATUS_URL, _http_json

CLIENT_WIDTH = 14  # the CLIENT column: longer names end in "…"
MODEL_WIDTH = 24
ROWS_SHOWN = 20

# User-Agent prefixes that say little by themselves, mapped to a short name.
_UA_NAMES = (
    ("openai/python", "openai-py"),  # OpenAI Python SDK clients (or set X-Strata-Client)
    ("openai/js", "openai-js"),
    ("python-httpx", "httpx"),
    ("python-requests", "requests"),
    ("python-urllib", "urllib"),
)
_OPENCODE_SESSION = re.compile(r"^(\S+)\s+ses_\S+$")


def _cut(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def short_client(who: object, width: int = CLIENT_WIDTH) -> str:
    """A narrow client label for one gate row."""
    text = str(who or "").strip()
    if not text:
        return "?"
    session = _OPENCODE_SESSION.match(text)
    if session:
        agent = session.group(1)
        # "session" means the box server did not know the session (the Mac).
        return _cut("opencode" if agent == "session" else f"oc:{agent}", width)
    lower = text.lower()
    for prefix, name in _UA_NAMES:
        if lower.startswith(prefix):
            return _cut(name, width)
    # "omp/19.4.2 (linux)" -> "omp/19.4.2": the first word carries the name.
    return _cut(text.split()[0], width)


def _clock(ms: object) -> str:
    try:
        return time.strftime("%H:%M:%S", time.localtime(float(ms) / 1000.0))
    except (TypeError, ValueError, OverflowError, OSError):
        return "--"


def _secs(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "--"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds // 60:.0f}m{seconds % 60:02.0f}"
    return f"{seconds // 3600:.0f}h{(seconds % 3600) // 60:02.0f}"


def gate_rows(data: object, now: float | None = None, limit: int = ROWS_SHOWN) -> list[tuple[str, ...]]:
    """Rows (STARTED, STATE, CLIENT, CLASS, KIND, MODEL, TIME), newest first.

    Queued requests come first, then ``recent`` (a running request is there
    with no ``end``). Unknown or broken entries are skipped.
    """
    if not isinstance(data, dict):
        return []
    now_ms = (time.time() if now is None else now) * 1000.0
    rows: list[tuple[str, ...]] = []
    for item in data.get("queue") or []:
        if not isinstance(item, dict):
            continue
        waited = item.get("waiting_s")
        rows.append((
            "--",
            "queued",
            short_client(item.get("who")),
            str(item.get("cls") or ""),
            "",
            _cut(str(item.get("model") or ""), MODEL_WIDTH),
            _secs(float(waited)) if isinstance(waited, (int, float)) else "--",
        ))
    for item in data.get("recent") or []:
        if not isinstance(item, dict):
            continue
        start, end = item.get("start"), item.get("end")
        running = not isinstance(end, (int, float))
        took = None
        if isinstance(start, (int, float)):
            took = ((now_ms if running else float(end)) - float(start)) / 1000.0
        kind = str(item.get("kind") or "")
        rows.append((
            _clock(start),
            "running" if running else "done",
            short_client(item.get("who")),
            str(item.get("cls") or ""),
            "compact" if kind == "compaction" else kind,
            _cut(str(item.get("model") or ""), MODEL_WIDTH),
            _secs(took),
        ))
    return rows[:limit]


def fetch_gate_rows(url: str | None = None) -> tuple[list[tuple[str, ...]], str | None]:
    """``(rows, error)``. One short GET; never raises, never loads a model."""
    url = url or GATE_STATUS_URL
    if url.lower() in ("", "off", "0", "none"):
        return [], "gate polling is off"
    data, error = _http_json(url, None, timeout=0.3)
    if not isinstance(data, dict):
        return [], error or "no data"
    return gate_rows(data), None

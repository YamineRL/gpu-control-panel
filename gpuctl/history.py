"""Optional bounded SQLite telemetry history.

Each row is one JSON event.  One locked connection is reused by Textual
workers and the daemon, with schema/WAL setup performed once.  The database
is deliberately small: 24 hours of retention and a hard row cap bound disk
use; pruning runs periodically rather than on every sample.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, get_origin, get_type_hints

from . import config
from .host import HostSample
from .hwmon import Sample
from .llama import InferenceSnapshot, RequestRecord

RETENTION_S = 24 * 60 * 60
MAX_ROWS = 100_000
PRUNE_INTERVAL_S = 60.0


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _dataclass_dict(value) -> dict:
    return _json_value(asdict(value))


def _construct(cls, raw: dict):
    names = {item.name for item in fields(cls)}
    values = {key: value for key, value in raw.items() if key in names}
    hints = get_type_hints(cls)
    for name, value in list(values.items()):
        if isinstance(value, list) and get_origin(hints.get(name)) is tuple:
            values[name] = tuple(value)
    return cls(**values)


def _inference_from_dict(raw: dict) -> InferenceSnapshot:
    history = raw.get("history") or ()
    records = tuple(_construct(RequestRecord, item) for item in history if isinstance(item, dict))
    raw = dict(raw)
    raw["history"] = records
    return _construct(InferenceSnapshot, raw)


class MetricStore:
    """SQLite ring buffer for GPU, host, and inference events."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or config.HISTORY_FILE)
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        self._last_prune: float | None = None

    def _connect(self) -> sqlite3.Connection:
        with self._lock:
            if self._connection is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                connection = sqlite3.connect(
                    self.path, timeout=5, check_same_thread=False
                )
                try:
                    connection.execute("PRAGMA journal_mode=WAL")
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS metrics ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "t REAL NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL)"
                    )
                    connection.execute(
                        "CREATE INDEX IF NOT EXISTS metrics_t_kind ON metrics(t, kind)"
                    )
                except sqlite3.Error:
                    connection.close()
                    raise
                self._connection = connection
            return self._connection

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def _insert(self, kind: str, payload: dict, wall_time: float | None = None) -> None:
        now = time.time() if wall_time is None else wall_time
        try:
            with self._lock:
                connection = self._connect()
                with connection:
                    connection.execute(
                        "INSERT INTO metrics(t, kind, payload) VALUES (?, ?, ?)",
                        (now, kind, json.dumps(payload, separators=(",", ":"), allow_nan=False)),
                    )
                    if (
                        self._last_prune is None
                        or now < self._last_prune
                        or now - self._last_prune >= PRUNE_INTERVAL_S
                    ):
                        connection.execute(
                            "DELETE FROM metrics WHERE t < ?", (now - RETENTION_S,)
                        )
                        connection.execute(
                            "DELETE FROM metrics WHERE id NOT IN "
                            "(SELECT id FROM metrics ORDER BY id DESC LIMIT ?)", (MAX_ROWS,)
                        )
                        self._last_prune = now
        except (OSError, sqlite3.Error, TypeError, ValueError):
            # Metrics persistence must never stop monitoring or fan control.
            return

    def record_gpu(self, sample: Sample) -> None:
        self._insert("gpu", _dataclass_dict(sample))

    def record_host(self, sample: HostSample) -> None:
        self._insert("host", _dataclass_dict(sample))

    def record_inference(self, snapshot: InferenceSnapshot) -> None:
        # Do not call asdict() here: it recursively serializes the growing
        # request history even when that history is not persisted.
        payload = {
            item.name: _json_value(getattr(snapshot, item.name))
            for item in fields(snapshot)
            if item.name != "history"
        }
        payload["history_count"] = len(snapshot.history)
        self._insert("inference", payload)

    def _load(self, kind: str, window_s: float) -> list[dict]:
        try:
            with self._lock:
                connection = self._connect()
                rows = connection.execute(
                    "SELECT t, payload FROM metrics WHERE kind = ? AND t >= ? "
                    "ORDER BY t ASC", (kind, time.time() - window_s),
                ).fetchall()
                return [{"wall_t": row[0], **json.loads(row[1])} for row in rows]
        except (OSError, sqlite3.Error, TypeError, ValueError):
            return []

    def gpu_history(self, window_s: float = 3600) -> list[Sample]:
        result = []
        for raw in self._load("gpu", window_s):
            try:
                result.append(_construct(Sample, raw))
            except (TypeError, ValueError):
                continue
        return result

    def host_history(self, window_s: float = 3600) -> list[HostSample]:
        result = []
        for raw in self._load("host", window_s):
            try:
                result.append(_construct(HostSample, raw))
            except (TypeError, ValueError):
                continue
        return result

    def inference_history(self, window_s: float = 3600) -> list[InferenceSnapshot]:
        result = []
        for raw in self._load("inference", window_s):
            try:
                result.append(_inference_from_dict(raw))
            except (TypeError, ValueError):
                continue
        return result

"""XDG configuration and state locations for gpuctl.

The application remains usable without a daemon.  Paths are evaluated at import
 time so existing tests and screenshot tooling can override XDG_* in the usual
 way; ``GPUCTL_CONFIG_DIR`` and ``GPUCTL_STATE_DIR`` are explicit overrides.
"""

from __future__ import annotations

import os
from pathlib import Path


def _xdg_dir(variable: str, fallback: str, override: str) -> Path:
    explicit = os.environ.get(override)
    if explicit:
        return Path(explicit).expanduser()
    value = os.environ.get(variable)
    if value:
        return Path(value).expanduser()
    return Path.home() / fallback


CONFIG_DIR = _xdg_dir("XDG_CONFIG_HOME", ".config", "GPUCTL_CONFIG_DIR") / "gpuctl"
STATE_DIR = _xdg_dir("XDG_STATE_HOME", ".local/state", "GPUCTL_STATE_DIR") / "gpuctl"
RUNTIME_DIR = Path(
    os.environ.get("GPUCTL_RUNTIME_DIR")
    or os.environ.get("XDG_RUNTIME_DIR")
    or "/run"
) / "gpuctl"

CONFIG_FILE = Path(os.environ.get("GPUCTL_CONFIG_FILE") or CONFIG_DIR / "config.toml")
STATE_FILE = STATE_DIR / "state.json"
PROBE_STATE_FILE = STATE_DIR / "probe-interval.json"
LAYOUT_STATE_FILE = STATE_DIR / "layout.json"
FAN_CURVE_FILE = CONFIG_DIR / "fancurve.json"
HISTORY_FILE = STATE_DIR / "metrics.db"
SOCKET_FILE = Path(os.environ.get("GPUCTL_SOCKET_FILE") or RUNTIME_DIR / "control.sock")

# The v1 files lived at the repository root.  Keep reading them during the
# first v2 run, then write only to XDG locations.
LEGACY_FILES = {
    "fancurve": Path(".gpuctl_fancurve.json"),
    "state": Path(".gpuctl_state"),
    "probe": Path(".gpuctl_probe_interval"),
    "layout": Path(".gpuctl_layout"),
}


def ensure_dirs() -> None:
    for directory in (CONFIG_DIR, STATE_DIR, RUNTIME_DIR):
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            # A read-only home or runtime directory must not prevent monitor-
            # only use.  The individual read/write helpers report failures.
            pass


def migrate_legacy() -> None:
    """Copy v1 state into XDG paths without destroying the old files."""
    ensure_dirs()
    destinations = {
        "fancurve": FAN_CURVE_FILE,
        "state": STATE_FILE,
        "probe": PROBE_STATE_FILE,
        "layout": LAYOUT_STATE_FILE,
    }
    for name, source in LEGACY_FILES.items():
        destination = destinations[name]
        if destination.exists():
            continue
        # v1 used both .gpuctl_state and .gpuctl_state.json (and similarly
        # for probe/layout) during its lifetime.  Accept either without
        # destroying the original file.
        candidates = (source, Path(str(source) + ".json"))
        legacy = next((path for path in candidates if path.is_file()), None)
        if legacy is None:
            continue
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(legacy.read_bytes())
        except OSError:
            pass

"""Isolate gpuctl XDG config/state paths during pytest runs.

Must execute before ``gpuctl.config`` is imported so tests never overwrite the
user's real ``~/.config/gpuctl/config.toml`` or ``~/.local/state/gpuctl/*``.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile

_TEST_ROOT = tempfile.mkdtemp(prefix="gpuctl-pytest-")
os.environ.setdefault("GPUCTL_CONFIG_DIR", os.path.join(_TEST_ROOT, "config"))
os.environ.setdefault("GPUCTL_STATE_DIR", os.path.join(_TEST_ROOT, "state"))
os.environ.setdefault("GPUCTL_RUNTIME_DIR", os.path.join(_TEST_ROOT, "runtime"))
atexit.register(shutil.rmtree, _TEST_ROOT, True)

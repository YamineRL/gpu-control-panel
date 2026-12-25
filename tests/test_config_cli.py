from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from gpuctl import config


def test_legacy_state_migration_accepts_both_filename_variants(tmp_path: Path, monkeypatch) -> None:
    destination = tmp_path / "xdg" / "state.json"
    legacy = tmp_path / ".gpuctl_state"
    monkeypatch.setattr(config, "STATE_FILE", destination)
    monkeypatch.setattr(config, "PROBE_STATE_FILE", tmp_path / "probe.json")
    monkeypatch.setattr(config, "LAYOUT_STATE_FILE", tmp_path / "layout.json")
    monkeypatch.setattr(config, "FAN_CURVE_FILE", tmp_path / "fancurve.json")
    monkeypatch.setattr(config, "LEGACY_FILES", {"state": legacy})

    legacy.write_text("300")
    config.migrate_legacy()
    assert destination.read_text() == "300"
    assert legacy.read_text() == "300"

    destination.unlink()
    legacy.unlink()
    legacy.with_name(legacy.name + ".json").write_text("900")
    config.migrate_legacy()
    assert destination.read_text() == "900"


def test_root_cli_rejects_missing_gpu_value() -> None:
    result = subprocess.run(
        [sys.executable, "main.py", "--gpu"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert "--gpu requires an index or PCI-slot substring" in result.stderr


def test_explicit_gpu_without_devices_is_an_error(monkeypatch) -> None:
    import gpuctl.app as app_module
    import gpuctl.backends as backends

    monkeypatch.setattr(backends, "discover_all", lambda: [])
    with pytest.raises(SystemExit, match="matches no discovered GPU"):
        app_module.main(gpu="0")


def test_monitor_only_mode_still_runs_without_devices(monkeypatch) -> None:
    import gpuctl.app as app_module
    import gpuctl.backends as backends

    monkeypatch.setattr(backends, "discover_all", lambda: [])
    runs = []

    class FakeApp:
        def __init__(self, backend, debug=False) -> None:
            self.backend = backend
            self.debug = debug

        def run(self) -> None:
            runs.append(self)

    monkeypatch.setattr(app_module, "GpuCtlApp", FakeApp)
    app_module.main()
    assert len(runs) == 1
    assert runs[0].backend.__class__.__name__ == "NullBackend"

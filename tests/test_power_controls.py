"""Hardware-free power-cap and prefill-control regression tests."""

from __future__ import annotations

import asyncio
import tomllib
from dataclasses import replace
from types import SimpleNamespace

from gpuctl.app import GpuCtlApp
from gpuctl.fancurve import (
    CurveConfig,
    CurveProfile,
    FanCurveController,
    DEFAULT_PROFILES,
    _from_raw,
    _toml_config,
)
from gpuctl.hwmon import GpuLimits
from gpuctl.privileged import RootFanHelper, sudo_nvidia_fan
from gpuctl.screens import PowerCapModal
from textual.app import App
from textual.widgets import Input, Label


def _limits() -> GpuLimits:
    return GpuLimits(
        pwm_min=0,
        pwm_max=255,
        fan_min=0,
        fan_max=0,
        power_cap=200.0,
        power_cap_default=220.0,
        power_cap_min=100.0,
        power_cap_max=300.0,
    )


def test_power_cap_target_clamps_and_restores_stock() -> None:
    app = object.__new__(GpuCtlApp)
    app.hwmon = SimpleNamespace(limits=_limits)

    assert app._power_cap_target(50) == 100.0
    assert app._power_cap_target(999) == 300.0
    assert app._power_cap_target(180) == 180.0
    assert app._power_cap_target(None) == 220.0


class FakeStdin:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.closing = False

    def is_closing(self) -> bool:
        return self.closing

    def write(self, data: bytes) -> None:
        self.lines.append(data.decode().strip())

    async def drain(self) -> None:
        pass

    def close(self) -> None:
        self.closing = True


class FakeProcess:
    def __init__(self) -> None:
        self.returncode = None
        self.stdin = FakeStdin()


def test_native_power_cap_uses_microwatts_without_clock_or_voltage_commands() -> None:
    async def run() -> None:
        process = FakeProcess()
        helper = RootFanHelper(process, native_curve=True)
        assert await helper.set_power_cap(220_000_000)
        assert process.stdin.lines == ["power_cap 220000000"]

    asyncio.run(run())


def test_profile_power_cap_and_prefill_fields_roundtrip() -> None:
    profile = CurveProfile(
        curves={"edge": [[0, 0], [100, 100]]},
        min_spin_pct=0,
        hysteresis_c=2,
        spin_down_delay_s=1,
        ramp_down_pct_per_s=5,
        ramp_up_pct_per_s=10,
        smoothing_s=0,
        lookahead_s=0,
        primary_sensor="edge",
        power_cap_w=180.0,
        prefill_boost_pct=25.0,
        prefill_min_tokens=128,
    )
    raw = tomllib.loads(_toml_config(CurveConfig(profiles={"test": profile})))
    restored = _from_raw(raw).profiles["test"]
    assert restored.power_cap_w == 180.0
    assert restored.prefill_boost_pct == 25.0
    assert restored.prefill_min_tokens == 128


def test_prefill_boost_and_idle_relaxation() -> None:
    profile = CurveProfile(
        curves={"edge": [[0, 0], [100, 0]]},
        min_spin_pct=0,
        hysteresis_c=2,
        spin_down_delay_s=0,
        ramp_down_pct_per_s=10,
        ramp_up_pct_per_s=10,
        smoothing_s=0,
        lookahead_s=0,
        prefill_boost_pct=30,
        prefill_min_tokens=100,
    )
    controller = FanCurveController(profile, {}, 10, 0, primary_sensor="edge")
    assert controller.step(0, {"edge": 50}, True, 100) == 30
    assert controller.step(1, {"edge": 50}, False, 100) == 20


class _FakeExecProcess:
    returncode = 0

    async def communicate(self) -> tuple[bytes, bytes]:
        return b"", b""


def test_nvidia_power_cap_helper_receives_microwatts(monkeypatch) -> None:
    import gpuctl.privileged as privileged

    commands: list[tuple[str, ...]] = []

    async def fake_exec(*command: str, **kwargs) -> _FakeExecProcess:
        commands.append(command)
        return _FakeExecProcess()

    monkeypatch.setattr(privileged.asyncio, "create_subprocess_exec", fake_exec)
    async def run() -> None:
        result = await sudo_nvidia_fan(2, "power_cap", "secret", microwatts=220_000_000)
        assert result.ok
        assert commands[0][-2:] == ("power_cap", "220000000")
        assert "microwatts // 1000" in commands[0][5]

    asyncio.run(run())


def test_negative_nvidia_cap_is_rejected_before_askpass_creation(monkeypatch) -> None:
    import gpuctl.privileged as privileged

    def fail_if_created(_password: str) -> str:
        raise AssertionError("askpass script must not be created for invalid input")

    monkeypatch.setattr(privileged, "_make_askpass_script", fail_if_created)

    async def run() -> None:
        result = await sudo_nvidia_fan(0, "power_cap", "secret", microwatts=-1)
        assert not result.ok
        assert result.message == "Power cap must be non-negative."

    asyncio.run(run())


class _PowerHarness(App):
    def on_mount(self) -> None:
        self.result = None
        self.push_screen(PowerCapModal(), self._done)

    def _done(self, value: float | None) -> None:
        self.result = value


async def _check_power_modal(pilot, raw: str) -> None:
    screen = pilot.app.screen
    screen.query_one("#power-input", Input).value = raw
    await pilot.press("enter")
    await pilot.pause()


def test_power_cap_modal_rejects_invalid_values_and_accepts_finite_positive() -> None:
    async def run() -> None:
        app = _PowerHarness()
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            for raw in ("", "abc", "nan", "inf", "0", "-2"):
                await _check_power_modal(pilot, raw)
                assert isinstance(app.screen, PowerCapModal)
                assert app.screen.query_one("#power-error", Label).content
            await _check_power_modal(pilot, "220.5")
            assert app.result == 220.5

    asyncio.run(run())


def test_native_profile_failure_rolls_back_cap_and_profile() -> None:
    profiles = dict(DEFAULT_PROFILES)
    profiles["cool"] = replace(profiles["cool"], power_cap_w=180.0)
    app = object.__new__(GpuCtlApp)
    app.curve_config = CurveConfig(active="quiet", profiles=profiles)
    app.hwmon = SimpleNamespace(
        limits=lambda: GpuLimits(
            pwm_min=0, pwm_max=255, fan_min=0, fan_max=0,
            power_cap=200.0, power_cap_default=220.0,
            power_cap_min=100.0, power_cap_max=300.0,
        )
    )
    notifications = []
    app.notify = lambda *args, **kwargs: notifications.append((args, kwargs))
    writes: list[float | None] = []
    selected: list[str] = []

    async def ensure_password(*args, **kwargs):
        return "local-password"

    async def write_cap(watts, password=None):
        writes.append(watts)
        return watts != 200.0

    def select_profile(name):
        selected.append(name)
        app.curve_config.active = name

    async def fail_curve():
        return False

    app._ensure_password = ensure_password
    app._write_power_cap = write_cap
    app._select_profile = select_profile
    app._native_curve_active = lambda: True
    app._apply_native_curve = fail_curve

    async def run() -> None:
        await GpuCtlApp._select_profile_explicit.__wrapped__(app, "cool")

    asyncio.run(run())
    assert writes == [180.0, 200.0]
    assert selected == ["cool", "quiet"]
    assert app.curve_config.active == "quiet"
    assert any("rollback also failed" in str(args) for args, _kwargs in notifications)


def test_native_profile_power_cap_success_does_not_roll_back() -> None:
    profiles = dict(DEFAULT_PROFILES)
    profiles["cool"] = replace(profiles["cool"], power_cap_w=180.0)
    app = object.__new__(GpuCtlApp)
    app.curve_config = CurveConfig(active="quiet", profiles=profiles)
    app.hwmon = SimpleNamespace(
        limits=lambda: GpuLimits(
            pwm_min=0, pwm_max=255, fan_min=0, fan_max=0,
            power_cap=200.0, power_cap_default=220.0,
            power_cap_min=100.0, power_cap_max=300.0,
        )
    )
    app.notify = lambda *args, **kwargs: None
    writes: list[float | None] = []
    selected: list[str] = []

    async def ensure_password(*args, **kwargs):
        return "local-password"

    async def write_cap(watts, password=None):
        writes.append(watts)
        return True

    def select_profile(name):
        selected.append(name)
        app.curve_config.active = name

    async def apply_curve():
        return True

    app._ensure_password = ensure_password
    app._write_power_cap = write_cap
    app._select_profile = select_profile
    app._native_curve_active = lambda: True
    app._apply_native_curve = apply_curve

    async def run() -> None:
        await GpuCtlApp._select_profile_explicit.__wrapped__(app, "cool")

    asyncio.run(run())
    assert writes == [180.0]
    assert selected == ["cool"]
    assert app.curve_config.active == "cool"

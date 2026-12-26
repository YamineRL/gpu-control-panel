"""Lazy-sudo and polling/refresh checks with a fake GPU source.

Run with:  PYTHONPATH=. .venv/bin/python -m pytest tests/test_lazy_sudo_polling.py -q
       or: PYTHONPATH=. .venv/bin/python tests/test_lazy_sudo_polling.py

No real GPU, sudo, or password is needed: the fake source records
which thread reads it, and ``push_screen_wait`` / ``sudo_write`` are
stubbed. All addresses and names here are generic placeholders.
"""

from __future__ import annotations

import asyncio
import threading
import time

import gpuctl.app as app_module
from gpuctl.app import GpuCtlApp, PollUpdated
from gpuctl.fancurve import CurveConfig
from gpuctl.host import HostSample
from gpuctl.hwmon import GpuLimits, PcieLink, Sample
from gpuctl.llama import InferenceSnapshot
from gpuctl.privileged import SudoWriteResult
from gpuctl.gpu_processes import GpuProcessMonitor
from gpuctl.hwmon import HwmonSource


class FakeHwmon:
    """Minimal hwmon stand-in; records the thread that reads it."""

    is_nvidia = False
    gpu_name = ""
    hwmon_dir = "/fake/hwmon"
    pwm1_path = "/fake/pwm1"
    pwm1_enable_path = "/fake/pwm1_enable"
    pci_slot = "0000:00:00.0"
    card_index = 0
    _link = PcieLink()

    def limits(self) -> GpuLimits:
        return GpuLimits(pwm_min=0, pwm_max=255, fan_min=0, fan_max=0)

    def __init__(self) -> None:
        self.read_threads: list[int] = []

    @property
    def link(self) -> PcieLink:
        return self._link

    def read_sample(self) -> Sample:
        self.read_threads.append(threading.get_ident())
        return Sample(t=time.monotonic(), edge_c=50.0, pwm=128, pwm_enable=1)

    def pwm_to_pct(self, pwm: int) -> float:
        return max(0.0, min(100.0, pwm / 255.0 * 100.0))

    def pct_to_pwm(self, pct: float) -> int:
        return round(max(0.0, min(100.0, pct)) / 100.0 * 255)


def _make_app(autostart: bool = True) -> GpuCtlApp:
    original = app_module.load_config
    app_module.load_config = lambda: (CurveConfig(autostart=autostart), None)
    try:
        return GpuCtlApp(FakeHwmon())
    finally:
        app_module.load_config = original


def _stop_timers(app: GpuCtlApp) -> None:
    for timer in (app._poll_timer, app._host_timer, app._inference_timer):
        if timer is not None:
            timer.stop()


async def _wait_until(pilot, condition, attempts: int = 50) -> None:
    for _ in range(attempts):
        if condition():
            return
        await pilot.pause()
        await asyncio.sleep(0.02)
    raise AssertionError("condition not reached")


async def _launch_no_prompt() -> None:
    app = _make_app(autostart=True)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        _stop_timers(app)
        # Even with autostart=True in the config, launching must not
        # prompt, start a helper, or cache a password.
        assert app.sudo_password is None, app.sudo_password
        assert app.fan_helper is None, app.fan_helper
        assert app.curve is None
        assert len(app.screen_stack) == 1, app.screen_stack
        assert app.curve_config.autostart is True


def test_launch_with_autostart_config_does_not_prompt() -> None:
    """Startup is sudo-free even when the fan-curve config autostarts."""
    asyncio.run(_launch_no_prompt())


async def _ensure_password_prompts_for_each_operation() -> None:
    app = _make_app()
    prompts: list[str] = []

    async def fake_push(screen):
        prompts.append(type(screen).__name__)
        return "demo-pw"

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        _stop_timers(app)
        app.push_screen_wait = fake_push
        assert await app._ensure_password() == "demo-pw"
        assert app.sudo_password == "demo-pw"
        assert prompts == ["PasswordModal"]
        # Subsequent operations reuse the cached session password without re-prompting.
        assert await app._ensure_password() == "demo-pw"
        assert prompts == ["PasswordModal"], prompts
        assert app.sudo_password == "demo-pw"


def test_ensure_password_prompts_for_each_operation() -> None:
    asyncio.run(_ensure_password_prompts_for_each_operation())


async def _ensure_password_cancel() -> None:
    app = _make_app()

    async def fake_push(screen):
        return None

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        _stop_timers(app)
        app.push_screen_wait = fake_push
        assert await app._ensure_password() is None
        assert app.sudo_password is None


def test_ensure_password_cancel_keeps_no_cache() -> None:
    asyncio.run(_ensure_password_cancel())


async def _privileged_write_prompts_once() -> None:
    app = _make_app()
    prompts: list[str] = []
    writes: list[tuple[str, str]] = []

    async def fake_push(screen):
        prompts.append(type(screen).__name__)
        return "demo-pw"

    async def fake_sudo_write(path, value, password):
        writes.append((path, value))
        assert password == "demo-pw"
        return SudoWriteResult(True)

    original = app_module.sudo_write
    app_module.sudo_write = fake_sudo_write
    try:
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            _stop_timers(app)
            app.push_screen_wait = fake_push
            assert await app._privileged_write("/fake/pwm1", "128", "test")
            assert await app._privileged_write("/fake/pwm1", "129", "test")
            await pilot.pause()
            assert app.sudo_password == "demo-pw"
    finally:
        app_module.sudo_write = original
    assert prompts == ["PasswordModal"], prompts
    assert writes == [("/fake/pwm1", "128"), ("/fake/pwm1", "129")], writes


def test_privileged_write_prompts_for_each_write() -> None:
    asyncio.run(_privileged_write_prompts_once())


async def _profile_change_prompts_for_each_change() -> None:
    app = _make_app()
    prompts: list[str] = []

    async def fake_push(screen):
        prompts.append(type(screen).__name__)
        return "demo-pw"

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        _stop_timers(app)
        app.push_screen_wait = fake_push
        start = app.curve_config.active
        await pilot.press("p")
        await _wait_until(pilot, lambda: app.curve_config.active != start)
        assert app.sudo_password == "demo-pw", app.sudo_password
        assert prompts == ["PasswordModal"], prompts
        # A second profile change reuses the cached session password.
        second = app.curve_config.active
        await pilot.press("p")
        await _wait_until(pilot, lambda: app.curve_config.active != second)
        assert prompts == ["PasswordModal"], prompts
        assert app.sudo_password == "demo-pw"


def test_profile_change_prompts_for_each_change() -> None:
    asyncio.run(_profile_change_prompts_for_each_change())


async def _polls_run_off_main_thread() -> None:
    app = _make_app()
    main_thread = threading.get_ident()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        _stop_timers(app)
        app.samples.clear()
        app.host_samples.clear()
        app._poll_once()
        app._poll_host()
        await _wait_until(pilot, lambda: len(app.samples) >= 1 and len(app.host_samples) >= 1)
        assert app.hwmon.read_threads, "GPU sample was not read"
        assert all(t != main_thread for t in app.hwmon.read_threads), (
            f"GPU read ran on main thread: {app.hwmon.read_threads}"
        )


def test_gpu_and_host_polls_run_off_main_thread() -> None:
    asyncio.run(_polls_run_off_main_thread())


async def _refresh_coalesces_burst() -> None:
    app = _make_app()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        _stop_timers(app)
        # Let the mount polls land, then clear them so only the burst
        # below is counted.
        await _wait_until(pilot, lambda: len(app.samples) >= 1 and len(app.host_samples) >= 1)
        app.samples.clear()
        app.host_samples.clear()
        refreshes = 0
        graphs = 0
        original_refresh = app._refresh_dashboard
        original_graph = app._update_graph

        def counting_refresh():
            nonlocal refreshes
            refreshes += 1
            original_refresh()

        def counting_graph():
            nonlocal graphs
            graphs += 1
            original_graph()

        app._refresh_dashboard = counting_refresh
        app._update_graph = counting_graph
        # A burst of GPU, host and inference results in one turn must
        # paint the dashboard once, with one graph update.
        app.on_poll_updated(PollUpdated(sample=Sample(t=time.monotonic(), edge_c=50.0)))
        app.on_poll_updated(PollUpdated(host=HostSample(t=time.monotonic())))
        app._apply_inference(
            InferenceSnapshot(ok=True, model="demo", state="generate", gen_tps=10.0)
        )
        await pilot.pause()
        await pilot.pause()
        assert refreshes == 1, f"dashboard repainted {refreshes} times"
        assert graphs == 1, f"graph repainted {graphs} times"
        assert len(app.samples) == 1 and len(app.host_samples) == 1


def test_gpu_host_and_inference_refresh_coalesce() -> None:
    asyncio.run(_refresh_coalesces_burst())


async def _async_helpers_off_main_thread() -> None:
    main_thread = threading.get_ident()

    class FakeHwmonSource(HwmonSource):
        def __init__(self) -> None:
            self.read_threads: list[int] = []

        def read_sample(self) -> Sample:
            self.read_threads.append(threading.get_ident())
            return Sample(t=time.monotonic())

    source = FakeHwmonSource()
    sample = await source.read_sample_async()
    assert sample.t > 0
    assert source.read_threads and source.read_threads[0] != main_thread

    class FakeMonitor(GpuProcessMonitor):
        def __init__(self) -> None:
            self.scan_threads: list[int] = []

        def scan(self, pci_slot: str, dev_index: int = 0) -> list:
            self.scan_threads.append(threading.get_ident())
            return []

    monitor = FakeMonitor()
    assert await monitor.scan_async("0000:00:00.0") == []
    assert monitor.scan_threads and monitor.scan_threads[0] != main_thread


def test_async_read_and_scan_helpers_run_off_main_thread() -> None:
    asyncio.run(_async_helpers_off_main_thread())


if __name__ == "__main__":
    test_launch_with_autostart_config_does_not_prompt()
    test_ensure_password_prompts_for_each_operation()
    test_ensure_password_cancel_keeps_no_cache()
    test_privileged_write_prompts_for_each_write()
    test_profile_change_prompts_for_each_change()
    test_gpu_and_host_polls_run_off_main_thread()
    test_gpu_host_and_inference_refresh_coalesce()
    test_async_read_and_scan_helpers_run_off_main_thread()
    print("all checks passed")

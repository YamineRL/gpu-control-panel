"""Pilot coverage for gate actions without a running gate service."""

from __future__ import annotations

import asyncio
import threading

from textual.app import App

from gpuctl import gatelock
from gpuctl.screens import GateModal


class GateHarness(App):
    def on_mount(self) -> None:
        self.push_screen(GateModal())


async def _wait_for(pilot, predicate) -> None:
    for _ in range(100):
        if predicate():
            return
        await pilot.pause()
        await asyncio.sleep(0.01)
    raise AssertionError("gate worker did not finish")


def test_gate_actions_use_thread_workers_and_update_ui(monkeypatch):
    writes = []
    write_threads = []
    info = gatelock.GateInfo(
        reachable=True, has_events=True, lock=None, loaded_model="model-a", events=[]
    )

    def fake_fetch():
        return info

    def fake_write(value, path=None):
        writes.append(value)
        write_threads.append(threading.get_ident())

    monkeypatch.setattr(gatelock, "fetch_gate", fake_fetch)
    monkeypatch.setattr(gatelock, "write_lock", fake_write)

    async def run():
        app = GateHarness()
        async with app.run_test(size=(100, 30)) as pilot:
            await _wait_for(pilot, lambda: hasattr(app.screen, "_info"))
            await pilot.press("n")
            await _wait_for(pilot, lambda: writes == ["none"])
            assert app.screen.query_one("#gate-msg").content == "Locked: no client can load or swap a model."
            await pilot.press("m")
            await _wait_for(pilot, lambda: writes == ["none", "model-a"])
            await pilot.press("r")
            await _wait_for(pilot, lambda: writes == ["none", "model-a", None])
            assert len(write_threads) == 3
            assert all(thread != threading.get_ident() for thread in write_threads)

    asyncio.run(run())

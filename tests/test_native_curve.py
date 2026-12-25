"""Hardware-free checks for AMD native curve conversion and commands."""

from __future__ import annotations

import asyncio

import pytest

from gpuctl.fancurve import DEFAULT_PROFILES, native_curve_points
from gpuctl.privileged import RootFanHelper


class FakeStdin:
    def __init__(self):
        self.lines = []
        self.closing = False

    def is_closing(self):
        return self.closing

    def write(self, data):
        self.lines.append(data.decode().strip())

    async def drain(self):
        pass

    def close(self):
        self.closing = True


class FakeProcess:
    def __init__(self):
        self.returncode = None
        self.stdin = FakeStdin()


def test_native_curve_points_are_indexed_temperature_pwm_triples():
    points = native_curve_points(DEFAULT_PROFILES["quiet"], "edge")
    assert points[0] == (0, 50, 0)
    assert points[-1] == (5, 98, 255)
    assert [point[0] for point in points] == list(range(len(points)))
    assert all(0 <= point[2] <= 255 for point in points)


def test_native_curve_points_reject_invalid_ranges_and_sensors():
    with pytest.raises(ValueError):
        native_curve_points(DEFAULT_PROFILES["quiet"], "missing")
    with pytest.raises(ValueError):
        native_curve_points(DEFAULT_PROFILES["quiet"], "edge", 0, 300)


def test_native_helper_writes_only_valid_curve_commands():
    async def run():
        process = FakeProcess()
        helper = RootFanHelper(process, native_curve=True)
        assert await helper.write_curve([(0, 50, 0), (1, 98, 255)])
        assert process.stdin.lines == [
            "point 0 50 0", "point 1 98 255", "commit"
        ]
        assert await helper.reset_curve()
        assert process.stdin.lines[-1] == "reset"
        assert not await helper.write_curve([(0, -1, 20)])
        assert not await helper.write_curve([])

    asyncio.run(run())

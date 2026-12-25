from __future__ import annotations

from pathlib import Path

from gpuctl.host import HostSource


def _source(tmp_path: Path) -> HostSource:
    (tmp_path / "stat").write_text("cpu 0 0 0 0 0 0 0 0 0 0\ncpu0 0 0 0 0 0 0 0 0 0 0\n")
    (tmp_path / "meminfo").write_text(
        "MemTotal: 1000 kB\nMemAvailable: 400 kB\n"
        "Cached: 100 kB\nBuffers: 50 kB\nSReclaimable: 25 kB\nShmem: 10 kB\n"
        "SwapTotal: 500 kB\nSwapFree: 250 kB\n"
    )
    (tmp_path / "diskstats").write_text("")
    (tmp_path / "block").mkdir()
    (tmp_path / "cpu").mkdir()
    return HostSource(
        stat_path=str(tmp_path / "stat"),
        meminfo_path=str(tmp_path / "meminfo"),
        diskstats_path=str(tmp_path / "diskstats"),
        block_dir=str(tmp_path / "block"),
        cpu_root=str(tmp_path / "cpu"),
        psi_root=str(tmp_path / "pressure"),
        zram_dir=str(tmp_path / "zram"),
        cgroup_path=str(tmp_path / "cgroup"),
    )


def test_psi_windows_and_full_memory_are_independent(tmp_path: Path) -> None:
    source = _source(tmp_path)
    pressure = tmp_path / "pressure"
    pressure.mkdir()
    (pressure / "cpu").write_text("some avg10=1.0 avg60=2.0 avg300=3.0\n")
    (pressure / "memory").write_text(
        "some avg10=1.25 avg60=2.5 avg300=5.0\n"
        "full avg10=6.0 avg60=12.0 avg300=20.0\n"
    )
    (pressure / "io").write_text("some avg10=4.0 avg60=5.0 avg300=6.0\n")

    sample = source.read(t=1.0)

    assert sample.cpu_psi10 == 0.01
    assert sample.cpu_psi300 == 0.03
    assert sample.memory_psi10 == 0.0125
    assert sample.memory_psi60 == 0.025
    assert sample.memory_psi300 == 0.05
    assert sample.memory_full_psi10 == 0.06
    assert sample.memory_full_psi60 == 0.12
    assert sample.memory_full_psi300 == 0.20
    assert sample.io_psi300 == 0.06


def test_zram_and_injected_cgroup_memory(tmp_path: Path) -> None:
    source = _source(tmp_path)
    zram = tmp_path / "zram"
    zram.mkdir()
    (zram / "data").write_text("256\n")
    (zram / "disksize").write_text("1024\n")
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.current").write_text("1000\n")
    (cgroup / "memory.max").write_text("4000\n")
    (cgroup / "memory.stat").write_text("anon 600\nfile 400\n")
    (cgroup / "cgroup.procs").write_text("")

    sample = source.read(t=1.0)

    assert sample.zram_used == 256
    assert sample.zram_total == 1024
    assert sample.zram_pct == 25.0
    assert sample.cgroup_used == 1000
    assert sample.cgroup_max == 4000
    assert sample.cgroup_anon == 600
    assert sample.cgroup_file == 400
    assert sample.engine_own == 600
    assert sample.engine_cache == 400
    assert sample.engine_cap == 4000
    assert sample.engine_total == 1000

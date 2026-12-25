import struct

from gpuctl.backends.amd_metrics import parse_gpu_metrics


def _header(fmt, revision, size):
    return struct.pack("<HBB", size, fmt, revision)


def _v1_1():
    data = bytearray(128)
    data[:4] = _header(1, 1, len(data))
    for offset, value in ((4, 61), (6, 72), (8, 81)):
        struct.pack_into("<H", data, offset, value)
    struct.pack_into("<HHH", data, 16, 37, 42, 3)
    struct.pack_into("<H", data, 22, 145)
    struct.pack_into("<Q", data, 24, 123456)
    struct.pack_into("<Q", data, 32, 987654)
    for index, value in enumerate((1500, 1600, 1800, 0, 0, 0, 0)):
        struct.pack_into("<H", data, 40 + index * 2, value)
    for index, value in enumerate((2100, 1700, 2400, 0, 0, 0, 0)):
        struct.pack_into("<H", data, 54 + index * 2, value)
    struct.pack_into("<I", data, 68, 0x20)
    struct.pack_into("<H", data, 72, 128)
    struct.pack_into("<HH", data, 74, 16, 160)
    return bytes(data)


def _v1_0():
    data = bytearray(80)
    data[:4] = _header(1, 0, len(data))
    struct.pack_into("<Q", data, 8, 1234)
    for offset, value in ((16, 55), (18, 66), (20, 77)):
        struct.pack_into("<H", data, offset, value)
    struct.pack_into("<HHH", data, 28, 10, 20, 0)
    struct.pack_into("<H", data, 34, 90)
    struct.pack_into("<I", data, 36, 1234)
    for index, value in enumerate((1000, 1100, 1200, 0, 0, 0, 0)):
        struct.pack_into("<H", data, 40 + index * 2, value)
    for index, value in enumerate((1400, 1150, 1300, 0, 0, 0, 0)):
        struct.pack_into("<H", data, 54 + index * 2, value)
    struct.pack_into("<I", data, 68, 1)
    struct.pack_into("<H", data, 72, 100)
    struct.pack_into("<BB", data, 74, 8, 80)
    return bytes(data)


def _v1_9():
    entries = []
    def add(attr_id, value, unit, attr_type=2):
        encoding = (attr_id << 10) | (attr_type << 20) | (unit << 24) | 1
        raw = value.to_bytes(1 << (attr_type // 2), "little")
        entries.append(struct.pack("<Q", encoding) + raw)
    add(0, 70, 2)       # hotspot temperature
    add(1, 80, 2)       # memory temperature
    add(3, 150, 3)      # socket power
    add(4, 55, 10)      # graphics activity
    add(5, 25, 10)      # memory activity
    add(16, 16, 0)      # PCIe width
    add(17, 160, 2)     # PCIe speed, 0.1 GT/s
    add(33, 2200, 1)    # current graphics clock
    add(37, 2000, 1)    # current memory clock
    body = b"".join(entries)
    data = bytearray(4 + 4 + len(body))
    data[:4] = _header(1, 9, len(data))
    struct.pack_into("<i", data, 4, len(entries))
    data[8:] = body
    return bytes(data)


def _v2_4():
    data = bytearray(128)
    data[:4] = _header(2, 4, len(data))
    struct.pack_into("<HH", data, 4, 6100, 5500)
    struct.pack_into("<HH", data, 28, 4200, 1000)
    struct.pack_into("<Q", data, 32, 999)
    struct.pack_into("<HHHH", data, 40, 25000, 10000, 5000, 8000)
    for index, value in enumerate((1800, 1600, 2000, 0, 0, 0)):
        struct.pack_into("<H", data, 64 + index * 2, value)
    for index, value in enumerate((2100, 1700, 2400, 0, 0, 0)):
        struct.pack_into("<H", data, 76 + index * 2, value)
    struct.pack_into("<I", data, 108, 0x40)
    struct.pack_into("<H", data, 112, 200)
    struct.pack_into("<Q", data, 120, 0x100000000)
    return bytes(data)


def _v3_0():
    data = bytearray(190)
    data[:4] = _header(3, 0, len(data))
    struct.pack_into("<HH", data, 4, 65, 55)
    # 19 temperature values and 30 activity/bandwidth values precede the
    # aligned timestamp at byte 104.
    struct.pack_into("<HH", data, 42, 40, 20)
    struct.pack_into("<HH", data, 94, 1234, 567)
    struct.pack_into("<Q", data, 104, 1000)
    struct.pack_into("<I", data, 112, 30000)
    struct.pack_into("<H", data, 116, 2000)
    struct.pack_into("<I", data, 120, 20000)
    struct.pack_into("<I", data, 124, 9000)
    for index, value in enumerate((1900, 1700, 0, 0, 0, 0, 2100, 0)):
        struct.pack_into("<H", data, 174 + index * 2, value)
    return bytes(data)


def test_rdna2_fixed_layout_and_units():
    metrics = parse_gpu_metrics(_v1_1())
    assert metrics is not None
    assert (metrics.edge_c, metrics.junction_c, metrics.mem_c) == (61, 72, 81)
    assert (metrics.gpu_busy_pct, metrics.mem_busy_pct) == (37, 42)
    assert metrics.power_w == 145
    assert (metrics.sclk_mhz, metrics.mclk_mhz) == (2100, 2400)
    assert metrics.fan_pwm == 128
    assert metrics.throttle_status == 0x20
    assert metrics.pcie.width == 16
    assert metrics.pcie.speed_gt == 16


def test_polaris_v1_0_layout():
    metrics = parse_gpu_metrics(_v1_0())
    assert metrics is not None
    assert metrics.edge_c == 55
    assert metrics.power_w == 90
    assert metrics.sclk_mhz == 1400
    assert metrics.mclk_mhz == 1300
    assert metrics.pcie.width == 8
    assert metrics.pcie.speed_gt == 8


def test_v1_9_interleaved_attribute_stream():
    metrics = parse_gpu_metrics(_v1_9())
    assert metrics is not None
    assert metrics.junction_c == 70
    assert metrics.mem_c == 80
    assert metrics.power_w == 150
    assert metrics.gpu_busy_pct == 55
    assert metrics.mem_busy_pct == 25
    assert metrics.sclk_mhz == 2200
    assert metrics.mclk_mhz == 2000
    assert metrics.pcie.width == 16
    assert metrics.pcie.speed_gt == 16


def test_apu_v2_4_units_and_independent_throttle():
    metrics = parse_gpu_metrics(_v2_4())
    assert metrics is not None
    assert metrics.edge_c == 61
    assert metrics.soc_c == 55
    assert metrics.gpu_busy_pct == 42
    assert metrics.power_w == 25
    assert metrics.gfx_power_w == 8
    assert metrics.sclk_mhz == 2100
    assert metrics.mclk_mhz == 2400
    assert metrics.fan_pwm == 200
    assert metrics.indep_throttle_status == 0x100000000


def test_apu_v3_layout_and_dram_bandwidth():
    metrics = parse_gpu_metrics(_v3_0())
    assert metrics is not None
    assert metrics.edge_c == 65
    assert metrics.soc_c == 55
    assert metrics.gpu_busy_pct == 40
    assert metrics.power_w == 30
    assert metrics.apu_power_w == 20
    assert metrics.gfx_power_w == 9
    assert metrics.sclk_mhz == 1900
    assert metrics.mclk_mhz == 2100
    assert metrics.dram_read_mbps == 1234
    assert metrics.dram_write_mbps == 567


def test_unknown_and_malformed_revisions_are_skipped():
    unknown = bytearray(_v1_1())
    unknown[3] = 4
    assert parse_gpu_metrics(bytes(unknown)) is None
    assert parse_gpu_metrics(_v1_1()[:20]) is None
    malformed = bytearray(_v1_9())
    struct.pack_into("<i", malformed, 4, -1)
    assert parse_gpu_metrics(bytes(malformed)) is None


def test_amd_backend_merges_metrics_and_detects_file_based_od_curve(tmp_path):
    from gpuctl.backends.amd_hwmon import AmdBackend

    hwmon = tmp_path / "hwmon"
    device = tmp_path / "device"
    hwmon.mkdir()
    device.mkdir()
    (device / "gpu_metrics").write_bytes(_v1_1())
    featuremask = tmp_path / "ppfeaturemask"
    featuremask.write_text("16384\n")
    curve = device / "gpu_od/fan_ctrl/fan_curve"
    curve.parent.mkdir(parents=True)
    curve.write_text("0 50 0\n")
    backend = AmdBackend(str(hwmon), str(device), str(featuremask))
    sample = backend.read_sample()
    assert sample.edge_c == 61
    assert sample.junction_c == 72
    assert sample.power_w == 145
    assert sample.throttle_status == 0x20
    assert backend.capabilities.fan_mode == "od_curve"


def test_amd_backend_skips_unknown_metrics_without_losing_hwmon_values(tmp_path):
    from gpuctl.backends.amd_hwmon import AmdBackend

    hwmon = tmp_path / "hwmon"
    device = tmp_path / "device"
    hwmon.mkdir()
    device.mkdir()
    (hwmon / "temp1_label").write_text("edge\n")
    (hwmon / "temp1_input").write_text("60000\n")
    unknown = bytearray(_v1_1())
    unknown[3] = 4
    (device / "gpu_metrics").write_bytes(unknown)
    backend = AmdBackend(str(hwmon), str(device))
    sample = backend.read_sample()
    assert sample.edge_c == 60
    assert sample.throttle_status is None


def test_amd_native_zero_rpm_and_ttm_are_not_missing_values(tmp_path):
    from gpuctl.backends.amd_hwmon import AmdBackend

    hwmon = tmp_path / "hwmon"
    device = tmp_path / "device"
    native = device / "gpu_od/fan_ctrl"
    hwmon.mkdir()
    native.mkdir(parents=True)
    (native / "fan_rpm").write_text("0\n")
    (native / "fan_pwm").write_text("0\n")
    pages = tmp_path / "pages_limit"
    pages.write_text("4096\n")
    backend = AmdBackend(str(hwmon), str(device))
    backend.ttm_pages_limit_path = str(pages)

    sample = backend.read_sample()
    assert sample.fan_rpm == 0
    assert sample.pwm == 0
    assert sample.ttm_pages_limit == 4096
    assert backend.capabilities.has_fan_rpm


def test_amd_module_parameters_accept_hex_and_use_default_ttm_path(tmp_path, monkeypatch):
    import gpuctl.backends.amd_hwmon as amd_hwmon

    hwmon = tmp_path / "hwmon"
    device = tmp_path / "device"
    hwmon.mkdir()
    device.mkdir()
    featuremask = tmp_path / "ppfeaturemask"
    featuremask.write_text("0xffffffff\n")
    curve = device / "gpu_od/fan_ctrl/fan_curve"
    curve.parent.mkdir(parents=True)
    curve.write_text("0 50 0\n")
    values = {
        str(featuremask): "0xffffffff",
        "/sys/module/ttm/parameters/pages_limit": "0x1000",
    }
    monkeypatch.setattr(amd_hwmon, "_read_text", lambda path: values.get(path))
    backend = amd_hwmon.AmdBackend(str(hwmon), str(device), str(featuremask))

    sample = backend.read_sample()
    assert backend.capabilities.fan_mode == "od_curve"
    assert sample.ttm_pages_limit == 4096


def test_apu_tiles_show_gtt_ttm_apu_power_and_throttle_reasons():
    from gpuctl.dashboard import TileGrid
    from gpuctl.hwmon import GpuLimits, Sample

    class FakeTile:
        def update_tile(self, **kwargs):
            self.kwargs = kwargs

    class FakeGrid:
        def __init__(self):
            self.tile_widget = FakeTile()

        def tile(self, _name):
            return self.tile_widget

    sample = Sample(
        t=1.0,
        vram_used=512 * 1024**2,
        vram_total=1024 * 1024**2,
        gtt_used=8 * 1024**3,
        gtt_total=16 * 1024**3,
        ttm_pages_limit=4096,
        power_w=20.0,
        apu_power_w=20.0,
        soc_c=55.0,
        throttle_reasons=("POWER CAP",),
    )
    grid = FakeGrid()
    TileGrid._update_vram(grid, [sample], 1.0)
    assert grid.tile_widget.kwargs["value"].plain.startswith("8.0 / 16.0 GB")
    assert "VRAM 0.5/1.0 GB" in grid.tile_widget.kwargs["sub"].plain
    assert "TTM pages 4,096" in grid.tile_widget.kwargs["sub"].plain

    limits = GpuLimits(pwm_min=0, pwm_max=255, fan_min=0, fan_max=0)
    TileGrid._update_power(grid, [sample], limits, 1.0)
    sub = grid.tile_widget.kwargs["sub"].plain
    assert "APU 20 W" in sub
    assert "soc 55°C" in sub
    assert "POWER CAP" in sub

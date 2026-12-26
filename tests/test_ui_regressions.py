"""Owner-boundary regressions for live prompt and request-phase UI."""

from __future__ import annotations

import asyncio
import time

from textual.app import App
from textual.widgets import Static

from gpuctl.backends.null import NullBackend
from gpuctl.dashboard import ControlDock, HeroBand, HintFooter, RequestTable, TileGrid
from gpuctl.dashboard_common import register_dashboard_themes
from gpuctl.host import HostSample
from gpuctl.hwmon import GpuLimits, PcieLink, Sample
from gpuctl.llama import InferenceSnapshot, RequestRecord


def _limits() -> GpuLimits:
    return GpuLimits(pwm_min=0, pwm_max=255, fan_min=0, fan_max=0)


def test_hero_band_prefill_progress() -> None:
    """The focus band shows the active prefill rate and honest progress."""

    async def run() -> None:
        class Harness(App):
            def compose(self):
                yield HeroBand()

        async with Harness().run_test(size=(140, 12)) as pilot:
            band = pilot.app.query_one(HeroBand)
            known = InferenceSnapshot(
                ok=True,
                state="prefill",
                gen_tps=None,
                last_gen_tps=80.0,
                prefill_tps=25.0,
                prompt_processed=800,
                prompt_cached=100,
                prompt_total=1000,
                prompt_total_known=True,
                ctx_used=500,
                ctx_total=1000,
            )
            band.update_band(
                Sample(t=1.0), None, known, rates=[25.0, 25.0], session_rates=[25.0, 25.0]
            )
            await pilot.pause()
            assert "PREFILL" in band.query_one("#hero-decode-title", Static).render().plain
            assert band.query_one("#hero-digits").value == "25.0"
            detail = band.query_one("#hero-decode-detail", Static).render().plain
            assert "reading 900 / 1,000" in detail, detail
            assert "25.0 tok/s" in detail, detail
            assert "~4s left" in detail, detail
            memory = band.query_one("#hero-memory-value", Static).render().plain
            assert "PROMPT 90%" in memory, memory

            unknown = InferenceSnapshot(
                ok=True,
                state="prefill",
                prefill_tps=None,
                last_prefill_tps=12.5,
                prompt_processed=64,
                prompt_cached=0,
                prompt_total=0,
                prompt_total_known=False,
            )
            band.update_band(
                Sample(t=2.0), None, unknown, rates=[12.5], session_rates=[12.5]
            )
            await pilot.pause()
            detail = band.query_one("#hero-decode-detail", Static).render().plain
            assert "reading 64" in detail, detail
            assert "12.5 tok/s" in detail, detail
            assert "left" not in detail, detail
            assert "PROMPT reading" in band.query_one(
                "#hero-memory-value", Static
            ).render().plain

    asyncio.run(run())


def test_classic_prefill_progress() -> None:
    """The classic speed tile keeps decode speed but shows prompt progress."""

    async def run() -> None:
        class Harness(App):
            def compose(self):
                yield TileGrid()

        async with Harness().run_test(size=(120, 18)) as pilot:
            grid = pilot.app.query_one(TileGrid)
            grid.set_layout("classic")
            snapshot = InferenceSnapshot(
                ok=True,
                state="prefill",
                prefill_tps=25.0,
                prompt_processed=800,
                prompt_cached=100,
                prompt_total=1000,
                prompt_total_known=True,
                ctx_used=0,
                ctx_total=0,
            )
            grid.push_inference(snapshot, 1000.0)
            grid.update_tiles(
                samples=[], hosts=[], limits=_limits(), link=PcieLink(), now=1000.0
            )
            await pilot.pause()
            tile = grid.tile("speed-classic")
            sub = tile.query_one(".tile-sub", Static).render().plain
            assert "reading 900 / 1,000" in sub, sub
            assert "25.0 tok/s" in sub, sub
            assert "~4s left" in sub, sub
            assert "█" in tile.query_one(".tile-bar", Static).render().plain

    asyncio.run(run())


def test_running_prefill_phase_attribution() -> None:
    """A request with no generated tokens is read time, not decode time."""

    async def run() -> None:
        class Harness(App):
            def compose(self):
                yield RequestTable()

        async with Harness().run_test(size=(80, 16)) as pilot:
            table = pilot.app.query_one(RequestTable)
            record = RequestRecord(
                at=time.time() - 12.0,
                status="running",
                prompt_tokens=100,
                output_tokens=0,
                read_tokens=64,
                duration_s=12.0,
            )
            table.update_records([record])
            await pilot.pause()
            compact = table._compact_row(record).plain
            assert "read 12.0s" in compact, compact
            assert "gen --" in compact, compact

            table.toggle_detail()
            detail = table._detail_lines().plain
            assert "read" in detail and "12.0s" in detail, detail

            table.cycle_mode()
            gantt = table._gantt_lines().plain
            assert "▒" in gantt, gantt
            assert "█" not in gantt, gantt

    asyncio.run(run())


def test_narrow_dock_and_footer() -> None:
    """Narrow profile buttons render without zero-width padding crashes."""

    async def run() -> None:
        for width in (30, 20):
            class Harness(App):
                def compose(self):
                    yield ControlDock()
                    yield HintFooter()

            app = Harness()
            register_dashboard_themes(app)
            app.theme = "obsidian"
            app.hwmon = NullBackend()
            async with app.run_test(size=(width, 8)) as pilot:
                await pilot.pause()
                dock = app.query_one(ControlDock)
                dock.update_meters(
                    Sample(t=1.0, pwm_enable=1),
                    HostSample(t=1.0),
                    InferenceSnapshot(ok=True),
                    pct=50.0,
                )
                await pilot.pause()
                assert dock.size.width > 0
                footer = app.query_one(HintFooter).render().plain
                assert footer.startswith("T theme"), footer

    asyncio.run(run())


def test_quad_layout_shows_hero_and_all_four_charts() -> None:
    """Layout 5 (quad) keeps HeroBand at top and renders all 4 charts together."""
    import time
    from gpuctl.app import GpuCtlApp
    from gpuctl.graphs import ChartView
    from gpuctl.hwmon import GpuLimits, PcieLink

    class FakeHwmon:
        gpu_name = "Fake GPU"
        hwmon_dir = "/dev/null"
        device_dir = "/dev/null"
        pci_slot = "0000:01:00.0"

        def limits(self) -> GpuLimits:
            return GpuLimits(
                pwm_min=0, pwm_max=255, fan_min=0, fan_max=3400,
                temp_crit={"edge": 100.0, "junction": 110.0, "mem": 95.0},
                power_cap=300.0,
            )

        def link(self) -> PcieLink:
            return PcieLink(speed_gt=16.0, width=16, max_speed_gt=16.0, max_width=16)

        def read_sample(self) -> Sample:
            return Sample(t=time.monotonic(), edge_c=60.0, junction_c=75.0, mem_c=55.0,
                          power_w=240.0, vram_used=8 * 1024**3, vram_total=16 * 1024**3,
                          gpu_busy_pct=95, mem_busy_pct=60, sclk_mhz=2200, mclk_mhz=1000)

        def pwm_to_pct(self, pwm: int) -> float:
            return pwm / 255.0 * 100.0

    class FakeInf:
        def snapshot(self) -> InferenceSnapshot:
            return InferenceSnapshot(ok=True, state="generate", gen_tps=65.0, prefill_tps=480.0,
                                     ctx_used=16384, ctx_total=131072, decoded_tokens=200)

        def poll(self) -> InferenceSnapshot:
            return self.snapshot()

        def close(self) -> None:
            pass

    async def run() -> None:
        app = GpuCtlApp(FakeHwmon(), inference_provider=FakeInf())
        async with app.run_test(size=(172, 48)) as pilot:
            now = time.monotonic()
            for i in range(6):
                t = now - (5 - i) * 2.0
                app.samples.append(Sample(
                    t=t, edge_c=58.0 + i, junction_c=72.0 + i, mem_c=54.0 + i,
                    power_w=220.0 + i * 5, vram_used=10 * 1024**3, vram_total=16 * 1024**3,
                    gpu_busy_pct=90 + i, mem_busy_pct=55 + i, sclk_mhz=2100 + i * 20, mclk_mhz=1000,
                    pwm=140,
                ))
                app._inference_history.append((t, 60.0 + i, 450.0 + i * 10))
            app.layout_name = "quad"
            app._update_graph()
            await pilot.pause()
            assert app.query_one("#hero-band").display
            assert not app.query_one("#tiles").display
            assert app.query_one("#quad-grid").display
            for mode in ("temps", "power", "vram", "inference"):
                chart = app.query_one(f"#graph-{mode}", ChartView)
                assert chart.display
                rendered = chart.render().plain
                assert "waiting for samples" not in rendered, (mode, rendered)
                title = app.query_one(f"#quad-title-{mode}").render().plain
                assert "━" in title, (mode, title)

            # Pressing 'h' opens HelpModal, and 'o' on LlamaProvider never crashes.
            await pilot.press("h")
            await pilot.pause()
            from gpuctl.screens import HelpModal
            assert isinstance(app.screen, HelpModal)
            await pilot.press("escape")
            await pilot.pause()
            from gpuctl.inference.base import LlamaProvider
            app.inference = LlamaProvider()
            await pilot.press("o")
            await pilot.pause()

    asyncio.run(run())


def test_responsive_breakpoints_quad_and_narrow() -> None:
    """Narrow (82x48), medium (115x40), and tiny (60x38) reshape cleanly without clipping."""
    import time
    from gpuctl.app import GpuCtlApp
    from gpuctl.hwmon import GpuLimits, PcieLink

    class FakeHwmon:
        gpu_name = "RX 6800 XT"
        hwmon_dir = "/dev/null"
        device_dir = "/dev/null"
        pci_slot = "0000:01:00.0"

        def limits(self) -> GpuLimits:
            return GpuLimits(
                pwm_min=0, pwm_max=255, fan_min=0, fan_max=3400,
                temp_crit={"edge": 100.0, "junction": 110.0, "mem": 100.0},
                power_cap=272.0,
            )

        def link(self) -> PcieLink:
            return PcieLink(speed_gt=16.0, width=16, max_speed_gt=16.0, max_width=16)

        def read_sample(self) -> Sample:
            return Sample(
                t=time.monotonic(), edge_c=70.0, junction_c=88.0, mem_c=58.0,
                power_w=251.0, vram_used=int(15.8 * 1024**3), vram_total=16 * 1024**3,
                gpu_busy_pct=97, mem_busy_pct=74, sclk_mhz=2150, mclk_mhz=1000,
                pwm=72, fan_speed_pct=(28.0,),
            )

        def pwm_to_pct(self, pwm: int) -> float:
            return pwm / 255.0 * 100.0

    class FakeInf:
        def snapshot(self) -> InferenceSnapshot:
            return InferenceSnapshot(
                ok=True, state="prefill", prefill_tps=489.0,
                ctx_used=73500, ctx_total=131072,
                prompt_tokens=73500, prompt_done=69600,
            )

        def poll(self) -> InferenceSnapshot:
            return self.snapshot()

        def close(self) -> None:
            pass

    async def run() -> None:
        app = GpuCtlApp(FakeHwmon(), inference_provider=FakeInf())
        async with app.run_test(size=(82, 48)) as pilot:
            now = time.monotonic()
            for i in range(6):
                t = now - (5 - i) * 2.0
                app.samples.append(Sample(
                    t=t, edge_c=65.0 + i, junction_c=82.0 + i, mem_c=55.0 + i,
                    power_w=225.0 + i * 5, vram_used=int(15.5 * 1024**3), vram_total=16 * 1024**3,
                    gpu_busy_pct=92 + i, mem_busy_pct=70 + i, sclk_mhz=2100 + i * 10, mclk_mhz=1000,
                    pwm=72, fan_speed_pct=(28.0,),
                ))
                app._inference_history.append((t, 65.0 + i, 460.0 + i * 5))
            app.host_samples.append(HostSample(
                t=now, cpu_pct=19.0, cores=6, threads=12, load1=1.92,
                ram_used=int(32.9 * 1024**3), ram_total=int(35.1 * 1024**3),
            ))
            app.layout_name = "quad"
            app._refresh_dashboard()
            app._update_graph()
            await pilot.pause()

            # Narrow 82x48: no dead bottom gap, tall quad chart, full compact hero rows.
            assert app.screen.has_class("narrow")
            assert not app.screen.show_vertical_scrollbar
            assert app.query_one("#hint-footer").region.bottom == 48
            assert app.query_one("#chart-panel").region.height >= 18
            thermal = app.query_one("#hero-thermal-compact").render().plain
            assert "FAN 28%" in thermal and "crit" not in thermal, thermal
            mem = app.query_one("#hero-memory-compact").render().plain
            assert "VRAM" in mem and "RAM" in mem, mem
            footer = app.query_one(HintFooter).render().plain
            assert len(footer) <= 80 and "? filter" in footer, footer
            assert app.query_one("#help").region.right <= 82
            for mode in ("temps", "power", "vram", "inference"):
                title = app.query_one(f"#quad-title-{mode}").render().plain.strip()
                assert not title.endswith("min") and not title.endswith("max"), (mode, title)

            # Medium 115x40: ribbon stays single-line, Help fits, and charts get >60% width.
            await pilot.resize_terminal(115, 40)
            await pilot.pause()
            assert app.screen.has_class("medium")
            assert app.query_one("#command-ribbon").region.height == 1
            assert app.query_one("#help").region.right <= 115
            assert app.query_one("#requests").region.width <= 46
            assert app.query_one("#chart-panel").region.width >= 68

            # Tiny 60x38 (phone): ribbon has 2 compact rows with tappable layout buttons.
            await pilot.resize_terminal(60, 38)
            await pilot.pause()
            assert app.screen.has_class("tiny")
            assert app.query_one("#command-ribbon").region.height == 2
            assert app.query_one("#layout-focus").display
            assert app.query_one("#layout-quad").display
            await pilot.click("#layout-focus")
            await pilot.pause()
            assert app.layout_name == "focus"

    asyncio.run(run())

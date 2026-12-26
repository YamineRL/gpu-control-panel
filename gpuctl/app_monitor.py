"""Polling, graph, inference, and timeframe behavior for :class:`GpuCtlApp`."""

from __future__ import annotations

from .app_common import *
from .app_common import _config, _graph_range, _graph_span, _time_ticks


class MonitorMixin:
    def _ui_widget(self, key: str, widget_type):
        cached = self._ui_widgets.get(key)
        if cached is None:
            cached = self.query_one(widget_type)
            self._ui_widgets[key] = cached
        return cached

    def _restart_poll_timer(self) -> None:
        """(Re)start the GPU, host and inference timers at the probe rate."""
        for timer in (self._poll_timer, self._host_timer, self._inference_timer):
            if timer is not None:
                timer.stop()
        interval = self.probe_interval_ms / 1000
        self._poll_timer = self.set_interval(interval, self._poll_once)
        self._host_timer = self.set_interval(interval, self._poll_host)
        self._inference_timer = self.set_interval(interval, self._schedule_inference)

    def _poll_once(self) -> None:
        """Schedule one GPU sample in a worker thread.

        ``read_sample`` may run ``nvidia-smi`` (up to ~1.5 s) on NVIDIA
        cards, so it must not run on the Textual event loop. The result
        arrives through ``PollUpdated`` and the repaint is coalesced.
        """
        if self._gpu_poll_busy:
            return
        self._gpu_poll_busy = True
        try:
            self.run_worker(
                self._gpu_poll_worker, name="gpu-poll", group="poll", thread=True
            )
        except Exception:
            # Worker submission can fail while shutting down; do not
            # leave the guard set forever.
            self._gpu_poll_busy = False

    def _compact_gpu_rows(self, selected_sample: Sample | None) -> list[dict]:
        """Read every discovered GPU without blocking the UI thread."""
        def make_row(name, slot, backend, sample):
            fan_pct = next(
                (value for value in sample.fan_speed_pct if value is not None), None
            )
            if fan_pct is None and sample.pwm is not None:
                try:
                    fan_pct = backend.pwm_to_pct(sample.pwm)
                except (AttributeError, TypeError, ValueError):
                    pass
            return {
                "name": name,
                "pci_slot": slot,
                "sample": sample,
                "fan_pct": fan_pct,
            }

        rows = []
        devices = self._gpu_devices
        if not devices:
            if selected_sample is not None:
                rows.append(make_row(
                    getattr(self.hwmon, "gpu_name", "gpu"),
                    getattr(self.hwmon, "pci_slot", ""),
                    self.hwmon,
                    selected_sample,
                ))
            return rows
        for device in devices:
            backend = getattr(device, "backend", None)
            if backend is None:
                continue
            try:
                sample = (
                    selected_sample if backend is self.hwmon
                    else backend.read_sample()
                )
                if sample is None:
                    continue
                refresh = getattr(backend, "refresh_link", None)
                if refresh is not None:
                    try:
                        refresh()
                    except Exception:
                        pass
                rows.append(make_row(
                    getattr(device, "name", getattr(backend, "gpu_name", "gpu")),
                    getattr(device, "pci_slot", getattr(backend, "pci_slot", "")),
                    backend,
                    sample,
                ))
            except Exception:
                # One unavailable card must not hide the other cards' rows.
                continue
        return rows

    def _gpu_poll_worker(self) -> None:
        try:
            sample = self.hwmon.read_sample()
            if hasattr(self.hwmon, "refresh_link"):
                self.hwmon.refresh_link()
        except OSError:
            sample = None
        compact = (
            self._compact_gpu_rows(sample) if self.layout_name == "compact" else None
        )
        self._gpu_poll_busy = False
        self.post_message(PollUpdated(sample=sample, compact=compact))

    def _poll_host(self) -> None:
        """Schedule one host sample in a worker thread."""
        if self._host_poll_busy:
            return
        self._host_poll_busy = True
        try:
            self.run_worker(
                self._host_poll_worker, name="host-poll", group="poll", thread=True
            )
        except Exception:
            self._host_poll_busy = False

    def _host_poll_worker(self) -> None:
        try:
            host = self.host.read()
        except Exception:
            host = None
        self._host_poll_busy = False
        self.post_message(PollUpdated(host=host))

    def _check_psi_alert(self, host: HostSample) -> None:
        """Notify once after a sustained memory-full pressure episode."""
        full = host.memory_full_psi10
        if full is None:
            full = host.memory_full_psi60
        now = host.t if host.t else time.monotonic()
        if full is None or full <= 0.20:
            self._psi_full_since = None
            self._psi_alert_sent = False
            return
        if self._psi_full_since is None:
            self._psi_full_since = now
            return
        if now - self._psi_full_since < 10 or self._psi_alert_sent:
            return
        self._psi_alert_sent = True
        self.notify(
            f"Memory PSI full pressure above 20% for 10s "
            f"({full * 100:.1f}% in the latest window)",
            severity="error",
            timeout=10,
        )

    def on_poll_updated(self, message: PollUpdated) -> None:
        if message.sample is not None:
            self.samples.append(message.sample)
            if isinstance(self.screen, CurveEditorModal):
                modal = self.screen
                sample = message.sample
                pct = self.curve.pct if self.curve is not None else None
                if pct is None and sample.pwm is not None:
                    try:
                        pct = self.hwmon.pwm_to_pct(sample.pwm)
                    except (AttributeError, ValueError):
                        pass
                modal.update_live(getattr(sample, f"{modal.sensor}_c", None), pct)
            if self.history is not None:
                self.history.record_gpu(message.sample)
            if self.exporter is not None:
                self.exporter.update_gpu(
                    message.sample,
                    getattr(self.hwmon, "gpu_name", "gpu"),
                    getattr(self.hwmon, "pci_slot", ""),
                )
            if self.show_processes:
                self._scan_processes()
        if message.host is not None:
            self._check_psi_alert(message.host)
            self.host_samples.append(message.host)
            if self.history is not None:
                self.history.record_host(message.host)
            if self.exporter is not None:
                self.exporter.update_host(message.host)
        if message.compact is not None:
            self._compact_rows = message.compact
            if not self._frozen:
                try:
                    self.query_one(TileGrid).update_compact(self._compact_rows)
                except Exception:
                    pass
        if message.sample is not None or message.host is not None:
            if self._frozen:
                # Sampling and the fan curve keep running; only the paint
                # is held until the user unfreezes.
                return
            self._request_refresh(update_graph=message.sample is not None)

    def _request_refresh(self, *, update_graph: bool = False) -> None:
        """Coalesce repaints arriving in the same event-loop turn.

        GPU, host and inference results are posted as separate messages.
        A pending flush absorbs later requests (merging the graph flag)
        instead of repainting the whole dashboard once per source.
        """
        if self._refresh_pending:
            self._refresh_graph_pending = self._refresh_graph_pending or update_graph
            return
        self._refresh_pending = True
        self._refresh_graph_pending = update_graph
        try:
            # Coalesce GPU, host, and inference worker completions arriving
            # within the same poll tick into a single frame repaint.
            self.set_timer(0.05, self._flush_refresh)
        except Exception:
            if not self.call_later(self._flush_refresh):
                self._flush_refresh()

    def _flush_refresh(self) -> None:
        self._refresh_pending = False
        update_graph = self._refresh_graph_pending
        self._refresh_graph_pending = False
        self._refresh_dashboard()
        if update_graph:
            self._update_graph()

    def _spark_window(self, now: float) -> list[Sample]:
        """Samples within the tile sparkline window, newest last."""
        from .dashboard import SPARK_SPAN

        cutoff = now - SPARK_SPAN
        # Samples arrive in order; scan backwards and stop at the window.
        out: list[Sample] = []
        for sample in reversed(self.samples):
            if sample.t < cutoff:
                break
            out.append(sample)
        out.reverse()
        return out

    def _host_window(self, now: float) -> list[HostSample]:
        from .dashboard import SPARK_SPAN

        cutoff = now - SPARK_SPAN
        out: list[HostSample] = []
        for sample in reversed(self.host_samples):
            if sample.t < cutoff:
                break
            out.append(sample)
        out.reverse()
        return out

    def _refresh_dashboard(self) -> None:
        """Paint the tiles, meters and request table from the latest data."""
        try:
            grid = self._ui_widget("tiles", TileGrid)
            meters = self._ui_widget("meters", Meters)
            table = self._ui_widget("requests", RequestTable)
            strip = self._ui_widget("status", StatusStrip)
            ribbon = self._ui_widget("ribbon", CommandRibbon)
            hero = self._ui_widget("hero", HeroBand)
        except Exception:
            return  # not mounted yet
        now = time.monotonic()
        latest_host = self.host_samples[-1] if self.host_samples else None
        latest_gpu = self.samples[-1] if self.samples else Sample(t=now)
        if grid.display:
            grid.update_tiles(
                samples=self._spark_window(now),
                hosts=self._host_window(now),
                limits=self.hwmon.limits(),
                link=self.hwmon.link,
                now=now,
            )
            grid.update_compact(self._compact_rows)
        if meters.display:
            meters.update_meters(
                latest_gpu,
                latest_host or HostSample(t=now),
                self._snapshot,
                self.hwmon.pwm_to_pct(latest_gpu.pwm or 0),
                curve_target=self.curve.pct if self.curve else None,
                curve_emergency=self.curve.emergency if self.curve else False,
            )
        table.update_records(self._snapshot.history)
        if strip.display:
            strip.update_status(self._snapshot, latest_host, frozen=self._frozen)
        if latest_host is not None:
            host_panel = self._ui_widget("host", HostPanel)
            if host_panel.display:
                host_panel.update_host(latest_host)
        psi_full = None
        if latest_host is not None:
            psi_full = latest_host.memory_full_psi10
            if psi_full is None:
                psi_full = latest_host.memory_full_psi60
        emergency = self.curve.emergency if self.curve else False
        ribbon.update_ribbon(
            self._snapshot, latest_host, frozen=self._frozen,
            gpu_name=getattr(self.hwmon, "gpu_name", "GPU0") or "GPU0",
            layout_name=self.layout_name, psi_full=psi_full or 0.0,
            emergency=emergency,
        )
        if hero.display:
            if self._snapshot.state == "prefill":
                rates = [
                    prefill
                    for _, _gen, prefill in self._inference_history
                    if prefill is not None
                ][-60:]
                session_started = getattr(grid, "_session_started", 0.0)
                session_rates = [
                    prefill
                    for at, _gen, prefill in self._inference_history
                    if at >= session_started and prefill is not None
                ][-60:]
            else:
                rates = [
                    gen for _, gen, _prefill in self._inference_history if gen is not None
                ][-60:]
                session_started = getattr(grid, "_session_started", 0.0)
                session_rates = [
                    gen
                    for at, gen, _prefill in self._inference_history
                    if at >= session_started and gen is not None
                ][-60:]
            power_rates = [
                sample.power_w for sample in self._spark_window(now)
                if sample.power_w is not None
            ][-60:]
            hero.update_band(
                latest_gpu, latest_host, self._snapshot,
                limits=self.hwmon.limits(), rates=rates,
                session_rates=session_rates, power_rates=power_rates,
                curve_target=self.curve.pct if self.curve else None,
                profile_name=self.curve_config.active, frozen=self._frozen,
            )
        self._update_curve_preview()

    def _update_graph_history(self) -> None:
        """Cache immutable point lists for every selectable chart metric.

        The fingerprint includes intermediate values, so an in-place fixture
        update cannot leave a stale graph behind.  Once the history is
        unchanged, binary searches find the visible slices without rebuilding
        thousands of point tuples on every timer tick.
        """
        names = (
            "edge", "junction", "mem", "fan", "power", "sclk", "mclk",
            "vram", "gpu_busy", "mem_busy",
        )
        fingerprint = tuple(
            (
                s.t, s.edge_c, s.junction_c, s.mem_c, s.fan_speed_pct, s.pwm,
                s.power_w, s.vram_used, s.vram_total, s.gtt_used, s.gtt_total,
                s.gpu_busy_pct, s.mem_busy_pct, s.sclk_mhz, s.mclk_mhz,
            )
            for s in self.samples
        )
        if fingerprint == self._graph_fingerprint:
            return
        times: dict[str, list[float]] = {name: [] for name in names}
        points: dict[str, list[tuple[float, float]]] = {name: [] for name in names}
        for s in self.samples:
            fan_pct = None
            if s.fan_speed_pct:
                fan_pct = next((v for v in s.fan_speed_pct if v is not None), None)
            elif s.pwm is not None:
                fan_pct = self.hwmon.pwm_to_pct(s.pwm)
            vram_used = s.vram_used
            if (
                s.vram_total is not None and s.vram_total < 2 * 1024**3
                and s.gtt_used is not None and s.gtt_total > s.vram_total
            ):
                vram_used = s.gtt_used
            elif vram_used is None:
                vram_used = s.gtt_used
            values = {
                "edge": s.edge_c,
                "junction": s.junction_c,
                "mem": s.mem_c,
                "fan": fan_pct,
                "power": s.power_w,
                "sclk": s.sclk_mhz,
                "mclk": s.mclk_mhz,
                "vram": None if vram_used is None else vram_used / 1024**3,
                "gpu_busy": s.gpu_busy_pct,
                "mem_busy": s.mem_busy_pct,
            }
            for name, value in values.items():
                if value is not None:
                    times[name].append(s.t)
                    points[name].append((s.t, value))
        self._graph_fingerprint = fingerprint
        self._graph_times = times
        self._graph_points = points
        self._graph_starts = None

    def _chart_events(self, now: float) -> list[EventMarker]:
        """Model swaps, throttle episodes, and emergency fan transitions."""
        wall_now = time.time()
        events = [
            EventMarker(now - (wall_now - record.at), record.model or "swap")
            for record in self._snapshot.history
            if record.status == "swap" and record.at > 0
        ]
        previous_reasons: tuple[str, ...] = ()
        palette = signal_palette(self.theme)
        for sample in self.samples:
            reasons = tuple(sample.throttle_reasons)
            if reasons and reasons != previous_reasons:
                events.append(
                    EventMarker(sample.t, "throttle: " + ", ".join(reasons), palette["border_warn"])
                )
            previous_reasons = reasons
        events.extend(
            EventMarker(t, label, color) for t, label, color in self._emergency_events
        )
        events.sort(key=lambda event: event.time)
        return events

    def _render_chart_mode(
        self,
        mode: str,
        graph: ChartView,
        now: float,
        window: int,
        cutoff: float,
        palette: dict[str, str],
        *,
        use_cache: bool = True,
    ) -> tuple[Text, Text]:
        """Compute and push series for one chart mode onto a ChartView."""
        color_map = {
            "edge": "edge", "junction": "junction", "mem": "mem",
            "fan": "fan", "power": "power", "sclk": "memory",
            "mclk": "text_muted", "vram": "memory",
            "gpu_busy": "speed", "mem_busy": "fan",
            "gen": "speed", "prefill": "prefill",
        }
        if mode == "inference":
            names = ("gen", "prefill")
            times: dict[str, list[float]] = {"gen": [], "prefill": []}
            points: dict[str, list[tuple[float, float]]] = {"gen": [], "prefill": []}
            for t, gen, prefill in self._inference_history:
                if gen is not None:
                    times["gen"].append(t)
                    points["gen"].append((t, gen))
                if prefill is not None:
                    times["prefill"].append(t)
                    points["prefill"].append((t, prefill))
        else:
            names = {
                "temps": ("edge", "junction", "mem"),
                "temps_fan": ("edge", "junction", "mem", "fan"),
                "power": ("power", "sclk", "mclk"),
                "vram": ("vram", "gpu_busy", "mem_busy"),
            }[mode]
            times = self._graph_times
            points = self._graph_points

        starts = {name: bisect_left(times[name], cutoff) for name in names}
        if not use_cache or starts != self._graph_starts or self._graph_mode != mode or mode == "inference":
            visible = {name: points[name][start:] for name, start in starts.items()}
            series: list[Series] = []
            for name in names:
                metric_points = visible[name]
                if len(metric_points) >= 2:
                    color_key = color_map.get(name, "text_primary")
                    series.append(Series(metric_points, palette[color_key], palette["bg_pill_active"]))
            values = [value for item in series for _, value in item.points]
            if use_cache:
                self._graph_series = series
                self._graph_values = values
                self._graph_starts = starts
                self._graph_mode = mode
        else:
            series = self._graph_series
            values = self._graph_values

        crit_limits = self.hwmon.limits().temp_crit
        crits = tuple(
            crit_limits[name]
            for name in ("edge", "junction", "mem")
            if mode in ("temps", "temps_fan") and name in crit_limits
        )
        if values:
            y_range = _graph_range(min(values), max(values), crits)
        else:
            y_range = (30.0, 60.0) if mode in ("temps", "temps_fan") else (0.0, 100.0)

        summary = Text(CHART_LABELS[mode], style="bold " + palette["text_primary"])
        if values:
            suffix = "\u00b0" if mode in ("temps", "temps_fan") else ""
            summary.append(f"  min {min(values):.0f}{suffix}  max {max(values):.0f}{suffix}",
                           style=palette["text_muted"])
        legend = Text()
        for name in names:
            color_key = color_map.get(name, "text_primary")
            legend.append("━ ", style=palette[color_key])
            legend.append(f"{METRIC_LABELS[name]}  ", style=palette["text_muted"])

        oldest = (
            self._inference_history[0][0]
            if mode == "inference" and self._inference_history
            else self.samples[0].t if self.samples else None
        )
        span = _graph_span(now, window, oldest)
        glyph_mode = self.curve_config.glyph_mode
        if glyph_mode not in ("block", "braille", "tty"):
            glyph_mode = "block"

        chart_series = series
        if mode == "temps":
            fan_start = bisect_left(self._graph_times["fan"], cutoff)
            fan_points = self._graph_points["fan"][fan_start:]
            if len(fan_points) >= 2:
                low, high = y_range
                scaled = [
                    (t, low + max(0.0, min(100.0, value) / 100.0) * (high - low))
                    for t, value in fan_points
                ]
                chart_series = [*series, Series(scaled, palette["fan"], palette["bg_pill_active"])]
                legend.append("━ ", style=palette["fan"])
                legend.append(f"{METRIC_LABELS['fan']} (overlay)  ", style=palette["text_muted"])
        graph.set_series(
            chart_series,
            x_range=(now - span, now),
            snap=True,
            y_range=y_range,
            title=None,
            title_right=None,
            x_labels=_time_ticks,
            y_fmt=(
                (lambda value: f"{value:.0f}\u00b0")
                if mode in ("temps", "temps_fan")
                else (lambda value: f"{value:.0f}")
            ),
            end_labels=True,
            thresholds=[Threshold(crit, palette["border_crit"]) for crit in sorted(set(crits))],
            events=self._chart_events(now),
            presorted=True,
            glyph_mode=glyph_mode,
        )
        return summary, legend

    def _update_graph(self) -> None:
        try:
            graph = self.query_one("#graph", ChartView)
        except Exception:
            return  # a timer fired while the screen is being torn down

        palette = signal_palette(self.theme)
        now = time.monotonic()
        window = self.timeframe_seconds
        cutoff = now - window
        self._update_graph_history()

        if self.layout_name == "quad":
            try:
                panel = self.query_one(ChartPanel)
            except Exception:
                return
            short_names = {
                "edge": "edge", "junction": "jct", "mem": "mem", "fan": "fan",
                "power": "pwr", "sclk": "sclk", "mclk": "mclk",
                "vram": "vram", "gpu_busy": "gpu%", "mem_busy": "mem%",
                "gen": "dec", "prefill": "pre",
            }
            color_map = {
                "edge": "edge", "junction": "junction", "mem": "mem", "fan": "fan",
                "power": "power", "sclk": "memory", "mclk": "text_muted",
                "vram": "memory", "gpu_busy": "speed", "mem_busy": "fan",
                "gen": "speed", "prefill": "prefill",
            }
            quad_series = {
                "temps": ("edge", "junction", "mem", "fan"),
                "power": ("power", "sclk", "mclk"),
                "vram": ("vram", "gpu_busy", "mem_busy"),
                "inference": ("gen", "prefill"),
            }
            quad_titles = {
                "temps": "Temps",
                "power": "Power",
                "vram": "VRAM",
                "inference": "Speed",
            }
            for qmode in ("temps", "power", "vram", "inference"):
                try:
                    qgraph = self.query_one(f"#graph-{qmode}", ChartView)
                except Exception:
                    continue
                summary, _legend = self._render_chart_mode(
                    qmode, qgraph, now, window, cutoff, palette, use_cache=False,
                )
                header = Text(
                    quad_titles[qmode],
                    style="bold " + palette["text_primary"],
                    no_wrap=True,
                    overflow="crop",
                )
                header.append("  ")
                for metric in quad_series[qmode]:
                    header.append("━", style=palette[color_map[metric]])
                    header.append(f"{short_names[metric]} ", style=palette["text_muted"])
                # Append range only when it fits cleanly inside the quad title width
                # so narrow panes never chop "min " / "max " mid-word.
                avail = qgraph.size.width - 2 if qgraph.size.width > 4 else max(0, self.size.width // 2 - 4)
                plain = summary.plain
                if "  min " in plain:
                    range_full = plain.split("  ", 1)[1]
                    # Build compact "53–81°" form for medium/narrow panes.
                    parts = range_full.split()
                    compact_range = (
                        f"{parts[1]}–{parts[3]}"
                        if len(parts) >= 4 and parts[0] == "min" and parts[2] == "max"
                        else range_full
                    )
                    if header.cell_len + len(range_full) + 2 <= avail:
                        header.append(" " + range_full, style=palette["text_dim"])
                    elif header.cell_len + len(compact_range) + 2 <= avail:
                        header.append(" " + compact_range, style=palette["text_dim"])
                panel.set_quad_summary(qmode, header)
            return

        mode = self.chart_mode if self.chart_mode in CHART_MODES else "temps"
        self.chart_mode = mode
        summary, legend = self._render_chart_mode(
            mode, graph, now, window, cutoff, palette, use_cache=True,
        )
        try:
            panel = self.query_one(ChartPanel)
            panel.set_active_metric(mode)
            panel.set_summary(summary)
            panel.set_legend(legend)
        except Exception:
            pass

    def _schedule_inference(self) -> None:
        """Ask for one slot snapshot, in a thread so the UI never waits."""
        if self._inference_busy:
            return
        self._inference_busy = True
        try:
            self.run_worker(
                self._inference_worker, name="llama-poll", group="llama", thread=True
            )
        except Exception:
            # Worker submission can fail while the app is shutting down; do
            # not leave the guard set forever.
            self._inference_busy = False

    def _inference_worker(self) -> None:
        try:
            snapshot = self.inference.poll()
        except Exception as exc:  # a broken endpoint must not stop the poller
            snapshot = InferenceSnapshot(ok=False, error=str(exc))
        self._inference_busy = False
        # Thread-safe and non-blocking; a no-op if the app already closed.
        self.post_message(InferenceUpdated(snapshot))

    def on_inference_updated(self, message: InferenceUpdated) -> None:
        if self.history is not None:
            self.history.record_inference(message.snapshot)
        if self.exporter is not None:
            self.exporter.update_inference(message.snapshot)
        if self._frozen:
            return
        self._apply_inference(message.snapshot)

    @staticmethod
    def _decode_window(record, now_wall: float) -> tuple[float, float] | None:
        """Return the wall-clock decode interval for a request, if known."""
        if record.at <= 0 or record.output_tokens <= 0:
            return None
        start = record.at + (record.read_s or 0.0)
        if record.status == "running":
            end = now_wall
        else:
            decode_s = record.decode_s
            if decode_s is None and record.tok_s:
                decode_s = record.output_tokens / record.tok_s
            if decode_s is None:
                return None
            end = start + decode_s
        return (start, end) if end > start else None

    def _update_energy_metrics(self, snapshot: InferenceSnapshot) -> None:
        """Integrate retained GPU power samples into request records."""
        now_wall = time.time()
        now_mono = time.monotonic()
        points = [
            (now_wall - (now_mono - sample.t), sample.power_w)
            for sample in self.samples
            if sample.power_w is not None
        ]
        for record in snapshot.history:
            if record.status != "running" and record.energy_j is not None:
                continue
            window = self._decode_window(record, now_wall)
            if window is None:
                continue
            energy = integrate_power(points, *window)
            if energy is None:
                continue
            joules = energy / record.output_tokens * 1000.0
            efficiency = record.output_tokens / energy if energy > 0 else None
            if (
                record.energy_j != energy
                or record.joules_per_1k != joules
                or record.tok_s_per_watt != efficiency
            ):
                record.energy_j = energy
                record.joules_per_1k = joules
                record.tok_s_per_watt = efficiency

    def _apply_inference(self, snapshot: InferenceSnapshot) -> None:
        try:
            grid = self.query_one(TileGrid)
        except Exception:
            return  # not mounted yet
        self._snapshot = snapshot
        if snapshot.ok:
            self._inference_history.append(
                (time.monotonic(), snapshot.gen_tps, snapshot.prefill_tps)
            )
        self._update_energy_metrics(snapshot)
        if not snapshot.ok and not self._inference_seen:
            # No server yet: the hardware tiles still fill in from hwmon.
            self._request_refresh()
            return
        self._inference_seen = True
        now = time.monotonic()
        if snapshot.new_session:
            # A fresh session starts its own min/max instead of carrying the
            # previous one's numbers into the tiles.
            grid.start_session(now)
        grid.push_inference(snapshot, now)
        self._request_refresh(update_graph=self.chart_mode == "inference")

    def _apply_inference_visibility(self) -> None:
        try:
            grid = self.query_one(TileGrid)
        except Exception:
            return
        grid.display = self.show_inference and self.layout_name != "focus"

    def action_toggle_inference(self) -> None:
        self.show_inference = not self.show_inference
        if self.show_inference and not self._inference_seen:
            # Discovery does network and /proc work; the poller runs it in a
            # worker, so only nudge it instead of probing from here.
            self.notify("Looking for an inference server...", timeout=3)
            self._schedule_inference()
        self._apply_inference_visibility()
        self._request_refresh()

    def watch_timeframe_seconds(self, seconds: int) -> None:
        try:
            self.query_one(ChartPanel).set_timeframe(seconds)
        except Exception:
            pass  # widget not mounted yet
        self._save_last_timeframe(seconds)

    def action_timeframe_next(self) -> None:
        self._cycle_timeframe(1)

    def action_timeframe_prev(self) -> None:
        self._cycle_timeframe(-1)

    def _cycle_timeframe(self, direction: int) -> None:
        seconds_list = [s for _, s in TIMEFRAMES]
        idx = seconds_list.index(self.timeframe_seconds)
        idx = (idx + direction) % len(seconds_list)
        self.timeframe_seconds = seconds_list[idx]
        self._update_graph()

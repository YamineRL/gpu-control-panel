"""UI controls, process scanning, fan, and power-cap behavior."""

from __future__ import annotations

from .app_common import *


class ControlsMixin:
    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id and event.button.id.startswith("tf-"):
            self.timeframe_seconds = int(event.button.id.removeprefix("tf-"))
            self._update_graph()
        elif event.button.id and event.button.id.startswith("profile-"):
            self._select_profile_explicit(event.button.id.removeprefix("profile-"))
        elif event.button.id == "open-log":
            self._copy_log_dir()
        elif event.button.id == "probe-inc":
            self._adjust_probe_interval(PROBE_INTERVAL_STEP_MS)
        elif event.button.id == "probe-dec":
            self._adjust_probe_interval(-PROBE_INTERVAL_STEP_MS)
        elif event.button.id and event.button.id.startswith("layout-"):
            self._select_layout(event.button.id.removeprefix("layout-"))
        elif event.button.id and event.button.id.startswith("metric-"):
            self._select_chart(event.button.id.removeprefix("metric-"))
        elif event.button.id == "gpu-select":
            self.action_cycle_gpu()
        elif event.button.id == "help":
            self.action_help()

    def _copy_log_dir(self) -> None:
        """Copy the request-log folder to the clipboard (OSC 52, works over ssh)."""
        path = getattr(self.inference, "log_path", None)
        if path is None:
            self.notify("no log folder", severity="warning")
            return
        self.inference.save_log()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        folder = str(path.parent)
        self.copy_to_clipboard(folder)
        self.notify(f"copied: {folder}", title="Request logs")

    @staticmethod
    def _load_last_timeframe() -> int:
        try:
            seconds = int(STATE_FILE.read_text().strip())
            if seconds in [s for _, s in TIMEFRAMES]:
                return seconds
        except (OSError, ValueError):
            pass
        return TIMEFRAMES[1][1]

    @staticmethod
    def _save_last_timeframe(seconds: int) -> None:
        try:
            STATE_FILE.write_text(str(seconds))
        except OSError:
            pass

    def watch_probe_interval_ms(self, ms: int) -> None:
        try:
            self.query_one(ChartPanel).set_probe(ms)
        except Exception:
            pass  # widget not mounted yet
        if self._poll_timer is not None:
            self._restart_poll_timer()
        self._save_probe_interval(ms)

    def _adjust_probe_interval(self, delta_ms: int) -> None:
        new_ms = self.probe_interval_ms + delta_ms
        new_ms = max(PROBE_INTERVAL_MIN_MS, min(PROBE_INTERVAL_MAX_MS, new_ms))
        self.probe_interval_ms = new_ms

    @staticmethod
    def _load_probe_interval() -> int:
        try:
            ms = int(PROBE_STATE_FILE.read_text().strip())
            if PROBE_INTERVAL_MIN_MS <= ms <= PROBE_INTERVAL_MAX_MS:
                return ms
        except (OSError, ValueError):
            pass
        return PROBE_INTERVAL_DEFAULT_MS

    @staticmethod
    def _save_probe_interval(ms: int) -> None:
        try:
            PROBE_STATE_FILE.write_text(str(ms))
        except OSError:
            pass

    def watch_layout_name(self, name: str) -> None:
        try:
            screen = self.screen
        except Exception:
            return  # no screen yet: on_mount applies it
        for other, _ in LAYOUTS:
            screen.set_class(other == name, f"layout-{other}")
        try:
            tiles = self._ui_widget("tiles", TileGrid)
            tiles.set_layout(name)
            tiles.display = self.show_inference and name not in ("focus", "quad")
        except Exception:
            # Reactive layout changes can happen before the grid is mounted.
            pass
        try:
            self.query_one(CurvePreview).display = name == "thermal"
            self.query_one(CommandRibbon).set_layout(name)
        except Exception:
            pass
        self._update_curve_preview()
        # Tiles hidden during the previous layout were deliberately not
        # repainted; paint them once they become visible again.
        self._request_refresh(update_graph=True)

    def _update_curve_preview(self) -> None:
        try:
            preview = self.query_one(CurvePreview)
        except Exception:
            return
        if not preview.display:
            return
        profile = self.curve_config.profile
        sensor = self._curve_primary_sensor() or "edge"
        latest = self.samples[-1] if self.samples else None
        try:
            critical = self.hwmon.limits().temp_crit.get(sensor)
        except Exception:
            critical = None
        emergency = (
            None if critical is None
            else critical - self.curve_config.emergency_margin_c
        )
        current_temp = getattr(latest, f"{sensor}_c", None) if latest is not None else None
        current_pct = self.curve.pct if self.curve is not None else None
        if current_pct is None and latest is not None and latest.pwm is not None:
            try:
                current_pct = self.hwmon.pwm_to_pct(latest.pwm)
            except (AttributeError, ValueError):
                pass
        preview.set_curve(
            profile,
            sensor,
            emergency_temp=emergency,
            current_temp=current_temp,
            current_pct=current_pct,
        )

    def _select_layout(self, name: str) -> None:
        if name not in dict(LAYOUTS):
            return
        self.layout_name = name
        self.curve_config.layout = name
        save_config(self.curve_config)
        self.notify(f"Layout {dict(LAYOUTS)[name]}", timeout=2)
        self._request_refresh(update_graph=True)

    def action_cycle_layout(self) -> None:
        names = [name for name, _ in LAYOUTS]
        index = names.index(self.layout_name) if self.layout_name in names else -1
        self.layout_name = names[(index + 1) % len(names)]
        try:
            LAYOUT_STATE_FILE.write_text(self.layout_name)
        except OSError:
            pass
        self.curve_config.layout = self.layout_name
        save_config(self.curve_config)
        label = dict(LAYOUTS)[self.layout_name]
        self.notify(f"Layout {label}", timeout=2)
        if self.layout_name == "compact":
            self._poll_once()
        self._request_refresh(update_graph=True)

    def action_cycle_theme(self) -> None:
        try:
            index = THEME_CYCLE.index(self.theme)
        except ValueError:
            index = -1
        next_theme = THEME_CYCLE[(index + 1) % len(THEME_CYCLE)]
        try:
            self.theme = next_theme
        except ValueError:
            self.notify(f"Theme {next_theme} is unavailable", severity="error")
            return
        self.curve_config.theme = next_theme
        save_config(self.curve_config)
        # Cached chart series contain colors from the previous theme.
        self._graph_starts = None
        self._update_graph()
        self._request_refresh(update_graph=True)
        self.notify(f"Theme: {next_theme}", timeout=2)

    def action_cycle_glyphs(self) -> None:
        modes = ("block", "braille", "tty")
        try:
            index = modes.index(self.curve_config.glyph_mode)
        except ValueError:
            index = -1
        self.curve_config.glyph_mode = modes[(index + 1) % len(modes)]
        save_config(self.curve_config)
        self._update_graph()
        self.notify(f"Chart glyphs: {self.curve_config.glyph_mode}", timeout=2)

    @staticmethod
    def _load_layout() -> str:
        try:
            name = load_config()[0].layout
        except (OSError, ValueError):
            return LAYOUTS[0][0]
        return name if name in dict(LAYOUTS) else LAYOUTS[0][0]

    def action_copy_log(self) -> None:
        self._copy_log_dir()

    def action_request_or_process_sort(self) -> None:
        # Preserve the old process-sort shortcut when the process panel is
        # open; in the normal dashboard `o` is the request-log affordance.
        if self.show_processes:
            self.action_process_sort()
        else:
            self.action_copy_log()

    def action_gate(self) -> None:
        self.push_screen(GateModal())

    def action_toggle_processes(self) -> None:
        self.show_processes = not self.show_processes

    def watch_show_processes(self, visible: bool) -> None:
        try:
            self.query_one(ProcessPanel).display = visible
        except Exception:
            pass  # widget not mounted yet
        if visible:
            self._scan_processes()

    def _scan_processes(self) -> None:
        # One pass over /proc takes ~25ms here. That is short but it is still
        # the UI thread, so it runs in a worker and the result is handed
        # back through the event loop.
        if self._scanning_processes:
            return
        self._scanning_processes = True
        try:
            self.run_worker(
                self._scan_processes_worker, name="proc-scan", group="proc", thread=True
            )
        except Exception:
            self._scanning_processes = False

    def _scan_processes_worker(self) -> None:
        try:
            if getattr(self.hwmon, "is_nvidia", False) and hasattr(self.hwmon, "processes"):
                processes = self.hwmon.processes()
            else:
                processes = self.gpu_process_monitor.scan(
                    self.hwmon.pci_slot, self.hwmon.card_index
                )
        except Exception:
            processes = []
        try:
            gate_rows, gate_error = fetch_gate_rows()
        except Exception as exc:  # the panel must not die on a gate quirk
            gate_rows, gate_error = [], str(exc)
        self._scanning_processes = False
        self.post_message(GpuProcessesScanned(processes, gate_rows, gate_error))

    def on_gpu_processes_scanned(self, message: GpuProcessesScanned) -> None:
        if self._frozen:
            return
        self._apply_processes(message.processes)
        try:
            self.query_one(ProcessPanel).update_gate(message.gate_rows, message.gate_error)
        except Exception:
            pass  # widget not mounted / not visible yet

    def _apply_processes(self, processes: list) -> None:
        try:
            self.query_one(ProcessPanel).update_processes(processes)
        except Exception:
            pass  # widget not mounted / not visible yet

    def _current_pwm_enable(self) -> int | None:
        return self.samples[-1].pwm_enable if self.samples else None

    def _current_pct(self) -> float:
        if not self.samples:
            return 0.0
        return self.hwmon.pwm_to_pct(self.samples[-1].pwm or 0)

    @work
    async def action_set_auto(self) -> None:
        if self.fan_helper is not None:
            # Stopping the helper is what restores firmware auto.
            await self._stop_curve("Switched to firmware auto")
            return
        await self._set_pwm_enable(2, "Switched to firmware auto")

    @work
    async def action_set_manual(self) -> None:
        await self._leave_curve()
        await self._set_pwm_enable(1, "Switched to manual")

    async def _set_pwm_enable(self, mode: int, description: str) -> bool:
        if getattr(self.hwmon, "is_nvidia", False):
            if mode == 2:
                ok = await self._privileged_nvidia("auto", description)
                if ok:
                    self.hwmon._pwm_enable = 2
                return ok
            # On NVIDIA NVML, manual mode is entered by setting a fan %.
            pct = max(30.0, self._current_pct())
            ok = await self._privileged_nvidia("pct", f"{description} ({round(pct)}%)", pct=round(pct))
            if ok:
                self.hwmon._pwm_enable = 1
            return ok
        return await self._privileged_write(
            self.hwmon.pwm1_enable_path, str(mode), description
        )

    @work
    async def action_fan_increase(self) -> None:
        await self._adjust_fan(5)

    @work
    async def action_fan_decrease(self) -> None:
        await self._adjust_fan(-5)

    async def _adjust_fan(self, delta_pct: float) -> None:
        await self._leave_curve()
        if self._current_pwm_enable() != 1:
            if not await self._set_pwm_enable(1, "Switched to manual"):
                return
        new_pct = max(0.0, min(100.0, self._current_pct() + delta_pct))
        await self._set_fan_pct(new_pct)

    @work
    async def action_jump_pct(self, pct: int) -> None:
        await self._leave_curve()
        if self._current_pwm_enable() != 1:
            if not await self._set_pwm_enable(1, "Switched to manual"):
                return
        await self._set_fan_pct(float(pct))

    @work
    async def action_set_speed(self) -> None:
        pct = await self.push_screen_wait(SetSpeedModal())
        if pct is None:
            return
        await self._leave_curve()
        if self._current_pwm_enable() != 1:
            if not await self._set_pwm_enable(1, "Switched to manual"):
                return
        await self._set_fan_pct(float(pct))

    def _rpc_gpu(self) -> str:
        return getattr(self.hwmon, "pci_slot", "") or str(getattr(self.hwmon, "card_index", 0))

    async def _rpc_call(self, method: str, params: dict):
        client = getattr(self, "control_client", None)
        if client is None:
            return None
        try:
            return await asyncio.to_thread(client.call, method, params)
        except Exception as exc:
            self.notify(f"GPU daemon request failed: {exc}", severity="error", timeout=6)
            return False

    async def _set_fan_pct(self, pct: float) -> bool:
        if getattr(self, "control_client", None) is not None:
            result = await self._rpc_call(
                "set_fan_pct", {"gpu": self._rpc_gpu(), "pct": pct}
            )
            if result:
                self.notify(f"Fan set to {round(pct)}%", timeout=2)
                self._poll_once()
            return bool(result)
        if getattr(self.hwmon, "is_nvidia", False):
            ok = await self._privileged_nvidia("pct", f"Fan set to {round(pct)}%", pct=round(pct))
            if ok:
                self.hwmon._pwm_enable = 1
            return ok
        pwm_val = self.hwmon.pct_to_pwm(pct)
        return await self._privileged_write(
            self.hwmon.pwm1_path, str(pwm_val), f"Fan set to {round(pct)}%"
        )

    async def _privileged_nvidia(
        self, action: str, description: str, pct: int | None = None
    ) -> bool:
        password = await self._ensure_password()
        if password is None:
            return False
        result = await sudo_nvidia_fan(
            self.hwmon.card_index, action, password, pct=pct
        )
        if not result.ok:
            if "password" in (result.message or "").lower():
                self.sudo_password = None
            self.notify(f"{description} failed: {result.message}", severity="error", timeout=6)
            return False
        self.notify(description, timeout=2)
        self._poll_once()
        return True

    async def _ensure_password(
        self,
        cancel_message: str = "Cancelled - sudo password needed to change fan settings.",
    ) -> str | None:
        """Lazy sudo: prompt once per session and cache the password in memory."""
        if self.sudo_password is not None:
            return self.sudo_password
        password = await self.push_screen_wait(PasswordModal())
        if password is None:
            self.notify(cancel_message, severity="warning", timeout=6)
            return None
        self.sudo_password = password
        return password

    def _power_cap_target(self, watts: float | None) -> float:
        limits = self.hwmon.limits()
        if watts is None:
            watts = limits.power_cap_default
        if watts is None or not math.isfinite(watts) or watts <= 0:
            raise ValueError("no stock power cap is reported")
        if limits.power_cap_min is not None:
            watts = max(watts, limits.power_cap_min)
        if limits.power_cap_max is not None:
            watts = min(watts, limits.power_cap_max)
        return watts

    async def _write_power_cap(
        self, watts: float | None, password: str | None = None
    ) -> bool:
        try:
            target = self._power_cap_target(watts)
        except ValueError as exc:
            self.notify(str(exc), severity="error", timeout=6)
            return False
        microwatts = int(round(target * 1_000_000))
        description = (
            f"Power cap set to {target:g} W"
            if watts is not None else f"Power cap restored to {target:g} W"
        )
        if getattr(self, "control_client", None) is not None:
            result = await self._rpc_call(
                "set_power_cap",
                {"gpu": self._rpc_gpu(), "watts": target if watts is not None else "default"},
            )
            if result:
                self.hwmon.limits().power_cap = target
                self.notify(description, timeout=2)
                self._poll_once()
            return bool(result)
        if password is None:
            password = await self._ensure_password(
                "Cancelled - sudo password needed to change the power cap."
            )
        if password is None:
            return False
        if getattr(self.hwmon, "is_nvidia", False):
            result = await sudo_nvidia_fan(
                self.hwmon.card_index, "power_cap", password, microwatts=microwatts
            )
        else:
            if not getattr(self.hwmon, "capabilities", None).power_cap_write:
                self.notify("This GPU does not expose a writable power cap.", severity="warning")
                return False
            result = await sudo_write(self.hwmon.power_cap_path, str(microwatts), password)
        if not result.ok:
            if "password" in (result.message or "").lower():
                self.sudo_password = None
            self.notify(f"{description} failed: {result.message}", severity="error", timeout=6)
            return False
        # Keep the cached limits consistent until the next backend poll.
        self.hwmon.limits().power_cap = target
        self.notify(description, timeout=2)
        self._poll_once()
        return True

    @work
    async def action_set_power_cap(self) -> None:
        if not getattr(self.hwmon, "capabilities", None).power_cap_write:
            self.notify("This GPU does not expose a writable power cap.", severity="warning")
            return
        watts = await self.push_screen_wait(PowerCapModal())
        if watts is not None:
            await self._write_power_cap(watts)

    @work
    async def action_reset_power_cap(self) -> None:
        if not getattr(self.hwmon, "capabilities", None).power_cap_write:
            self.notify("This GPU does not expose a writable power cap.", severity="warning")
            return
        await self._write_power_cap(None)

    def action_process_sort(self) -> None:
        panels = self.query(ProcessPanel)
        if panels:
            panels.first().action_sort()

    def action_process_tree(self) -> None:
        panels = self.query(ProcessPanel)
        if panels:
            panels.first().action_tree()

    def action_kill_process(self) -> None:
        panels = self.query(ProcessPanel)
        if panels:
            panels.first().kill_selected()

    def action_kill_process_double(self) -> None:
        panels = self.query(ProcessPanel)
        if panels:
            panels.first().action_kill_double()

    def action_kill_process_force(self) -> None:
        panels = self.query(ProcessPanel)
        if panels:
            panels.first().action_kill_force()

    def terminate_gpu_process(self, process, sig: int = signal.SIGTERM) -> None:
        """Verify the selected PID and command before sending the chosen signal."""
        pid = process.pid
        if not isinstance(pid, int) or pid <= 0:
            self.notify("Invalid process PID", severity="error")
            return
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", errors="replace"
            ).strip()
        except OSError:
            self.notify("Process disappeared or cannot be verified; nothing sent", severity="error")
            return
        executable = process.command.split(" ", 1)[0] if process.command else ""
        if not cmdline or (executable and executable not in cmdline):
            self.notify("Process changed; refusing to signal a reused PID", severity="error")
            return
        signal_name = "SIGKILL" if sig == signal.SIGKILL else "SIGTERM" if sig == signal.SIGTERM else str(sig)
        try:
            os.kill(pid, 0)
            os.kill(pid, sig)
        except ProcessLookupError:
            self.notify("Process already exited", timeout=2)
        except PermissionError:
            self.notify(f"Permission denied terminating PID {pid}", severity="error")
        else:
            self.notify(f"Sent {signal_name} to PID {pid}", timeout=2)

    def _select_chart(self, name: str) -> None:
        mode = {"temps": "temps", "power": "power", "vram": "vram", "speed": "inference"}.get(name)
        if mode is None:
            return
        self.chart_mode = mode
        self._graph_starts = None
        self._update_graph()

    def action_cycle_chart(self) -> None:
        index = CHART_MODES.index(self.chart_mode) if self.chart_mode in CHART_MODES else -1
        self.chart_mode = CHART_MODES[(index + 1) % len(CHART_MODES)]
        self._graph_starts = None
        self._update_graph()
        try:
            self.query_one(ChartPanel).set_active_metric(self.chart_mode)
        except Exception:
            pass
        self.notify(f"Chart: {CHART_LABELS[self.chart_mode]}", timeout=2)

"""Fan-curve, profile, shutdown, and GPU-selection behavior."""

from __future__ import annotations

from .app_common import *


class CurvesMixin:
    @work
    async def action_toggle_curve(self) -> None:
        if self.fan_helper is not None or getattr(self, "_daemon_curve", False):
            await self._stop_curve("Fan curve off, back on firmware auto")
        else:
            await self._start_curve()

    def action_cycle_profile(self) -> None:
        self._select_profile_explicit(self.curve_config.next_profile())

    @work
    async def _select_profile_explicit(self, name: str) -> None:
        """Apply a user-selected profile without caching a password."""
        if name not in self.curve_config.profiles:
            return
        if getattr(self, "control_client", None) is not None:
            previous_cap = self.hwmon.limits().power_cap
            power_cap = self.curve_config.profiles[name].power_cap_w
            if power_cap is not None:
                result = await self._rpc_call(
                    "set_power_cap", {"gpu": self._rpc_gpu(), "watts": power_cap}
                )
                if not result:
                    return
            result = await self._rpc_call(
                "set_profile", {"gpu": self._rpc_gpu(), "name": name}
            )
            if not result:
                if power_cap is not None:
                    rollback = await self._rpc_call(
                        "set_power_cap",
                        {"gpu": self._rpc_gpu(), "watts": previous_cap},
                    )
                    if not rollback:
                        self.notify(
                            "Profile curve failed; power-cap rollback also failed.",
                            severity="error",
                            timeout=8,
                        )
                return
            self.curve_config.active = name
            save_config(self.curve_config)
            self.query_one(Meters).set_profile(name)
            self._daemon_curve = True
            self.notify(f"Fan curve profile: {name}", timeout=2)
            return
        previous_name = self.curve_config.active
        previous_cap = self.hwmon.limits().power_cap
        password = None
        power_cap = self.curve_config.profiles[name].power_cap_w
        cap_changed = False
        if power_cap is not None:
            password = await self._ensure_password(
                "Cancelled - sudo password needed to apply the profile power cap."
            )
            if password is None or not await self._write_power_cap(power_cap, password):
                return
            cap_changed = True
        self._select_profile(name)
        if self._native_curve_active():
            # The native helper is already authenticated; reuse its pipe.
            if not await self._apply_native_curve():
                # A cap write can succeed before the curve write fails. Use
                # the same local password to roll both hardware and config
                # back rather than leaving a half-applied profile behind.
                if cap_changed and not await self._write_power_cap(
                    previous_cap, password
                ):
                    self.notify(
                        "Profile curve failed; power-cap rollback also failed.",
                        severity="error",
                        timeout=8,
                    )
                self._select_profile(previous_name)
                return
        else:
            # Preserve the existing PWM profile behavior: profile selection
            # itself is not a write, but explicit selection authenticates once.
            if password is None:
                await self._ensure_password()

    def _curve_primary_sensor(self) -> str | None:
        """Choose a sensor the selected backend actually exposes.

        NVIDIA exposes edge only. Passing that explicitly makes a missing
        junction reading safe instead of triggering a spurious emergency.
        """
        capabilities = getattr(self.hwmon, "capabilities", None)
        sensors = getattr(capabilities, "sensors", frozenset())
        if not sensors:
            return None
        profile = self.curve_config.profile
        if profile.primary_sensor in sensors and profile.primary_sensor in profile.curves:
            return profile.primary_sensor
        for sensor in ("edge", "junction", "mem"):
            if sensor in sensors and sensor in profile.curves:
                return sensor
        return None

    def _native_curve_active(self) -> bool:
        return self.fan_helper is not None and getattr(self.fan_helper, "native_curve", False)

    def _native_points(self) -> list[tuple[int, int, int]]:
        sensor = self._curve_primary_sensor()
        if sensor is None:
            raise ValueError("no supported primary sensor")
        limits = self.hwmon.limits()
        return native_curve_points(
            self.curve_config.profile, sensor, limits.pwm_min, limits.pwm_max
        )

    async def _apply_native_curve(self) -> bool:
        helper = self.fan_helper
        if helper is None or not self._native_curve_active():
            return False
        try:
            points = self._native_points()
        except (ValueError, KeyError) as exc:
            self.notify(f"Native fan curve unavailable: {exc}", severity="error", timeout=6)
            return False
        if not await helper.write_curve(points):
            self.notify("Native fan curve write failed", severity="error", timeout=6)
            return False
        self.notify(f"Fan curve profile: {self.curve_config.active}", timeout=2)
        self._poll_once()
        return True

    def _select_profile(self, name: str) -> None:
        if name not in self.curve_config.profiles:
            return
        self.curve_config.active = name
        save_config(self.curve_config)
        self.query_one(Meters).set_profile(name)
        if self.curve is not None:
            self.curve.set_profile(
                self.curve_config.profile,
                self.curve_config.emergency_margin_c,
                primary_sensor=self._curve_primary_sensor(),
            )
            self.notify(f"Fan curve profile: {name}", timeout=2)
        elif self._native_curve_active():
            self.notify(f"Fan curve profile: {name} (applying)", timeout=2)
        else:
            self.notify(f"Fan curve profile: {name} (press c to run it)", timeout=3)
        self._update_curve_preview()

    def action_toggle_request_detail(self) -> None:
        tables = self.query(RequestTable)
        if tables:
            tables.first().cycle_mode()

    def action_request_detail(self) -> None:
        tables = self.query(RequestTable)
        if tables:
            tables.first().show_detail()

    def action_filter_requests(self) -> None:
        tables = self.query(RequestTable)
        if not tables:
            return
        table = tables.first()
        self.push_screen(
            RequestFilterModal(table.filter_text),
            lambda value: table.set_filter(value) if value is not None else None,
        )

    def action_edit_curve(self) -> None:
        profile = self.curve_config.profile
        # The modal edits the shared mapping in place. Keep an independent
        # snapshot before that happens so a failed daemon RPC can restore the
        # actual pre-edit profile rather than the edited one.
        self._curve_edit_previous_profile = copy.deepcopy(profile)
        # Copy the nested lists before editing: CurveConfig's default profiles
        # are shared with DEFAULT_PROFILES.
        profile.curves = {
            name: [list(point) for point in curve]
            for name, curve in profile.curves.items()
        }
        sensor = self._curve_primary_sensor() or "edge"
        points = profile.curves.get(sensor, [])
        critical = self.hwmon.limits().temp_crit.get(sensor)
        emergency_temp = (
            None if critical is None else critical - self.curve_config.emergency_margin_c
        )
        latest = self.samples[-1] if self.samples else None
        current_temp = getattr(latest, f"{sensor}_c", None) if latest is not None else None
        current_pct = self.curve.pct if self.curve is not None else None
        if current_pct is None and latest is not None and latest.pwm is not None:
            try:
                current_pct = self.hwmon.pwm_to_pct(latest.pwm)
            except (AttributeError, ValueError):
                pass
        self.push_screen(
            CurveEditorModal(
                sensor,
                points,
                curves=profile.curves,
                hysteresis_c=profile.hysteresis_c,
                emergency_temp=emergency_temp,
                min_spin_pct=profile.min_spin_pct,
                current_temp=current_temp,
                current_pct=current_pct,
            ),
            self._curve_edit_done,
        )

    def _curve_edit_done(self, result) -> None:
        previous_profile = getattr(self, "_curve_edit_previous_profile", None)
        self._curve_edit_previous_profile = None
        if result is None:
            return
        profile = self.curve_config.profile
        if not getattr(self, "_daemon_curve", False):
            previous_profile = None
        sensor, operation, raw_temp, raw_pct = result
        if operation == "reset":
            default = DEFAULT_PROFILES.get(self.curve_config.active)
            if default is None:
                self.notify("No default profile to restore", severity="error")
                return
            profile.curves = {
                name: [list(point) for point in curve]
                for name, curve in default.curves.items()
            }
        elif operation != "save":
            try:
                index = int(operation)
                temp = float(raw_temp)
                pct = float(raw_pct)
            except (ValueError, TypeError):
                self.notify("Invalid curve point", severity="error")
                return
            if sensor not in profile.curves or not 0 <= index < len(profile.curves[sensor]):
                self.notify("Curve sensor or point index is invalid", severity="error")
                return
            if not math.isfinite(temp) or not math.isfinite(pct) or not 0 <= pct <= 100:
                self.notify("Curve temperature/percentage is invalid", severity="error")
                return
            updated = [list(point) for point in profile.curves[sensor]]
            updated[index] = [temp, pct]
            if any(a[0] > b[0] for a, b in zip(updated, updated[1:])):
                self.notify("Curve temperatures must remain ascending", severity="error")
                return
            profile.curves[sensor] = updated
        if getattr(self, "_daemon_curve", False):
            self.run_worker(
                self._apply_daemon_curve_edit(
                    self.curve_config.active, profile, previous_profile
                ),
                group="daemon-curve",
                exclusive=True,
            )
            return
        self._select_profile(self.curve_config.active)
        if self._native_curve_active():
            self.run_worker(self._apply_native_curve, group="native-curve", exclusive=True)
        else:
            self.notify("Fan curve saved; press c to apply it", timeout=3)

    async def _apply_daemon_curve_edit(self, name: str, profile, previous_profile) -> None:
        result = await self._rpc_call(
            "set_curve",
            {"gpu": self._rpc_gpu(), "name": name, "profile": asdict(profile)},
        )
        if not result:
            self.curve_config.profiles[name] = previous_profile
            self.notify("Daemon curve edit failed; local profile restored", severity="error")
            return
        save_config(self.curve_config)
        self.query_one(Meters).set_profile(name)
        self.notify(f"Fan curve profile: {name}", timeout=2)
        self._poll_once()
        self._update_curve_preview()

    def action_reload_curve(self) -> None:
        config, error = load_config()
        if error:
            self.notify(f"Fan curve config not reloaded: {error}", severity="error", timeout=10)
            return
        self.curve_config = config
        self._select_profile(config.active)
        if self._native_curve_active():
            self.run_worker(self._apply_native_curve, group="native-curve", exclusive=True)

    async def _start_native_curve(self, password: str) -> bool:
        helper, result = await RootFanHelper.start_amd_curve(
            self.hwmon.fan_curve_path, self.hwmon.pwm1_enable_path, password
        )
        if helper is None:
            if "password" in (result.message or "").lower():
                self.sudo_password = None
            self.notify(f"Fan curve failed to start: {result.message}", severity="error", timeout=6)
            return False
        try:
            points = self._native_points()
        except (ValueError, KeyError) as exc:
            await helper.reset_curve()
            await helper.stop()
            self.notify(f"Native fan curve unavailable: {exc}", severity="error", timeout=6)
            return False
        if not await helper.write_curve(points):
            await helper.reset_curve()
            await helper.stop()
            self.notify("Native fan curve write failed", severity="error", timeout=6)
            return False
        self.fan_helper = helper
        self.curve = None
        self._last_pwm_written = None
        self.notify(f"Fan curve on ({self.curve_config.active})", timeout=2)
        return True

    async def _start_curve(self) -> bool:
        if self.fan_helper is not None:
            return True
        if getattr(self, "control_client", None) is not None:
            result = await self._rpc_call(
                "set_profile", {"gpu": self._rpc_gpu(), "name": self.curve_config.active}
            )
            if result:
                self._daemon_curve = True
                self.query_one(Meters).set_profile(self.curve_config.active)
                self.notify(f"Fan curve on ({self.curve_config.active})", timeout=2)
            return bool(result)
        fan_mode = getattr(self.hwmon, "capabilities", None)
        if fan_mode is not None and fan_mode.fan_mode == "none":
            self.notify("No fan control on this card (firmware/EC locked).", severity="warning")
            return False
        password = await self._ensure_password()
        if password is None:
            return False
        if fan_mode is not None and fan_mode.fan_mode == "od_curve":
            return await self._start_native_curve(password)
        if getattr(self.hwmon, "is_nvidia", False):
            helper, result = await RootFanHelper.start_nvidia(
                self.hwmon.card_index, password
            )
            if helper is not None:
                self.hwmon._pwm_enable = 1
        else:
            helper, result = await RootFanHelper.start(
                self.hwmon.pwm1_enable_path,
                self.hwmon.pwm1_path,
                password,
                power_cap_path=getattr(self.hwmon, "power_cap_path", None),
            )
        if helper is None:
            if "password" in (result.message or "").lower():
                self.sudo_password = None
            self.notify(f"Fan curve failed to start: {result.message}", severity="error", timeout=6)
            return False

        self.fan_helper = helper
        self.curve = FanCurveController(
            self.curve_config.profile,
            crit=self.hwmon.limits().temp_crit,
            emergency_margin_c=self.curve_config.emergency_margin_c,
            start_pct=self._current_pct(),
            primary_sensor=self._curve_primary_sensor(),
        )
        self._last_pwm_written = None
        self._curve_timer = self.set_interval(CURVE_INTERVAL_S, self._curve_tick)
        await self._curve_tick()
        self.notify(f"Fan curve on ({self.curve_config.active})", timeout=2)
        return True

    async def _stop_curve(
        self, message: str | None, severity: str = "information", preserve_native: bool = False
    ) -> None:
        if getattr(self, "_daemon_curve", False):
            result = await self._rpc_call("set_auto", {"gpu": self._rpc_gpu()})
            if result:
                self._daemon_curve = False
                if message:
                    self.notify(message, severity=severity, timeout=4 if severity == "information" else 8)
                self._poll_once()
            return
        helper = self.fan_helper
        if helper is not None and getattr(helper, "native_curve", False) and not preserve_native:
            if not await helper.reset_curve():
                self.notify("Could not reset the native fan curve", severity="error", timeout=6)
                return
        self.fan_helper = None
        self.curve = None
        if self._curve_timer is not None:
            self._curve_timer.stop()
            self._curve_timer = None
        if helper is not None:
            await helper.stop()
            if getattr(self.hwmon, "is_nvidia", False):
                self.hwmon._pwm_enable = 2
        if message:
            self.notify(message, severity=severity, timeout=4 if severity == "information" else 8)
        self._poll_once()

    async def _leave_curve(self) -> None:
        """Manual fan actions take over from the curve."""
        if self.fan_helper is not None or getattr(self, "_daemon_curve", False):
            await self._stop_curve(None)

    async def _curve_tick(self) -> None:
        helper, curve = self.fan_helper, self.curve
        if helper is None or curve is None or self._curve_busy:
            return
        self._curve_busy = True
        try:
            if not helper.alive:
                await self._stop_curve(
                    "Fan curve helper exited. The fan is on firmware auto.", "error"
                )
                return
            now = time.monotonic()
            latest = self.samples[-1] if self.samples else None
            # Reuse a fresh poll sample whenever possible. At slower probe
            # rates the curve still needs its own fresh reading.
            if latest is not None and now - latest.t < 0.75 * CURVE_INTERVAL_S and self.probe_interval_ms <= 1000:
                sample = latest
            else:
                try:
                    # Off the event loop: read_sample may run nvidia-smi.
                    sample = await asyncio.to_thread(self.hwmon.read_sample)
                except (OSError, RuntimeError):
                    sample = None
            if sample is not None and sample.pwm_enable != 1:
                await self._stop_curve(
                    "Fan mode was changed outside GPU Control Panel. Fan curve stopped.", "warning"
                )
                return

            readings = {
                "edge": sample.edge_c if sample else None,
                "junction": sample.junction_c if sample else None,
                "mem": sample.mem_c if sample else None,
            }
            snapshot = self._snapshot
            was_emergency = curve.emergency
            step_now = time.monotonic()
            pct = curve.step(
                step_now, readings,
                prefill_active=snapshot.ok and snapshot.state == "prefill",
                prefill_tokens=snapshot.prompt_processed,
            )
            if curve.emergency and not was_emergency:
                self._emergency_events.append((step_now, "emergency fan", "#ff4d5e"))
            pwm = self.hwmon.pct_to_pwm(pct)
            drifted = (
                sample is not None
                and sample.pwm is not None
                and abs(sample.pwm - pwm) > PWM_DRIFT_TOLERANCE
            )
            if pwm != self._last_pwm_written or drifted:
                if await helper.write_pwm(pwm):
                    self._last_pwm_written = pwm
        finally:
            self._curve_busy = False

    async def action_quit(self) -> None:
        if self.fan_helper is not None or getattr(self, "_daemon_curve", False):
            # Closing a native helper leaves the kernel-owned curve active;
            # PWM helpers still restore firmware auto through their EXIT trap.
            await self._stop_curve(None, preserve_native=True)
        if self._metrics_server is not None:
            from .prometheus import stop_metrics_server
            stop_metrics_server(self._metrics_server)
            self._metrics_server = None
        self.inference.save_log()
        close_history = getattr(self.history, "close", None)
        if close_history is not None:
            close_history()
        self.exit()

    def action_toggle_freeze(self) -> None:
        self._frozen = not self._frozen
        if not self._frozen:
            self._request_refresh(update_graph=True)
        self.notify("Frozen — sampling continues" if self._frozen else "Live", timeout=2)

    def action_help(self) -> None:
        self.push_screen(HelpModal())

    async def action_cycle_gpu(self) -> None:
        devices = self._gpu_devices
        if len(devices) < 2:
            return
        if self.fan_helper is not None:
            # A helper is bound to the old card; never leave it writing to
            # that card after the UI switches devices.
            await self._stop_curve("Fan curve stopped for GPU switch", "warning")
        current = self.hwmon
        index = next(
            (i for i, d in enumerate(devices) if d.backend is current), 0
        )
        device = devices[(index + 1) % len(devices)]
        self.hwmon = device.backend
        self.samples.clear()
        self._compact_rows.clear()
        self._emergency_events.clear()
        self.host_samples.clear()
        self.sub_title = device.name
        self._request_refresh(update_graph=True)
        self.notify(f"GPU: {device.name} ({device.pci_slot})", timeout=2)

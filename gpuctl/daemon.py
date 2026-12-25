"""Optional root daemon for passwordless, persistent GPU fan control.

The daemon is intentionally separate from the Textual process.  It reads the
same backends, owns a one-second curve loop, and writes hardware directly as
root (or as the group permitted by the supplied udev rules).  Clients use the
newline-delimited JSON protocol in :mod:`gpuctl.rpc`.
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import queue
import signal
import socketserver
import stat
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import config
from .backends import discover_all, select_default
from .fancurve import (
    FanCurveController,
    _validate_profile,
    load_config,
    native_curve_points,
    save_config,
)
from .history import MetricStore
from .host import HostSource
from .rpc import RPCError

MAX_REQUEST_BYTES = 1024 * 1024
SUBSCRIBER_QUEUE_MAXSIZE = 32


class ControlError(ValueError):
    """An RPC request or hardware operation was rejected."""


def _dict(value):
    return asdict(value) if value is not None else None


def _write(path: str, value: str | int) -> None:
    if not path:
        raise ControlError("hardware control path is unavailable")
    try:
        with open(path, "w") as stream:
            stream.write(str(value))
    except OSError as exc:
        raise ControlError(f"cannot write {path}: {exc}") from exc


class DirectHardware:
    """Root-side hardware operations; no sudo or askpass helper is involved."""

    @staticmethod
    def _primary_sensor(backend, profile) -> str:
        capabilities = getattr(backend, "capabilities", None)
        sensors = getattr(capabilities, "sensors", frozenset())
        if profile.primary_sensor in sensors and profile.primary_sensor in profile.curves:
            return profile.primary_sensor
        for sensor in ("edge", "junction", "mem"):
            if sensor in sensors and sensor in profile.curves:
                return sensor
        raise ControlError("no supported primary temperature sensor")

    def set_fan_pct(self, backend, pct: float) -> None:
        if not math.isfinite(pct) or not 0 <= pct <= 100:
            raise ControlError("fan percentage must be between 0 and 100")
        if getattr(backend, "is_nvidia", False):
            lib = getattr(backend, "_library", lambda: None)()
            if lib is None:
                raise ControlError("NVML is unavailable")
            handle = backend._handle
            count = backend._uint("nvmlDeviceGetNumFans", handle) or 1
            for fan in range(count):
                result = backend._invoke(
                    "nvmlDeviceSetFanSpeed_v2", handle, fan, round(pct)
                )
                if result != 0:
                    raise ControlError(f"NVML fan write failed (status {result})")
            backend._pwm_enable = 1
            return
        if getattr(backend, "capabilities", None).fan_mode == "od_curve":
            raise ControlError("native AMD curve owns the fan; use set_profile or set_auto")
        _write(backend.pwm1_enable_path, 1)
        _write(backend.pwm1_path, backend.pct_to_pwm(pct))
        backend._pwm_enable = 1

    def set_auto(self, backend) -> None:
        if getattr(backend, "is_nvidia", False):
            lib = getattr(backend, "_library", lambda: None)()
            if lib is None:
                raise ControlError("NVML is unavailable")
            handle = backend._handle
            count = backend._uint("nvmlDeviceGetNumFans", handle) or 1
            for fan in range(count):
                result = backend._invoke(
                    "nvmlDeviceSetDefaultFanSpeed_v2", handle, fan
                )
                if result != 0:
                    raise ControlError(f"NVML auto restore failed (status {result})")
            backend._pwm_enable = 2
            return
        if getattr(backend, "capabilities", None).fan_mode == "od_curve":
            try:
                _write(backend.fan_curve_path, "r")
            except ControlError:
                pass
        _write(backend.pwm1_enable_path, 2)
        backend._pwm_enable = 2

    def set_native_curve(self, backend, profile) -> None:
        if getattr(backend, "capabilities", None).fan_mode != "od_curve":
            raise ControlError("this GPU does not expose a native AMD fan curve")
        sensor = self._primary_sensor(backend, profile)
        limits = backend.limits()
        points = native_curve_points(profile, sensor, limits.pwm_min, limits.pwm_max)
        for index, temperature, pwm in points:
            _write(backend.fan_curve_path, f"{index} {temperature} {pwm}")
        _write(backend.fan_curve_path, "c")

    def set_power_cap(self, backend, watts: float | None) -> float:
        limits = backend.limits()
        target = limits.power_cap_default if watts is None else watts
        if target is None or not math.isfinite(target) or target <= 0:
            raise ControlError("no stock power cap is reported")
        if limits.power_cap_min is not None:
            target = max(target, limits.power_cap_min)
        if limits.power_cap_max is not None:
            target = min(target, limits.power_cap_max)
        microwatts = int(round(target * 1_000_000))
        if getattr(backend, "is_nvidia", False):
            result = backend._invoke(
                "nvmlDeviceSetPowerManagementLimit", backend._handle, microwatts // 1000
            )
            if result != 0:
                raise ControlError(f"NVML power-cap write failed (status {result})")
        else:
            if not getattr(backend, "capabilities", None).power_cap_write:
                raise ControlError("this GPU does not expose a writable power cap")
            _write(backend.power_cap_path, microwatts)
        limits.power_cap = target
        return target


class GpuDaemon:
    """Daemon state, RPC dispatch, telemetry loop, and cleanup."""

    def __init__(
        self,
        socket_path: str | Path | None = None,
        devices: list | None = None,
        curve_config=None,
        hardware: DirectHardware | None = None,
        store: MetricStore | None = None,
        persist: bool = True,
        config_path: str | Path | None = None,
    ) -> None:
        self.socket_path = Path(socket_path or config.SOCKET_FILE)
        self.devices = discover_all() if devices is None else list(devices)
        self.config_path = Path(config_path) if config_path is not None else None
        if curve_config is not None:
            self.config = curve_config
        elif self.config_path is None:
            self.config = load_config()[0]
        else:
            self.config = load_config(self.config_path)[0]
        self.hardware = hardware or DirectHardware()
        self.store = store if store is not None else (MetricStore() if persist else None)
        self.host = HostSource()
        self.modes: dict[str, str] = {}
        self.controllers: dict[str, FanCurveController] = {}
        self.subscribers: set[queue.Queue] = set()
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._telemetry_thread: threading.Thread | None = None
        self._server = None
        for device in self.devices:
            self._ensure_controller(device)

    @staticmethod
    def _key(device) -> str:
        return device.pci_slot or str(device.backend.card_index)

    def _save_config(self) -> None:
        if self.config_path is None:
            save_config(self.config)
        else:
            save_config(self.config, self.config_path)

    def _ensure_controller(self, device):
        key = self._key(device)
        if key in self.controllers:
            return self.controllers[key]
        backend = device.backend
        limits = backend.limits()
        profile = self.config.profile
        try:
            sensor = DirectHardware._primary_sensor(backend, profile) if profile.curves else None
        except ControlError:
            sensor = None
        try:
            sample = backend.read_sample()
            start = backend.pwm_to_pct(sample.pwm or 0)
        except Exception:
            start = 0.0
        controller = FanCurveController(
            profile,
            limits.temp_crit,
            self.config.emergency_margin_c,
            start,
            primary_sensor=sensor,
        )
        self.controllers[key] = controller
        self.modes.setdefault(key, "auto")
        return controller

    def _device(self, wanted=None):
        if not self.devices:
            raise ControlError("no supported GPU is available")
        if wanted is None:
            device = select_default(self.devices)
        else:
            device = select_default(self.devices, str(wanted))
        if device is None:
            raise ControlError(f"GPU {wanted!r} matches no discovered GPU")
        return device

    def _status(self, device, sample=None) -> dict:
        backend = device.backend
        key = self._key(device)
        if sample is None:
            try:
                sample = backend.read_sample()
            except Exception as exc:
                return {"gpu": device.name, "pci_slot": device.pci_slot, "error": str(exc)}
        limits = backend.limits()
        return {
            "gpu": device.name,
            "pci_slot": device.pci_slot,
            "card_index": backend.card_index,
            "profile": self.config.active,
            "mode": self.modes.get(key, "auto"),
            "sample": _dict(sample),
            "limits": _dict(limits),
            "host": _dict(self.host.read()),
        }

    def get_status(self, params: dict) -> dict:
        return self._status(self._device(params.get("gpu")))

    def _controller_for_profile(self, device, profile) -> FanCurveController:
        key = self._key(device)
        old = self.controllers.get(key)
        if old is None:
            try:
                sample = device.backend.read_sample()
                start = device.backend.pwm_to_pct(sample.pwm or 0)
            except Exception:
                start = 0.0
        else:
            start = old.pct
        sensor = DirectHardware._primary_sensor(device.backend, profile)
        return FanCurveController(
            profile,
            device.backend.limits().temp_crit,
            self.config.emergency_margin_c,
            start,
            primary_sensor=sensor,
        )

    def _apply_profile(self, device, profile, controller) -> None:
        if getattr(device.backend, "capabilities", None).fan_mode == "od_curve":
            self.hardware.set_native_curve(device.backend, profile)
        else:
            self.hardware.set_fan_pct(device.backend, controller.pct)

    def _commit_profile(self, device, name: str, profile) -> dict:
        """Apply hardware first, then commit config; restore on any failure."""
        key = self._key(device)
        old_active = self.config.active
        old_profile = self.config.profiles.get(name)
        old_controller = self.controllers.get(key)
        old_mode = self.modes.get(key, "auto")
        try:
            controller = self._controller_for_profile(device, profile)
            self._apply_profile(device, profile, controller)
            self.config.active = name
            self.config.profiles[name] = profile
            self.controllers[key] = controller
            self.modes[key] = (
                "native"
                if getattr(device.backend, "capabilities", None).fan_mode == "od_curve"
                else "curve"
            )
            self._save_config()
        except Exception as exc:
            self.config.active = old_active
            if old_profile is not None:
                self.config.profiles[name] = old_profile
            if old_controller is not None:
                self.controllers[key] = old_controller
            else:
                self.controllers.pop(key, None)
            self.modes[key] = old_mode
            try:
                self._save_config()
            except Exception:
                pass
            try:
                self.hardware.set_auto(device.backend)
            except Exception:
                pass
            if isinstance(exc, ControlError):
                raise
            raise ControlError(str(exc)) from exc
        return {"ok": True, "profile": name, "gpu": device.name}

    def set_profile(self, params: dict) -> dict:
        raw = params.get("profile")
        if isinstance(raw, dict):
            return self.set_curve(params)
        name = params.get("name") or raw
        if not isinstance(name, str) or name not in self.config.profiles:
            raise ControlError(f"unknown profile {name!r}")
        device = self._device(params.get("gpu"))
        with self._lock:
            return self._commit_profile(device, name, self.config.profiles[name])

    def set_curve(self, params: dict) -> dict:
        name = params.get("name") or self.config.active
        if name not in self.config.profiles:
            raise ControlError(f"unknown profile {name!r}")
        raw = params.get("profile")
        if raw is None:
            raw = asdict(self.config.profiles[name])
        if isinstance(raw, dict) and "curves" not in raw:
            current = asdict(self.config.profiles[name])
            current.update(raw)
            raw = current
        try:
            profile = _validate_profile(name, raw)
        except (TypeError, ValueError, KeyError) as exc:
            raise ControlError(str(exc)) from exc
        device = self._device(params.get("gpu"))
        with self._lock:
            return self._commit_profile(device, name, profile)

    def set_fan_pct(self, params: dict) -> dict:
        try:
            pct = float(params["pct"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ControlError("pct must be a number from 0 to 100") from exc
        device = self._device(params.get("gpu"))
        with self._lock:
            self.hardware.set_fan_pct(device.backend, pct)
            self.modes[self._key(device)] = "manual"
        return {"ok": True, "pct": pct, "gpu": device.name}

    def set_auto(self, params: dict) -> dict:
        device = self._device(params.get("gpu"))
        with self._lock:
            self.hardware.set_auto(device.backend)
            self.modes[self._key(device)] = "auto"
        return {"ok": True, "mode": "auto", "gpu": device.name}

    def set_power_cap(self, params: dict) -> dict:
        raw = params.get("watts", params.get("power_cap_w"))
        if raw == "default" or params.get("default"):
            watts = None
        else:
            try:
                watts = float(raw)
            except (TypeError, ValueError) as exc:
                raise ControlError("watts must be a positive number or 'default'") from exc
        device = self._device(params.get("gpu"))
        with self._lock:
            target = self.hardware.set_power_cap(device.backend, watts)
        return {"ok": True, "watts": target, "gpu": device.name}

    def dispatch(self, request: dict) -> dict:
        method = request.get("method")
        params = request.get("params") or {}
        if not isinstance(params, dict):
            raise ControlError("params must be an object")
        handlers = {
            "get_status": self.get_status,
            "set_profile": self.set_profile,
            "set_curve": self.set_curve,
            "set_fan_pct": self.set_fan_pct,
            "set_auto": self.set_auto,
            "set_power_cap": self.set_power_cap,
        }
        if method not in handlers:
            raise ControlError(f"unknown RPC method {method!r}")
        return handlers[method](params)

    def _readings(self, sample) -> dict[str, float | None]:
        return {"edge": sample.edge_c, "junction": sample.junction_c, "mem": sample.mem_c}

    def _publish(self, event: dict) -> None:
        with self._lock:
            subscribers = list(self.subscribers)
        for subscriber in subscribers:
            try:
                subscriber.put_nowait(event)
            except queue.Full:
                # A client that cannot consume events must not grow the
                # daemon's memory without bound.
                with self._lock:
                    self.subscribers.discard(subscriber)

    def _telemetry_loop(self) -> None:
        while not self._stop_event.is_set():
            events = []
            for device in self.devices:
                key = self._key(device)
                try:
                    sample = device.backend.read_sample()
                    refresh = getattr(device.backend, "refresh_link", None)
                    if refresh is not None:
                        refresh()
                except Exception:
                    continue
                if self.store is not None:
                    self.store.record_gpu(sample)
                mode = self.modes.get(key, "auto")
                if mode == "curve":
                    controller = self._ensure_controller(device)
                    try:
                        pct = controller.step(
                            time.monotonic(), self._readings(sample)
                        )
                        self.hardware.set_fan_pct(device.backend, pct)
                    except Exception:
                        # A transient driver error must not kill the daemon.
                        pass
                events.append({"gpu": device.name, "pci_slot": device.pci_slot, "sample": _dict(sample)})
            try:
                host = self.host.read()
                if self.store is not None:
                    self.store.record_host(host)
            except Exception:
                host = None
            event = {"gpu": None, "sample": None, "host": _dict(host), "events": events}
            self._publish(event)
            self._stop_event.wait(1.0)

    def start(self) -> None:
        if self._telemetry_thread is None:
            self._telemetry_thread = threading.Thread(
                target=self._telemetry_loop, name="gpuctl-telemetry", daemon=True
            )
            self._telemetry_thread.start()

    def _open_socket(self):
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            if not stat.S_ISSOCK(self.socket_path.stat().st_mode):
                raise ControlError(f"refusing to replace non-socket {self.socket_path}")
            self.socket_path.unlink()
        server = _ThreadingUnixServer(str(self.socket_path), _RPCHandler)
        server.gpuctl = self
        os.chmod(self.socket_path, 0o660)
        try:
            group = __import__("grp").getgrnam("gpuctl")
            os.chown(self.socket_path, -1, group.gr_gid)
        except (KeyError, OSError):
            pass
        return server

    def serve(self) -> None:
        self.start()
        self._server = self._open_socket()
        try:
            self._server.serve_forever()
        finally:
            self.stop()

    def stop(self) -> None:
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        server, self._server = self._server, None
        if server is not None:
            try:
                server.shutdown()
                server.server_close()
            except OSError:
                pass
        thread, self._telemetry_thread = self._telemetry_thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3)
        for device in self.devices:
            if self.modes.get(self._key(device), "auto") == "auto":
                continue
            try:
                self.hardware.set_auto(device.backend)
            except Exception:
                pass
        store, self.store = self.store, None
        close_store = getattr(store, "close", None)
        if close_store is not None:
            close_store()


class _ThreadingUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class _RPCHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        daemon: GpuDaemon = self.server.gpuctl
        while True:
            try:
                line = self.rfile.readline(MAX_REQUEST_BYTES + 1)
            except OSError:
                return
            if not line:
                return
            if len(line) > MAX_REQUEST_BYTES:
                self._send({"error": "request too large"})
                return
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ControlError("request must be an object")
                if request.get("method") == "subscribe_telemetry":
                    self._subscribe(daemon, request.get("params") or {})
                    return
                try:
                    result = daemon.dispatch(request)
                    self._send({"result": result})
                except Exception as exc:
                    self._send({"error": str(exc)})
            except (ValueError, TypeError, ControlError) as exc:
                self._send({"error": str(exc)})

    def _send(self, message: dict) -> None:
        try:
            self.wfile.write((json.dumps(message, separators=(",", ":"), allow_nan=False) + "\n").encode())
            self.wfile.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass

    def _subscribe(self, daemon: GpuDaemon, params: dict) -> None:
        subscriber: queue.Queue = queue.Queue(maxsize=SUBSCRIBER_QUEUE_MAXSIZE)
        with daemon._lock:
            daemon.subscribers.add(subscriber)
        try:
            # Send one immediate snapshot, then subsequent loop events.
            try:
                device = daemon._device(params.get("gpu"))
                initial = {"gpu": device.name, "sample": _dict(device.backend.read_sample()), "events": []}
                self._send({"event": "telemetry", "result": initial})
            except Exception:
                pass
            while not daemon._stop_event.is_set():
                try:
                    event = subscriber.get(timeout=0.5)
                except queue.Empty:
                    continue
                self._send({"event": "telemetry", "result": event})
        finally:
            with daemon._lock:
                daemon.subscribers.discard(subscriber)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="gpuctld", description="Persistent gpuctl control daemon")
    parser.add_argument("--socket", default=str(config.SOCKET_FILE))
    parser.add_argument("--config", default=os.environ.get("GPUCTL_CONFIG_FILE"))
    parser.add_argument("--no-history", action="store_true")
    args = parser.parse_args(argv)
    daemon = GpuDaemon(
        socket_path=args.socket, persist=not args.no_history, config_path=args.config
    )
    atexit.register(daemon.stop)

    def request_stop(*_args) -> None:
        # shutdown() must run outside the serve_forever thread.
        threading.Thread(target=daemon.stop, daemon=True).start()

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, request_stop)
    try:
        daemon.serve()
    except KeyboardInterrupt:
        daemon.stop()


if __name__ == "__main__":
    main()

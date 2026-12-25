"""Command-line entry points for the TUI, one-shot controls, and JSON stream."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

from . import config
from .backends import discover_all, select_default
from .backends.null import NullBackend
from .daemon import ControlError, DirectHardware
from .fancurve import load_config, save_config
from .host import HostSource
from .rpc import ControlClient, RPCError
from .udev import install_udev


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _devices(gpu: str | None):
    devices = discover_all()
    if not devices:
        if gpu is not None:
            raise ControlError(f"--gpu {gpu!r} matches no discovered GPU")
        return None, None
    device = select_default(devices, gpu)
    if device is None:
        raise ControlError(f"--gpu {gpu!r} matches no discovered GPU")
    return device, device.backend


def _status(gpu: str | None, as_json: bool) -> int:
    device, backend = _devices(gpu)
    if backend is None:
        backend = NullBackend()
        name, slot = "monitor-only", ""
    else:
        name, slot = device.name, device.pci_slot
    sample = backend.read_sample()
    host = HostSource().read()
    result = {
        "gpu": name,
        "pci_slot": slot,
        "sample": asdict(sample),
        "host": asdict(host),
        "limits": asdict(backend.limits()),
    }
    if as_json:
        print(json.dumps(_json_safe(result), separators=(",", ":")))
    else:
        print(f"GPU: {name} ({slot or 'no PCI slot'})")
        print(f"  edge={sample.edge_c} C  junction={sample.junction_c} C  power={sample.power_w} W")
        print(f"  fan={sample.pwm} PWM  VRAM={sample.vram_used}/{sample.vram_total} bytes")
    return 0


def _rpc(method: str, params: dict) -> dict:
    return ControlClient().call(method, params)


def _local_control(method: str, params: dict) -> dict:
    """Direct group-permitted writes; never prompt for a password.

    Continuous software curves require gpuctld.  Native AMD curves and
    one-shot fan/power writes can still be applied by an appropriately
    permissioned standalone invocation.
    """
    device, backend = _devices(params.get("gpu"))
    if backend is None:
        raise ControlError("no supported GPU is available")
    hardware = DirectHardware()
    if method == "set_fan_pct":
        hardware.set_fan_pct(backend, float(params["pct"]))
        return {"ok": True, "pct": float(params["pct"])}
    if method == "set_auto":
        hardware.set_auto(backend)
        return {"ok": True, "mode": "auto"}
    if method == "set_power_cap":
        raw = params.get("watts")
        watts = None if raw == "default" or params.get("default") else float(raw)
        return {"ok": True, "watts": hardware.set_power_cap(backend, watts)}
    if method == "set_profile":
        name = params["name"]
        curve_config, error = load_config()
        if error:
            raise ControlError(error)
        if name not in curve_config.profiles:
            raise ControlError(f"unknown profile {name!r}")
        if backend.capabilities.fan_mode != "od_curve":
            raise ControlError(
                "continuous software fan curves require gpuctld; profile not changed"
            )
        previous_name = curve_config.active
        previous_profile = curve_config.profile
        applied = False
        try:
            hardware.set_native_curve(backend, curve_config.profiles[name])
            applied = True
            curve_config.active = name
            save_config(curve_config)
        except (ControlError, OSError, ValueError) as exc:
            curve_config.active = previous_name
            if applied:
                try:
                    hardware.set_native_curve(backend, previous_profile)
                except (ControlError, OSError, ValueError) as rollback_exc:
                    raise ControlError(f"{exc}; native curve rollback failed: {rollback_exc}") from exc
            raise
        return {"ok": True, "profile": name, "mode": "native"}
    raise ControlError(f"unsupported local control {method!r}")


def _control(method: str, params: dict) -> int:
    try:
        if Path(config.SOCKET_FILE).exists():
            result = _rpc(method, params)
        else:
            result = _local_control(method, params)
    except (RPCError, ControlError, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(_json_safe(result), separators=(",", ":")))
    return 0


def _stream(gpu: str | None, once: bool, interval: float, metrics_port: int | None, provider_name: str, provider_url: str | None) -> int:
    from .inference import create_provider
    from .prometheus import PrometheusExporter, start_metrics_server, stop_metrics_server

    device, backend = _devices(gpu)
    if backend is None:
        backend = NullBackend()
        name, slot = "monitor-only", ""
    else:
        name, slot = device.name, device.pci_slot
    host_source = HostSource()
    provider = create_provider(provider_name, provider_url)
    exporter = PrometheusExporter()
    server = None
    if metrics_port is not None:
        server, _ = start_metrics_server(metrics_port, exporter)
    try:
        while True:
            sample = backend.read_sample()
            host = host_source.read()
            snapshot = provider.poll()
            exporter.update_gpu(sample, name, slot)
            exporter.update_host(host)
            exporter.update_inference(snapshot)
            payload = _json_safe({
                "t": time.time(),
                "gpu": name,
                "pci_slot": slot,
                "sample": asdict(sample),
                "host": asdict(host),
                "inference": asdict(snapshot),
            })
            print(json.dumps(payload, separators=(",", ":")), flush=True)
            if once:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            stop_metrics_server(server)
        save_log = getattr(provider, "save_log", None)
        if save_log is not None:
            save_log()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpuctl", description="GPU Control Panel")
    parser.add_argument("--gpu", help="GPU index or PCI-slot substring")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--json", action="store_true", help="NDJSON telemetry stream")
    parser.add_argument("--once", action="store_true", help="emit one JSON sample and exit")
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--metrics-port", type=int)
    parser.add_argument("--inference-provider", default=os.environ.get("GPUCTL_INFERENCE_PROVIDER", "auto"))
    parser.add_argument("--inference-url")
    sub = parser.add_subparsers(dest="command")
    status = sub.add_parser("status", help="print one hardware/host snapshot")
    status.add_argument("--json", action="store_true")
    status.add_argument("--gpu")
    profile = sub.add_parser("profile", help="select a fan profile")
    profile.add_argument("name")
    profile.add_argument("--gpu")
    fan = sub.add_parser("fan", help="set firmware auto or a fan percentage")
    fan.add_argument("value", help="auto or 0-100")
    fan.add_argument("--gpu")
    cap = sub.add_parser("power-cap", help="set a hardware-bounded power cap")
    cap.add_argument("watts", help="watts or default")
    cap.add_argument("--gpu")
    udev = sub.add_parser("install-udev", help="write an example udev rules file")
    udev.add_argument("--output", default="/etc/udev/rules.d/99-gpuctl.rules")
    udev.add_argument("--group", default="gpuctl")
    udev.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            raise SystemExit(_status(args.gpu, args.json))
        if args.command == "profile":
            raise SystemExit(_control("set_profile", {"name": args.name, "gpu": args.gpu}))
        if args.command == "fan":
            if args.value == "auto":
                params = {"gpu": args.gpu}
                method = "set_auto"
            else:
                value = float(args.value)
                if not math.isfinite(value) or not 0 <= value <= 100:
                    raise ValueError("fan percentage must be between 0 and 100")
                params = {"gpu": args.gpu, "pct": value}
                method = "set_fan_pct"
            raise SystemExit(_control(method, params))
        if args.command == "power-cap":
            if args.watts == "default":
                params = {"gpu": args.gpu, "default": True}
            else:
                value = float(args.watts)
                if not math.isfinite(value) or value <= 0:
                    raise ValueError("power cap must be positive")
                params = {"gpu": args.gpu, "watts": value}
            raise SystemExit(_control("set_power_cap", params))
        if args.command == "install-udev":
            if args.dry_run:
                from .udev import rules_text
                print(rules_text(args.group), end="")
            else:
                path = install_udev(args.output, args.group)
                print(path)
            return
        if args.json:
            if args.interval <= 0:
                raise ValueError("interval must be positive")
            raise SystemExit(_stream(args.gpu, args.once, args.interval, args.metrics_port, args.inference_provider, args.inference_url))
        from .app import main as app_main
        app_main(
            debug=args.debug,
            gpu=args.gpu,
            metrics_port=args.metrics_port,
            inference_provider=args.inference_provider,
            inference_url=args.inference_url,
        )
    except (ControlError, RPCError, OSError, ValueError) as exc:
        parser.exit(2, f"gpuctl: {exc}\n")


if __name__ == "__main__":
    main()

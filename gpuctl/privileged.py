"""Privileged sysfs writes, authenticated via an in-TUI sudo password prompt.

We never shell out to `sudo` and let it prompt on the raw terminal -- that
scribbles over the Textual screen. Instead the app collects the password
through a masked modal Input, and every privileged write feeds it to sudo
via `-A` (askpass), not by piping it over stdin with `-S`.

`-S` was tried first and dropped: on this system it intermittently fails
with `pam_unix(sudo:auth): auth could not identify password` / `conversation
failed` even for a correct password -- a known-fragile interaction between
sudo's stdin-conversation reader and the PAM stack (e.g. under `use_pty`).
`-A` sidesteps that entirely: sudo execs the askpass program and reads the
password from *its* stdout, never touching the piped-stdin conversation
path. The askpass "program" here is a tiny throwaway shell script that
prints the password, written to the per-user tmpfs runtime dir (mode 0600,
owner-only) for just the duration of the subprocess call and unlinked
immediately after.

`sudo_write` runs a single `sudo -A ... tee <path>` process rather than
authenticating and writing in two separate sudo invocations. An earlier
version split them (a leftover from the `-S` design, where the password and
the value both needed stdin and so had to be kept apart) -- but with `-A`
the password never touches this process's stdin at all, so nothing was
gained by splitting, and splitting was actively broken: the on-disk sudo
timestamp/ticket written by the first process wasn't reliably visible to
the second under Textual (no shared controlling tty), so the follow-up
`sudo -n` call kept failing with "a password is required" right after a
successful, correct-password authentication step. One process, one ticket,
no cross-process handoff needed.

The password is kept only in the local variable for one authenticated
operation or helper connection.  It is never cached on the App instance or
written to a persistent disk location.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import tempfile
from dataclasses import dataclass


class SudoError(RuntimeError):
    """Raised when a privileged write fails (wrong password, or other error)."""


@dataclass
class SudoWriteResult:
    ok: bool
    message: str = ""


def _runtime_dir() -> str:
    return os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()


def _make_askpass_script(password: str) -> str:
    """Write a one-shot askpass helper that prints `password`, return its path.

    On a wrong password, `sudo` doesn't just fail once -- it re-invokes the
    askpass program up to its internal `passwd_tries` (default 3), each one
    a real PAM authentication attempt. This system's pam_faillock locks the
    account after 3 consecutive failures, so without a guard a single typo
    could burn all 3 strikes in one call and lock the account for 10 minutes.
    A marker file makes the script answer only sudo's *first* call and exit
    nonzero (which sudo treats as "no password available", giving up
    immediately) on any retry, so one typo costs at most one strike.
    """
    fd, path = tempfile.mkstemp(prefix="gpuctl-askpass-", dir=_runtime_dir())
    marker = f"{path}.used"
    try:
        script = (
            "#!/bin/sh\n"
            f"[ -e {shlex.quote(marker)} ] && exit 1\n"
            f": > {shlex.quote(marker)}\n"
            f"printf '%s\\n' {shlex.quote(password)}\n"
        )
        os.write(fd, script.encode())
    finally:
        os.close(fd)
    os.chmod(path, 0o700)
    return path


def _classify_sudo_error(stderr: bytes) -> str:
    err = stderr.decode(errors="replace").strip()
    lowered = err.lower()
    # "no password was provided" / "a password is required" both show up
    # when our askpass script refuses a retry (see _make_askpass_script)
    # after the real, first attempt already failed -- same meaning to the
    # user as "Incorrect password."
    if (
        "incorrect password" in lowered
        or "sorry, try again" in lowered
        or "no password was provided" in lowered
        or "a password is required" in lowered
    ):
        return "Incorrect password."
    return err or "Authentication failed."


async def verify_password(password: str) -> SudoWriteResult:
    """Check that `password` is a valid sudo password for the current user.

    `-k` drops any cached ticket first so this is a real check of the
    password rather than a reuse of an existing one. No command is run.
    """
    askpass = _make_askpass_script(password)
    try:
        proc = await asyncio.create_subprocess_exec(
            "sudo", "-A", "-k", "-v",
            env={**os.environ, "SUDO_ASKPASS": askpass},
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=15)
    except FileNotFoundError:
        return SudoWriteResult(False, "sudo not found on this system.")
    except asyncio.TimeoutError:
        return SudoWriteResult(False, "Authentication timed out.")
    finally:
        for f in (askpass, f"{askpass}.used"):
            try:
                os.unlink(f)
            except OSError:
                pass

    if proc.returncode == 0:
        return SudoWriteResult(True)
    return SudoWriteResult(False, _classify_sudo_error(stderr))


async def sudo_write(path: str, value: str, password: str) -> SudoWriteResult:
    """Write `value` to `path` as root in a single authenticated sudo call."""
    askpass = _make_askpass_script(password)
    try:
        proc = await asyncio.create_subprocess_exec(
            "sudo", "-A", "-k", "tee", path,
            env={**os.environ, "SUDO_ASKPASS": askpass},
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(
            proc.communicate(input=f"{value}\n".encode()), timeout=15
        )
    except FileNotFoundError:
        return SudoWriteResult(False, "sudo not found on this system.")
    except asyncio.TimeoutError:
        return SudoWriteResult(False, "Write timed out.")
    finally:
        for f in (askpass, f"{askpass}.used"):
            try:
                os.unlink(f)
            except OSError:
                pass

    if proc.returncode == 0:
        return SudoWriteResult(True)
    return SudoWriteResult(False, _classify_sudo_error(stderr))


# Root side of the fan-curve loop. One `sudo` (one PAM auth) starts it, and
# the app then feeds it one pwm value (0-255) per line on stdin. Anything
# that is not a plain number in range is dropped, so the pipe cannot be used
# to write anything else. When stdin closes (quit, crash, SIGKILL of the
# app: the kernel closes the pipe in every case) the EXIT trap puts the fan
# back on firmware auto, so the GPU is never left on a stale manual speed.
_FAN_HELPER_SCRIPT = r"""
en="$1"; pwm="$2"; cap="${3:-}"
trap 'echo 2 > "$en"' EXIT
trap 'exit 0' HUP INT TERM
echo 1 > "$en" || exit 1
echo ready
while IFS= read -r line; do
    case "$line" in
        auto)
            echo 2 > "$en" 2>/dev/null
            ;;
        manual)
            echo 1 > "$en" 2>/dev/null
            ;;
        pwm\ *)
            v="${line#pwm }"
            case "$v" in ''|*[!0-9]*) continue ;; esac
            [ "$v" -le 255 ] || continue
            # Nobody drains stderr after startup, so keep it quiet here: a
            # pipe that fills up would block the loop.
            echo "$v" > "$pwm" 2>/dev/null
            ;;
        power_cap\ *)
            v="${line#power_cap }"
            [ -n "$cap" ] || continue
            case "$v" in ''|*[!0-9]*) continue ;; esac
            echo "$v" > "$cap" 2>/dev/null
            ;;
    esac
done
"""


# RDNA3/RDNA4 native fan curve.  Points are sent as validated integer triples;
# the kernel owns the curve after commit.  EOF deliberately leaves that curve
# in place so a TUI exit does not change thermal behavior.  Explicit reset
# restores the default curve and firmware auto.
_AMD_CURVE_HELPER_SCRIPT = r"""
curve="$1"; enable="$2"
echo ready
while IFS= read -r line; do
    case "$line" in
        point\ *)
            rest="${line#point }"
            set -- $rest
            [ "$#" -eq 3 ] || continue
            case "$1$2$3" in ''|*[!0-9]*) continue ;; esac
            echo "$1 $2 $3" > "$curve" 2>/dev/null || exit 1
            ;;
        commit)
            echo c > "$curve" 2>/dev/null || exit 1
            ;;
        reset)
            echo r > "$curve" 2>/dev/null
            echo 2 > "$enable" 2>/dev/null
            ;;
        auto)
            echo 2 > "$enable" 2>/dev/null
            ;;
    esac
done
# No EXIT trap: native curves survive TUI exit by design.
"""


# Root side of the NVIDIA NVML fan-curve loop (no X11 / nvidia-settings needed).
# Uses libnvidia-ml.so.1 via ctypes: reads 0-255 PWM values on stdin, sets fan
# speed % via nvmlDeviceSetFanSpeed_v2, and restores firmware auto via
# nvmlDeviceSetDefaultFanSpeed_v2 on EOF/signal/exit.
_NVIDIA_FAN_HELPER_PY = r"""
import ctypes, signal, sys

idx = int(sys.argv[1])
nvml = ctypes.CDLL("libnvidia-ml.so.1")
if nvml.nvmlInit_v2() != 0:
    sys.stderr.write("nvmlInit_v2 failed\n")
    sys.exit(1)

handle = ctypes.c_void_p()
if nvml.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(handle)) != 0:
    nvml.nvmlShutdown()
    sys.stderr.write("nvmlDeviceGetHandleByIndex_v2 failed\n")
    sys.exit(1)

nfans = ctypes.c_uint(1)
try:
    if nvml.nvmlDeviceGetNumFans(handle, ctypes.byref(nfans)) != 0 or nfans.value < 1:
        nfans.value = 1
except AttributeError:
    nfans.value = 1

def restore_auto():
    for i in range(nfans.value):
        try:
            nvml.nvmlDeviceSetDefaultFanSpeed_v2(handle, i)
        except Exception:
            pass

def set_pct(pct):
    rc = 0
    for i in range(nfans.value):
        rc |= nvml.nvmlDeviceSetFanSpeed_v2(handle, i, int(pct))
    return rc

def _stop(*_a):
    sys.exit(0)

for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, _stop)

try:
    if len(sys.argv) >= 3:
        cmd = sys.argv[2]
        if cmd == "auto":
            restore_auto()
        elif cmd == "pct":
            pct = max(0, min(100, int(sys.argv[3])))
            rc = set_pct(pct)
            if rc != 0:
                sys.stderr.write(f"nvmlDeviceSetFanSpeed_v2 failed (rc={rc})\n")
                sys.exit(1)
        elif cmd == "power_cap":
            microwatts = int(sys.argv[3])
            if microwatts < 0:
                sys.exit(2)
            rc = nvml.nvmlDeviceSetPowerManagementLimit(handle, microwatts // 1000)
            if rc != 0:
                sys.stderr.write(f"nvmlDeviceSetPowerManagementLimit failed (rc={rc})\n")
                sys.exit(1)
        sys.exit(0)

    sys.stdout.write("ready\n")
    sys.stdout.flush()
    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        command = parts[0]
        if command == "auto":
            restore_auto()
        elif command == "manual":
            # NVML manual mode is entered by setting a fan speed; keep the
            # current speed until the next pwm command.
            continue
        elif command == "pwm" and len(parts) == 2:
            try:
                v = int(parts[1])
            except ValueError:
                continue
            if 0 <= v <= 255:
                set_pct(round(v * 100 / 255))
        elif command == "power_cap" and len(parts) == 2:
            try:
                microwatts = int(parts[1])
            except ValueError:
                continue
            if microwatts < 0:
                continue
            try:
                nvml.nvmlDeviceSetPowerManagementLimit(handle, microwatts // 1000)
            except (AttributeError, OSError):
                pass
finally:
    if len(sys.argv) < 3:
        restore_auto()
    nvml.nvmlShutdown()
"""


async def sudo_nvidia_fan(
    gpu_index: int, action: str, password: str, pct: int | None = None,
    microwatts: int | None = None,
) -> SudoWriteResult:
    """One-shot NVIDIA NVML fan or power-cap command as root."""
    if microwatts is not None and microwatts < 0:
        return SudoWriteResult(False, "Power cap must be non-negative.")
    askpass = _make_askpass_script(password)
    cmd = ["sudo", "-A", "-k", "python3", "-c", _NVIDIA_FAN_HELPER_PY, str(gpu_index), action]
    if pct is not None:
        cmd.append(str(max(0, min(100, round(pct)))))
    if microwatts is not None:
        cmd.append(str(microwatts))
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            env={**os.environ, "SUDO_ASKPASS": askpass},
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=15)
    except FileNotFoundError:
        return SudoWriteResult(False, "sudo or python3 not found on this system.")
    except asyncio.TimeoutError:
        return SudoWriteResult(False, "NVIDIA fan command timed out.")
    finally:
        for f in (askpass, f"{askpass}.used"):
            try:
                os.unlink(f)
            except OSError:
                pass

    if proc.returncode == 0:
        return SudoWriteResult(True)
    return SudoWriteResult(False, _classify_sudo_error(stderr))


class RootFanHelper:
    """Long-lived root process for software PWM or native AMD curves."""

    def __init__(self, proc: asyncio.subprocess.Process, native_curve: bool = False) -> None:
        self._proc = proc
        self.native_curve = native_curve

    @property
    def alive(self) -> bool:
        return self._proc.returncode is None

    @classmethod
    async def start(
        cls, enable_path: str, pwm_path: str, password: str,
        power_cap_path: str | None = None,
    ) -> tuple["RootFanHelper | None", SudoWriteResult]:
        """Authenticate once, switch the fan to manual, return the helper."""
        askpass = _make_askpass_script(password)
        try:
            proc = await asyncio.create_subprocess_exec(
                "sudo", "-A", "-k", "sh", "-c", _FAN_HELPER_SCRIPT,
                "gpuctl-fan", enable_path, pwm_path, power_cap_path or "",
                env={**os.environ, "SUDO_ASKPASS": askpass},
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=15)
        except FileNotFoundError:
            return None, SudoWriteResult(False, "sudo not found on this system.")
        except asyncio.TimeoutError:
            proc.stdin.close()
            return None, SudoWriteResult(False, "Authentication timed out.")
        finally:
            for f in (askpass, f"{askpass}.used"):
                try:
                    os.unlink(f)
                except OSError:
                    pass

        if line.strip() == b"ready":
            return cls(proc), SudoWriteResult(True)
        _, stderr = await proc.communicate()
        return None, SudoWriteResult(False, _classify_sudo_error(stderr))

    @classmethod
    async def start_amd_curve(
        cls, curve_path: str, enable_path: str, password: str
    ) -> tuple["RootFanHelper | None", SudoWriteResult]:
        """Start the kernel-owned AMD fan-curve helper."""
        askpass = _make_askpass_script(password)
        try:
            proc = await asyncio.create_subprocess_exec(
                "sudo", "-A", "-k", "sh", "-c", _AMD_CURVE_HELPER_SCRIPT,
                "gpuctl-amd-curve", curve_path, enable_path,
                env={**os.environ, "SUDO_ASKPASS": askpass},
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=15)
        except FileNotFoundError:
            return None, SudoWriteResult(False, "sudo not found on this system.")
        except asyncio.TimeoutError:
            proc.stdin.close()
            return None, SudoWriteResult(False, "Authentication timed out.")
        finally:
            for f in (askpass, f"{askpass}.used"):
                try:
                    os.unlink(f)
                except OSError:
                    pass

        if line.strip() == b"ready":
            return cls(proc, native_curve=True), SudoWriteResult(True)
        _, stderr = await proc.communicate()
        return None, SudoWriteResult(False, _classify_sudo_error(stderr))

    @classmethod
    async def start_nvidia(
        cls, gpu_index: int, password: str
    ) -> tuple["RootFanHelper | None", SudoWriteResult]:
        """Authenticate once and start the NVIDIA NVML fan-curve helper."""
        askpass = _make_askpass_script(password)
        try:
            proc = await asyncio.create_subprocess_exec(
                "sudo", "-A", "-k", "python3", "-c", _NVIDIA_FAN_HELPER_PY,
                str(gpu_index),
                env={**os.environ, "SUDO_ASKPASS": askpass},
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=15)
        except FileNotFoundError:
            return None, SudoWriteResult(False, "sudo or python3 not found on this system.")
        except asyncio.TimeoutError:
            proc.stdin.close()
            return None, SudoWriteResult(False, "Authentication timed out.")
        finally:
            for f in (askpass, f"{askpass}.used"):
                try:
                    os.unlink(f)
                except OSError:
                    pass

        if line.strip() == b"ready":
            return cls(proc), SudoWriteResult(True)
        _, stderr = await proc.communicate()
        return None, SudoWriteResult(False, _classify_sudo_error(stderr))

    async def _command(self, command: str) -> bool:
        if not self.alive:
            return False
        try:
            self._proc.stdin.write(f"{command}\n".encode())
            await self._proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            return False
        return True

    async def write_pwm(self, value: int) -> bool:
        if not 0 <= value <= 255:
            return False
        return await self._command(f"pwm {value}")

    async def set_auto(self) -> bool:
        return await self._command("auto")

    async def set_manual(self) -> bool:
        return await self._command("manual")

    async def set_power_cap(self, microwatts: int) -> bool:
        if microwatts < 0:
            return False
        return await self._command(f"power_cap {microwatts}")

    async def write_curve(self, points: list[tuple[int, int, int]]) -> bool:
        """Write AMD ``index temperature pwm`` points and commit them."""
        if not points:
            return False
        for index, temperature, pwm in points:
            if index < 0 or temperature < 0 or not 0 <= pwm <= 255:
                return False
        for index, temperature, pwm in points:
            if not await self._command(f"point {index} {temperature} {pwm}"):
                return False
        return await self._command("commit")

    async def reset_curve(self) -> bool:
        if not self.native_curve:
            return False
        return await self._command("reset")

    async def stop(self) -> None:
        """Close the pipe; PWM helpers restore auto, native curves persist."""
        if self._proc.stdin and not self._proc.stdin.is_closing():
            self._proc.stdin.close()
        try:
            await asyncio.wait_for(self._proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            pass

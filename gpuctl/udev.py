"""Generation of an opt-in AMD hwmon/overdrive udev rule file."""

from __future__ import annotations

from pathlib import Path
import re


_GROUP_NAME = re.compile(r"[A-Za-z0-9_.-]+")


def rules_text(group: str = "gpuctl") -> str:
    # Group names are interpolated into both udev rules and command arguments.
    # Keep them to the conservative set accepted by common group databases.
    if not group or _GROUP_NAME.fullmatch(group) is None:
        raise ValueError("invalid udev group name")
    return f"""# gpuctl: allow the gpuctl group to read telemetry and write fan controls.
# Install as root, then reload udev; review the rules before applying them.
ACTION=="add|change", SUBSYSTEM=="hwmon", KERNEL=="hwmon*", ATTR{{name}}=="amdgpu", DRIVERS=="amdgpu", RUN+="/bin/chgrp -R {group} /sys/class/hwmon/%k/", RUN+="/bin/chmod -R g+rX /sys/class/hwmon/%k/", RUN+="/bin/chmod g+w /sys/class/hwmon/%k/pwm1 /sys/class/hwmon/%k/pwm1_enable /sys/class/hwmon/%k/power1_cap"
ACTION=="add|change", SUBSYSTEM=="drm", KERNEL=="card*", DRIVERS=="amdgpu", GROUP="{group}", MODE="0660", RUN+="/bin/chgrp -R {group} /sys/class/drm/%k/device/gpu_od", RUN+="/bin/chmod -R g+rwX /sys/class/drm/%k/device/gpu_od"
"""


def install_udev(output: str | Path, group: str = "gpuctl") -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rules_text(group))
    return path

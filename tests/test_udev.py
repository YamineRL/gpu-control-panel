from __future__ import annotations

import pytest

from gpuctl.udev import rules_text


def test_rules_match_amdgpu_hwmon_and_fix_sysfs_ownership() -> None:
    text = rules_text("gpuctl")

    assert 'SUBSYSTEM=="hwmon", KERNEL=="hwmon*", ATTR{name}=="amdgpu", DRIVERS=="amdgpu"' in text
    assert "/bin/chgrp -R gpuctl /sys/class/hwmon/%k" in text
    assert "/bin/chmod -R g+rX /sys/class/hwmon/%k" in text
    assert "/bin/chmod g+w /sys/class/hwmon/%k/pwm1 /sys/class/hwmon/%k/pwm1_enable /sys/class/hwmon/%k/power1_cap" in text
    assert 'SUBSYSTEM=="drm", KERNEL=="card*", DRIVERS=="amdgpu"' in text
    assert "/bin/chgrp -R gpuctl /sys/class/drm/%k/device/gpu_od" in text
    assert "/bin/chmod -R g+rwX /sys/class/drm/%k/device/gpu_od" in text


@pytest.mark.parametrize(
    "group",
    ["", "gpuctl group", "gpuctl;id", "gpuctl'", 'gpuctl"', "gpuctl$", "gpuctl\nid"],
)
def test_invalid_group_names_are_rejected(group: str) -> None:
    with pytest.raises(ValueError, match="invalid udev group name"):
        rules_text(group)

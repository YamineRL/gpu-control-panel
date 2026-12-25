"""Power integration for inference request energy metrics."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence


def integrate_power(
    points: Sequence[tuple[float, float]], start: float, end: float
) -> float | None:
    """Integrate ``(wall_time, power_w)`` points over a decode window.

    Values at the window boundaries are linearly interpolated. A boundary up
    to two seconds outside the sampled range uses the nearest sample, which
    covers the normal polling gap without inventing a long extrapolation.
    ``None`` means that the window cannot be measured from the supplied data.
    """
    if end <= start:
        return None
    ordered = sorted((float(t), float(power)) for t, power in points)
    if not ordered:
        return None
    times = [t for t, _ in ordered]

    def at(time: float) -> float | None:
        index = bisect_right(times, time)
        if index == 0:
            nearest = ordered[0]
            return nearest[1] if time >= nearest[0] - 2.0 else None
        if index == len(ordered):
            nearest = ordered[-1]
            return nearest[1] if time <= nearest[0] + 2.0 else None
        t0, p0 = ordered[index - 1]
        t1, p1 = ordered[index]
        if t1 == t0:
            return p1
        fraction = (time - t0) / (t1 - t0)
        return p0 + fraction * (p1 - p0)

    left = at(start)
    right = at(end)
    if left is None or right is None:
        return None
    timeline = [(start, left)]
    timeline.extend((t, power) for t, power in ordered if start < t < end)
    timeline.append((end, right))
    energy = 0.0
    for (t0, p0), (t1, p1) in zip(timeline, timeline[1:]):
        energy += (p0 + p1) * 0.5 * (t1 - t0)
    return energy

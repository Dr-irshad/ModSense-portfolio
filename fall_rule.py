"""Audited fall decision used by ModSense.

Inputs are normalized image coordinates from a COCO-17 pose. Image y grows
downward and is already divided by the frame height. Joints 11 and 12 are
the hip midpoint. Joints 5 and 6 are the shoulder line. Velocities are
d(y)/dt in those units, so a descent is positive.

This file does not load a network. The demo board in server_vlan.py still
emits synthetic alerts so the confirm-and-log path can be watched without
weights. The care decision is this rule, because it states the joints, the
velocities, and the time window.
"""

from __future__ import annotations

from dataclasses import dataclass


HIP_DESCENT = 0.90
SHOULDER_DESCENT = 0.45
DESCENT_MEMORY_S = 2.0
HIP_FLOOR = 0.72
SHOULDER_FLOOR = 0.60
STILL_SPEED = 0.08
PROLONGED_S = 60.0


@dataclass
class FallUpdate:
    state: str
    descent_remembered: bool
    on_floor: bool


class FallRule:
    """Remember a descent, then require a still floor posture."""

    def __init__(self) -> None:
        self._descent_until = -1.0
        self._still_since: float | None = None
        self.state = "clear"

    def update(
        self,
        t: float,
        hip_y: float,
        shoulder_y: float,
        hip_vy: float,
        shoulder_vy: float,
    ) -> FallUpdate:
        if hip_vy >= HIP_DESCENT and shoulder_vy >= SHOULDER_DESCENT:
            self._descent_until = t + DESCENT_MEMORY_S

        descent = t <= self._descent_until
        on_floor = hip_y >= HIP_FLOOR and shoulder_y >= SHOULDER_FLOOR
        still = abs(hip_vy) <= STILL_SPEED and abs(shoulder_vy) <= STILL_SPEED

        if not on_floor:
            self._still_since = None
            self.state = "clear"
        elif still and (descent or self.state in {"fall", "prolonged"}):
            if self._still_since is None:
                self._still_since = t
            held = t - self._still_since
            self.state = "prolonged" if held >= PROLONGED_S else "fall"
        elif on_floor and self.state in {"fall", "prolonged"}:
            self._still_since = None
            self.state = "fall"
        else:
            self._still_since = None
            self.state = "clear"

        return FallUpdate(self.state, descent, on_floor)


def _demo() -> None:
    """One schematic descent. Not a recorded person."""
    rule = FallRule()
    # t, hip_y, shoulder_y, hip_vy, shoulder_vy
    samples = [
        (0.0, 0.45, 0.28, 0.05, 0.02),
        (0.4, 0.62, 0.40, 1.10, 0.60),
        (1.2, 0.80, 0.66, 0.04, 0.03),
        (61.2, 0.80, 0.66, 0.02, 0.01),
        (62.0, 0.50, 0.32, 0.10, 0.05),
    ]
    for sample in samples:
        result = rule.update(*sample)
        print(
            f"t={sample[0]:5.1f}s  state={result.state:10}  "
            f"descent={result.descent_remembered}  floor={result.on_floor}"
        )


if __name__ == "__main__":
    _demo()

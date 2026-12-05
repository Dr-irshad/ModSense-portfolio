"""Kinematic fall rule for one resident pose track.

Inputs are normalized image coordinates from a COCO-17 pose. The origin is
the top-left corner, x increases to the right, and y increases downward.
``hip_y`` and ``shoulder_y`` are already divided by the frame height.
Joints 11 and 12 form the hip midpoint. Joints 5 and 6 form the shoulder
line. Velocities are d(y)/dt in those normalized units, so a descent is
positive.

The stored label is ``clear``, ``fall``, or ``prolonged``. A descent is not
a fourth stored label: it is a memory bit that stays true for
``DESCENT_MEMORY_S`` seconds after both velocities cross their thresholds.
The four phases exercised by ``--verify`` are that memory bit, then
``fall``, then ``prolonged``, then ``clear``.

This file does not load a network.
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
    """Remember a descent, then require a still floor posture.

    Parameters of each ``update`` call are one timestamp in seconds and four
    scalars in frame-normalized units. The return value reports the stored
    label, whether the descent memory is still active, and whether both the
    hip and the shoulders are inside the floor band.
    """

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


# t, hip_y, shoulder_y, hip_vy, shoulder_vy. Synthetic, not a recorded person.
VERIFY_SAMPLES: tuple[tuple[float, float, float, float, float], ...] = (
    (0.0, 0.45, 0.28, 0.05, 0.02),
    (0.4, 0.62, 0.40, 1.10, 0.60),
    (1.2, 0.80, 0.66, 0.04, 0.03),
    (61.2, 0.80, 0.66, 0.02, 0.01),
    (62.0, 0.50, 0.32, 0.10, 0.05),
)

def reported_phase(update: FallUpdate) -> str:
    """Name the phase a reviewer should see for one update.

    ``Prolonged lying`` and ``Fall`` follow the stored label. ``Descent`` is
    the memory bit while the body is not on the floor. Every other sample is
    ``Clear``.
    """
    if update.state == "prolonged":
        return "Prolonged lying"
    if update.state == "fall":
        return "Fall"
    if update.descent_remembered and not update.on_floor:
        return "Descent"
    return "Clear"


# phase, stored state, descent memory, on floor
VERIFY_EXPECTED: tuple[tuple[str, str, bool, bool], ...] = (
    ("Clear", "clear", False, False),
    ("Descent", "clear", True, False),
    ("Fall", "fall", True, True),
    ("Prolonged lying", "prolonged", False, True),
    ("Clear", "clear", False, False),
)


def _demo() -> None:
    """Print one schematic trajectory. Not a recorded person."""
    rule = FallRule()
    for sample in VERIFY_SAMPLES:
        result = rule.update(*sample)
        print(
            f"t={sample[0]:5.1f}s  state={result.state:10}  "
            f"descent={result.descent_remembered}  floor={result.on_floor}"
        )


def verify() -> int:
    """Replay the synthetic trajectory and assert the four kinematic phases.

    Returns 0 when every sample matches ``VERIFY_EXPECTED``. The stored
    labels are ``clear``, ``fall``, and ``prolonged``. ``descent`` is the
    memory bit, which is true on the second sample and still true when the
    stored label first becomes ``fall``.
    """
    rule = FallRule()
    failures: list[str] = []
    for sample, expected in zip(VERIFY_SAMPLES, VERIFY_EXPECTED, strict=True):
        result = rule.update(*sample)
        phase, state, descent, on_floor = expected
        got_phase = reported_phase(result)
        observed = (got_phase, result.state, result.descent_remembered, result.on_floor)
        wanted = (phase, state, descent, on_floor)
        mark = "ok" if observed == wanted else "FAIL"
        print(
            f"{mark:4}  t={sample[0]:5.1f}s  phase={got_phase:16}  "
            f"state={result.state:10}  descent={result.descent_remembered}  "
            f"floor={result.on_floor}"
        )
        if observed != wanted:
            failures.append(f"t={sample[0]} expected {wanted} observed {observed}")
    if failures:
        for line in failures:
            print(line)
        return 1
    print("verify: Clear -> Descent -> Fall -> Prolonged lying -> Clear")
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Kinematic fall rule.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Assert the synthetic Descent, Fall, Prolonged lying, and Clear phases.",
    )
    args = parser.parse_args(argv)
    if args.verify:
        return verify()
    _demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

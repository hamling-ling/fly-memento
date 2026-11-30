"""Metres per second to the STS3032 steps/s the sketch expects.

Copied from fly-car ``src/flycar/sts3032.py`` (commits ``8194625`` and
the sign fix in ``862a4e9``). The servo runs its own speed closed loop
(mode 1), so this is a unit change: no dead band and no reverse shift.
The 2026-10-17 FM90 table (forward below pulse 13 dropped, reverse
shifted by 36) does not apply. Bench on 2026-11-28: no dead band at
16 RPM, forward and reverse within about 1%.

Wheel diameter is the kit's nominal 60 mm, not a measurement of this
chassis. The encoder is 4096 steps per revolution, so

    steps/s = v / (pi * 0.060) * 4096

At 0.05 m/s that is about 1086 steps/s (16 RPM). At this repo's
``VMAX`` of 0.06 m/s it is ``round(4096 / pi)`` = 1304 steps/s.
"""

from __future__ import annotations

import math

WHEEL_DIAMETER_M = 0.060
STEPS_PER_REV = 4096
STEPS_PER_MPS = STEPS_PER_REV / (math.pi * WHEEL_DIAMETER_M)

# No-load speed at 6 V is 111 RPM = 7578 steps/s. Keep a margin.
MAX_STEPS = 7000


def wheel_step(meters_per_second: float) -> int:
    steps = round(float(meters_per_second) * STEPS_PER_MPS)
    return max(-MAX_STEPS, min(MAX_STEPS, steps))


def wheel_pulses(v_left: float, v_right: float) -> tuple[int, int]:
    """Return ``(right, left)`` steps/s, the order ``setMotorSpeed`` uses.

    The name stays ``wheel_pulses`` so the log column and the call sites
    keep their shape. The integers are steps/s, not the old −255..255 pulse.
    """
    return wheel_step(v_right), wheel_step(v_left)


def settle_speeds(v_left: float, v_right: float, floor: float) -> tuple[float, float]:
    """Zero a wheel quieter than ``floor`` metres per second.

    ``floor`` is ``WHEEL_STOP_MPS``. The STS3032 map has no dead band, so
    the default floor is 0 and this leaves every speed alone. A positive
    floor still drops a quiet wheel before the linear steps map. The old
    FM90 reason for the floor (a negative speck was shifted by 36 and
    reversed) is gone.
    """
    limit = float(floor)
    left = 0.0 if abs(float(v_left)) < limit else float(v_left)
    right = 0.0 if abs(float(v_right)) < limit else float(v_right)
    return left, right

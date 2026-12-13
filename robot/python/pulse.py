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

The robot multiplies the brain command by ``config.SPEED_SCALE`` before
calling ``wheel_pulses`` (see ``command_speeds``). At the default 5.0,
``VMAX`` arrives here as 0.30 m/s and rounds to 6519 steps/s. This
function itself stays linear: 0.06 m/s is still 1304 steps/s.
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


def scale_steering(v_left: float, v_right: float, gain: float) -> tuple[float, float]:
    """Scale ``(v_right - v_left)`` by ``gain``. The mean speed stays.

    A gain of 1 returns the pair unchanged. The approach path passes
    ``STEER_GAIN``. Avoidance does not call this.
    """
    left = float(v_left)
    right = float(v_right)
    mean = 0.5 * (left + right)
    half = 0.5 * (right - left) * float(gain)
    return mean - half, mean + half


def limit_rotation(
    v_left: float, v_right: float, omega_safe: float, track_m: float
) -> tuple[float, float]:
    """Shrink a pair whose yaw exceeds ``omega_safe``. The mean stays.

    Yaw is ``(v_right - v_left) / track_m`` in rad/s. A pair already
    inside the cap is returned unchanged. ``track_m`` is the measured
    rear track, not the arena's ``TRACK``.
    """
    left = float(v_left)
    right = float(v_right)
    track = float(track_m)
    limit = float(omega_safe)
    omega = (right - left) / track
    if abs(omega) <= limit:
        return left, right
    mean = 0.5 * (left + right)
    sign = 1.0 if omega >= 0.0 else -1.0
    half = sign * limit * track / 2.0
    return mean - half, mean + half


def command_speeds(
    v_left: float,
    v_right: float,
    drive: str,
    scale: float,
    steer_gain: float,
    omega_safe: float,
    track_m: float,
    floor: float,
) -> tuple[float, float]:
    """Brain wheel speeds to the pair the sketch is about to receive.

    Multiply by ``scale``, shrink the difference when ``drive`` is
    ``approach``, cap yaw, then drop a wheel quieter than ``floor``.
    The mean is kept through the shrink and the cap. The floor is per
    wheel and can change the mean; the default floor of 0 does not.
    Returns ``(left, right)`` in m/s. ``wheel_pulses`` turns that pair
    into STS3032 steps/s.
    """
    left = float(v_left) * float(scale)
    right = float(v_right) * float(scale)
    if drive == "approach":
        left, right = scale_steering(left, right, steer_gain)
    left, right = limit_rotation(left, right, omega_safe, track_m)
    return settle_speeds(left, right, floor)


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

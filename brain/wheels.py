"""Learned valence on crossed wheels.

Each eye drives the opposite wheel. Approach, the PAM signal, is positive:
a reward in the right eye speeds the left wheel, so the robot turns toward
that eye (Braitenberg 2b, the same sign as fly-car's DNa02 path). Avoidance
is the same wire with a minus sign: a punishment in the right eye reverses
the left wheel, so the robot turns away from that eye while backing up.
Equal avoidance on both eyes is ``-WHEEL_AVOID`` on both wheels, a straight
retreat at the same gain as a one-eyed turn. Brightness is not a drive.
With both signals at 0 the only command is the cruise bias, so a naive eye
does not steer and a robot with bias 0 holds still.

When the two eyes agree, an extra yaw can be held so the arena spins off
the colour instead of dithering. A strong match clips both wheels to
``-VMAX`` and that yaw disappears inside the clip. The robot leaves the
yaw off (``AVOID_SPIN`` is false) and the centred colour reverses straight.
fly-car stops both wheels when red fills the frame (``RED_FILL``); here
the learned match backs away. Positive speed is forward. Negative pulses
are reverse, the same sign fly-car sends to the sketch.

Speeds are metres per second, clipped to ``VMAX``.
"""

from __future__ import annotations

import numpy as np

from brain.constants import (
    VMAX,
    WHEEL_APPROACH,
    WHEEL_AVOID,
    WHEEL_BIAS,
    WHEEL_SPIN,
    WHEEL_SYMM_MIN,
    WHEEL_SYMM_RELEASE,
)


def _unit(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def update_avoid_spin(previous: float, avoid_left: float, avoid_right: float) -> tuple[float, float]:
    """Remember a turn and say whether to apply it on this step.

    Returns ``(stored, applied)``. ``applied`` is -1, 0, or +1. +1 speeds the
    right wheel. A clear imbalance (``|right - left| >= WHEEL_SYMM_RELEASE``)
    is left to the differential and only stored. Inside that band, and only
    while the mean avoidance is at least ``WHEEL_SYMM_MIN``, the stored turn
    is applied. The first choice, when nothing is stored, is +1 (a left
    turn). A small wobble does not flip it.
    """
    left = _unit(avoid_left)
    right = _unit(avoid_right)
    mean = 0.5 * (left + right)
    if mean < WHEEL_SYMM_MIN:
        return 0.0, 0.0
    difference = right - left
    if abs(difference) >= WHEEL_SYMM_RELEASE:
        return (1.0 if difference > 0.0 else -1.0), 0.0
    stored = float(previous) if float(previous) != 0.0 else (1.0 if difference >= 0.0 else -1.0)
    return stored, stored


def _commands(
    pn_left,
    pn_right,
    avoid_left,
    avoid_right,
    bias,
    spin,
    approach_left=0.0,
    approach_right=0.0,
):
    # The eyes stay in the signature so every caller can keep passing them.
    # Steering uses the valence signals, not brightness.
    del pn_left, pn_right
    cruise = WHEEL_BIAS if bias is None else float(bias)
    left_avoid = _unit(avoid_left)
    right_avoid = _unit(avoid_right)
    left_app = _unit(approach_left)
    right_app = _unit(approach_right)
    # A punished eye does not also pull. Right-eye approach speeds the left wheel.
    approach_left = WHEEL_APPROACH * right_app * (1.0 - right_avoid)
    approach_right = WHEEL_APPROACH * left_app * (1.0 - left_avoid)
    # The same cross, negative. Right-eye punishment reverses the left wheel.
    yaw = WHEEL_SPIN * float(spin)
    left = cruise + approach_left - WHEEL_AVOID * right_avoid - yaw
    right = cruise + approach_right - WHEEL_AVOID * left_avoid + yaw
    avoid = WHEEL_AVOID * (left_avoid + right_avoid) + 2.0 * abs(yaw)
    return left, right, abs(approach_left) + abs(approach_right), avoid, abs(cruise) * 2.0


def wheel_speeds(
    pn_left,
    pn_right,
    avoid_left,
    avoid_right,
    vmax=VMAX,
    bias=None,
    spin=0.0,
    approach_left=0.0,
    approach_right=0.0,
):
    """Left and right speeds in metres per second.

    ``bias`` is the dark cruise. The arena omits it and keeps ``WHEEL_BIAS``.
    The robot passes ``EXPLORE_BIAS``, which defaults to 0. ``spin`` is the
    held symmetric-avoidance turn from ``update_avoid_spin`` (-1, 0, or +1).
    ``approach_*`` is the PAM valence of each eye. Both default to 0, which
    is the naive balance: no steering from colour.
    """
    left, right, _approach, _avoid, _explore = _commands(
        pn_left,
        pn_right,
        avoid_left,
        avoid_right,
        bias,
        spin,
        approach_left,
        approach_right,
    )
    return (
        float(np.clip(left, -1.0, 1.0) * vmax),
        float(np.clip(right, -1.0, 1.0) * vmax),
    )


def drive_name(
    pn_left,
    pn_right,
    avoid_left,
    avoid_right,
    bias=0.0,
    spin=0.0,
    approach_left=0.0,
    approach_right=0.0,
) -> str:
    """Which term is carrying the command: explore, approach, or avoid.

    The caller prints ``none`` when the settled command is zero. Ties go to
    avoidance, then approach. The crossed reverse and the held spin count
    as avoidance, so a centred punished colour is not labelled as approach.
    """
    _left, _right, approach, avoid, explore = _commands(
        pn_left,
        pn_right,
        avoid_left,
        avoid_right,
        bias,
        spin,
        approach_left,
        approach_right,
    )
    name = "explore"
    score = explore
    if approach > score:
        name, score = "approach", approach
    if avoid > score:
        name = "avoid"
    return name

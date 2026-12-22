"""Knobs for the UNO Q app. The brain's equations live in ``brain``."""

import os


def _env_float(name: str, default: float) -> float:
    """``default`` when ``name`` is unset or blank. Otherwise parse a float.

    Read once, at import. A running app keeps the value it started with.
    """
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return float(default)
    return float(raw)


def _env_str(name: str, default: str) -> str:
    """``default`` when ``name`` is unset or blank. Otherwise the stripped text."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return str(default)
    return raw.strip()


def _env_bool(name: str, default: bool) -> bool:
    """``default`` when ``name`` is unset or blank. Otherwise a flag.

    ``1`` and ``true`` are true, in any case. Every other text is false,
    including ``0`` and ``false``. Read once, at import. A running app
    keeps the value it started with.
    """
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return bool(default)
    return raw.strip().lower() in {"1", "true"}


# Measured chassis. Rear track is 9.75 cm between the rear wheels, wheelbase
# is 8.0 cm from the rear axle to the front axle. The steps map uses the
# kit's nominal 60 mm wheel diameter (see pulse.py). The yaw cap uses
# REAR_TRACK_M. The arena unicycle keeps brain.constants.TRACK (0.12 m).
from brain.constants import CHASSIS_REAR_TRACK_M as REAR_TRACK_M
from brain.constants import CHASSIS_WHEELBASE_M as WHEELBASE_M

# Biological minutes per robot-second. The single knob is
# brain.constants.DEFAULT_COMPRESSION; this name is what the robot reads.
# 5 → 24 h is 4.8 min, and the oscillator is scaled so the biological
# trajectory matches compression 1.
from brain.constants import DEFAULT_COMPRESSION as COMPRESSION

# Robot brain. ``nextgen`` is the membrane-tag mushroom body. ``v1`` keeps
# the first reduced model. FLY_MEMENTO_BRAIN or BRAIN_BACKEND selects it
# at startup. The first model stays importable as make_brain(backend="v1").
BRAIN_BACKEND = _env_str("FLY_MEMENTO_BRAIN", _env_str("BRAIN_BACKEND", "nextgen")).lower()

# Nextgen live training is slower than rest so a 1-minute CS can be shown
# by hand. 0.2 biological minutes per real second → 1 bio min = 5 real s,
# long enough to present a card and deliver 12 shocks. Rest stays at 5 so
# a 15-minute spaced interval is 3 real minutes. These knobs do not change
# NextBrain time constants. FLY_MEMENTO_TRAIN_COMPRESSION and
# FLY_MEMENTO_REST_COMPRESSION override them.
TRAIN_COMPRESSION = _env_float("FLY_MEMENTO_TRAIN_COMPRESSION", 0.2)
REST_COMPRESSION = _env_float("FLY_MEMENTO_REST_COMPRESSION", 5.0)

# Picture left is the robot's right when this is True.
MIRROR = False

# Brain step. Matches fly-car TICK_S.
TICK_S = 0.02

# Camera refresh. Slower than the brain, same idea as fly-car COUNT_S.
COUNT_S = 0.10

# Idle heartbeat. While colour, avoidance, or the wheels are active,
# main.py also prints every DETAIL_S and whenever the command changes.
LOG_S = 1.0
DETAIL_S = 0.10

# A stalled loop may catch up, but not by more than this.
MAX_CATCHUP_S = 0.70

# Phone page. App Lab must publish this port (see app.yaml).
PORT = 8000

# How strongly a filled eye drives the projection neurons.
# 1.0 means "this colour fills the eye" has intensity 1, which is brighter
# than a lamp at half a metre in the arena sim. Turn it down if the robot
# rushes every patch of colour. The STS3032 map has no dead zone, so a
# fill that passes fraction_floor (0.05) already produces steps. Raise
# this if a small real panel should crawl faster.
COLOR_GAIN = 1.0

# Dark cruise added to both wheels, in the same units as brain WHEEL_BIAS
# (dimensionless, then multiplied by VMAX). The arena keeps 0.35, which is
# 0.021 m/s (456 steps/s on the STS3032 map). fly-car has no baseline
# drive. Leave this at 0 unless that wander is wanted; 0.35 turns the old
# creep back on. Nothing under it is dropped by a motor dead zone.
EXPLORE_BIAS = 0.0

# Held symmetric-avoidance yaw. The brain still runs ``update_avoid_spin``
# and the arena still turns. The robot, by default, drops that yaw and
# reverses straight when a punished colour is centred. ``1`` or ``true``
# in FLY_MEMENTO_AVOID_SPIN puts the held spin back on the wheels.
# Read once, at import, like the other knobs.
AVOID_SPIN = _env_bool("FLY_MEMENTO_AVOID_SPIN", False)

# Robot-only multiplier on the brain's wheel speeds. The brain and the
# arena stay at VMAX (0.06 m/s). 5.0 commands 0.30 m/s, which is
# round(0.30 * 4096 / (pi * 0.060)) = 6519 steps/s: under the STS3032
# cap of 7000, and a little faster than fly-car's 0.225 m/s. Confirmed
# on the UNO Q. FLY_MEMENTO_SPEED_SCALE overrides this without editing
# the file.
SPEED_SCALE = _env_float("FLY_MEMENTO_SPEED_SCALE", 5.0)

# Approach only. Shrink (v_right - v_left) by this factor and keep the
# mean speed, so a faster robot does not hunt a target at the frame
# edge. Avoidance, retreat, and the held spin are not shrunk. This is
# fly-car's STEER_GAIN. 1.0 leaves the brain's difference alone.
# FLY_MEMENTO_STEER_GAIN overrides.
STEER_GAIN = _env_float("FLY_MEMENTO_STEER_GAIN", 0.5)

# After the scale (and the approach shrink), hold
# |v_right - v_left| / REAR_TRACK_M at or under this many rad/s by
# shrinking the difference around the mean. fly-car's OMEGA_SAFE, on
# this chassis's 0.0975 m rear track rather than fly-car's 0.12 m.
# At SPEED_SCALE 5 the brain's clipped pair (opposite wheels at ±VMAX)
# peaks near 6.2 rad/s, so the ceiling is still spare.
# FLY_MEMENTO_OMEGA_SAFE overrides.
OMEGA_SAFE = _env_float("FLY_MEMENTO_OMEGA_SAFE", 6.75)

# Speeds quieter than this, after the scale and the yaw shaping, are
# sent as 0 m/s and 0 steps/s. The STS3032 speed loop has no dead band
# (fly-car bench, 2026-11-28), so this is 0. The old FM90 floor was
# forward pulse 13 = 13 * 0.20/160 = 0.01625 m/s, and it also kept a
# negative speck from being shifted into a reverse.
WHEEL_STOP_MPS = 0.0

# Innate looming. The camera fraction is sampled every COUNT_S (0.1 s).
# A colour whose larger eye grows by more than LOOMING_RATE per second,
# and is already past LOOMING_MIN, is one approach. 2.0 means +0.2 fill
# in one frame: a panel pushed at the lens, not a flicker or a slow
# presentation. The cooldown keeps that approach to one shock and one
# flinch. The flinch is straight back at 0.18 m/s for half a second:
# the previous scaled top speed (3911 steps/s), slower than the learned
# 0.30 m/s, and still under the servo cap. FLY_MEMENTO_LOOMING_*
# overrides these at startup.
LOOMING_ENABLED = _env_bool("FLY_MEMENTO_LOOMING_ENABLED", True)
LOOMING_RATE = _env_float("FLY_MEMENTO_LOOMING_RATE", 2.0)
LOOMING_MIN = _env_float("FLY_MEMENTO_LOOMING_MIN", 0.20)
LOOMING_COOLDOWN_S = _env_float("FLY_MEMENTO_LOOMING_COOLDOWN", 1.0)
LOOMING_RETREAT_S = _env_float("FLY_MEMENTO_LOOMING_RETREAT_S", 0.5)
LOOMING_RETREAT_MPS = _env_float("FLY_MEMENTO_LOOMING_RETREAT_MPS", 0.18)

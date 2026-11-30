"""Knobs for the UNO Q app. The brain's equations live in ``brain``."""

# Measured chassis. Rear track is 9.75 cm between the rear wheels, wheelbase
# is 8.0 cm from the rear axle to the front axle. The steps map does not use
# them; it uses the kit's nominal 60 mm wheel diameter (see pulse.py).
# The arena unicycle keeps brain.constants.TRACK (0.12 m).
from brain.constants import CHASSIS_REAR_TRACK_M as REAR_TRACK_M
from brain.constants import CHASSIS_WHEELBASE_M as WHEELBASE_M

# Biological minutes per robot-second. The single knob is
# brain.constants.DEFAULT_COMPRESSION; this name is what the robot reads.
# 5 → 24 h is 4.8 min, and the oscillator is scaled so the biological
# trajectory matches compression 1.
from brain.constants import DEFAULT_COMPRESSION as COMPRESSION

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

# Speeds quieter than this are sent as 0 m/s and 0 steps/s. The STS3032
# speed loop has no dead band (fly-car bench, 2026-11-28), so this is 0.
# The old FM90 floor was forward pulse 13 = 13 * 0.20/160 = 0.01625 m/s,
# and it also kept a negative speck from being shifted into a reverse.
WHEEL_STOP_MPS = 0.0

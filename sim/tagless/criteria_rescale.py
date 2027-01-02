"""Rescaled criteria, fixed before the sweeps.

The 0.56 floor is replaced by a ratio to immediate learning:
spaced 12-trial avoidance at 24 h, divided by avoidance immediately
after one training trial, must lie in 0.40-0.60.

Verified literature used only as a check, not as a refit:
Yin et al. 1995 report immediate PI 83 +/- 1 after one trial and a
7-day maximum PI of 39 after ten spaced trials, ratio about 0.47.
That ratio is inside 0.40-0.60. It is not a 12-trial, 24 h measurement.
Isabel et al. 2004 report 5 h PI 31.4 after one cycle and 43.5 after
five spaced cycles. Those are not immediate scores, so they do not
set this window. The window is therefore left at 0.40-0.60.

Mapping PI onto model avoidance is an assumption. The ratio avoids
requiring the two scales to match.

Also required: spaced 3 h component sum < 1, so the readout is linear.
Other previous windows stay, except the 0.56 floor.
"""

from __future__ import annotations

import numpy as np

RATIO_LO = 0.40
RATIO_HI = 0.60
CXM_3H_UNCLIPPED_MIN = 0.80
ONCE_OVER_SPACED_MAX = 0.30
REWARD_OVER_SPACED_MIN = 0.10
REWARD_APPROACH_PIN = 0.999
BLUE_OVER_RED_MAX = 0.20
BLOCK_EARLY_MAX = 0.50
BLOCK_LATE_MIN = 0.90
REWARD_L_MIN = 0.10
PLATEAU_MIN = 60.0
PLATEAU_MAX = 360.0
SPACED_3H_SUM_MAX = 1.0

SWEEP_DT = 0.1
SWEEP_METHOD = "rk4"
K_A_REP = 0.0015
K_L_REP = 0.018
SESSION_PLATEAU_RATIO = 1.10
ROBOT_TARGET = (0.60, 0.70)

# Sweep A: no capacity.
A_SCALE = tuple(float(x) for x in np.geomspace(0.03, 0.6, 6))
A_RATIO = tuple(float(x) for x in np.geomspace(0.25, 4.0, 5))
A_KX = tuple(float(x) for x in np.geomspace(0.001, 0.1, 5))
A_KM = tuple(float(x) for x in np.geomspace(0.001, 0.016, 4))

# Sweep B: capacity. k = representative * scale * ratio / cap, so
# scale 1, ratio 1, cap 1 recovers the representative initial rate.
B_A_MAX = (0.25, 0.5, 1.0, 1.5)
B_L_MAX = (0.3, 0.6, 1.0, 1.5)
B_SCALE = tuple(float(x) for x in np.geomspace(0.1, 1.0, 4))
B_RATIO = tuple(float(x) for x in np.geomspace(0.25, 4.0, 4))
B_KX = tuple(float(x) for x in np.geomspace(0.001, 0.1, 4))
B_KM = tuple(float(x) for x in np.geomspace(0.001, 0.016, 4))


def passes(row: dict) -> bool:
    imm = row["immediate_avoid"]
    ratio = row["spaced_avoid_24"] / max(imm, 1e-12)
    return (
        RATIO_LO <= ratio <= RATIO_HI
        and row["spaced_total_3"] < SPACED_3H_SUM_MAX
        and RATIO_LO <= row["massed_spaced_24"] <= RATIO_HI
        and RATIO_LO <= row["cxm_spaced_24"] <= RATIO_HI
        and row["cxm_ratio_3_unclipped"] >= CXM_3H_UNCLIPPED_MIN
        and row["once_over_spaced"] <= ONCE_OVER_SPACED_MAX
        and row["reward_over_spaced"] >= REWARD_OVER_SPACED_MIN
        and row["reward_approach"] < REWARD_APPROACH_PIN
        and row["block_early_frac"] <= BLOCK_EARLY_MAX
        and row["block_late_frac"] >= BLOCK_LATE_MIN
        and row["blue_over_red"] <= BLUE_OVER_RED_MAX
        and row["reward_L_frac"] >= REWARD_L_MIN
        and PLATEAU_MIN <= row["plateau_min"] <= PLATEAU_MAX
    )

"""Criteria for the MBON-E / CREB-gate variant, fixed before the run.

Primary retention criterion, provisional:
7-day spaced avoidance / immediate avoidance after one trial, window 0.40-0.60.
Yin et al. 1995 give immediate PI 83 +/- 1 and a 7-day maximum PI of 39,
ratio about 0.47. That is a 10-trial measurement, not 12 trials.
Mapping PI onto model avoidance is an assumption.

Also required: spaced 3 h sum < 1.
The 0.56 floor is not used.
24 h / immediate is reported, not used as the primary window.

Other windows match the rescale sweep, with L replaced by E:
reward 1x E >= 10% of spaced E.

Separate CREB-blockade test, also fixed before the run:
forcing the gate shut leaves 3 h spaced avoidance at least 80% of the
unblocked value, and cuts 7-day spaced avoidance to at most 60% of the
unblocked value.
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
REWARD_E_MIN = 0.10
PLATEAU_MIN = 60.0
PLATEAU_MAX = 360.0
SPACED_3H_SUM_MAX = 1.0
CREB_3H_MIN_FRAC = 0.80
CREB_7D_MAX_FRAC = 0.60

SWEEP_DT = 0.1
SWEEP_METHOD = "rk4"
K_A_REP = 0.0015
SESSION_PLATEAU_RATIO = 1.10

# Fixed gate shape. Not swept.
TAU_G = 180.0
GATE_THETA = 0.45
GATE_N = 4.0
TAU_E = 7.0 * 24.0 * 60.0

S_A = tuple(float(x) for x in np.geomspace(0.05, 1.0, 5))
K_E = tuple(float(x) for x in np.geomspace(0.001, 0.05, 5))
K_G = tuple(float(x) for x in np.geomspace(0.01, 0.3, 4))
K_X_GATE = (0.0, 0.003, 0.01, 0.03)
GATE_ON = (True, False)


def passes_core(row: dict) -> bool:
    return (
        RATIO_LO <= row["ratio_7d_over_immediate"] <= RATIO_HI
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
        and row["reward_E_frac"] >= REWARD_E_MIN
        and PLATEAU_MIN <= row["plateau_min"] <= PLATEAU_MAX
    )


def passes(row: dict) -> bool:
    return passes_core(row) and row["creb_test"]

"""Readout-sweep criteria fixed before the K, s, k_x grid was computed.

The pass bounds are the same windows as the previous tagless sweep.
Smooth readouts have no hard pin, so "reward not pinned" is read as
approach below 0.99, one percent under the asymptotic approach ceiling 1.
That reading was fixed before the grid run.
"""

from __future__ import annotations

RATIO_LO = 0.40
RATIO_HI = 0.60
CXM_3H_MIN = 0.80
SPACED_AVOID_MIN = 0.56
SPACED_AVOID_RELAXED = 0.50
MASSED_OVER_SPACED_MAX = 0.60
ONCE_OVER_SPACED_MAX = 0.30
REWARD_OVER_SPACED_MIN = 0.10
REWARD_APPROACH_PIN = 0.99
BLUE_OVER_RED_MAX = 0.20
BLOCK_EARLY_MAX = 0.50
BLOCK_LATE_MIN = 0.90
REWARD_L_MIN = 0.10
PLATEAU_MIN = 60.0
PLATEAU_MAX = 360.0

# Grids chosen by the agent before the run.
K_RANGE = (0.3, 5.0)
S_RANGE = (0.3, 5.0)
K_X_RANGE = (0.001, 0.1)
N_K = 6
N_S = 6
N_K_X = 7
FORMS = ("hill", "exp")
K_A_REP = 0.0015
K_L_REP = 0.018
K_M_FIXED = 0.004

# Reporting thresholds, not pass gates. Fixed before the run.
DISTINGUISH_DELTA = 0.02
RETENTION_DROP_MIN = 0.05
RETENTION_RISE_TOL = 1e-4


def passes_ratios(row: dict) -> bool:
    return (
        RATIO_LO <= row["massed_spaced_24"] <= RATIO_HI
        and RATIO_LO <= row["cxm_spaced_24"] <= RATIO_HI
    )


def passes_output(row: dict, spaced_floor: float = SPACED_AVOID_MIN) -> bool:
    return (
        row["spaced_avoid_24"] >= spaced_floor
        and row["massed_spaced_24"] <= MASSED_OVER_SPACED_MAX
        and row["once_over_spaced"] <= ONCE_OVER_SPACED_MAX
        and row["reward_over_spaced"] >= REWARD_OVER_SPACED_MIN
        and row["reward_approach"] < REWARD_APPROACH_PIN
        and row["block_early_frac"] <= BLOCK_EARLY_MAX
        and row["block_late_frac"] >= BLOCK_LATE_MIN
        and row["blue_over_red"] <= BLUE_OVER_RED_MAX
    )


def passes_all(row: dict, spaced_floor: float = SPACED_AVOID_MIN) -> bool:
    return (
        passes_ratios(row)
        and row["cxm_ratio_3"] >= CXM_3H_MIN
        and passes_output(row, spaced_floor=spaced_floor)
        and row["reward_L_frac"] >= REWARD_L_MIN
        and PLATEAU_MIN <= row["plateau_min"] <= PLATEAU_MAX
    )

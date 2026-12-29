"""Capacity-sweep criteria fixed before the grid was computed.

Pass windows match the earlier tagless sweeps. The readout stays the
hard clip, so reward "not pinned" is approach < 0.999. Floors 0.56,
0.50, and 0.30 are reported separately.
"""

from __future__ import annotations

RATIO_LO = 0.40
RATIO_HI = 0.60
CXM_3H_MIN = 0.80
SPACED_AVOID_MIN = 0.56
SPACED_AVOID_RELAXED = 0.50
SPACED_AVOID_LOOSE = 0.30
MASSED_OVER_SPACED_MAX = 0.60
ONCE_OVER_SPACED_MAX = 0.30
REWARD_OVER_SPACED_MIN = 0.10
REWARD_APPROACH_PIN = 0.999
BLUE_OVER_RED_MAX = 0.20
BLOCK_EARLY_MAX = 0.50
BLOCK_LATE_MIN = 0.90
REWARD_L_MIN = 0.10
PLATEAU_MIN = 60.0
PLATEAU_MAX = 360.0

# Grid fixed by the agent before the run.
A_MAX_RANGE = (0.1, 1.0)
L_MAX_RANGE = (0.1, 1.0)
RATE_RANGE = (0.3, 3.0)
K_X_RANGE = (0.001, 0.1)
N_MAX = 5
N_RATE = 3
N_K_X = 5
K_A_REP = 0.0015
K_L_REP = 0.018
K_M_FIXED = 0.004

DISTINGUISH_DELTA = 0.02
SESSION_PLATEAU_RATIO = 1.10  # L(20)/L(10) below this counts as a held-out plateau

# Hypothesis stated before computing:
# Under CXM, P = 0 so A is not erased and can saturate at A_max. That cap
# could keep the 24 h CXM/spaced ratio in 0.4-0.6 while spaced avoidance
# stays high. The 3 h spaced sum may also stop exceeding 1.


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

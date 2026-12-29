"""Sweep criteria fixed before the k_M, k_x, k_L grid was computed.

Ranges and these bounds were written down before the grid run.
The 0.4-0.6 bands are the owner's reading of "about half".
"""

from __future__ import annotations

# Literature-ratio windows.
RATIO_LO = 0.40
RATIO_HI = 0.60

# 3 h CXM / control. Task floor for this follow-up.
CXM_3H_MIN = 0.80

# Owner output criteria. Ceiling avoidance is 0.800, so 70% is 0.56.
SPACED_AVOID_MIN = 0.56
SPACED_AVOID_RELAXED = 0.50
MASSED_OVER_SPACED_MAX = 0.60
ONCE_OVER_SPACED_MAX = 0.30
REWARD_OVER_SPACED_MIN = 0.10
REWARD_APPROACH_PIN = 0.999
BLUE_OVER_RED_MAX = 0.20

# Blockade direction, read as the owner's earlier block windows.
BLOCK_EARLY_MAX = 0.50
BLOCK_LATE_MIN = 0.90

REWARD_L_MIN = 0.10
PLATEAU_MIN = 60.0
PLATEAU_MAX = 360.0

# Log grid around the representative point. Chosen by the agent.
K_M_REP = 0.004
K_L_REP = 0.018
K_M_FACTORS = (0.1, 3.0)
K_X_RANGE = (0.001, 0.1)
K_L_FACTORS = (0.5, 3.0)
N_K_M = 7
N_K_X = 9
N_K_L = 7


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
        and row["cxm_ratio_3_clipped"] >= CXM_3H_MIN
        and passes_output(row, spaced_floor=spaced_floor)
        and row["reward_L_frac"] >= REWARD_L_MIN
        and PLATEAU_MIN <= row["plateau_min"] <= PLATEAU_MAX
    )

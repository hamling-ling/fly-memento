"""Acceptance criteria fixed before the parameter sweep.

These bounds are the owner's stated windows. They were written down
before the 4000-point sweep of the improved model was run.
"""

from __future__ import annotations

# Minimal-model criteria from the owner's 2026-12-24 check.
L_RATIO_MIN = 1.5
ONE_SHOT_L_MAX = 0.05
REWARD_L_MIN = 0.10
BLOCK_EARLY_MAX = 0.50
BLOCK_LATE_MIN = 0.90
PLATEAU_MIN = 60.0
PLATEAU_MAX = 360.0

# Literature-ratio windows used by the owner after exclusivity was added.
# The 0.4-0.6 band is a reading of "about half", not a fitted interval.
RATIO_LO = 0.40
RATIO_HI = 0.60

# Improvement target stated in the task, fixed before the sweep.
CXM_3H_MIN = 0.85


def passes_minimal(row: dict) -> bool:
    return (
        row["L_ratio"] >= L_RATIO_MIN
        and row["one_L_frac"] <= ONE_SHOT_L_MAX
        and row["reward_L_frac"] >= REWARD_L_MIN
        and row["block_early_frac"] <= BLOCK_EARLY_MAX
        and row["block_late_frac"] >= BLOCK_LATE_MIN
        and PLATEAU_MIN <= row["plateau_min"] <= PLATEAU_MAX
    )


def passes_ratios(row: dict) -> bool:
    return (
        RATIO_LO <= row["massed_spaced_24"] <= RATIO_HI
        and RATIO_LO <= row["cxm_spaced_24"] <= RATIO_HI
    )


def passes_improved(row: dict) -> bool:
    return passes_minimal(row) and passes_ratios(row) and row["cxm_spaced_3"] >= CXM_3H_MIN

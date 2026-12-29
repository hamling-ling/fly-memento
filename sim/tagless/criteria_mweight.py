"""M-weight sweep criteria, fixed before the run.

The base points are the 54 floor-0.56 passes of the wide capacity sweep.
M enters only the readout, so k_M is also reported as a weight relative
to 0.004. Integration is RK4 with dt = 0.1 min.

Previous pass windows stay in force. The 3 h set, fixed here, adds:
- unclipped 3 h CXM / no-CXM component-sum ratio >= 0.8
- clipped 3 h CXM ratio >= 0.8
- spaced and massed avoidance differ by at least 0.02 at 3 h
- removing S+M at 3 h lowers avoidance on both the no-CXM and CXM sides

The cold-shock comparison stays qualitative. The owner's 2026-12-26 note
says the literature figure of about 50% at 3 h matches the CXM-side drop,
not the no-CXM side, which was pinned at the ceiling. No numeric gate is
placed on that fraction.
"""

from __future__ import annotations

import numpy as np

from sim.tagless.criteria_capacity import (  # noqa: F401
    SPACED_AVOID_LOOSE,
    SPACED_AVOID_MIN,
    SPACED_AVOID_RELAXED,
    passes_all,
    passes_output,
    passes_ratios,
)

K_M_REF = 0.004
K_M_ZERO = 0.0
K_M_LOG = tuple(float(x) for x in np.geomspace(0.0005, 0.02, 9))
K_M_VALUES = (K_M_ZERO,) + K_M_LOG + (K_M_REF,)
TAU_M_VALUES = (120.0, 180.0, 240.0, 360.0)

SWEEP_DT = 0.1
SWEEP_METHOD = "rk4"

CXM_3H_MIN = 0.80
DISTINGUISH_DELTA = 0.02
SESSION_PLATEAU_RATIO = 1.10


def passes_3h(row: dict) -> bool:
    return (
        row["cxm_ratio_3_unclipped"] >= CXM_3H_MIN
        and row["cxm_ratio_3"] >= CXM_3H_MIN
        and row["spaced_avoid_3"] - row["massed_avoid_3"] >= DISTINGUISH_DELTA
        and row["cold_spaced_drop"] > 0.0
        and row["cold_cxm_drop"] > 0.0
    )


def passes_full(row: dict, spaced_floor: float = SPACED_AVOID_MIN) -> bool:
    return passes_all(row, spaced_floor=spaced_floor) and passes_3h(row)

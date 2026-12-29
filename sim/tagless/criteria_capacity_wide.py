"""Wide capacity-sweep grid, fixed before the run.

Pass windows are the same functions as the first capacity sweep.
The old grid is included as an explicit subset so the two runs can be
compared. The integrator for this run is RK4 with dt = 0.1 min, chosen
after a convergence check on the representative point and before the
grid was scored.
"""

from __future__ import annotations

import numpy as np

from sim.tagless.criteria_capacity import (  # noqa: F401
    SESSION_PLATEAU_RATIO,
    SPACED_AVOID_LOOSE,
    SPACED_AVOID_MIN,
    SPACED_AVOID_RELAXED,
    passes_all,
    passes_output,
    passes_ratios,
)

K_A_REP = 0.0015
K_L_REP = 0.018
K_M_FIXED = 0.004
DISTINGUISH_DELTA = 0.02

# Previous grid, kept as a subset.
OLD_A_MAX = tuple(float(x) for x in np.geomspace(0.1, 1.0, 5))
OLD_L_MAX = tuple(float(x) for x in np.geomspace(0.1, 1.0, 5))
OLD_RATE = tuple(float(x) for x in np.geomspace(0.3, 3.0, 3))
OLD_K_X = tuple(float(x) for x in np.geomspace(0.001, 0.1, 5))

# Upward extension. A_max covers 0.2-1.5. L_max reaches 5. Rates reach 30.
# k_x is refined to 9 log steps from 0.01 to 0.1.
WIDE_A_MAX = (0.2, float(np.geomspace(0.1, 1.0, 5)[2]), float(np.geomspace(0.1, 1.0, 5)[3]), 1.0, 1.5)
WIDE_L_MAX = (
    float(np.geomspace(0.1, 1.0, 5)[3]),
    1.0,
    float(np.geomspace(1.0, 5.0, 5)[1]),
    float(np.geomspace(1.0, 5.0, 5)[2]),
    5.0,
)
WIDE_RATE = tuple(float(x) for x in np.geomspace(3.0, 30.0, 5))
WIDE_K_X = tuple(float(x) for x in np.geomspace(0.01, 0.1, 9))

SWEEP_DT = 0.1
SWEEP_METHOD = "rk4"

# L_max > 1 means L alone can exceed the readout ceiling of 1. The
# safety clip can then bind even when S, M, and A are small. That is
# outside the earlier reading that each component is normalized to 1.


def _key(a_max, l_max, rate_a, rate_l, k_x):
    return (round(a_max, 8), round(l_max, 8), round(rate_a, 8), round(rate_l, 8), round(k_x, 8))


def grid_points():
    """Union of the old grid and the upward extension, without duplicates."""
    points = []
    seen = set()

    def add(a_max, l_max, rate_a, rate_l, k_x, old):
        key = _key(a_max, l_max, rate_a, rate_l, k_x)
        if key in seen:
            return
        seen.add(key)
        points.append({
            "A_max": float(a_max),
            "L_max": float(l_max),
            "rate_A": float(rate_a),
            "rate_L": float(rate_l),
            "k_x": float(k_x),
            "old_subset": bool(old),
        })

    for a_max in OLD_A_MAX:
        for l_max in OLD_L_MAX:
            for rate_a in OLD_RATE:
                for rate_l in OLD_RATE:
                    for k_x in OLD_K_X:
                        add(a_max, l_max, rate_a, rate_l, k_x, True)
    for a_max in WIDE_A_MAX:
        for l_max in WIDE_L_MAX:
            for rate_a in WIDE_RATE:
                for rate_l in WIDE_RATE:
                    for k_x in WIDE_K_X:
                        add(a_max, l_max, rate_a, rate_l, k_x, False)
    # Mark overlap points as old as well, so the subset count stays exact.
    old_keys = set()
    for a_max in OLD_A_MAX:
        for l_max in OLD_L_MAX:
            for rate_a in OLD_RATE:
                for rate_l in OLD_RATE:
                    for k_x in OLD_K_X:
                        old_keys.add(_key(a_max, l_max, rate_a, rate_l, k_x))
    for point in points:
        point["old_subset"] = _key(point["A_max"], point["L_max"], point["rate_A"], point["rate_L"], point["k_x"]) in old_keys
    return points

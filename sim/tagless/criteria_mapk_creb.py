"""MAPK-driven CREB-gate criteria and grid, fixed before the run.

The only model change from the formation-gate run is the input of G:
G is driven by the MAPK state X instead of S. No new state variable.
E formation stays gated. The readout stays S+M+A+E.
tau_E is fixed at 7 d. k_A stays at the representative 0.0015.
k_x_gate stays 0. mapk_mode stays the default "stimulus".

Primary retention window, provisional:
7-day spaced avoidance / immediate avoidance after one trial, 0.40-0.60.
Yin et al. 1995 give about 0.47 for 7-day / immediate, from 10 trials.
Mapping PI onto avoidance is an assumption.
24 h / immediate is reported on the same window, not used as the primary pass.

Also required: spaced 3 h sum < 1. The 0.56 floor is reported, not required.

Massed / spaced at 24 h is required to lie in 0.40-0.60, the same window
as the earlier sweeps. The owner example 0.310 / 0.574 is about 0.54.

Gate check, fixed before the run:
gate(G) >= 0.5 at the end of training counts as open.
Chen-style check: open after 5x spaced, and not open after 10x massed.
The owner massed ruler is 12 min continuous. The trial check uses 10 min
continuous, matching 10 x 1 min. Both are reported.

Other windows match the formation-gate sweep.
"""

from __future__ import annotations

import numpy as np

from sim.tagless.criteria_mbon_creb import (  # noqa: F401
    BLOCK_EARLY_MAX,
    BLOCK_LATE_MIN,
    BLUE_OVER_RED_MAX,
    CREB_3H_MIN_FRAC,
    CREB_7D_MAX_FRAC,
    CXM_3H_UNCLIPPED_MIN,
    K_A_REP,
    ONCE_OVER_SPACED_MAX,
    PLATEAU_MAX,
    PLATEAU_MIN,
    RATIO_HI,
    RATIO_LO,
    REWARD_APPROACH_PIN,
    REWARD_E_MIN,
    REWARD_OVER_SPACED_MIN,
    SESSION_PLATEAU_RATIO,
    SPACED_3H_SUM_MAX,
    SWEEP_DT,
    SWEEP_METHOD,
    passes,
    passes_core,
)

TAU_E_MIN = 7.0 * 24.0 * 60.0
K_X_GATE = 0.0
GATE_OPEN = 0.5

K_G = (0.05, 0.15, 0.40, 1.00)
GATE_THETA = (0.25, 0.45, 0.65)
GATE_N = (2.0, 4.0, 6.0)
TAU_G_MIN = (60.0, 180.0, 360.0)
K_E = tuple(float(x) for x in np.geomspace(0.001, 0.05, 6))


def jobs():
    out = []
    for k_g in K_G:
        for theta in GATE_THETA:
            for n in GATE_N:
                for tau_g in TAU_G_MIN:
                    for k_e in K_E:
                        out.append({
                            "k_G": k_g,
                            "gate_theta": theta,
                            "gate_n": n,
                            "tau_G": tau_g,
                            "k_E": k_e,
                            "tau_E": TAU_E_MIN,
                            "k_x_gate": K_X_GATE,
                            "s_A": 1.0,
                        })
    return out

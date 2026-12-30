"""Formation-gate criteria and grid, fixed before the run.

Same provisional windows as the previous MBON run. The only model change
is that the readout is S+M+A+E. The gate multiplies E formation only.

Primary: spaced 7 d avoidance / immediate avoidance after one trial,
window 0.40-0.60. Yin et al. 1995 give about 0.47 for 7-day / immediate,
from 10 trials. Mapping PI onto avoidance is an assumption.

Also required: spaced 3 h sum < 1. The 0.56 floor is not used.
CREB blockade: gate forced shut; 3 h avoidance stays at least 80% of
unblocked, and 7 d avoidance falls to at most 60% of unblocked.

n is fixed at 4. tau_G includes 180 min and hour-to-day scales.
Wu et al. 2017 0-12 h is an MBON synthesis window, not a CREB-gate lifetime.
"""

from __future__ import annotations

from sim.tagless.criteria_mbon_creb import (  # noqa: F401
    CREB_3H_MIN_FRAC,
    CREB_7D_MAX_FRAC,
    K_A_REP,
    SESSION_PLATEAU_RATIO,
    SWEEP_DT,
    SWEEP_METHOD,
    passes,
    passes_core,
)

GATE_N = 4.0
TAU_G_MIN = (180.0, 360.0, 720.0, 1440.0)
K_G = (0.02, 0.1, 0.3)
GATE_THETA = (0.3, 0.5)
K_E = (0.002, 0.01, 0.04)
TAU_E_MIN = (3.0 * 24.0 * 60.0, 7.0 * 24.0 * 60.0)
S_A = (0.25, 1.0)
K_X_GATE = (0.0, 0.01)


def jobs():
    out = []
    for s_a in S_A:
        for k_e in K_E:
            for tau_e in TAU_E_MIN:
                for k_x in K_X_GATE:
                    # Gate off: gate identically 1. Gate parameters do not enter.
                    out.append({
                        "gate_on": False, "s_A": s_a, "k_E": k_e, "tau_E": tau_e,
                        "k_x_gate": k_x, "k_G": 0.0, "tau_G": 180.0, "gate_theta": 0.5,
                    })
                    for tau_g in TAU_G_MIN:
                        for k_g in K_G:
                            for theta in GATE_THETA:
                                out.append({
                                    "gate_on": True, "s_A": s_a, "k_E": k_e, "tau_E": tau_e,
                                    "k_x_gate": k_x, "k_G": k_g, "tau_G": tau_g, "gate_theta": theta,
                                })
    return out

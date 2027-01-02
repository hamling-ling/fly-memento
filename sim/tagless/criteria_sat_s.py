"""Saturating S criteria, fixed before the run.

Built on the delayed saturating M base point. Earlier defaults stay unchanged.
use_sat_s is off by default.

Binding:
immediate unclipped component sum <= 1 after 1 trial, 5 spaced trials,
and 10 massed trials;
multi-trial immediate sum / single-trial immediate sum in 0.85-1.2;
no avoidance at the 0.8 ceiling at the sampled times;
spaced 3 h component sum < 1;
single-trial 3 h / immediate in 0.35-0.50;
5x massed / 1x memory at 3 h in 1.2-1.7;
massed/spaced, CXM/spaced, 24 h / immediate, and 7 d / immediate
all in 0.40-0.60;
gate checks; B switch;
Hirano knockdown checks with 15% pre-training B tolerance.

The stored 24 h / immediate and 7 d / immediate ratios use the clipped
immediate avoidance, as in the earlier sweeps. The unclipped versions
are reported beside them.
"""

from __future__ import annotations

from sim.tagless.criteria_delayed_sat_m import knockdown_ok
from sim.tagless.criteria_ma_swap import ANCHOR
from sim.tagless.criteria_wu_b import PINNED_AVOID, SWEEP_DT, b_switch_ok, gate_checks

# Single-trial S at the delayed-M base point, before this change.
SINGLE_TRIAL_S = 0.9835
S_MAX_FACTORS = (1.0, 1.1, 1.25, 1.5)
K_M = (0.02, 0.03, 0.04)
K_P = (0.7, 1.0, 1.3)
K_A = (0.0012, 0.0015)
K_E = (0.006, 0.007, 0.008)

BASE = {
    **ANCHOR,
    "k_M": 0.03,
    "tau_M": 120.0,
    "k_A": 0.0015,
    "tau_A": 36.0 * 60.0,
    "tau_P": 30.0,
    "M_max": 0.45,
    "k_P": 1.0,
    "use_sat_a": False,
    "A_max": 1.0,
}


def jobs():
    out = []
    for factor in S_MAX_FACTORS:
        s_max = SINGLE_TRIAL_S * factor
        for k_m in K_M:
            for k_p in K_P:
                for k_a in K_A:
                    for k_e in K_E:
                        out.append({
                            **BASE,
                            "s_max_factor": factor,
                            "S_max": s_max,
                            "k_M": k_m,
                            "k_P": k_p,
                            "k_A": k_a,
                            "k_E": k_e,
                        })
    return out

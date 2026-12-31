"""Delayed saturating M criteria, fixed before the M-only run.

Built on the M/A-swap base point. Earlier defaults stay unchanged.
use_delayed_m is off by default.

Binding:
spaced 3 h component sum < 1;
massed/spaced, CXM/spaced, 24 h / immediate, and 7 d / immediate
all in 0.40-0.60, with 24 h avoidance < 0.799;
gate checks; B switch;
Hirano knockdown checks with 15% pre-training B tolerance;
single-trial 3 h / immediate in 0.35-0.50;
single-trial immediate unclipped sum <= 1;
5x massed / 1x memory at 3 h in 1.2-1.7;
M peak after a single trial between 30 and 120 min.

k_P is fixed at 1. The swept rates are tau_P, M_max, tau_M, and k_M.
"""

from __future__ import annotations

from sim.tagless.criteria_ma_swap import ANCHOR, knockdown_ok
from sim.tagless.criteria_wu_b import PINNED_AVOID, SWEEP_DT, b_switch_ok, gate_checks

TAU_P = (15.0, 30.0, 60.0, 90.0)
M_MAX = (0.3, 0.45, 0.6)
TAU_M = (90.0, 120.0, 180.0)
K_M = (0.03, 0.05, 0.08, 0.12)
K_P = 1.0

BASE = {
    **ANCHOR,
    "k_M": 0.012,
    "tau_M": 90.0,
    "k_A": 0.0015,
    "tau_A": 36.0 * 60.0,
}


def jobs():
    out = []
    for tau_p in TAU_P:
        for m_max in M_MAX:
            for tau_m in TAU_M:
                for k_m in K_M:
                    out.append({
                        **BASE,
                        "tau_P": tau_p,
                        "M_max": m_max,
                        "tau_M": tau_m,
                        "k_M": k_m,
                        "k_P": K_P,
                        "use_sat_a": False,
                        "A_max": 1.0,
                    })
    return out

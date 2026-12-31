"""M/A swap criteria, fixed before the run.

Built on the Wu E plus B replenishment variant. Earlier defaults stay unchanged.
Wu delay and B replenishment stay fixed in the first grid.

The absolute 0.56 floor is dropped.
Binding retention: 24 h / immediate in 0.40-0.60, and 7 d / immediate
in 0.40-0.60, with 24 h avoidance < 0.799.

Also binding:
3 h spaced component sum < 1;
massed/spaced and CXM/spaced at 24 h in 0.40-0.60;
gate checks; B switch;
Hirano knockdown checks with 15% pre-training B tolerance.

Diagnostic only: single-trial 3 h / immediate, target about 0.43
from DeZazzo et al. 1999. Unclipped 3 h CXM ratio.

Anchor: the Wu+B pass point
k_E 0.007, k_EB 0.0006, tau_E 2 d, drive Crtc^2,
k_self 0.0003, n 4, tau_B 4 d, tau_crtc 6 d,
k_M 0.002, k_A 0.0015, tau_M 120 min, tau_A 48 h.
"""

from __future__ import annotations

from sim.tagless.criteria_wu_b import (
    PINNED_AVOID,
    SWEEP_DT,
    b_switch_ok,
    gate_checks,
    knockdown_ok,
)

K_M = (0.002, 0.004, 0.006, 0.008, 0.012)
TAU_M = (90.0, 120.0, 180.0)
K_A = (0.0010, 0.0012, 0.0015)
TAU_A = (36.0 * 60.0, 48.0 * 60.0)

ANCHOR = {
    "bx_mode": "e",
    "gain": 0.0006,
    "tau_crtc": 6.0 * 24.0 * 60.0,
    "k_crtc": 0.001,
    "k_in": 0.0004,
    "k_self": 0.0003,
    "bx_n": 4.0,
    "tau_B": 4.0 * 24.0 * 60.0,
    "bx_K": 0.3,
    "bx_leak": 1.0e-5,
    "e_wu_drive": "crtc2",
    "tau_E": 2.0 * 24.0 * 60.0,
    "k_E": 0.007,
}


def jobs():
    out = []
    for k_m in K_M:
        for tau_m in TAU_M:
            for k_a in K_A:
                for tau_a in TAU_A:
                    out.append({
                        **ANCHOR,
                        "k_M": k_m,
                        "tau_M": tau_m,
                        "k_A": k_a,
                        "tau_A": tau_a,
                    })
    return out

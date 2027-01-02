"""Multiwave gate criteria and grid, fixed before the run.

Same rest-onset X equation as the previous variant. The change is the
parameter range: g and tau_W are restricted so a single rest wave stays
at or below 0.5, including the wave after 10x massed. The clip on X is
left in the code as a numerical bound, but the grid is chosen so that
bound is not the mechanism that limits X.

G still follows dG/dt = k_G X (1-G) - G/tau_G. theta is placed above a
single-wave G increment, so several waves are needed. That count rule
is a model assumption.

New gate checks, replacing the end-of-training check:
max gate over the 24 h after training < 0.1 for 1x and for 10x massed;
max gate >= 0.5 for 5x spaced and 10x spaced.
3x spaced is reported as intermediate.

Other windows match the previous rest-wave sweep.
"""

from __future__ import annotations

import numpy as np

from sim.tagless.criteria_mbon_creb import (  # noqa: F401
    K_A_REP,
    SWEEP_DT,
    SWEEP_METHOD,
    passes,
    passes_core,
)

TAU_E_MIN = 7.0 * 24.0 * 60.0
PINNED_AVOID = 0.799
GATE_LOW = 0.1
GATE_OPEN = 0.5
SINGLE_WAVE_PEAK_MAX = 0.5

# (rest_g, tau_W). Chosen before the run so the 1x peak and the
# post-massed peak are both <= 0.5 at k_off 0.5 and 2.0.
WAVE = ((0.05, 5.0), (0.05, 10.0), (0.08, 5.0), (0.10, 5.0))
K_OFF = (0.5, 2.0)
K_G = (0.015, 0.03, 0.06)
TAU_G_MIN = (120.0, 360.0, 720.0)
GATE_THETA = (0.20, 0.35, 0.50)
GATE_N = (4.0, 6.0)
K_E = tuple(float(x) for x in np.geomspace(1.0e-4, 5.0e-3, 4))


def jobs():
    out = []
    for rest_g, tau_w in WAVE:
        for k_off in K_OFF:
            for k_g in K_G:
                for tau_g in TAU_G_MIN:
                    for theta in GATE_THETA:
                        for n in GATE_N:
                            for k_e in K_E:
                                out.append({
                                    "rest_g": rest_g,
                                    "tau_W": tau_w,
                                    "k_off": k_off,
                                    "k_G": k_g,
                                    "tau_G": tau_g,
                                    "gate_theta": theta,
                                    "gate_n": n,
                                    "k_E": k_e,
                                    "tau_E": TAU_E_MIN,
                                    "k_x_gate": 0.0,
                                })
    return out


def gate_checks(row: dict) -> bool:
    return (
        row["max_gate_1"] < GATE_LOW
        and row["max_gate_10m"] < GATE_LOW
        and row["max_gate_5"] >= GATE_OPEN
        and row["max_gate_10"] >= GATE_OPEN
    )

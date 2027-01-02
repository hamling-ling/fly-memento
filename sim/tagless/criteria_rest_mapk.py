"""Rest-rising MAPK gate criteria and grid, fixed before the run.

New variant on top of the MAPK-driven CREB gate. X rises during rest,
driven by the existing PKA residual. A trial resets X. No new state.
G is still driven by X. E formation stays gated. Readout stays S+M+A+E.

R = PKA is an assumption. PKA is driven by residual S, so it remains
after a trial. Its peak after one trial is a few minutes into rest,
set by tau_PKA = 3 min and tau_S = 30 min, not by a fit to the pERK peak.

Primary window, provisional: 7 d spaced / immediate in 0.40-0.60.
Yin et al. 1995 give about 0.47 at 7 days after 10 trials.
Also required: spaced 3 h sum < 1. The 0.56 floor is reported only.

Pinned: spaced avoidance at 24 h >= 0.799.
Gate open: gate(G) >= 0.5 at the end of training.
Target check: 5x spaced open, and 10x massed (10 min continuous) closed.

Main grid keeps k_x_gate = 0. A separate small grid turns k_x_gate on,
with the wave and gate fixed at the previous diagnostic neighborhood.
"""

from __future__ import annotations

import numpy as np

from sim.tagless.criteria_mbon_creb import (  # noqa: F401
    K_A_REP,
    SESSION_PLATEAU_RATIO,
    SWEEP_DT,
    SWEEP_METHOD,
    passes,
    passes_core,
)

TAU_E_MIN = 7.0 * 24.0 * 60.0
PINNED_AVOID = 0.799
GATE_OPEN = 0.5

REST_G = (0.5, 1.5, 3.0)
K_OFF = (0.5, 2.0)
TAU_W = (5.0, 15.0, 30.0)
K_G = (0.05, 0.15)
GATE_THETA = (0.45, 0.65)
GATE_N = (4.0, 6.0)
TAU_G_MIN = (180.0, 360.0)
K_E = tuple(float(x) for x in np.geomspace(1.0e-4, 5.0e-3, 4))

# Separate ARM-erasure slice. Wave and gate fixed before the run.
ARM_REST_G = 1.5
ARM_K_OFF = 2.0
ARM_TAU_W = 15.0
ARM_K_G = 0.05
ARM_THETA = 0.65
ARM_N = 6.0
ARM_TAU_G = 360.0
K_X_GATE = (0.003, 0.01, 0.03)


def jobs():
    out = []
    for rest_g in REST_G:
        for k_off in K_OFF:
            for tau_w in TAU_W:
                for k_g in K_G:
                    for theta in GATE_THETA:
                        for n in GATE_N:
                            for tau_g in TAU_G_MIN:
                                for k_e in K_E:
                                    out.append({
                                        "sweep": "main",
                                        "rest_g": rest_g,
                                        "k_off": k_off,
                                        "tau_W": tau_w,
                                        "k_G": k_g,
                                        "gate_theta": theta,
                                        "gate_n": n,
                                        "tau_G": tau_g,
                                        "k_E": k_e,
                                        "tau_E": TAU_E_MIN,
                                        "k_x_gate": 0.0,
                                    })
    return out


def arm_jobs():
    out = []
    for k_e in K_E:
        for k_x in K_X_GATE:
            out.append({
                "sweep": "arm",
                "rest_g": ARM_REST_G,
                "k_off": ARM_K_OFF,
                "tau_W": ARM_TAU_W,
                "k_G": ARM_K_G,
                "gate_theta": ARM_THETA,
                "gate_n": ARM_N,
                "tau_G": ARM_TAU_G,
                "k_E": k_e,
                "tau_E": TAU_E_MIN,
                "k_x_gate": k_x,
            })
    return out

"""Fixed-amplitude wave criteria and grid, fixed before the run.

A saturating function of PKA or S cannot meet the Pagani timing:
those residuals are still high 30 min after a trial, so X peaks late
and has not decayed. One trigger state is added. It is unused unless
mapk_rise == "fixed". Earlier defaults stay unchanged.

Pagani constraints, checked on a 1 min trial before a point enters
the grid:
- peak of X occurs 10-20 min after trial end
- X at 30 min after trial end is at most half the peak
- a 30 s trial starting 15.5 min after the first trial starts leaves
  X at or below 20% of the single-trial peak

Gate checks match the multiwave run:
24 h max gate < 0.1 for 1x and 10x massed;
24 h max gate >= 0.5 for 5x and 10x spaced.

Other windows match the previous sweeps.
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
from sim.tagless.criteria_multiwave import GATE_LOW, GATE_OPEN, PINNED_AVOID, gate_checks

TAU_E_MIN = 7.0 * 24.0 * 60.0
K_R = 4.0
K_OFF = 4.0
PEAK_LO = 10.0
PEAK_HI = 20.0
DECAY_FRAC = 0.5
RESET_FRAC = 0.2

# (tau_R, tau_W, rest_g). Filled only with sets that pass the Pagani
# checks on the model integrator. The candidate list is fixed here;
# the sweep records which candidates passed.
CANDIDATES = tuple(
    (tau_r, tau_w, g)
    for tau_r, tau_w in ((8.0, 15.0), (10.0, 10.0), (10.0, 12.0), (12.0, 10.0))
    for g in (0.08, 0.12)
)
K_G = (0.02, 0.04, 0.08)
TAU_G_MIN = (120.0, 360.0, 720.0)
GATE_THETA = (0.20, 0.35, 0.50)
GATE_N = (4.0, 6.0)
K_E = tuple(float(x) for x in np.geomspace(1.0e-4, 5.0e-3, 4))


def jobs(kinetics):
    out = []
    for tau_r, tau_w, g in kinetics:
        for k_g in K_G:
            for tau_g in TAU_G_MIN:
                for theta in GATE_THETA:
                    for n in GATE_N:
                        for k_e in K_E:
                            out.append({
                                "tau_R": tau_r,
                                "tau_W": tau_w,
                                "rest_g": g,
                                "k_off": K_OFF,
                                "k_R": K_R,
                                "k_G": k_g,
                                "tau_G": tau_g,
                                "gate_theta": theta,
                                "gate_n": n,
                                "k_E": k_e,
                                "tau_E": TAU_E_MIN,
                                "k_x_gate": 0.0,
                            })
    return out

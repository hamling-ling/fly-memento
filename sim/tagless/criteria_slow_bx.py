"""Slow-B criteria and grid, fixed before the run.

New variant on the Bx loop. bx_slow is off by default.
CRTC charging and B induction require protein synthesis.
B has an extra leak. No state variable is added beyond B and the
CRTC-phase drive.

Primary retention, provisional:
7-day / immediate in 0.40-0.60, and spaced avoidance at 24 h < 0.799.

B switch over 7 days:
max B < 0.2 after 1x and 10x massed;
max B >= 0.5 after 5x and 10x spaced.
Also required: B at 1 day after 5x spaced < 0.20, so 1-day memory
does not depend on B.

Knockdowns:
CRTC drive blocked days 1-4: 4-day avoidance <= 0.80 of unblocked.
CRTC drive blocked days 4-7: 7-day avoidance >= 0.90 of unblocked.
B blocked days 1-4: 4-day avoidance <= 0.80 of unblocked.
B blocked days 4-7: 7-day avoidance <= 0.80 of unblocked.
B blocked from before training through day 1: 1-day avoidance within
5% of unblocked.

CRTC report: drive at day 4 at least 0.30 of the day-1 drive, and
drive at day 7 at most 0.30 of the day-1 drive. Reported, not required
for the pass count.
"""

from __future__ import annotations

from sim.tagless.criteria_bx import (
    GATE_N,
    GATE_THETA,
    K_G,
    K_OFF,
    REST_G,
    TAU_G,
    TAU_R,
    TAU_W,
)
from sim.tagless.criteria_mbon_creb import K_A_REP, SWEEP_DT, SWEEP_METHOD  # noqa: F401
from sim.tagless.criteria_multiwave import PINNED_AVOID, gate_checks  # noqa: F401

BX_K = 0.3
K_CRTC = 0.001
BX_LEAK = 1.0e-5
TAU_CRTC = (4.0 * 24.0 * 60.0, 6.0 * 24.0 * 60.0)
K_IN = (0.0004, 0.0008)
K_SELF = (0.0003, 0.0006)
BX_N = (2.0, 4.0)
TAU_B = (2.0 * 24.0 * 60.0, 4.0 * 24.0 * 60.0)
K_E = (0.001, 0.003)
TAU_E = (2.0 * 24.0 * 60.0, 7.0 * 24.0 * 60.0)
OUTPUTS = (("e", 0.0005), ("e", 0.001), ("readout", 0.3), ("readout", 0.6))

B_LOW = 0.2
B_HIGH = 0.5
B_DAY1_MAX = 0.20
KD_IMPAIR = 0.80
KD_SPARE = 0.90
DAY1_TOL = 0.05


def jobs():
    out = []
    for mode, gain in OUTPUTS:
        for tau_e in TAU_E:
            for k_e in K_E:
                for tau_c in TAU_CRTC:
                    for k_in in K_IN:
                        for k_self in K_SELF:
                            for n in BX_N:
                                for tau_b in TAU_B:
                                    out.append({
                                        "bx_mode": mode,
                                        "gain": gain,
                                        "tau_E": tau_e,
                                        "k_E": k_e,
                                        "tau_crtc": tau_c,
                                        "k_crtc": K_CRTC,
                                        "k_in": k_in,
                                        "k_self": k_self,
                                        "bx_n": n,
                                        "tau_B": tau_b,
                                        "bx_K": BX_K,
                                        "bx_leak": BX_LEAK,
                                    })
    return out


def knockdown_ok(row):
    return (
        row["kd_din_4"] <= KD_IMPAIR
        and row["kd_din_7"] >= KD_SPARE
        and row["kd_b_4"] <= KD_IMPAIR
        and row["kd_b_7"] <= KD_IMPAIR
        and abs(row["kd_b_pre_1"] - 1.0) <= DAY1_TOL
    )


def b_switch_ok(row):
    return (
        row["max_B_1x"] < B_LOW
        and row["max_B_10m"] < B_LOW
        and row["max_B_5"] >= B_HIGH
        and row["max_B_10"] >= B_HIGH
        and row["B_day1_5"] < B_DAY1_MAX
    )

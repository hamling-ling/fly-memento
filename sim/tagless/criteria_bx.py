"""Bx-loop criteria and grid, fixed before the run.

Built on the fixed-wave diagnostic gate. G is near baseline by 1 day,
so the CRTC-phase drive is one slow variable charged by the gate.
B is the Bx-like maintenance state. Both are off unless use_bx_loop.

Primary retention, provisional:
7-day spaced avoidance / immediate avoidance in 0.40-0.60,
and spaced avoidance at 24 h below 0.799.
4-day / immediate is reported on the same window.

B switch, over the 7 days after training:
max B < 0.2 after 1x and after 10x massed;
max B >= 0.5 after 5x and 10x spaced.

Knockdowns, fixed before the run:
D_in blocked from day 1 to 4: 4-day avoidance <= 0.80 of unblocked.
D_in blocked from day 4 to 7: 7-day avoidance >= 0.90 of unblocked.
B blocked from day 1 to 4: 4-day avoidance <= 0.80 of unblocked.
B blocked from day 4 to 7: 7-day avoidance <= 0.80 of unblocked.
B blocked from before training through day 1: 1-day avoidance >= 0.90 of unblocked.

Output modes (a) and (b) are both model assumptions.
"""

from __future__ import annotations

from sim.tagless.criteria_mbon_creb import (  # noqa: F401
    K_A_REP,
    SWEEP_DT,
    SWEEP_METHOD,
    passes,
    passes_core,
)
from sim.tagless.criteria_multiwave import PINNED_AVOID, gate_checks

# Fixed-wave diagnostic gate.
REST_G = 0.12
TAU_R = 12.0
TAU_W = 10.0
K_OFF = 4.0
K_G = 0.02
TAU_G = 720.0
GATE_THETA = 0.35
GATE_N = 6.0

BX_K = 0.3
TAU_CRTC = 2.0 * 24.0 * 60.0
K_CRTC = (0.0005, 0.001)
K_IN = (0.002, 0.01)
K_SELF = (0.01, 0.03)
BX_N = (2.0, 4.0)
TAU_B = (6.0 * 60.0, 24.0 * 60.0)
TAU_E = (2.0 * 24.0 * 60.0, 7.0 * 24.0 * 60.0)
K_E = (0.001, 0.005)
MODES = ("e", "readout")
K_EB = (0.0005, 0.002)
W_B = (0.2, 0.5)

B_LOW = 0.2
B_HIGH = 0.5
KD_IMPAIR = 0.80
KD_SPARE = 0.90


def jobs():
    out = []
    for mode in MODES:
        gains = K_EB if mode == "e" else W_B
        for gain in gains:
            for tau_e in TAU_E:
                for k_e in K_E:
                    for k_crtc in K_CRTC:
                        for k_in in K_IN:
                            for k_self in K_SELF:
                                for n in BX_N:
                                    for tau_b in TAU_B:
                                        out.append({
                                            "bx_mode": mode,
                                            "gain": gain,
                                            "tau_E": tau_e,
                                            "k_E": k_e,
                                            "k_crtc": k_crtc,
                                            "k_in": k_in,
                                            "k_self": k_self,
                                            "bx_n": n,
                                            "tau_B": tau_b,
                                            "bx_K": BX_K,
                                            "tau_crtc": TAU_CRTC,
                                        })
    return out


def knockdown_ok(row: dict) -> bool:
    return (
        row["kd_din_4"] <= KD_IMPAIR
        and row["kd_din_7"] >= KD_SPARE
        and row["kd_b_4"] <= KD_IMPAIR
        and row["kd_b_7"] <= KD_IMPAIR
        and row["kd_b_pre_1"] >= KD_SPARE
    )


def b_switch_ok(row: dict) -> bool:
    return (
        row["max_B_1"] < B_LOW
        and row["max_B_10m"] < B_LOW
        and row["max_B_5"] >= B_HIGH
        and row["max_B_10"] >= B_HIGH
    )

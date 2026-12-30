"""M and A review criteria, fixed before the run.

Built on delayed E. Earlier defaults stay unchanged.
The pre-training B knockdown tolerance is 15%, by user decision.
The previous delayed-E sweep used 5%.

Neighborhood:
the delayed-E diagnostic point, and the 8 delayed-E points that
passed every Hirano check at the previous 5% tolerance.

Swept, because the spaced 3 h sum is mostly M and A:
k_M 0.002, 0.003, 0.004
k_A 0.0010, 0.00125, 0.0015
tau_M 120 min, 180 min
tau_A 24 h, 48 h

A_max is not swept. The MBON-E equations do not use A_max.
k_x is not swept. In this variant A erasure uses k_x_gate, which stays 0.

Primary windows stay the delayed-E windows, plus spaced 3 h sum < 1.
"""

from __future__ import annotations

import json
from pathlib import Path

from sim.tagless.criteria_delayed_e import (
    GATE_N,
    GATE_THETA,
    K_A_REP,
    K_G,
    K_OFF,
    PINNED_AVOID,
    REST_G,
    SWEEP_DT,
    TAU_G,
    TAU_R,
    TAU_W,
    b_switch_ok,
    gate_checks,
)
from sim.tagless.criteria_slow_bx import (
    KD_IMPAIR,
    KD_SPARE,
)

DAY1_TOL = 0.15
K_M = (0.002, 0.003, 0.004)
K_A = (0.0010, 0.00125, 0.0015)
TAU_M = (120.0, 180.0)
TAU_A = (24.0 * 60.0, 48.0 * 60.0)

DELAYED = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless" / "delayed_e_sweep.json"
DETAIL = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless" / "delayed_e_detail.json"

KEEP = (
    "bx_mode",
    "gain",
    "tau_E",
    "k_E",
    "tau_crtc",
    "k_crtc",
    "k_in",
    "k_self",
    "bx_n",
    "tau_B",
    "bx_K",
    "bx_leak",
)


def knockdown_ok(row):
    return (
        row["kd_din_4"] <= KD_IMPAIR
        and row["kd_din_7"] >= KD_SPARE
        and row["kd_b_4"] <= KD_IMPAIR
        and row["kd_b_7"] <= KD_IMPAIR
        and abs(row["kd_b_pre_1"] - 1.0) <= DAY1_TOL
    )


def bases():
    payload = json.loads(DELAYED.read_text())
    chosen = json.loads(DETAIL.read_text())["chosen"]
    rows = [chosen]
    for row in payload["rows"]:
        if row["knockdown"]:
            rows.append(row)
    return rows


def jobs():
    out = []
    for base in bases():
        kept = {key: base[key] for key in KEEP}
        for k_m in K_M:
            for k_a in K_A:
                for tau_m in TAU_M:
                    for tau_a in TAU_A:
                        out.append({
                            **kept,
                            "k_M": k_m,
                            "k_A": k_a,
                            "tau_M": tau_m,
                            "tau_A": tau_a,
                        })
    return out

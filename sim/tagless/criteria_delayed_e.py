"""Delayed-E criteria and grid, fixed before the run.

New variant on slow B. e_delay is off by default.
When on, E formation is driven by the gate only while the trial is off.
No new state variable.

The 18 slow-B points that passed every Hirano knockdown check are the
neighborhood. Their B parameters are kept. k_E and tau_E are swept
because the formation drive changed.

Primary retention, provisional:
7-day / immediate in 0.40-0.60, and spaced avoidance at 24 h < 0.799.

3 h component sum must be below 1.
"""

from __future__ import annotations

import json
from pathlib import Path

from sim.tagless.criteria_slow_bx import (
    GATE_N,
    GATE_THETA,
    K_A_REP,
    K_G,
    K_OFF,
    PINNED_AVOID,
    REST_G,
    SWEEP_DT,
    SWEEP_METHOD,
    TAU_G,
    TAU_R,
    TAU_W,
    b_switch_ok,
    gate_checks,
    knockdown_ok,
)

# Fixed before the sweep. The slow-B rates 0.001 and 0.003 formed E
# during training. Delayed formation needs a smaller rate if E is to
# stay small at 3 h.
K_E = (0.0002, 0.0004, 0.0006, 0.001)
TAU_E = (2.0 * 24.0 * 60.0, 7.0 * 24.0 * 60.0)

SLOW_BX = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless" / "slow_bx_sweep.json"

KEEP = (
    "bx_mode",
    "gain",
    "tau_crtc",
    "k_crtc",
    "k_in",
    "k_self",
    "bx_n",
    "tau_B",
    "bx_K",
    "bx_leak",
)


def neighborhood():
    rows = json.loads(SLOW_BX.read_text())["rows"]
    return [row for row in rows if row["knockdown"]]


def jobs():
    out = []
    for base in neighborhood():
        kept = {key: base[key] for key in KEEP}
        for tau_e in TAU_E:
            for k_e in K_E:
                out.append({**kept, "tau_E": tau_e, "k_E": k_e})
    return out

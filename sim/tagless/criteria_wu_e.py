"""Wu-window E criteria and grid, fixed before the run.

New variant on delayed E and the MA review. e_wu is off by default.
E formation is driven by the CRTC-phase drive after the trial ends.
No new state variable.

The unclipped 3 h CXM ratio is reported and is not a pass criterion.
The previous 0.80 floor is counted only for comparison.

Binding pass:
3 h component sum < 1;
massed/spaced 24 h in 0.40-0.60;
CXM/spaced 24 h in 0.40-0.60;
7 d / immediate in 0.40-0.60 and 24 h avoidance < 0.799;
gate checks;
Hirano knockdown checks with 15% pre-training B tolerance;
B switch;
0.56 floor, reported and required while spaced 24 h avoidance can still
sit near that value.

Neighborhood: the 8 delayed-E points that passed Hirano checks at 5%,
with the MA-review near-pass rates
k_M 0.002, k_A 0.0015, tau_M 120 min, tau_A 48 h.
"""

from __future__ import annotations

import json
from pathlib import Path

from sim.tagless.criteria_ma_review import DAY1_TOL, knockdown_ok
from sim.tagless.criteria_delayed_e import (
    PINNED_AVOID,
    SWEEP_DT,
    b_switch_ok,
    gate_checks,
)

K_M = 0.002
K_A = 0.0015
TAU_M = 120.0
TAU_A = 48.0 * 60.0
K_E = (0.001, 0.002, 0.004, 0.008)
TAU_E = (2.0 * 24.0 * 60.0, 7.0 * 24.0 * 60.0)
DRIVES = ("crtc", "crtc2")

DELAYED = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless" / "delayed_e_sweep.json"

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


def bases():
    rows = json.loads(DELAYED.read_text())["rows"]
    return [row for row in rows if row["knockdown"]]


def jobs():
    out = []
    for base in bases():
        kept = {key: base[key] for key in KEEP}
        for drive in DRIVES:
            for tau_e in TAU_E:
                for k_e in K_E:
                    out.append({
                        **kept,
                        "e_wu_drive": drive,
                        "tau_E": tau_e,
                        "k_E": k_e,
                        "k_M": K_M,
                        "k_A": K_A,
                        "tau_M": TAU_M,
                        "tau_A": TAU_A,
                    })
    return out

"""Wu E plus B replenishment criteria, fixed before the run.

New variant. e_wu_b is off by default.
Formation uses the CRTC-phase drive, multiplied by the gate so it slows
as the gate closes. Replenishment from B starts after E exceeds 0.15.
A B block does not freeze the CRTC-phase drive.
Readout stays S+M+A+E.

Binding pass:
3 h component sum < 1;
massed/spaced and CXM/spaced at 24 h in 0.40-0.60;
7 d / immediate in 0.40-0.60 and 24 h avoidance < 0.799;
gate checks; B switch;
Hirano knockdown checks with 15% pre-training B tolerance.

The 0.56 floor is reported and is not binding.
The unclipped 3 h CXM ratio is diagnostic only.

Neighborhood: the 8 delayed-E knockdown points, with
k_M 0.002, k_A 0.0015, tau_M 120 min, tau_A 48 h.
"""

from __future__ import annotations

import json
from pathlib import Path

from sim.tagless.criteria_ma_review import knockdown_ok
from sim.tagless.criteria_delayed_e import PINNED_AVOID, SWEEP_DT, b_switch_ok, gate_checks

K_M = 0.002
K_A = 0.0015
TAU_M = 120.0
TAU_A = 48.0 * 60.0
K_E = (0.005, 0.006, 0.007)
K_EB = (0.0006, 0.0008, 0.0010)
TAU_E = (2.0 * 24.0 * 60.0, 7.0 * 24.0 * 60.0)
DRIVES = ("crtc", "crtc2")
E_REPL_HALF = 0.15

DELAYED = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless" / "delayed_e_sweep.json"

KEEP = (
    "bx_mode",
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
        kept["bx_mode"] = "e"
        for drive in DRIVES:
            for tau_e in TAU_E:
                for k_e in K_E:
                    for k_eb in K_EB:
                        out.append({
                            **kept,
                            "gain": k_eb,
                            "e_wu_drive": drive,
                            "tau_E": tau_e,
                            "k_E": k_e,
                            "k_M": K_M,
                            "k_A": K_A,
                            "tau_M": TAU_M,
                            "tau_A": TAU_A,
                        })
    return out

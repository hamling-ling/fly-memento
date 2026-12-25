"""Robot presentation mapped onto the tagless coincidence drive."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from brain.tagless import constants as C
from brain.tagless.ode import (
    SynapseState,
    avoidance_from_total,
    baseline_params,
    improved_params,
    rest_intervals,
    run_protocol,
    step_synapse,
)

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def _eligibility_protocol(params, rest, colour, n=12, tau_e=2.0, dt=0.05, hold=24 * 60, shock_pulses=False):
    state = SynapseState()
    e = 0.0

    def advance(dur, colour_on, shock_on):
        nonlocal e
        steps = int(max(1, np.ceil(dur / dt - 1e-12)))
        h = dur / steps
        for _ in range(steps):
            decay = np.exp(-h / tau_e)
            e = e * decay + (1.0 - decay) * (1.0 if colour_on else 0.0)
            if shock_pulses:
                cs = e if shock_on else 0.0
            else:
                cs = e if colour_on else 0.0
            step_synapse(state, h, cs, params, reward=False, block_d=False)

    for i in range(n):
        if shock_pulses:
            t = 0.0
            next_shock = 0.0
            while t < colour - 1e-12:
                shock = t + 1e-9 >= next_shock
                step = min(dt, colour - t)
                advance(step, True, shock)
                t += step
                if shock:
                    next_shock += C.ROBOT_SHOCK_EVERY_MIN
        else:
            advance(colour, True, True)
        if i < n - 1 and rest > 0.0:
            advance(rest, False, False)
    advance(hold, False, False)
    total = state.expressed(params)
    return {"L": state.L, "A": state.A, "avoid": avoidance_from_total(total), "total": total}


def compare(params):
    mapped_spaced = run_protocol(rest_intervals(12, 15.0), params=params, hold_min=24 * 60)
    mapped_massed = run_protocol(rest_intervals(12, 2.0), params=params, hold_min=24 * 60)
    elig_1min_spaced = _eligibility_protocol(params, rest=15.0, colour=1.0)
    elig_1min_massed = _eligibility_protocol(params, rest=0.0, colour=1.0)
    elig_20_spaced = _eligibility_protocol(params, rest=15.0, colour=20.0, shock_pulses=True)
    elig_20_massed = _eligibility_protocol(params, rest=2.0, colour=20.0, shock_pulses=True)
    return {
        "eligibility_1min": {
            "spaced_L": elig_1min_spaced["L"],
            "massed_L": elig_1min_massed["L"],
            "spaced_over_massed": elig_1min_spaced["L"] / max(elig_1min_massed["L"], 1e-12),
        },
        "eligibility_20min_pulses": {
            "spaced_L": elig_20_spaced["L"],
            "massed_L": elig_20_massed["L"],
            "spaced_over_massed": elig_20_spaced["L"] / max(elig_20_massed["L"], 1e-12),
            "spaced_avoid": elig_20_spaced["avoid"],
            "massed_avoid": elig_20_massed["avoid"],
        },
        "mapped_1min_cs": {
            "spaced_L": mapped_spaced["L"],
            "massed_L": mapped_massed["L"],
            "spaced_over_massed": mapped_spaced["L"] / max(mapped_massed["L"], 1e-12),
            "spaced_avoid": mapped_spaced["avoid"],
            "massed_avoid": mapped_massed["avoid"],
        },
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "baseline": compare(baseline_params()),
        "improved": compare(improved_params()),
        "note": (
            "Robot colour lasts 20 biological minutes and shocks arrive every 1.2 min. "
            "The fly ruler is a 1 min coincidence pulse. Mapping keeps the scheduled rest "
            "and replaces each robot cycle with that 1 min pulse."
        ),
    }
    (OUT / "robot_protocol.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

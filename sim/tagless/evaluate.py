"""Reproduce baseline numbers and score the improved model.

    python3 -m sim.tagless.evaluate
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from brain.tagless import constants as C
from brain.tagless.model import TaglessBrain
from brain.tagless.ode import (
    baseline_params,
    improved_params,
    massed_intervals,
    once_intervals,
    rest_intervals,
    run_protocol,
    spaced_intervals,
)
from brain.tagless.protocol import train_massed_continuous, train_punish, train_reward

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"
SEEDS = tuple(range(20))


def _ode_table(params, dt=C.DT_MIN):
    rows = {}
    specs = {
        "spaced": (spaced_intervals(), {}),
        "massed": (massed_intervals(), {}),
        "once": (once_intervals(), {}),
        "spaced_cxm": (spaced_intervals(), {"protein_synthesis": False}),
        "reward": (once_intervals(), {"reward": True}),
    }
    for name, (iv, kw) in specs.items():
        p = params.copy(protein_synthesis=kw.get("protein_synthesis", True))
        rows[name] = run_protocol(iv, params=p, reward=kw.get("reward", False), hold_min=24 * 60, dt=dt)
    rows["reward_block_early"] = run_protocol(
        once_intervals(), params=params, reward=True, hold_min=24 * 60, dt=dt, block=(1.0, 61.0)
    )
    rows["reward_block_late"] = run_protocol(
        once_intervals(),
        params=params,
        reward=True,
        hold_min=24 * 60,
        dt=dt,
        block=(1.0 + 22 * 60.0, 1.0 + 24 * 60.0),
    )
    return rows


def _retention(params, hours=(1, 3, 6, 24, 72, 168), dt=C.DT_MIN):
    out = []
    for h in hours:
        sp = run_protocol(spaced_intervals(), params=params, hold_min=h * 60, dt=dt)
        ma = run_protocol(massed_intervals(), params=params, hold_min=h * 60, dt=dt)
        cx = run_protocol(
            spaced_intervals(),
            params=params.copy(protein_synthesis=False),
            hold_min=h * 60,
            dt=dt,
        )
        out.append(
            {
                "hours": h,
                "spaced": sp["avoid"],
                "massed": ma["avoid"],
                "cxm": cx["avoid"],
                "cxm_ratio": cx["avoid"] / max(sp["avoid"], 1e-12),
                "massed_ratio": ma["avoid"] / max(sp["avoid"], 1e-12),
            }
        )
    return out


def _brain_table(improved: bool):
    rows = {k: [] for k in ("spaced", "massed", "once", "cxm", "reward", "blue")}
    overlaps = []
    for seed in SEEDS:
        red = C.CS_PLUS_HUE
        blue = C.CS_MINUS_HUE
        b = TaglessBrain(seed, improved=improved)
        overlaps.append(float(np.logical_and(b.code.kenyon(red) > 0, b.code.kenyon(blue) > 0).sum()))

        spaced = TaglessBrain(seed, improved=improved)
        train_punish(spaced, red, C.N_TRIALS, C.REST_SPACED)
        spaced.hold(24)
        rows["spaced"].append(spaced.readout(red))
        rows["blue"].append(spaced.readout(blue)["avoid"])

        massed = TaglessBrain(seed, improved=improved)
        train_massed_continuous(massed, red)
        massed.hold(24)
        rows["massed"].append(massed.readout(red))

        once = TaglessBrain(seed, improved=improved)
        train_punish(once, red, 1, 0.0)
        once.hold(24)
        rows["once"].append(once.readout(red))

        cxm = TaglessBrain(seed, improved=improved)
        cxm.set_protein_synthesis(False)
        train_punish(cxm, red, C.N_TRIALS, C.REST_SPACED)
        cxm.hold(24)
        rows["cxm"].append(cxm.readout(red))

        rew = TaglessBrain(seed, improved=improved)
        train_reward(rew, red)
        rew.hold(24)
        rows["reward"].append(rew.readout(red))

    def mean_key(items, key):
        return float(np.mean([item[key] for item in items]))

    return {
        "spaced_avoid": mean_key(rows["spaced"], "avoid"),
        "spaced_A": mean_key(rows["spaced"], "A"),
        "spaced_L": mean_key(rows["spaced"], "L"),
        "spaced_total": mean_key(rows["spaced"], "total"),
        "massed_avoid": mean_key(rows["massed"], "avoid"),
        "massed_A": mean_key(rows["massed"], "A"),
        "massed_L": mean_key(rows["massed"], "L"),
        "once_avoid": mean_key(rows["once"], "avoid"),
        "cxm_avoid": mean_key(rows["cxm"], "avoid"),
        "cxm_A": mean_key(rows["cxm"], "A"),
        "reward_approach": mean_key(rows["reward"], "approach"),
        "blue_avoid": float(np.mean(rows["blue"])),
        "overlap": float(np.mean(overlaps)),
        "n_seeds": len(SEEDS),
    }


def _yin(params):
    rest_curve = []
    for rest in (0, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120):
        r = run_protocol(rest_intervals(10, rest), params=params, hold_min=7 * 24 * 60)
        rest_curve.append({"rest": rest, "L": r["L"], "avoid": r["avoid"]})
    session_curve = []
    for n in (1, 2, 3, 5, 8, 10, 12, 15, 20):
        iv = once_intervals() if n == 1 else rest_intervals(n, 15.0)
        r = run_protocol(iv, params=params, hold_min=7 * 24 * 60)
        session_curve.append({"sessions": n, "L": r["L"], "avoid": r["avoid"]})
    return {"rest": rest_curve, "sessions": session_curve}


def _candidates():
    """Score the CXM-time-course candidates on the single-synapse model."""
    base = baseline_params()
    specs = {
        "baseline": base,
        "delay_L_180": base.copy(tau_mature=180.0),
        "delay_L_300": base.copy(tau_mature=300.0),
        "slow_exclusivity_180": base.copy(tau_E=180.0),
        "delay_L_and_slow_exclusivity": base.copy(tau_mature=300.0, tau_E=180.0),
        "mtm_90": improved_params(),
    }
    out = {}
    for name, params in specs.items():
        sp3 = run_protocol(spaced_intervals(), params=params, hold_min=3 * 60)
        cx3 = run_protocol(spaced_intervals(), params=params.copy(protein_synthesis=False), hold_min=3 * 60)
        sp = run_protocol(spaced_intervals(), params=params, hold_min=24 * 60)
        ma = run_protocol(massed_intervals(), params=params, hold_min=24 * 60)
        cx = run_protocol(spaced_intervals(), params=params.copy(protein_synthesis=False), hold_min=24 * 60)
        out[name] = {
            "avoid_3_spaced": sp3["avoid"],
            "avoid_3_cxm": cx3["avoid"],
            "cxm_ratio_3": cx3["avoid"] / max(sp3["avoid"], 1e-12),
            "avoid_24_spaced": sp["avoid"],
            "avoid_24_massed": ma["avoid"],
            "avoid_24_cxm": cx["avoid"],
            "massed_spaced_24": ma["avoid"] / max(sp["avoid"], 1e-12),
            "cxm_ratio_24": cx["avoid"] / max(sp["avoid"], 1e-12),
        }
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = baseline_params()
    imp = improved_params()
    payload = {
        "baseline_ode": _ode_table(base),
        "improved_ode": _ode_table(imp),
        "baseline_retention": _retention(base),
        "improved_retention": _retention(imp),
        "baseline_brain": _brain_table(False),
        "improved_brain": _brain_table(True),
        "yin_baseline": _yin(base),
        "yin_improved": _yin(imp),
        "candidates": _candidates(),
        "owner_targets": {
            "spaced": {"A": 0.158, "L": 0.603, "avoid": 0.609},
            "massed": {"A": 0.214, "L": 0.142, "avoid": 0.285},
            "once_avoid": 0.023,
            "reward_approach": 0.131,
            "block_early": 0.029,
            "block_late": 0.131,
            "cxm": {"A": 0.321, "avoid": 0.257},
            "cxm_ratio": {"3h": 0.50, "24h": 0.42, "72h": 0.23},
        },
    }
    # JSON cannot hold nothing exotic; drop nothing.
    (OUT / "metrics.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps({
        "baseline_spaced_avoid": payload["baseline_ode"]["spaced"]["avoid"],
        "baseline_cxm_3h": payload["baseline_retention"][1]["cxm_ratio"],
        "improved_cxm_3h": payload["improved_retention"][1]["cxm_ratio"],
        "improved_cxm_24h": payload["improved_retention"][3]["cxm_ratio"],
        "brain_blue_ratio": payload["baseline_brain"]["blue_avoid"] / payload["baseline_brain"]["spaced_avoid"],
    }, indent=2))


if __name__ == "__main__":
    main()

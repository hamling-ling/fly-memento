"""Reproduce the membrane-tag model numbers.

    python3 -m sim.nextgen_eval
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from brain.nextgen import constants as C
from brain.nextgen.brain import NextBrain
from brain.nextgen.connectome import build_network
from brain.nextgen.electrical import run_episode
from brain.nextgen.protocol import train_long, train_punish, train_reward
from brain.nextgen.sensory import pn_drive
from brain.nextgen.stage1 import Stage1Brain
from sim.retention_stats import endpoint

OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "membrane_tag"
SEEDS = (0, 1, 2, 3, 4)


def _avoid_index(brain, naive, hue):
    trained = brain.readout(hue)
    base = naive.readout(hue)
    return (base["approach_u"] - trained["approach_u"]) / max(base["approach_u"], 1e-6)


def _approach_index(brain, naive, hue):
    trained = brain.readout(hue)
    base = naive.readout(hue)
    return (base["avoid_u"] - trained["avoid_u"]) / max(base["avoid_u"], 1e-6)


def _hold(brain, hours):
    brain.sense(None, 0.0)
    if hours > 0.0:
        brain.advance(hours * 60.0)


def stage0():
    rows = []
    for seed in range(4):
        for rest, name in ((15.0, "spaced"), (2.0, "massed")):
            got = endpoint(seed, rest)
            rows.append(
                {
                    "seed": seed,
                    "protocol": name,
                    "LTM24": got["24"]["LTM"],
                    "ARM24": got["24"]["ARM"],
                    "alpha24": got["24"]["alpha"],
                    "LTM72": got["72"]["LTM"],
                    "alpha72": got["72"]["alpha"],
                }
            )
    return rows


def representation(n_kc, apl_on=True, shuffle=None, seed=0):
    net = build_network(n_kc=n_kc, seed=seed, shuffle=shuffle)
    blue = run_episode(net, pn_drive(net["pn_type"], C.CS_BLUE_HUE, 0.5), apl_on=apl_on, seed=seed)
    red = run_episode(net, pn_drive(net["pn_type"], C.CS_RED_HUE, 0.5), apl_on=apl_on, seed=seed)
    b = blue["kc_rate"] > 0
    r = red["kc_rate"] > 0
    union = np.logical_or(b, r).sum()
    return {
        "n_kc": net["n_kc"],
        "apl_on": apl_on,
        "shuffle": shuffle,
        "frac_blue": blue["frac_active"],
        "frac_red": red["frac_active"],
        "jaccard": float(np.logical_and(b, r).sum() / union) if union else 0.0,
        "table_bytes": net["table_bytes"],
    }


def train_and_score(seed, rest, hours=24.0, **kwargs):
    naive = NextBrain(seed, **kwargs)
    brain = NextBrain(seed, **kwargs)
    train_punish(brain, rest)
    immediate = {
        "avoid_blue": _avoid_index(brain, naive, C.CS_BLUE_HUE),
        "avoid_red": _avoid_index(brain, naive, C.CS_RED_HUE),
        "S": brain.readout(C.CS_BLUE_HUE)["S"],
        "ARM": brain.readout(C.CS_BLUE_HUE)["ARM"],
        "LTM": brain.readout(C.CS_BLUE_HUE)["LTM"],
        "shocks": brain.n_shocks,
    }
    _hold(brain, hours)
    late = brain.readout(C.CS_BLUE_HUE)
    immediate.update(
        {
            "avoid_blue_late": _avoid_index(brain, naive, C.CS_BLUE_HUE),
            "LTM_late": late["LTM"],
            "ARM_late": late["ARM"],
            "S_late": late["S"],
        }
    )
    return immediate


def _pam_duration(brain, step=1.0, limit=400.0):
    """Minutes of rest until PAM falls to 0.05. The brain is not given a rest label."""
    brain.sense(None, 0.0)
    elapsed = 0.0
    while brain.pam > 0.05 and elapsed < limit:
        brain.advance(step)
        elapsed += step
    return elapsed


def reward_loop_trace(seed=0, minutes=180.0, step=1.0, loop_feedback=True):
    """PAM and MBON-alpha1 after one red reward, sampled during rest."""
    brain = NextBrain(seed, loop_feedback=loop_feedback)
    train_reward(brain)
    brain.sense(None, 0.0)
    rows = [
        {
            "minute": 0.0,
            "pam": float(brain.pam),
            "mbon_a1": float(brain.mbon_a1),
        }
    ]
    elapsed = 0.0
    while elapsed < minutes - 1e-12:
        brain.advance(step)
        elapsed += step
        rows.append(
            {
                "minute": float(elapsed),
                "pam": float(brain.pam),
                "mbon_a1": float(brain.mbon_a1),
            }
        )
    return rows


def reward_score(seed=0, hours=24.0):
    naive = NextBrain(seed)
    brain = NextBrain(seed)
    train_reward(brain)
    out = {
        "approach_red": _approach_index(brain, naive, C.CS_RED_HUE),
        "approach_blue": _approach_index(brain, naive, C.CS_BLUE_HUE),
        "LTM_pam": brain.readout(C.CS_RED_HUE)["LTM_pam"],
        "pam_after_train": float(brain.pam),
    }
    out["pam_duration_min"] = _pam_duration(brain)
    # Duration measurement already advanced the clock. Finish the 24 h hold.
    held = out["pam_duration_min"]
    if held < hours * 60.0:
        _hold(brain, hours - held / 60.0)
    out["approach_red_late"] = _approach_index(brain, naive, C.CS_RED_HUE)
    out["approach_blue_late"] = _approach_index(brain, naive, C.CS_BLUE_HUE)
    out["LTM_pam_late"] = brain.readout(C.CS_RED_HUE)["LTM_pam"]
    blocked = NextBrain(seed, protein_synthesis=False)
    train_reward(blocked)
    _hold(blocked, hours)
    out["cxm_approach_red_late"] = _approach_index(blocked, naive, C.CS_RED_HUE)
    out["cxm_LTM_pam_late"] = blocked.readout(C.CS_RED_HUE)["LTM_pam"]
    cut = NextBrain(seed, loop_feedback=False)
    train_reward(cut)
    out["loop_cut_approach_red"] = _approach_index(cut, naive, C.CS_RED_HUE)
    out["loop_cut_pam_duration_min"] = _pam_duration(cut)
    _hold(cut, hours - out["loop_cut_pam_duration_min"] / 60.0)
    out["loop_cut_approach_red_late"] = _approach_index(cut, naive, C.CS_RED_HUE)
    out["loop_cut_LTM_pam_late"] = cut.readout(C.CS_RED_HUE)["LTM_pam"]
    return out


def retention_curve(seed, rest, hours, **kwargs):
    naive = NextBrain(seed, **kwargs)
    brain = NextBrain(seed, **kwargs)
    train_punish(brain, rest)
    rows = []
    elapsed = 0.0
    for hour in hours:
        _hold(brain, hour - elapsed)
        elapsed = hour
        got = brain.readout(C.CS_BLUE_HUE)
        rows.append(
            {
                "hour": hour,
                "S": got["S"],
                "ARM": got["ARM"],
                "LTM": got["LTM"],
                "protein": got["protein"],
                "mrna": got["mrna"],
                "creb": got["creb"],
                "tag": got["tag"],
                "avoid": _avoid_index(brain, naive, C.CS_BLUE_HUE),
            }
        )
    return rows


def stage1_score(seed, rest):
    brain = Stage1Brain(seed)
    for cycle in range(C.N_CYCLES):
        brain.sense(C.CS_BLUE_HUE, 0.5)
        brain.advance(C.CS_MIN)
        # Stage 1 uses the same shock count, delivered by the experimenter.
        for _ in range(C.SHOCKS_PER_CS):
            brain.punish()
            brain.advance(C.CS_MIN / C.SHOCKS_PER_CS)
        brain.sense(C.CS_RED_HUE, 0.5)
        brain.advance(C.CS_MIN)
        if cycle < C.N_CYCLES - 1 and rest > 0.0:
            brain.sense(None, 0.0)
            brain.advance(rest)
    brain.sense(None, 0.0)
    brain.advance(24 * 60)
    return brain.readout(C.CS_BLUE_HUE)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"seeds": list(SEEDS), "stage0": stage0()}
    report["representation"] = [
        representation(512),
        representation(1024),
        representation(None),
        representation(512, apl_on=False),
        representation(512, shuffle="pn_kc"),
    ]
    main_rows = []
    for seed in SEEDS:
        for rest, name in ((C.ITI_SPACED_MIN, "spaced"), (C.ITI_MASSED_MIN, "massed")):
            row = train_and_score(seed, rest)
            row["seed"] = seed
            row["protocol"] = name
            main_rows.append(row)
            print(name, seed, "LTM24", round(row["LTM_late"], 3), "avoid", round(row["avoid_blue"], 3), flush=True)
    report["main"] = main_rows
    report["tau_sweep"] = {}
    for tau in (30.0, 60.0, 120.0, 180.0):
        report["tau_sweep"][str(int(tau))] = {
            "spaced": train_and_score(0, 15.0, tau_tag=tau)["LTM_late"],
            "massed": train_and_score(0, 0.0, tau_tag=tau)["LTM_late"],
        }
        print("tau", tau, report["tau_sweep"][str(int(tau))], flush=True)
    report["reward"] = reward_score(0)
    print("reward", report["reward"], flush=True)
    report["reward_loop_trace"] = {
        "closed": reward_loop_trace(0, loop_feedback=True),
        "loop_cut": reward_loop_trace(0, loop_feedback=False),
    }

    hours = [0, 1, 3, 6, 12, 24]
    report["curve_spaced"] = retention_curve(0, 15.0, hours)
    report["curve_massed"] = retention_curve(0, 0.0, hours)
    report["curve_cxm"] = retention_curve(0, 15.0, hours, protein_synthesis=False)
    report["curve_spaced_tag60"] = retention_curve(0, 15.0, [24], tau_tag=60.0)
    report["curve_massed_tag60"] = retention_curve(0, 0.0, [24], tau_tag=60.0)
    report["chi_spaced"] = train_and_score(0, 15.0, chi_mode="quiet")
    report["chi_massed"] = train_and_score(0, 0.0, chi_mode="quiet")
    report["long_spaced"] = None
    # Long protocol, same constants.
    for rest, key in ((15.0, "long_spaced"), (2.0, "long_massed")):
        naive = NextBrain(0)
        brain = NextBrain(0)
        train_long(brain, rest)
        _hold(brain, 24)
        report[key] = {
            "LTM": brain.readout(C.CS_BLUE_HUE)["LTM"],
            "avoid": _avoid_index(brain, naive, C.CS_BLUE_HUE),
        }
        print(key, report[key], flush=True)

    report["shuffle"] = {}
    for shuffle in (None, "pn_kc", "kc_apl", "kc_mbon"):
        row = train_and_score(0, 15.0, shuffle=shuffle)
        report["shuffle"][str(shuffle)] = row
        print("shuffle", shuffle, "avoid", round(row["avoid_blue"], 3), "LTM", round(row["LTM_late"], 3), flush=True)
    report["apl_off"] = train_and_score(0, 15.0, apl_on=False)
    report["n1024"] = train_and_score(0, 15.0, n_kc=1024)
    report["stage1_spaced"] = stage1_score(0, 15.0)
    report["stage1_massed"] = stage1_score(0, 0.0)

    path = OUT / "metrics.json"
    path.write_text(json.dumps(report, indent=2, default=float))
    print("wrote", path)
    return report


if __name__ == "__main__":
    main()

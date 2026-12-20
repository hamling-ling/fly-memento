"""Cross effects between the punishment and reward pathways, and the
untrained colour, for seeds 0..19 at compression 5.

Punishment training is ``sim.retention_stats.train`` (5 trials of blue then
red, punishment during blue). Retention time 0 is the end of the last
trial. The reward protocol is ``sim.valence.train_reward``: red is viewed
for 4 biological minutes, then one reward pulse.

The eligibility check repeats the same training, but at the start of each
blue presentation after the first trial it sets the eligibility of the
Kenyon cells that respond to red and not to blue to 0.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.constants import PROTOCOL
from sim import retention_stats as rs
from sim import reward_stats as rw
from sim.valence import train_reward

SEEDS = list(range(20))


def _masks(brain):
    red, _ = brain.mb.kenyon(rs.RED)
    blue, _ = brain.mb.kenyon(rs.BLUE)
    return red > 0, blue > 0


def _readout(brain):
    avoid_red, approach_red, _ = brain.mb.valence(rs.RED)
    avoid_blue, approach_blue, _ = brain.mb.valence(rs.BLUE)
    mb = brain.mb
    red, blue = _masks(brain)
    red_only = red & ~blue
    ppl = mb.S + mb.A + mb.L
    clamp = lambda x: min(1.0, max(0.0, float(x)))
    return {
        "alpha_red": clamp(avoid_red),
        "alpha_blue": clamp(avoid_blue),
        "beta_red": clamp(approach_red),
        "beta_blue": clamp(approach_blue),
        "reward_trace_max": float(max(mb.R_S.max(), mb.R_L.max(), mb.R_tag.max())),
        "punish_trace_max": float(max(mb.S.max(), mb.A.max(), mb.L.max())),
        "n_shared": int((red & blue).sum()),
        "n_red": int(red.sum()),
        "n_blue": int(blue.sum()),
        "ppl_red_only": [float(ppl[c, red_only].mean()) for c in range(ppl.shape[0])] if red_only.any() else [],
    }


def punishment_job(args):
    seed, rest = args
    brain = rs.train(seed, rest)
    out = {"0": _readout(brain)}
    rs._advance(brain, 10.0 / 60.0, False)
    out["10min"] = _readout(brain)
    rs._advance(brain, 24.0 - 10.0 / 60.0, False)
    out["24h"] = _readout(brain)
    return seed, out


def reward_job(seed):
    brain = rw._brain(seed)
    train_reward(brain, rw.REWARD_HUE)
    return seed, _readout(brain)


def eligibility_check(seed, rest, zero_red_only):
    """Same schedule as ``retention_stats.train``; optionally remove the
    eligibility carried by red-only Kenyon cells into each blue presentation."""
    brain = rs._brain(seed)
    rest_eligibility = []
    shock_eligibility = []
    for trial in range(5):
        brain.begin_cycle()
        red, blue = _masks(brain)
        red_only = red & ~blue
        if zero_red_only and trial > 0:
            brain.mb.eligibility[red_only] = 0.0
        dt = rs._robot_dt()
        steps = int(round(PROTOCOL["blue"] / rs.BIO_DT))
        every = int(round(PROTOCOL["punish_every"] / rs.BIO_DT))
        start = int(round(PROTOCOL["in_view"] / rs.BIO_DT))
        for i in range(steps):
            if i >= start and (i - start) % every == 0:
                brain.request_shock()
                if i == start and trial > 0:
                    shock_eligibility.append(float(brain.mb.eligibility[red_only].mean()))
            brain.step(rs.BLUE, rs.BLUE, dt, in_train=True)
        rs._phase(brain, rs.RED, PROTOCOL["red"], False, False)
        brain.end_cycle()
        if trial < 4:
            red, blue = _masks(brain)
            red_only = red & ~blue
            before = float(brain.mb.eligibility[red_only].mean())
            rs._rest(brain, rest, False)
            rest_eligibility.append((before, float(brain.mb.eligibility[red_only].mean())))
    out = _readout(brain)
    out["rest_eligibility"] = rest_eligibility
    out["first_shock_eligibility"] = shock_eligibility
    return out


def _mean_sd(values):
    arr = np.asarray(values, dtype=float)
    return f"{arr.mean():.3f} ± {arr.std(ddof=1):.3f} [{arr.min():.3f}, {arr.max():.3f}]"


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        trained = {}
        for name, rest in (("spaced", PROTOCOL["rest_spaced"]), ("massed", PROTOCOL["rest_massed"])):
            rows = dict(pool.map(punishment_job, [(s, rest) for s in SEEDS]))
            trained[name] = [rows[s] for s in SEEDS]
        rows = dict(pool.map(reward_job, SEEDS))
        rewarded = [rows[s] for s in SEEDS]

    shared = [r["0"]["n_shared"] for r in trained["spaced"]]
    print("shared KCs per seed:", shared)
    print("KCs per colour:", sorted({r["0"]["n_red"] for r in trained["spaced"]}),
          sorted({r["0"]["n_blue"] for r in trained["spaced"]}))
    for name in ("spaced", "massed"):
        print(f"== punishment, {name}")
        for t in ("0", "10min", "24h"):
            rows = [r[t] for r in trained[name]]
            print(f"  {t}: reward trace max {max(r['reward_trace_max'] for r in rows):.6f}")
            for key in ("beta_red", "beta_blue", "alpha_red", "alpha_blue"):
                print(f"    {key}: {_mean_sd([r[key] for r in rows])}")
        print("  alpha_red per seed at 0:", [round(r["0"]["alpha_red"], 3) for r in trained[name]])
        print("  red-only S+ARM+LTM per compartment at 0:",
              [[round(x, 3) for x in r["0"]["ppl_red_only"]] for r in trained[name]])
    print("== reward on red")
    print(f"  punishment trace max {max(r['punish_trace_max'] for r in rewarded):.6f}")
    for key in ("alpha_red", "alpha_blue", "beta_red", "beta_blue"):
        print(f"    {key}: {_mean_sd([r[key] for r in rewarded])}")
    print("  beta_blue / beta_red:", [round(r["beta_blue"] / r["beta_red"], 3) for r in rewarded])

    for name, rest in (("spaced", PROTOCOL["rest_spaced"]), ("massed", PROTOCOL["rest_massed"])):
        print(f"== eligibility check, {name}")
        base = [eligibility_check(s, rest, False) for s in SEEDS]
        zero = [eligibility_check(s, rest, True) for s in SEEDS]
        print("  red-only eligibility before/after rest, seed 0:",
              [(round(a, 4), round(b, 4)) for a, b in base[0]["rest_eligibility"]])
        print("  red-only eligibility at first shock of later trials, seed 0:",
              [round(x, 4) for x in base[0]["first_shock_eligibility"]])
        print("  unchanged alpha_red:", [round(r["alpha_red"], 3) for r in base])
        print("  red-only eligibility zeroed, alpha_red:", [round(r["alpha_red"], 3) for r in zero])
        print("  red-only eligibility zeroed, red-only S+ARM+LTM max:",
              round(max((max(r["ppl_red_only"]) if r["ppl_red_only"] else 0.0) for r in zero), 6))
        print("  red-only eligibility zeroed, alpha_blue:", _mean_sd([r["alpha_blue"] for r in zero]))


if __name__ == "__main__":
    main()

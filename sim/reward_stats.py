"""Multi-seed retention of one PAM reward.

The pairing matches ``sim.valence.train_reward`` and Table 3: red is viewed
for 4 biological minutes, then one reward pulse. Time 0 is that pulse.
Seeds 0..19 use oscillator set ``seed % 4``. Compression is 5. Retention
advances with the exact idle used by ``sim.retention_stats``.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.brain import Brain
from brain.coding import pn_code
from brain.constants import CS_MINUS_HUE, CS_PLUS_HUE, DEFAULT_COMPRESSION
from brain.sets import NORMS, OSC_SETS
from sim.retention_stats import _idle_exact
from sim.valence import train_reward

SEEDS = list(range(20))
COMPRESSION = float(DEFAULT_COMPRESSION)
REWARD_HUE = CS_PLUS_HUE
OTHER_HUE = CS_MINUS_HUE
# Minutes after the reward pulse, through 30 days. Steps are multiples of
# the 0.4 min memory block, so a sample at 10 min or 24 h matches one idle
# of that length. The first 10 minutes are sampled every block.
CURVE_MINUTES = np.unique(
    np.concatenate(
        [
            np.arange(0.0, 30.0 + 1e-9, 0.4),
            np.arange(30.0, 24.0 * 60.0 + 1e-9, 6.0),
            np.arange(24.0 * 60.0, 30.0 * 24.0 * 60.0 + 1e-9, 30.0),
            np.array([0.0, 10.0, 60.0, 1440.0, 4320.0, 30.0 * 24.0 * 60.0]),
        ]
    )
)
KEY_MINUTES = (0.0, 10.0, 1440.0, 4320.0, 30.0 * 24.0 * 60.0)
OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "reward_stats.json"


def _brain(seed):
    index = int(seed) % len(OSC_SETS)
    return Brain(seed, OSC_SETS[index], NORMS[index], compression=COMPRESSION)


def _probe(brain, hue):
    pn = pn_code([0.5], [hue])
    _avoid, approach, kenyon = brain.mb.valence(pn)
    mask = kenyon > 0
    if not np.any(mask):
        traces = {"R_S": 0.0, "R_L": 0.0, "R_tag": 0.0}
    else:
        traces = {
            "R_S": float(brain.mb.R_S[mask].mean()),
            "R_L": float(brain.mb.R_L[mask].mean()),
            "R_tag": float(brain.mb.R_tag[mask].mean()),
        }
    traces["beta"] = min(1.0, max(0.0, float(approach)))
    return traces


def reward_curve(seed):
    brain = _brain(seed)
    train_reward(brain, REWARD_HUE)
    origin = float(brain.bio_min)
    rows = []
    for minute in CURVE_MINUTES:
        target = origin + float(minute)
        left = target - float(brain.bio_min)
        if left > 1e-9:
            _idle_exact(brain, left)
        rewarded = _probe(brain, REWARD_HUE)
        other = _probe(brain, OTHER_HUE)
        rows.append(
            {
                "minute": float(minute),
                "R_S": rewarded["R_S"],
                "R_tag": rewarded["R_tag"],
                "R_L": rewarded["R_L"],
                "beta": rewarded["beta"],
                "beta_other": other["beta"],
            }
        )
    return rows


def _mean_sd(values):
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)), "n": int(arr.size)}


def _summarize(curves):
    summary = {}
    for i, minute in enumerate(CURVE_MINUTES):
        summary[str(float(minute))] = {
            key: _mean_sd([curve[i][key] for curve in curves])
            for key in ("R_S", "R_tag", "R_L", "beta", "beta_other")
        }
    return summary


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        curves = list(pool.map(reward_curve, SEEDS, chunksize=1))
    payload = {
        "compression": COMPRESSION,
        "seeds": SEEDS,
        "protocol": "view red 4 bio-min, one reward pulse, time 0 is the pulse",
        "reward_hue": REWARD_HUE,
        "other_hue": OTHER_HUE,
        "curve_minutes": [float(m) for m in CURVE_MINUTES],
        "curves": _summarize(curves),
        "key_minutes": {},
        "seed1": {},
    }
    for minute in KEY_MINUTES:
        idx = int(np.argmin(np.abs(CURVE_MINUTES - minute)))
        payload["key_minutes"][str(float(minute))] = payload["curves"][str(float(CURVE_MINUTES[idx]))]
    seed1 = curves[SEEDS.index(1)]
    for minute in (0.0, 10.0, 1440.0):
        idx = int(np.argmin(np.abs(CURVE_MINUTES - minute)))
        payload["seed1"][str(float(minute))] = {
            key: seed1[idx][key] for key in ("R_S", "R_L", "beta", "beta_other")
        }
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

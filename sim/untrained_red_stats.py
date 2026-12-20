"""Avoidance of the untrained red colour after punishment training on blue.

Seeds 0..19, compression 5. Training is ``sim.retention_stats.train``:
blue first, then red, with punishment during blue. Time 0 is the end of
the last trial. Retention uses the exact idle in ``sim.retention_stats``.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.constants import PROTOCOL
from sim import retention_stats as rs
from sim.cross_stats import _readout

SEEDS = list(range(20))
# 0.5 h samples from the end of training through 30 days.
CURVE_HOURS = np.linspace(0.0, 30.0 * 24.0, 1441)
KEY_HOURS = (0.0, 24.0, 72.0, 30.0 * 24.0)
OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "untrained_red_stats.json"


def curve_job(args):
    seed, rest = args
    brain = rs.train(seed, rest)
    rows = []
    prev = 0.0
    for hour in CURVE_HOURS:
        rs._advance(brain, float(hour) - prev, False)
        prev = float(hour)
        row = _readout(brain)
        rows.append(
            {
                "hour": float(hour),
                "alpha_blue": row["alpha_blue"],
                "alpha_red": row["alpha_red"],
                "n_shared": row["n_shared"],
                "n_red": row["n_red"],
                "n_blue": row["n_blue"],
            }
        )
    return seed, rows


def _mean_sd(values):
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)), "n": int(arr.size)}


def _summarize(curves):
    summary = {}
    for i, hour in enumerate(CURVE_HOURS):
        summary[str(float(hour))] = {
            key: _mean_sd([curve[i][key] for curve in curves])
            for key in ("alpha_blue", "alpha_red")
        }
    return summary


def main():
    payload = {
        "compression": rs.COMPRESSION,
        "seeds": SEEDS,
        "curve_hours": [float(h) for h in CURVE_HOURS],
        "protocols": {},
    }
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, rest in (("spaced", PROTOCOL["rest_spaced"]), ("massed", PROTOCOL["rest_massed"])):
            rows = dict(pool.map(curve_job, [(seed, rest) for seed in SEEDS]))
            curves = [rows[seed] for seed in SEEDS]
            payload["protocols"][name] = {
                "n_shared": [curve[0]["n_shared"] for curve in curves],
                "alpha_blue_t0": [curve[0]["alpha_blue"] for curve in curves],
                "alpha_red_t0": [curve[0]["alpha_red"] for curve in curves],
                "curves": _summarize(curves),
                "key_hours": {},
            }
            for hour in KEY_HOURS:
                idx = int(np.argmin(np.abs(CURVE_HOURS - hour)))
                payload["protocols"][name]["key_hours"][str(float(hour))] = payload["protocols"][name]["curves"][
                    str(float(CURVE_HOURS[idx]))
                ]
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

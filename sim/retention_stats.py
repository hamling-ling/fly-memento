"""Multi-seed retention, ablation, and rest-interval sweeps of the brain model.

Training is the fixed-colour protocol: 5 trials of blue then red, with
punishment during blue. The punished colour is shown first, matching the
robot's automatic protocol. Seeds 0..19 cover oscillator sets 0..3 equally,
because ``make_brain`` selects the set by ``seed % 4``. Compression is the
paper default, 5. Retention time 0 is the end of the last trial.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.brain import Brain, make_brain
from brain.coding import pn_code
from brain.constants import DEFAULT_COMPRESSION, MEMORY, N_COMPARTMENTS, PROTOCOL, SHOCK_DECAY
from brain.sets import NORMS, OSC_SETS

RED = pn_code([0.5], [0.0])
BLUE = pn_code([0.5], [240.0])
PUNISHED = BLUE
SEEDS = list(range(20))
COMPRESSION = float(DEFAULT_COMPRESSION)
BIO_DT = 0.02
HOURS = [0.0, 1.0, 3.0, 24.0, 36.0, 48.0, 72.0]
# 0.5 h samples from the end of training through 30 days.
CURVE_HOURS = np.linspace(0.0, 30.0 * 24.0, 1441)
ITI_MINUTES = [2.0, 5.0, 8.0, 9.0, 9.5, 10.0, 10.5, 11.0, 12.0, 15.0, 20.0]
OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "retention_stats.json"


def _brain(seed, eps=0.1):
    index = int(seed) % len(OSC_SETS)
    return Brain(seed, OSC_SETS[index], NORMS[index], eps=eps, compression=COMPRESSION)


def _robot_dt():
    return BIO_DT / COMPRESSION


def _clamp_phi(brain, freeze_phi):
    if freeze_phi:
        brain.mb.phi = 0.0


def _phase(brain, pn, minutes, punish, freeze_phi):
    dt = _robot_dt()
    steps = int(round(minutes / BIO_DT))
    every = int(round(PROTOCOL["punish_every"] / BIO_DT))
    start = int(round(PROTOCOL["in_view"] / BIO_DT))
    for i in range(steps):
        if punish and i >= start and (i - start) % every == 0:
            brain.request_shock()
        brain.step(pn, pn, dt, in_train=True)
        _clamp_phi(brain, freeze_phi)


def _idle_exact(brain, bio_minutes):
    """Advance a parked brain by an exact biological duration.

    ``Brain.idle`` rounds to 0.4 biological-minute blocks, so a commanded
    rest of 5, 9, 9.5, 10.5, 11, or 15 minutes would not be that length.
    This uses the same microstep as ``idle``, including a final partial block.
    """
    if bio_minutes <= 0.0:
        return
    dt = 0.02
    sub = 20
    comp = COMPRESSION
    bio_block = dt * sub
    robot_block = bio_block / comp
    kenyon = np.zeros(brain.mb.n_kc, np.float32)
    remaining = float(bio_minutes)
    while remaining > 1e-12:
        this_bio = bio_block if remaining >= bio_block - 1e-12 else remaining
        this_robot = this_bio / comp
        n_micro = sub if this_bio >= bio_block - 1e-12 else max(1, int(round(this_bio / dt)))
        brain.dan.off = -0.5 * brain.mb.phi
        acc_f = np.zeros(N_COMPARTMENTS, np.float64)
        acc_z = 0.0
        for _ in range(n_micro):
            dopamine = brain.dan.step(dt, ext=brain.us_ext)
            brain.us_ext = max(0.0, brain.us_ext - dt * SHOCK_DECAY)
            forgetting, coincidence = brain.mb.signals(dopamine)
            acc_f += forgetting
            acc_z += coincidence
        acc_f /= n_micro
        acc_z /= n_micro
        brain.mb.step_mem(
            this_bio,
            brain.bio_min,
            acc_f.astype(np.float32),
            acc_z,
            kenyon=kenyon,
            dt_robot=this_robot,
            compression=comp,
        )
        brain.t += this_robot
        remaining -= this_bio


def _rest(brain, minutes, freeze_phi):
    if minutes <= 0.0:
        return
    _idle_exact(brain, minutes)
    _clamp_phi(brain, freeze_phi)


def train(seed, rest, eps=0.1, freeze_phi=False):
    brain = _brain(seed, eps=eps)
    for trial in range(5):
        brain.begin_cycle()
        _phase(brain, BLUE, PROTOCOL["blue"], True, freeze_phi)
        _phase(brain, RED, PROTOCOL["red"], False, freeze_phi)
        brain.end_cycle()
        _clamp_phi(brain, freeze_phi)
        if trial < 4:
            _rest(brain, rest, freeze_phi)
    return brain


def probe(brain):
    avoid, _approach, kenyon = brain.mb.valence(PUNISHED)
    alpha = min(1.0, max(0.0, float(avoid)))
    # Traces are averaged over the Kenyon cells active for the punished colour,
    # matching the retention readout. phi is a scalar.
    tr = brain.traces(kenyon)
    return {
        "S": tr["S"],
        "ARM": tr["ARM"],
        "LTM": tr["LTM"],
        "phi": tr["phi"],
        "alpha": alpha,
        "z": float(brain.mb.z_slow),
        "shocks": int(brain.n_shocks),
    }


def _advance(brain, hours, freeze_phi):
    if hours <= 0.0:
        return
    # hours of biological time: 60 bio-min per hour, robot seconds = bio-min / rho
    _idle_exact(brain, hours * 60.0)
    _clamp_phi(brain, freeze_phi)


def retention_curve(seed, rest, eps=0.1, freeze_phi=False, hours=None):
    brain = train(seed, rest, eps=eps, freeze_phi=freeze_phi)
    hours = CURVE_HOURS if hours is None else np.asarray(hours, dtype=float)
    rows = []
    prev = 0.0
    for h in hours:
        _advance(brain, float(h) - prev, freeze_phi)
        prev = float(h)
        row = probe(brain)
        row["hour"] = float(h)
        rows.append(row)
    return rows


def endpoint(seed, rest, eps=0.1, freeze_phi=False, hours=(24.0, 72.0)):
    brain = train(seed, rest, eps=eps, freeze_phi=freeze_phi)
    out = {"0": probe(brain)}
    prev = 0.0
    for h in hours:
        _advance(brain, float(h) - prev, freeze_phi)
        prev = float(h)
        out[str(int(h)) if float(h).is_integer() else str(h)] = probe(brain)
    return out


def _job(spec):
    kind = spec["kind"]
    if kind == "curve":
        return spec, retention_curve(spec["seed"], spec["rest"], spec["eps"], spec["freeze_phi"])
    return spec, endpoint(spec["seed"], spec["rest"], spec["eps"], spec["freeze_phi"], spec["hours"])


def _mean_sd(values):
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)), "n": int(arr.size)}


def summarize_curves(curves):
    summary = {}
    hours = [row["hour"] for row in curves[0]]
    for i, hour in enumerate(hours):
        summary[str(hour)] = {
            key: _mean_sd([curve[i][key] for curve in curves])
            for key in ("S", "ARM", "LTM", "phi", "alpha", "z")
        }
    return summary


def summarize_endpoints(rows, hour_keys):
    out = {}
    for hour in hour_keys:
        out[hour] = {
            key: _mean_sd([row[hour][key] for row in rows])
            for key in ("S", "ARM", "LTM", "phi", "alpha", "z")
        }
    return out


def _curve_jobs():
    jobs = []
    for protocol, rest in (("spaced", PROTOCOL["rest_spaced"]), ("massed", PROTOCOL["rest_massed"])):
        for seed in SEEDS:
            jobs.append({"kind": "curve", "group": "baseline", "protocol": protocol, "seed": seed,
                         "rest": rest, "eps": 0.1, "freeze_phi": False})
    return jobs


def _run_curves():
    curves = {"spaced": [], "massed": []}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for spec, result in pool.map(_job, _curve_jobs(), chunksize=1):
            curves[spec["protocol"]].append(result)
    return curves


def write_curves_only():
    """Replace the retention curves and leave the 72 h tables unchanged."""
    payload = json.loads(OUT.read_text())
    curves = _run_curves()
    payload["baseline_curves"] = {name: summarize_curves(curves[name]) for name in curves}
    payload["raw_curve_alpha"] = {
        name: [[row["alpha"] for row in curve] for curve in curves[name]]
        for name in curves
    }
    payload["curve_hours"] = [float(h) for h in CURVE_HOURS]
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote curves {OUT}")


def main():
    jobs = []
    for protocol, rest in (("spaced", PROTOCOL["rest_spaced"]), ("massed", PROTOCOL["rest_massed"])):
        for seed in SEEDS:
            jobs.append({"kind": "curve", "group": "baseline", "protocol": protocol, "seed": seed,
                         "rest": rest, "eps": 0.1, "freeze_phi": False})
            jobs.append({"kind": "end", "group": "eps0", "protocol": protocol, "seed": seed,
                         "rest": rest, "eps": 0.0, "freeze_phi": False, "hours": (24.0, 72.0)})
            jobs.append({"kind": "end", "group": "phi0", "protocol": protocol, "seed": seed,
                         "rest": rest, "eps": 0.1, "freeze_phi": True, "hours": (24.0, 72.0)})
    for rest in ITI_MINUTES:
        for seed in SEEDS:
            jobs.append({"kind": "end", "group": "iti", "protocol": "iti", "seed": seed,
                         "rest": rest, "eps": 0.1, "freeze_phi": False, "hours": (24.0, 72.0)})

    curves = {"spaced": [], "massed": []}
    ends = {"eps0": {"spaced": [], "massed": []}, "phi0": {"spaced": [], "massed": []}}
    iti = {str(rest): [] for rest in ITI_MINUTES}
    baseline_end = {"spaced": [], "massed": []}

    with ProcessPoolExecutor(max_workers=4) as pool:
        for spec, result in pool.map(_job, jobs, chunksize=1):
            if spec["kind"] == "curve":
                curves[spec["protocol"]].append(result)
                # endpoints of the baseline curve, including t=0
                picked = {"0": result[0]}
                for row in result:
                    if row["hour"] in (24.0, 72.0):
                        picked[str(int(row["hour"]))] = row
                baseline_end[spec["protocol"]].append(picked)
            elif spec["group"] == "iti":
                iti[str(spec["rest"])].append(result)
            else:
                ends[spec["group"]][spec["protocol"]].append(result)

    payload = {
        "compression": COMPRESSION,
        "seeds": SEEDS,
        "gate_rule": "gap >= gate opens the LTM window; gap < gate sets phi to 1",
        "gate_min": MEMORY["gate"],
        "t0": "end of the last trial, after end_cycle and before any further rest",
        "baseline_curves": {name: summarize_curves(curves[name]) for name in curves},
        "baseline_key_hours": {},
        "ablation": {},
        "iti": {},
        "raw_curve_alpha": {
            name: [[row["alpha"] for row in curve] for curve in curves[name]]
            for name in curves
        },
        "curve_hours": [float(h) for h in CURVE_HOURS],
    }
    for name in ("spaced", "massed"):
        payload["baseline_key_hours"][name] = {}
        for hour in HOURS:
            # nearest curve sample
            idx = int(np.argmin(np.abs(CURVE_HOURS - hour)))
            payload["baseline_key_hours"][name][str(hour)] = {
                key: _mean_sd([curve[idx][key] for curve in curves[name]])
                for key in ("S", "ARM", "LTM", "phi", "alpha", "z")
            }
        payload["ablation"].setdefault("baseline", {})[name] = summarize_endpoints(
            baseline_end[name], ("0", "24", "72")
        )
    for group in ("eps0", "phi0"):
        payload["ablation"][group] = {
            name: summarize_endpoints(ends[group][name], ("0", "24", "72"))
            for name in ("spaced", "massed")
        }
    for rest, rows in iti.items():
        payload["iti"][rest] = summarize_endpoints(rows, ("0", "24", "72"))

    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--curves-only":
        write_curves_only()
    else:
        main()

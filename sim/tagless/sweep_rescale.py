"""Sweep the original form and the capacity form under the rescaled criteria."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brain.tagless import constants as C
from brain.tagless.coding import KenyonCode
from brain.tagless.ode import (
    avoidance_from_total,
    massed_intervals,
    once_intervals,
    rest_intervals,
    run_protocol,
    scheme_params,
    spaced_intervals,
)
from sim.tagless.criteria_rescale import (
    A_KM,
    A_KX,
    A_RATIO,
    A_SCALE,
    B_A_MAX,
    B_KM,
    B_KX,
    B_L_MAX,
    B_RATIO,
    B_SCALE,
    K_A_REP,
    K_L_REP,
    ROBOT_TARGET,
    SESSION_PLATEAU_RATIO,
    SWEEP_DT,
    SWEEP_METHOD,
    passes,
)

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def _overlap(n_seeds=20) -> float:
    vals = []
    for seed in range(n_seeds):
        code = KenyonCode(seed)
        red = code.kenyon(C.CS_PLUS_HUE) > 0
        blue = code.kenyon(C.CS_MINUS_HUE) > 0
        vals.append(float(np.logical_and(red, blue).sum()) / float(C.K_ACTIVE))
    return float(np.mean(vals))


def _params(job):
    p = scheme_params().copy(
        k_M=float(job["k_M"]),
        k_x=float(job["k_x"]),
        readout="clip",
        use_capacity=bool(job["capacity"]),
    )
    if job["capacity"]:
        p = p.copy(
            A_max=float(job["A_max"]),
            L_max=float(job["L_max"]),
            k_A=K_A_REP * job["scale"] * job["ratio"] / job["A_max"],
            k_L=K_L_REP * job["scale"] / job["ratio"] / job["L_max"],
        )
    else:
        p = p.copy(
            k_A=K_A_REP * job["scale"] * job["ratio"],
            k_L=K_L_REP * job["scale"] / job["ratio"],
        )
    return p


def _run(intervals, params, hold_min, reward=False, block=None):
    return run_protocol(
        intervals, params=params, reward=reward, block=block, hold_min=hold_min,
        dt=SWEEP_DT, method=SWEEP_METHOD,
    )


def simulate(job) -> dict:
    p = _params(job)
    cxm = p.copy(protein_synthesis=False)
    return {
        "immediate": _run(once_intervals(), p, 0.0),
        "spaced": _run(spaced_intervals(), p, 24 * 60),
        "massed": _run(massed_intervals(), p, 24 * 60),
        "once": _run(once_intervals(), p, 24 * 60),
        "cxm": _run(spaced_intervals(), cxm, 24 * 60),
        "spaced3": _run(spaced_intervals(), p, 3 * 60),
        "massed3": _run(massed_intervals(), p, 3 * 60),
        "cxm3": _run(spaced_intervals(), cxm, 3 * 60),
        "reward": _run(once_intervals(), p, 24 * 60, reward=True),
        "block0": _run(once_intervals(), p, 24 * 60, reward=True, block=(1.0, 61.0)),
        "block22": _run(once_intervals(), p, 24 * 60, reward=True, block=(1.0 + 22 * 60.0, 1.0 + 24 * 60.0)),
    }


def score(sim, job, overlap) -> dict:
    def av(total):
        return avoidance_from_total(total, "clip")

    def ap(total):
        return 1.25 * av(total)

    sp, ma, cx = sim["spaced"], sim["massed"], sim["cxm"]
    spaced_avoid = av(sp["total"])
    massed_avoid = av(ma["total"])
    cxm_avoid = av(cx["total"])
    immediate_avoid = av(sim["immediate"]["total"])
    reward_approach = ap(sim["reward"]["total"])
    erased = 0.0 if cx["A"] <= 0.0 else (cx["A"] - sp["A"]) / cx["A"]
    plateau = 0.0 if sim["reward"]["plateau_end"] is None else float(sim["reward"]["plateau_end"])
    row = {
        **job,
        "k_A": _params(job).k_A,
        "k_L": _params(job).k_L,
        "immediate_total": sim["immediate"]["total"],
        "immediate_avoid": immediate_avoid,
        "immediate_clipped": sim["immediate"]["total"] >= 1.0,
        "spaced_A": sp["A"], "spaced_L": sp["L"],
        "spaced_total_24": sp["total"],
        "spaced_avoid_24": spaced_avoid,
        "ratio_24_over_immediate": spaced_avoid / max(immediate_avoid, 1e-12),
        "ratio_24_over_immediate_sum": sp["total"] / max(sim["immediate"]["total"], 1e-12),
        "massed_A": ma["A"], "massed_L": ma["L"], "massed_avoid_24": massed_avoid,
        "cxm_A": cx["A"], "cxm_avoid_24": cxm_avoid,
        "massed_spaced_24": massed_avoid / max(spaced_avoid, 1e-12),
        "cxm_spaced_24": cxm_avoid / max(spaced_avoid, 1e-12),
        "once_over_spaced": av(sim["once"]["total"]) / max(spaced_avoid, 1e-12),
        "reward_approach": reward_approach,
        "reward_over_spaced": reward_approach / max(spaced_avoid, 1e-12),
        "reward_over_immediate": reward_approach / max(immediate_avoid, 1e-12),
        "reward_L_frac": sim["reward"]["L"] / max(sp["L"], 1e-12),
        "block_early": ap(sim["block0"]["total"]),
        "block_late": ap(sim["block22"]["total"]),
        "block_early_frac": ap(sim["block0"]["total"]) / max(reward_approach, 1e-12),
        "block_late_frac": ap(sim["block22"]["total"]) / max(reward_approach, 1e-12),
        "plateau_min": plateau,
        "blue_over_red": av(overlap * sp["total"]) / max(spaced_avoid, 1e-12),
        "A_erased_frac": erased,
        "A_share_spaced_24": sp["A"] / max(sp["total"], 1e-12),
        "spaced_total_3": sim["spaced3"]["total"],
        "massed_total_3": sim["massed3"]["total"],
        "cxm_total_3": sim["cxm3"]["total"],
        "spaced_avoid_3": av(sim["spaced3"]["total"]),
        "massed_avoid_3": av(sim["massed3"]["total"]),
        "cxm_avoid_3": av(sim["cxm3"]["total"]),
        "cxm_ratio_3": av(sim["cxm3"]["total"]) / max(av(sim["spaced3"]["total"]), 1e-12),
        "cxm_ratio_3_unclipped": sim["cxm3"]["total"] / max(sim["spaced3"]["total"], 1e-12),
        "avoid_gap_3": av(sim["spaced3"]["total"]) - av(sim["massed3"]["total"]),
        "cold_spaced_drop": av(sim["spaced3"]["total"]) - av(sim["spaced3"]["A"] + sim["spaced3"]["L"]),
        "cold_cxm_drop": av(sim["cxm3"]["total"]) - av(sim["cxm3"]["A"] + sim["cxm3"]["L"]),
    }
    row["cold_spaced_drop_frac"] = row["cold_spaced_drop"] / max(row["spaced_avoid_3"], 1e-12)
    row["cold_cxm_drop_frac"] = row["cold_cxm_drop"] / max(row["cxm_avoid_3"], 1e-12)
    row["gain_to_065"] = 0.65 / max(spaced_avoid, 1e-12)
    row["pass"] = passes(row)
    return row


def _worker(args):
    job, overlap = args
    return score(simulate(job), job, overlap)


def jobs_a():
    out = []
    for scale in A_SCALE:
        for ratio in A_RATIO:
            for k_x in A_KX:
                for k_m in A_KM:
                    out.append({
                        "capacity": False, "scale": scale, "ratio": ratio,
                        "k_x": k_x, "k_M": k_m, "A_max": 1.0, "L_max": 1.0,
                    })
    return out


def jobs_b():
    out = []
    for a_max in B_A_MAX:
        for l_max in B_L_MAX:
            for scale in B_SCALE:
                for ratio in B_RATIO:
                    for k_x in B_KX:
                        for k_m in B_KM:
                            out.append({
                                "capacity": True, "scale": scale, "ratio": ratio,
                                "k_x": k_x, "k_M": k_m, "A_max": a_max, "L_max": l_max,
                            })
    return out


def detail(row) -> dict:
    p = _params(row)
    retention = {}
    for hours in (1, 3, 6, 24, 72, 168):
        sp = _run(spaced_intervals(), p, hours * 60)
        ma = _run(massed_intervals(), p, hours * 60)
        cx = _run(spaced_intervals(), p.copy(protein_synthesis=False), hours * 60)
        retention[str(hours)] = {
            "spaced": sp["avoid"], "massed": ma["avoid"], "cxm": cx["avoid"],
            "spaced_total": sp["total"],
        }
    rest = []
    for gap in (0, 2, 5, 10, 15, 20, 30, 45, 60, 90):
        r = _run(rest_intervals(10, gap), p, 7 * 24 * 60)
        rest.append({"rest": gap, "L": r["L"]})
    sessions = []
    for count in (1, 5, 10, 15, 20):
        iv = once_intervals() if count == 1 else rest_intervals(count, 15.0)
        r = _run(iv, p, 7 * 24 * 60)
        sessions.append({"sessions": count, "L": r["L"]})
    peak = max(rest, key=lambda item: item["L"])
    by_count = {item["sessions"]: item["L"] for item in sessions}
    return {
        "retention": retention,
        "yin": {
            "rest": rest, "sessions": sessions,
            "peak_rest": peak["rest"], "peak_L": peak["L"],
            "session_L20_over_L10": by_count[20] / max(by_count[10], 1e-12),
            "session_plateau": by_count[20] / max(by_count[10], 1e-12) < SESSION_PLATEAU_RATIO,
        },
    }


def _central(rows):
    keys = ["scale", "ratio", "k_x", "k_M"]
    if rows and rows[0]["capacity"]:
        keys += ["A_max", "L_max"]
    target = {key: float(np.median([r[key] for r in rows])) for key in keys}

    def dist(row):
        return sum((np.log(row[key]) - np.log(target[key])) ** 2 for key in keys)

    return min(rows, key=dist), target


def _region(rows, key):
    vals = [r[key] for r in rows]
    if not vals:
        return None
    return {"min": float(min(vals)), "max": float(max(vals)), "median": float(np.median(vals))}


def _run_jobs(jobs, overlap):
    rows = []
    packed = [(job, overlap) for job in jobs]
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, packed, chunksize=2), start=1):
            rows.append(row)
            if i % 100 == 0 or i == len(packed):
                print(f"{i}/{len(packed)}", flush=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    overlap = _overlap()
    print("sweep A", flush=True)
    rows_a = _run_jobs(jobs_a(), overlap)
    print("sweep B", flush=True)
    rows_b = _run_jobs(jobs_b(), overlap)
    payload = {"overlap": overlap, "A": _pack("A", rows_a), "B": _pack("B", rows_b)}
    (OUT / "rescale_sweep.json").write_text(json.dumps(payload))
    print(json.dumps({"A": payload["A"]["summary"], "B": payload["B"]["summary"]}, indent=2))


def _pack(name, rows):
    passed = [r for r in rows if r["pass"]]
    summary = {
        "n_rows": len(rows),
        "n_pass": len(passed),
        "n_pass_L_le_1": int(sum(r["pass"] and r["L_max"] <= 1.0 for r in rows)),
        "n_immediate_clipped": int(sum(r["immediate_clipped"] for r in rows)),
        "region": {},
    }
    central = None
    detail_payload = None
    if passed:
        keys = ["scale", "ratio", "k_x", "k_M"] + (["A_max", "L_max"] if name == "B" else [])
        summary["region"] = {key: _region(passed, key) for key in keys}
        central, target = _central(passed)
        summary["central_target"] = target
        detail_payload = detail(central)
        summary["gain_to_065"] = central["gain_to_065"]
        summary["robot_target"] = list(ROBOT_TARGET)
    return {"summary": summary, "central": central, "detail": detail_payload, "rows": rows}


if __name__ == "__main__":
    main()

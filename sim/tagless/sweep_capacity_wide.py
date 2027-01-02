"""Wide capacity sweep with RK4.

Grid and criteria were fixed in criteria_capacity_wide.py before this run.
Retention and Yin curves are computed only for the central passing point.
"""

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
from sim.tagless.criteria_capacity_wide import (
    DISTINGUISH_DELTA,
    K_A_REP,
    K_L_REP,
    K_M_FIXED,
    SESSION_PLATEAU_RATIO,
    SPACED_AVOID_LOOSE,
    SPACED_AVOID_RELAXED,
    SWEEP_DT,
    SWEEP_METHOD,
    grid_points,
    passes_all,
    passes_output,
    passes_ratios,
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


def _params(a_max, l_max, rate_a, rate_l, k_x):
    return scheme_params().copy(
        k_M=K_M_FIXED,
        use_capacity=True,
        A_max=float(a_max),
        L_max=float(l_max),
        k_A=K_A_REP * float(rate_a) / float(a_max),
        k_L=K_L_REP * float(rate_l) / float(l_max),
        k_x=float(k_x),
        readout="clip",
    )


def _run(intervals, params, hold_min, reward=False, block=None):
    return run_protocol(
        intervals,
        params=params,
        reward=reward,
        block=block,
        hold_min=hold_min,
        dt=SWEEP_DT,
        method=SWEEP_METHOD,
    )


def simulate_point(a_max, l_max, rate_a, rate_l, k_x) -> dict:
    p = _params(a_max, l_max, rate_a, rate_l, k_x)
    cxm = p.copy(protein_synthesis=False)
    return {
        "spaced": _run(spaced_intervals(), p, 24 * 60),
        "massed": _run(massed_intervals(), p, 24 * 60),
        "once": _run(once_intervals(), p, 24 * 60),
        "cxm": _run(spaced_intervals(), cxm, 24 * 60),
        "spaced3": _run(spaced_intervals(), p, 3 * 60),
        "massed3": _run(massed_intervals(), p, 3 * 60),
        "cxm3": _run(spaced_intervals(), cxm, 3 * 60),
        "spaced6": _run(spaced_intervals(), p, 6 * 60),
        "massed6": _run(massed_intervals(), p, 6 * 60),
        "cxm6": _run(spaced_intervals(), cxm, 6 * 60),
        "reward": _run(once_intervals(), p, 24 * 60, reward=True),
        "block0": _run(once_intervals(), p, 24 * 60, reward=True, block=(1.0, 61.0)),
        "block22": _run(
            once_intervals(), p, 24 * 60, reward=True,
            block=(1.0 + 22 * 60.0, 1.0 + 24 * 60.0),
        ),
    }


def score(sim, point, overlap) -> dict:
    def av(total):
        return avoidance_from_total(total, "clip")

    def ap(total):
        return 1.25 * av(total)

    sp, ma, cx = sim["spaced"], sim["massed"], sim["cxm"]
    spaced_avoid = av(sp["total"])
    massed_avoid = av(ma["total"])
    cxm_avoid = av(cx["total"])
    reward_approach = ap(sim["reward"]["total"])
    erased = 0.0 if cx["A"] <= 0.0 else (cx["A"] - sp["A"]) / cx["A"]
    plateau = 0.0 if sim["reward"]["plateau_end"] is None else float(sim["reward"]["plateau_end"])
    scored = [
        sp["total"], ma["total"], cx["total"], sim["once"]["total"], sim["reward"]["total"],
        sim["spaced3"]["total"], sim["massed3"]["total"], sim["cxm3"]["total"],
        sim["spaced6"]["total"], sim["massed6"]["total"], sim["cxm6"]["total"],
    ]
    row = {
        **point,
        "k_A": K_A_REP * point["rate_A"] / point["A_max"],
        "k_L": K_L_REP * point["rate_L"] / point["L_max"],
        "spaced_A": sp["A"],
        "spaced_L": sp["L"],
        "spaced_total_24": sp["total"],
        "spaced_avoid_24": spaced_avoid,
        "massed_A": ma["A"],
        "massed_L": ma["L"],
        "massed_avoid_24": massed_avoid,
        "cxm_A": cx["A"],
        "cxm_avoid_24": cxm_avoid,
        "massed_spaced_24": massed_avoid / max(spaced_avoid, 1e-12),
        "cxm_spaced_24": cxm_avoid / max(spaced_avoid, 1e-12),
        "once_over_spaced": av(sim["once"]["total"]) / max(spaced_avoid, 1e-12),
        "reward_approach": reward_approach,
        "reward_over_spaced": reward_approach / max(spaced_avoid, 1e-12),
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
        "spaced_avoid_6": av(sim["spaced6"]["total"]),
        "massed_avoid_6": av(sim["massed6"]["total"]),
        "cxm_ratio_6": av(sim["cxm6"]["total"]) / max(av(sim["spaced6"]["total"]), 1e-12),
        "distinguish_3": (av(sim["spaced3"]["total"]) - av(sim["massed3"]["total"])) >= DISTINGUISH_DELTA,
        "distinguish_6": (av(sim["spaced6"]["total"]) - av(sim["massed6"]["total"])) >= DISTINGUISH_DELTA,
        "clip_binds": any(total > 1.0 for total in scored),
        "clip_binds_3": sim["spaced3"]["total"] > 1.0,
    }
    row["pass_ratios"] = passes_ratios(row)
    row["pass_all"] = passes_all(row)
    row["pass_all_050"] = passes_all(row, spaced_floor=SPACED_AVOID_RELAXED)
    row["pass_all_030"] = passes_all(row, spaced_floor=SPACED_AVOID_LOOSE)
    row["pass_output"] = passes_output(row)
    return row


def _worker(args):
    point, overlap = args
    sim = simulate_point(point["A_max"], point["L_max"], point["rate_A"], point["rate_L"], point["k_x"])
    return score(sim, point, overlap)


def detail(point) -> dict:
    p = _params(point["A_max"], point["L_max"], point["rate_A"], point["rate_L"], point["k_x"])
    retention = {}
    for hours in (1, 3, 6, 24, 72, 168):
        sp = _run(spaced_intervals(), p, hours * 60)
        ma = _run(massed_intervals(), p, hours * 60)
        cx = _run(spaced_intervals(), p.copy(protein_synthesis=False), hours * 60)
        retention[str(hours)] = {
            "spaced": sp["avoid"], "massed": ma["avoid"], "cxm": cx["avoid"],
            "spaced_total": sp["total"], "massed_total": ma["total"], "cxm_total": cx["total"],
            "spaced_A": sp["A"], "spaced_L": sp["L"], "spaced_M": sp["Mtm"],
        }
    sp3 = _run(spaced_intervals(), p, 3 * 60)
    cx3 = _run(spaced_intervals(), p.copy(protein_synthesis=False), 3 * 60)
    cold = {
        "spaced_full": sp3["avoid"],
        "spaced_without_SM": avoidance_from_total(sp3["A"] + sp3["L"], "clip"),
        "cxm_full": cx3["avoid"],
        "cxm_without_SM": avoidance_from_total(cx3["A"] + cx3["L"], "clip"),
    }
    cold["spaced_drop"] = cold["spaced_full"] - cold["spaced_without_SM"]
    cold["cxm_drop"] = cold["cxm_full"] - cold["cxm_without_SM"]
    rest = []
    for gap in (0, 2, 5, 10, 15, 20, 30, 45, 60, 90):
        r = _run(rest_intervals(10, gap), p, 7 * 24 * 60)
        rest.append({"rest": gap, "L": r["L"], "avoid": r["avoid"]})
    sessions = []
    for count in (1, 5, 10, 15, 20):
        iv = once_intervals() if count == 1 else rest_intervals(count, 15.0)
        r = _run(iv, p, 7 * 24 * 60)
        sessions.append({"sessions": count, "L": r["L"], "avoid": r["avoid"]})
    peak = max(rest, key=lambda item: item["L"])
    by_count = {item["sessions"]: item["L"] for item in sessions}
    session_ratio = by_count[20] / max(by_count[10], 1e-12)
    convergence = []
    for dt in (0.2, 0.1, 0.05, 0.025):
        r = run_protocol(spaced_intervals(), params=p, hold_min=24 * 60, dt=dt, method="rk4")
        convergence.append({"dt": dt, "L": r["L"], "A": r["A"], "avoid": r["avoid"]})
    return {
        "retention": retention,
        "cold": cold,
        "convergence": convergence,
        "yin": {
            "rest": rest,
            "sessions": sessions,
            "peak_rest": peak["rest"],
            "peak_L": peak["L"],
            "session_L20_over_L10": session_ratio,
            "session_plateau": session_ratio < SESSION_PLATEAU_RATIO,
        },
    }


def _region(rows, key):
    vals = [r[key] for r in rows]
    if not vals:
        return None
    return {
        "min": float(min(vals)),
        "max": float(max(vals)),
        "median": float(np.median(vals)),
        "n_unique": len({round(v, 6) for v in vals}),
    }


def _central(rows):
    """Passing point closest, in log coordinates, to the median of the pass set."""
    keys = ("A_max", "L_max", "rate_A", "rate_L", "k_x")
    target = {key: float(np.median([r[key] for r in rows])) for key in keys}

    def dist(row):
        return sum((np.log(row[key]) - np.log(target[key])) ** 2 for key in keys)

    return min(rows, key=dist), target


def _edges(rows, grid):
    if not rows:
        return {}
    bounds = {
        "A_max": (min(p["A_max"] for p in grid), max(p["A_max"] for p in grid)),
        "L_max": (min(p["L_max"] for p in grid), max(p["L_max"] for p in grid)),
        "rate_A": (min(p["rate_A"] for p in grid), max(p["rate_A"] for p in grid)),
        "rate_L": (min(p["rate_L"] for p in grid), max(p["rate_L"] for p in grid)),
        "k_x": (min(p["k_x"] for p in grid), max(p["k_x"] for p in grid)),
    }
    hit = {}
    for key, (lo, hi) in bounds.items():
        vals = [r[key] for r in rows]
        hit[key] = {
            "touches_low": any(abs(v - lo) < 1e-8 for v in vals),
            "touches_high": any(abs(v - hi) < 1e-8 for v in vals),
        }
    return hit


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    grid = grid_points()
    overlap = _overlap()
    rows = []
    jobs = [(point, overlap) for point in grid]
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, jobs, chunksize=4), start=1):
            rows.append(row)
            if i % 100 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)
    passed = [r for r in rows if r["pass_all"]]
    passed_050 = [r for r in rows if r["pass_all_050"]]
    passed_030 = [r for r in rows if r["pass_all_030"]]
    old = [r for r in rows if r["old_subset"]]
    summary = {
        "n_rows": len(rows),
        "n_old_subset": len(old),
        "method": SWEEP_METHOD,
        "dt": SWEEP_DT,
        "overlap_frac": overlap,
        "n_pass_ratios": int(sum(r["pass_ratios"] for r in rows)),
        "n_pass_all": len(passed),
        "n_pass_050": len(passed_050),
        "n_pass_030": len(passed_030),
        "n_old_pass_all": int(sum(r["pass_all"] for r in old)),
        "n_clip_binds": int(sum(r["clip_binds"] for r in rows)),
        "n_clip_binds_3": int(sum(r["clip_binds_3"] for r in rows)),
        "n_sum3_le_1": int(sum(r["spaced_total_3"] <= 1.0 for r in rows)),
        "n_sum3_le_1_and_spaced_056": int(sum(r["spaced_total_3"] <= 1.0 and r["spaced_avoid_24"] >= 0.56 for r in rows)),
        "max_spaced_when_sum3_le_1": float(max((r["spaced_avoid_24"] for r in rows if r["spaced_total_3"] <= 1.0), default=0.0)),
        "pass_region": {key: _region(passed, key) for key in ("A_max", "L_max", "rate_A", "rate_L", "k_x", "k_A", "k_L")},
        "pass_edges": _edges(passed, grid),
        "n_pass_L_max_gt_1": int(sum(r["L_max"] > 1.0 for r in passed)),
    }
    central = None
    detail_payload = None
    target = None
    if passed:
        central, target = _central(passed)
        detail_payload = detail(central)
        summary["central_target"] = target
    payload = {"summary": summary, "central": central, "detail": detail_payload, "rows": rows}
    (OUT / "capacity_wide_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    if central:
        print("central", central["A_max"], central["L_max"], central["rate_A"], central["rate_L"], central["k_x"], central["spaced_avoid_24"])


if __name__ == "__main__":
    main()

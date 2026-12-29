"""Sweep independent A and L capacities, rescaled rates, and k_x.

The readout stays the hard clip. Criteria and the grid were fixed in
criteria_capacity.py before this run. k_A and k_L are set so that the
initial production rate k * max equals the representative rate times
the swept rate factor.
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
from sim.tagless.criteria_capacity import (
    A_MAX_RANGE,
    DISTINGUISH_DELTA,
    K_A_REP,
    K_L_REP,
    K_M_FIXED,
    K_X_RANGE,
    L_MAX_RANGE,
    N_K_X,
    N_MAX,
    N_RATE,
    RATE_RANGE,
    SESSION_PLATEAU_RATIO,
    SPACED_AVOID_LOOSE,
    SPACED_AVOID_MIN,
    SPACED_AVOID_RELAXED,
    passes_all,
    passes_output,
    passes_ratios,
)

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"
SWEEP_DT = 0.05
RETENTION_DROP_MIN = 0.05
RETENTION_RISE_TOL = 1e-4


def _grid():
    return (
        np.geomspace(A_MAX_RANGE[0], A_MAX_RANGE[1], N_MAX),
        np.geomspace(L_MAX_RANGE[0], L_MAX_RANGE[1], N_MAX),
        np.geomspace(RATE_RANGE[0], RATE_RANGE[1], N_RATE),
        np.geomspace(RATE_RANGE[0], RATE_RANGE[1], N_RATE),
        np.geomspace(K_X_RANGE[0], K_X_RANGE[1], N_K_X),
    )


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


def simulate_point(a_max, l_max, rate_a, rate_l, k_x, dt=SWEEP_DT) -> dict:
    p = _params(a_max, l_max, rate_a, rate_l, k_x)
    return {
        "spaced": run_protocol(spaced_intervals(), params=p, hold_min=24 * 60, dt=dt),
        "massed": run_protocol(massed_intervals(), params=p, hold_min=24 * 60, dt=dt),
        "once": run_protocol(once_intervals(), params=p, hold_min=24 * 60, dt=dt),
        "cxm": run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=24 * 60, dt=dt),
        "spaced3": run_protocol(spaced_intervals(), params=p, hold_min=3 * 60, dt=dt),
        "massed3": run_protocol(massed_intervals(), params=p, hold_min=3 * 60, dt=dt),
        "cxm3": run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=3 * 60, dt=dt),
        "spaced6": run_protocol(spaced_intervals(), params=p, hold_min=6 * 60, dt=dt),
        "massed6": run_protocol(massed_intervals(), params=p, hold_min=6 * 60, dt=dt),
        "cxm6": run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=6 * 60, dt=dt),
        "reward": run_protocol(once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=dt),
        "block0": run_protocol(once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=dt, block=(1.0, 61.0)),
        "block22": run_protocol(
            once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=dt,
            block=(1.0 + 22 * 60.0, 1.0 + 24 * 60.0),
        ),
        "retention_totals": [
            run_protocol(spaced_intervals(), params=p, hold_min=h * 60, dt=dt)["total"]
            for h in (1, 3, 6, 24, 72, 168)
        ],
    }


def score(sim, a_max, l_max, rate_a, rate_l, k_x, overlap) -> dict:
    def av(total):
        return avoidance_from_total(total, "clip")

    def ap(total):
        return 1.25 * av(total)

    sp, ma, cx = sim["spaced"], sim["massed"], sim["cxm"]
    spaced_avoid = av(sp["total"])
    massed_avoid = av(ma["total"])
    cxm_avoid = av(cx["total"])
    reward_approach = ap(sim["reward"]["total"])
    curve = [av(total) for total in sim["retention_totals"]]
    rises = any(curve[i + 1] > curve[i] + RETENTION_RISE_TOL for i in range(len(curve) - 1))
    erased = 0.0 if cx["A"] <= 0.0 else (cx["A"] - sp["A"]) / cx["A"]
    plateau = 0.0 if sim["reward"]["plateau_end"] is None else float(sim["reward"]["plateau_end"])
    scored_totals = [
        sp["total"], ma["total"], cx["total"], sim["once"]["total"], sim["reward"]["total"],
        sim["spaced3"]["total"], sim["massed3"]["total"], sim["cxm3"]["total"],
        sim["spaced6"]["total"], sim["massed6"]["total"], sim["cxm6"]["total"],
        *sim["retention_totals"],
    ]
    row = {
        "A_max": float(a_max),
        "L_max": float(l_max),
        "rate_A": float(rate_a),
        "rate_L": float(rate_l),
        "k_A": K_A_REP * float(rate_a) / float(a_max),
        "k_L": K_L_REP * float(rate_l) / float(l_max),
        "k_x": float(k_x),
        "spaced_A": sp["A"],
        "spaced_L": sp["L"],
        "spaced_total_24": sp["total"],
        "spaced_avoid_24": spaced_avoid,
        "massed_A": ma["A"],
        "massed_L": ma["L"],
        "massed_total_24": ma["total"],
        "massed_avoid_24": massed_avoid,
        "cxm_A": cx["A"],
        "cxm_L": cx["L"],
        "cxm_total_24": cx["total"],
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
        "cxm_avoid_6": av(sim["cxm6"]["total"]),
        "cxm_ratio_6": av(sim["cxm6"]["total"]) / max(av(sim["spaced6"]["total"]), 1e-12),
        "distinguish_3": (av(sim["spaced3"]["total"]) - av(sim["massed3"]["total"])) >= DISTINGUISH_DELTA,
        "distinguish_6": (av(sim["spaced6"]["total"]) - av(sim["massed6"]["total"])) >= DISTINGUISH_DELTA,
        "clip_binds": any(total > 1.0 for total in scored_totals),
        "clip_binds_3": sim["spaced3"]["total"] > 1.0,
        "retention": curve,
        "retention_monotonic": not rises,
        "retention_nonflat": (curve[0] - curve[-1]) >= RETENTION_DROP_MIN,
    }
    row["pass_ratios"] = passes_ratios(row)
    row["pass_all"] = passes_all(row)
    row["pass_all_050"] = passes_all(row, spaced_floor=SPACED_AVOID_RELAXED)
    row["pass_all_030"] = passes_all(row, spaced_floor=SPACED_AVOID_LOOSE)
    row["pass_output"] = passes_output(row)
    return row


def _worker(args):
    a_max, l_max, rate_a, rate_l, k_x, overlap = args
    sim = simulate_point(a_max, l_max, rate_a, rate_l, k_x)
    return score(sim, a_max, l_max, rate_a, rate_l, k_x, overlap)


def detail(a_max, l_max, rate_a, rate_l, k_x) -> dict:
    p = _params(a_max, l_max, rate_a, rate_l, k_x)
    retention = {}
    clip_hours = []
    for hours in (1, 3, 6, 24, 72, 168):
        sp = run_protocol(spaced_intervals(), params=p, hold_min=hours * 60)
        ma = run_protocol(massed_intervals(), params=p, hold_min=hours * 60)
        cx = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=hours * 60)
        retention[str(hours)] = {
            "spaced": sp["avoid"],
            "massed": ma["avoid"],
            "cxm": cx["avoid"],
            "spaced_total": sp["total"],
            "massed_total": ma["total"],
            "cxm_total": cx["total"],
        }
        clip_hours.append(sp["total"] > 1.0 or ma["total"] > 1.0 or cx["total"] > 1.0)
    sp3 = run_protocol(spaced_intervals(), params=p, hold_min=3 * 60)
    cx3 = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=3 * 60)
    cold = {
        "spaced_full": sp3["avoid"],
        "spaced_without_SM": avoidance_from_total(sp3["A"] + sp3["L"], "clip"),
        "cxm_full": cx3["avoid"],
        "cxm_without_SM": avoidance_from_total(cx3["A"] + cx3["L"], "clip"),
        "spaced_total": sp3["total"],
        "cxm_total": cx3["total"],
    }
    cold["spaced_drop"] = cold["spaced_full"] - cold["spaced_without_SM"]
    cold["cxm_drop"] = cold["cxm_full"] - cold["cxm_without_SM"]
    rest = []
    for gap in (0, 2, 5, 10, 15, 20, 30, 45, 60, 90):
        r = run_protocol(rest_intervals(10, gap), params=p, hold_min=7 * 24 * 60)
        rest.append({"rest": gap, "L": r["L"], "avoid": r["avoid"]})
    sessions = []
    for count in (1, 5, 10, 15, 20):
        iv = once_intervals() if count == 1 else rest_intervals(count, 15.0)
        r = run_protocol(iv, params=p, hold_min=7 * 24 * 60)
        sessions.append({"sessions": count, "L": r["L"], "avoid": r["avoid"], "A": r["A"]})
    peak = max(rest, key=lambda item: item["L"])
    by_count = {item["sessions"]: item["L"] for item in sessions}
    session_ratio = by_count[20] / max(by_count[10], 1e-12)
    return {
        "retention": retention,
        "cold": cold,
        "clip_binds_retention": any(clip_hours),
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
    return {"min": float(min(vals)), "max": float(max(vals)), "n_unique": len(set(round(v, 6) for v in vals))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a_maxs, l_maxs, rate_as, rate_ls, kxs = _grid()
    overlap = _overlap()
    jobs = [
        (float(a), float(l), float(ra), float(rl), float(kx), overlap)
        for a in a_maxs
        for l in l_maxs
        for ra in rate_as
        for rl in rate_ls
        for kx in kxs
    ]
    rows = []
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, jobs, chunksize=4), start=1):
            rows.append(row)
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)
    passed = [r for r in rows if r["pass_all"]]
    passed_050 = [r for r in rows if r["pass_all_050"]]
    passed_030 = [r for r in rows if r["pass_all_030"]]
    summary = {
        "n_rows": len(rows),
        "overlap_frac": overlap,
        "n_pass_ratios": int(sum(r["pass_ratios"] for r in rows)),
        "n_pass_all": len(passed),
        "n_pass_050": len(passed_050),
        "n_pass_030": len(passed_030),
        "n_clip_binds": int(sum(r["clip_binds"] for r in rows)),
        "n_clip_binds_3": int(sum(r["clip_binds_3"] for r in rows)),
        "n_distinguish_3": int(sum(r["distinguish_3"] for r in rows)),
        "n_distinguish_6": int(sum(r["distinguish_6"] for r in rows)),
        "pass_region": {
            "A_max": _region(passed, "A_max"),
            "L_max": _region(passed, "L_max"),
            "rate_A": _region(passed, "rate_A"),
            "rate_L": _region(passed, "rate_L"),
            "k_A": _region(passed, "k_A"),
            "k_L": _region(passed, "k_L"),
            "k_x": _region(passed, "k_x"),
        },
        "pass_050_region": {
            "A_max": _region(passed_050, "A_max"),
            "L_max": _region(passed_050, "L_max"),
            "rate_A": _region(passed_050, "rate_A"),
            "rate_L": _region(passed_050, "rate_L"),
            "k_x": _region(passed_050, "k_x"),
        },
    }
    best = None
    detail_payload = None
    relaxed_detail = None
    pool_for_best = passed or passed_050 or passed_030
    if pool_for_best:
        best = sorted(pool_for_best, key=lambda r: (-int(r["pass_all"]), -int(r["pass_all_050"]), -r["A_erased_frac"], -r["spaced_avoid_24"]))[0]
        detail_payload = detail(best["A_max"], best["L_max"], best["rate_A"], best["rate_L"], best["k_x"])
    elif rows:
        # No pass even at 0.30. Still record the highest spaced avoidance
        # among points that satisfy the two 24 h ratios, for the report.
        ratio_rows = [r for r in rows if r["pass_ratios"]]
        source = ratio_rows or rows
        best = sorted(source, key=lambda r: (-r["spaced_avoid_24"], -r["A_erased_frac"]))[0]
        detail_payload = detail(best["A_max"], best["L_max"], best["rate_A"], best["rate_L"], best["k_x"])
        summary["best_is_diagnostic_only"] = True
    payload = {
        "summary": summary,
        "best": best,
        "detail": detail_payload,
        "relaxed_detail": relaxed_detail,
        "rows": rows,
    }
    (OUT / "capacity_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    if best:
        print(
            "best",
            best["A_max"], best["L_max"], best["rate_A"], best["rate_L"], best["k_x"],
            best["spaced_avoid_24"], best["cxm_spaced_24"], best["A_erased_frac"],
            best["spaced_total_3"], best["clip_binds"],
        )


if __name__ == "__main__":
    main()

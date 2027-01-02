"""Sweep saturating short-term memory S."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from brain.tagless.ode import (
    avoidance_from_total,
    massed_intervals,
    once_intervals,
    rest_intervals,
    run_protocol,
    spaced_intervals,
)
from sim.tagless.criteria_sat_s import (
    PINNED_AVOID,
    SWEEP_DT,
    b_switch_ok,
    gate_checks,
    jobs,
    knockdown_ok,
)
from sim.tagless.sweep_delayed_sat_m import _params as delayed_params
from sim.tagless.sweep_delayed_sat_m import simulate as delayed_simulate
from sim.tagless.sweep_mbon_creb import _overlap

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"
TARGET_S = 0.9835


def _params(job):
    return delayed_params(job).copy(
        use_sat_s=True,
        S_max=float(job["S_max"]),
        k_S=float(job["k_S"]),
        k_Pm=float(job["k_P"]),
        k_E=float(job["k_E"]),
        k_A=float(job["k_A"]),
        k_M=float(job["k_M"]),
    )


def calibrate_k_s(job, target=TARGET_S):
    """Choose k_S so one trial ends near the previous single-trial S."""
    lo, hi = 0.2, 12.0
    best = hi
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        params = _params({**job, "k_S": mid})
        end = run_protocol(once_intervals(), params=params, hold_min=0.0, dt=SWEEP_DT, method="rk4")
        best = mid
        if end["S"] < target:
            lo = mid
        else:
            hi = mid
    return best


def _cheap(job):
    params = _params(job)
    once = run_protocol(once_intervals(), params=params, hold_min=0.0, dt=SWEEP_DT, method="rk4")
    spaced = run_protocol(spaced_intervals(), params=params, hold_min=0.0, dt=SWEEP_DT, method="rk4")
    massed = run_protocol(massed_intervals(), params=params, hold_min=0.0, dt=SWEEP_DT, method="rk4")
    once3 = run_protocol(once_intervals(), params=params, hold_min=180.0, dt=SWEEP_DT, method="rk4")
    spaced3 = run_protocol(spaced_intervals(), params=params, hold_min=180.0, dt=SWEEP_DT, method="rk4")
    massed5 = run_protocol(rest_intervals(5, 0.0), params=params, hold_min=180.0, dt=SWEEP_DT, method="rk4")
    once_avoid = avoidance_from_total(once["total"], "clip")
    return {
        **job,
        "once_imm_sum": once["total"],
        "once_imm_S": once["S"],
        "spaced_imm_sum": spaced["total"],
        "massed_imm_sum": massed["total"],
        "spaced_over_once_imm": spaced["total"] / max(once["total"], 1e-12),
        "massed_over_once_imm": massed["total"] / max(once["total"], 1e-12),
        "once_3_over_immediate": once3["avoid"] / max(once_avoid, 1e-12),
        "massed5_over_once_3": massed5["avoid"] / max(once3["avoid"], 1e-12),
        "spaced_total_3": spaced3["total"],
        "imm_ok": once["total"] <= 1.0 and spaced["total"] <= 1.0 and massed["total"] <= 1.0,
    }


def simulate(job):
    import sim.tagless.sweep_delayed_sat_m as delayed

    original = delayed._params
    delayed._params = _params
    try:
        sim = delayed_simulate(job)
    finally:
        delayed._params = original
    params = _params(job)
    sim["once_imm"] = run_protocol(once_intervals(), params=params, hold_min=0.0, dt=SWEEP_DT, method="rk4")
    sim["spaced_imm"] = run_protocol(spaced_intervals(), params=params, hold_min=0.0, dt=SWEEP_DT, method="rk4")
    sim["massed_imm"] = run_protocol(massed_intervals(), params=params, hold_min=0.0, dt=SWEEP_DT, method="rk4")
    sim["massed5_3h"] = run_protocol(rest_intervals(5, 0.0), params=params, hold_min=180.0, dt=SWEEP_DT, method="rk4")
    sim["once3h"] = run_protocol(once_intervals(), params=params, hold_min=180.0, dt=SWEEP_DT, method="rk4")
    return sim


def score(sim, job, overlap):
    immediate_clip = avoidance_from_total(sim["immediate"]["total"], "clip")
    immediate_raw = 0.8 * sim["immediate"]["total"]
    spaced24 = sim["spaced24"]["avoid"]
    spaced7 = sim["spaced7"]["avoid"]
    once_imm = sim["once_imm"]["total"]
    spaced_imm = sim["spaced_imm"]["total"]
    massed_imm = sim["massed_imm"]["total"]
    sampled_avoid = [
        avoidance_from_total(sim["once_imm"]["total"], "clip"),
        avoidance_from_total(sim["spaced_imm"]["total"], "clip"),
        avoidance_from_total(sim["massed_imm"]["total"], "clip"),
        sim["spaced3h"]["avoid"],
        spaced24,
        spaced7,
        sim["massed"]["avoid"],
        sim["once3h"]["avoid"],
    ]
    row = {
        **job,
        "immediate_avoid_clipped": immediate_clip,
        "immediate_avoid_unclipped": immediate_raw,
        "spaced_avoid_24": spaced24,
        "spaced_avoid_7": spaced7,
        "ratio_24_over_immediate": spaced24 / max(immediate_clip, 1e-12),
        "ratio_7d_over_immediate": spaced7 / max(immediate_clip, 1e-12),
        "ratio_24_over_immediate_unclipped": spaced24 / max(immediate_raw, 1e-12),
        "ratio_7d_over_immediate_unclipped": spaced7 / max(immediate_raw, 1e-12),
        "massed_spaced_24": sim["massed"]["avoid"] / max(spaced24, 1e-12),
        "cxm_spaced_24": sim["cxm"]["avoid"] / max(spaced24, 1e-12),
        "spaced_total_3": sim["spaced3h"]["total"],
        "once_3_over_immediate": sim["once3h"]["avoid"] / max(immediate_clip, 1e-12),
        "once_imm_sum": once_imm,
        "spaced_imm_sum": spaced_imm,
        "massed_imm_sum": massed_imm,
        "spaced_over_once_imm": spaced_imm / max(once_imm, 1e-12),
        "massed_over_once_imm": massed_imm / max(once_imm, 1e-12),
        "massed5_over_once_3": sim["massed5_3h"]["avoid"] / max(sim["once3h"]["avoid"], 1e-12),
        "pinned_any": any(value >= PINNED_AVOID for value in sampled_avoid),
        "pinned_24": spaced24 >= PINNED_AVOID,
        "max_B_1x": sim["max_B_1x"],
        "max_B_5": sim["max_B_5"],
        "max_B_10": sim["max_B_10"],
        "max_B_10m": sim["max_B_10m"],
        "B_day1_5": sim["B_day1_5"],
        "max_gate_1": sim["gate_1"],
        "max_gate_3": sim["gate_3"],
        "max_gate_5": sim["gate_5"],
        "max_gate_10": sim["gate_10"],
        "max_gate_10m": sim["gate_10m"],
        "kd_din_4": sim["kd_din_4"] / max(sim["spaced4"]["avoid"], 1e-12),
        "kd_din_7": sim["kd_din_7"] / max(spaced7, 1e-12),
        "kd_b_4": sim["kd_b_4"] / max(sim["spaced4"]["avoid"], 1e-12),
        "kd_b_7": sim["kd_b_7"] / max(spaced7, 1e-12),
        "kd_b_pre_1": sim["kd_b_pre_1"] / max(sim["spaced1"]["avoid"], 1e-12),
        "once_over_spaced": sim["once"]["avoid"] / max(spaced24, 1e-12),
    }
    row["gate_checks"] = gate_checks(row)
    row["b_switch"] = b_switch_ok(row)
    row["knockdown"] = knockdown_ok(row)
    row["imm_ok"] = (
        once_imm <= 1.0
        and spaced_imm <= 1.0
        and massed_imm <= 1.0
        and 0.85 <= row["spaced_over_once_imm"] <= 1.2
        and 0.85 <= row["massed_over_once_imm"] <= 1.2
    )
    row["pass"] = (
        row["imm_ok"]
        and (not row["pinned_any"])
        and row["spaced_total_3"] < 1.0
        and 0.35 <= row["once_3_over_immediate"] <= 0.50
        and 1.2 <= row["massed5_over_once_3"] <= 1.7
        and 0.40 <= row["massed_spaced_24"] <= 0.60
        and 0.40 <= row["cxm_spaced_24"] <= 0.60
        and 0.40 <= row["ratio_24_over_immediate"] <= 0.60
        and 0.40 <= row["ratio_7d_over_immediate"] <= 0.60
        and row["once_over_spaced"] <= 0.30
        and row["gate_checks"]
        and row["b_switch"]
        and row["knockdown"]
    )
    return row


def _cheap_worker(job):
    job = {**job, "k_S": calibrate_k_s(job)}
    return _cheap(job)


def _full_worker(args):
    job, overlap = args
    return score(simulate(job), job, overlap)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    grid = jobs()
    print("cheap jobs", len(grid), flush=True)
    cheap = []
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_cheap_worker, grid, chunksize=1), start=1):
            cheap.append(row)
            if i % 24 == 0 or i == len(grid):
                print(f"cheap {i}/{len(grid)}", flush=True)
    survivors = [row for row in cheap if row["imm_ok"]]
    if survivors:
        full_jobs = [{k: row[k] for k in row if k in grid[0] or k == "k_S"} for row in survivors]
    else:
        ranked = sorted(
            cheap,
            key=lambda row: (
                max(row["spaced_imm_sum"], row["massed_imm_sum"], row["once_imm_sum"]),
                abs(row["once_3_over_immediate"] - 0.43),
            ),
        )
        picked = []
        seen = set()
        for row in ranked:
            key = (row["s_max_factor"], row["k_M"], row["k_A"], row["k_E"])
            if key in seen:
                continue
            seen.add(key)
            picked.append(row)
            if len(picked) == 8:
                break
        # Always keep the calibrated base point for each S_max.
        for row in cheap:
            if (
                row["k_M"] == 0.03
                and row["k_P"] == 1.0
                and row["k_A"] == 0.0015
                and row["k_E"] == 0.007
            ):
                picked.append(row)
        full_jobs = []
        seen_jobs = set()
        for row in picked:
            key = (row["S_max"], row["k_S"], row["k_M"], row["k_P"], row["k_A"], row["k_E"])
            if key in seen_jobs:
                continue
            seen_jobs.add(key)
            full_jobs.append({
                **{k: row[k] for k in grid[0]},
                "k_S": row["k_S"],
            })
    print("full jobs", len(full_jobs), flush=True)
    overlap = _overlap()
    rows = []
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_full_worker, [(job, overlap) for job in full_jobs], chunksize=1), start=1):
            rows.append(row)
            print(f"full {i}/{len(full_jobs)}", flush=True)
    passed = [row for row in rows if row["pass"]]
    if passed:
        chosen = sorted(passed, key=lambda row: abs(row["once_3_over_immediate"] - 0.43))[0]
        diagnostic = False
    else:
        chosen = sorted(
            rows,
            key=lambda row: (
                max(row["spaced_imm_sum"], row["massed_imm_sum"]),
                abs(row["once_3_over_immediate"] - 0.43),
            ),
        )[0]
        diagnostic = True
    summary = {
        "n_cheap": len(cheap),
        "n_imm_ok": int(sum(row["imm_ok"] for row in cheap)),
        "n_full": len(rows),
        "n_pass": len(passed),
        "min_spaced_imm": min(row["spaced_imm_sum"] for row in cheap),
        "min_massed_imm": min(row["massed_imm_sum"] for row in cheap),
        "max_once_imm": max(row["once_imm_sum"] for row in cheap),
        "chosen_is_diagnostic_only": diagnostic,
    }
    payload = {"summary": summary, "chosen": chosen, "cheap": cheap, "rows": rows}
    (OUT / "sat_s_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    print("chosen", chosen["S_max"], chosen["k_S"], chosen["spaced_imm_sum"], chosen["pass"])


if __name__ == "__main__":
    main()

"""Sweep M and A around the delayed-E diagnostic and knockdown points."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brain.tagless.ode import (
    avoidance_from_total,
    massed_intervals,
    once_intervals,
    run_protocol,
    spaced_intervals,
)
from sim.tagless.criteria_ma_review import (
    DAY1_TOL,
    PINNED_AVOID,
    SWEEP_DT,
    b_switch_ok,
    gate_checks,
    jobs,
    knockdown_ok,
)
from sim.tagless.sweep_delayed_e import _params as delayed_params
from sim.tagless.sweep_delayed_e import simulate as delayed_simulate
from sim.tagless.sweep_mbon_creb import _overlap

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"
DAY = 24.0 * 60.0


def _params(job):
    return delayed_params(job).copy(
        k_M=float(job["k_M"]),
        k_A=float(job["k_A"]),
        tau_M=float(job["tau_M"]),
        tau_A=float(job["tau_A"]),
    )


def simulate(job):
    # delayed_simulate builds params through sweep_delayed_e._params.
    # Rebuild the same protocol set with the M and A overrides.
    import sim.tagless.sweep_delayed_e as delayed

    original = delayed._params
    delayed._params = _params
    try:
        sim = delayed_simulate(job)
    finally:
        delayed._params = original
    p = _params(job)
    sim["once3h"] = run_protocol(once_intervals(), params=p, hold_min=180, dt=SWEEP_DT, method="rk4")
    sim["massed3h"] = run_protocol(massed_intervals(), params=p, hold_min=180, dt=SWEEP_DT, method="rk4")
    return sim


def score(sim, job, overlap):
    immediate = avoidance_from_total(sim["immediate"]["total"], "clip")
    spaced24 = sim["spaced24"]["avoid"]
    spaced4 = sim["spaced4"]["avoid"]
    spaced7 = sim["spaced7"]["avoid"]
    parts = sim["parts3h"]
    once3 = sim["once3h"]
    massed3 = sim["massed3h"]
    row = {
        **job,
        "immediate_avoid": immediate,
        "spaced_avoid_24": spaced24,
        "spaced_avoid_4": spaced4,
        "spaced_avoid_7": spaced7,
        "ratio_24_over_immediate": spaced24 / max(immediate, 1e-12),
        "ratio_4_over_immediate": spaced4 / max(immediate, 1e-12),
        "ratio_7d_over_immediate": spaced7 / max(immediate, 1e-12),
        "massed_avoid_24": sim["massed"]["avoid"],
        "massed_spaced_24": sim["massed"]["avoid"] / max(spaced24, 1e-12),
        "cxm_spaced_24": sim["cxm"]["avoid"] / max(spaced24, 1e-12),
        "cxm_B_7": sim["cxm7"]["B"],
        "spaced_total_3": sim["spaced3h"]["total"],
        "spaced_avoid_3": sim["spaced3h"]["avoid"],
        "spaced_3_over_immediate": sim["spaced3h"]["avoid"] / max(immediate, 1e-12),
        "S_3": parts["S"],
        "M_3": parts["M"],
        "A_3": parts["A"],
        "E_3": parts["E"],
        "wB_3": parts["wB"],
        "once_total_3": once3["total"],
        "once_avoid_3": once3["avoid"],
        "once_3_over_immediate": once3["avoid"] / max(immediate, 1e-12),
        "once_M_3": once3["Mtm"],
        "once_A_3": once3["A"],
        "massed_total_3": massed3["total"],
        "massed_avoid_3": massed3["avoid"],
        "massed_M_3": massed3["Mtm"],
        "massed_A_3": massed3["A"],
        "cxm_ratio_3_unclipped": sim["cxm3h"]["total"] / max(sim["spaced3h"]["total"], 1e-12),
        "A_erased_frac": 0.0,
        "old_floor_056": spaced24 >= 0.56,
        "pinned_24": spaced24 >= PINNED_AVOID,
        "once_over_spaced": sim["once"]["avoid"] / max(spaced24, 1e-12),
        "blue_over_red": avoidance_from_total(overlap * sim["spaced24"]["total"], "clip") / max(spaced24, 1e-12),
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
        "B_7": sim["spaced7"]["B"],
        "E_7": sim["spaced7"]["E"],
        "E_24": sim["spaced24"]["E"],
        "A_24": sim["spaced24"]["A"],
        "crtc_1": sim["crtc_1"],
        "crtc_4": sim["crtc_4"],
        "crtc_7": sim["crtc_7"],
        "kd_din_4": sim["kd_din_4"] / max(spaced4, 1e-12),
        "kd_din_7": sim["kd_din_7"] / max(spaced7, 1e-12),
        "kd_b_4": sim["kd_b_4"] / max(spaced4, 1e-12),
        "kd_b_7": sim["kd_b_7"] / max(spaced7, 1e-12),
        "kd_b_pre_1": sim["kd_b_pre_1"] / max(sim["spaced1"]["avoid"], 1e-12),
    }
    row["gate_checks"] = gate_checks(row)
    row["b_switch"] = b_switch_ok(row)
    row["knockdown"] = knockdown_ok(row)
    row["unpinned_7d"] = (not row["pinned_24"]) and 0.40 <= row["ratio_7d_over_immediate"] <= 0.60
    row["crtc_window"] = (
        row["crtc_4"] >= 0.30 * max(row["crtc_1"], 1e-12)
        and row["crtc_7"] <= 0.30 * max(row["crtc_1"], 1e-12)
    )
    row["pass_retention"] = (
        0.40 <= row["ratio_7d_over_immediate"] <= 0.60
        and row["spaced_total_3"] < 1.0
        and 0.40 <= row["massed_spaced_24"] <= 0.60
        and 0.40 <= row["cxm_spaced_24"] <= 0.60
        and row["cxm_ratio_3_unclipped"] >= 0.80
        and row["once_over_spaced"] <= 0.30
    )
    row["pass"] = (
        row["pass_retention"]
        and row["unpinned_7d"]
        and row["b_switch"]
        and row["knockdown"]
        and row["gate_checks"]
    )
    return row


def _worker(args):
    job, overlap = args
    return score(simulate(job), job, overlap)


def recount_delayed():
    rows = json.loads((OUT / "delayed_e_sweep.json").read_text())["rows"]

    def kd(row, tol):
        return (
            row["kd_din_4"] <= 0.80
            and row["kd_din_7"] >= 0.90
            and row["kd_b_4"] <= 0.80
            and row["kd_b_7"] <= 0.80
            and abs(row["kd_b_pre_1"] - 1.0) <= tol
        )

    def passed(row, tol):
        return (
            row["pass_retention"]
            and row["unpinned_7d"]
            and row["b_switch"]
            and kd(row, tol)
            and row["gate_checks"]
        )

    return {
        "n_rows": len(rows),
        "n_kd_b_pre_05": int(sum(abs(r["kd_b_pre_1"] - 1.0) <= 0.05 for r in rows)),
        "n_kd_b_pre_15": int(sum(abs(r["kd_b_pre_1"] - 1.0) <= DAY1_TOL for r in rows)),
        "n_knockdown_05": int(sum(kd(r, 0.05) for r in rows)),
        "n_knockdown_15": int(sum(kd(r, DAY1_TOL) for r in rows)),
        "n_pass_05": int(sum(passed(r, 0.05) for r in rows)),
        "n_pass_15": int(sum(passed(r, DAY1_TOL) for r in rows)),
        "n_kd15_unpinned_7d": int(sum(kd(r, DAY1_TOL) and r["unpinned_7d"] for r in rows)),
        "n_kd15_ceil": int(sum(kd(r, DAY1_TOL) and r["spaced_total_3"] < 1.0 for r in rows)),
        "n_kd15_and_windows": int(sum(
            kd(r, DAY1_TOL)
            and r["unpinned_7d"]
            and 0.40 <= r["massed_spaced_24"] <= 0.60
            and 0.40 <= r["cxm_spaced_24"] <= 0.60
            and r["spaced_total_3"] < 1.0
            for r in rows
        )),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recount = recount_delayed()
    (OUT / "ma_review_recount.json").write_text(json.dumps(recount, indent=2))
    overlap = _overlap()
    grid = jobs()
    print("jobs", len(grid), flush=True)
    rows = []
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, [(job, overlap) for job in grid], chunksize=1), start=1):
            rows.append(row)
            if i % 10 == 0 or i == len(grid):
                print(f"{i}/{len(grid)}", flush=True)
    passed = [r for r in rows if r["pass"]]
    if passed:
        chosen, diagnostic = sorted(passed, key=lambda r: abs(r["ratio_7d_over_immediate"] - 0.5))[0], False
    else:
        pool_rows = [r for r in rows if r["spaced_total_3"] < 1.0 and r["b_switch"]] or rows
        chosen = sorted(
            pool_rows,
            key=lambda r: (
                abs(r["ratio_7d_over_immediate"] - 0.5),
                not (0.40 <= r["massed_spaced_24"] <= 0.60),
                r["pinned_24"],
                r["spaced_total_3"],
            ),
        )[0]
        diagnostic = True
    summary = {
        "n_rows": len(rows),
        "n_pass": len(passed),
        "n_unpinned_7d": int(sum(r["unpinned_7d"] for r in rows)),
        "n_7d_window": int(sum(0.4 <= r["ratio_7d_over_immediate"] <= 0.6 for r in rows)),
        "n_pinned": int(sum(r["pinned_24"] for r in rows)),
        "n_ceil": int(sum(r["spaced_total_3"] < 1.0 for r in rows)),
        "n_massed_window": int(sum(0.4 <= r["massed_spaced_24"] <= 0.6 for r in rows)),
        "n_cxm_window": int(sum(0.4 <= r["cxm_spaced_24"] <= 0.6 for r in rows)),
        "n_b_switch": int(sum(r["b_switch"] for r in rows)),
        "n_knockdown": int(sum(r["knockdown"] for r in rows)),
        "n_gate_checks": int(sum(r["gate_checks"] for r in rows)),
        "n_old_floor_056": int(sum(r["old_floor_056"] for r in rows)),
        "n_ceil_and_massed": int(sum(r["spaced_total_3"] < 1.0 and 0.4 <= r["massed_spaced_24"] <= 0.6 for r in rows)),
        "n_ceil_unpinned_7d": int(sum(r["spaced_total_3"] < 1.0 and r["unpinned_7d"] for r in rows)),
        "n_kd_and_ceil_and_windows": int(sum(
            r["knockdown"] and r["spaced_total_3"] < 1.0 and r["unpinned_7d"]
            and 0.4 <= r["massed_spaced_24"] <= 0.6 and 0.4 <= r["cxm_spaced_24"] <= 0.6
            for r in rows
        )),
        "massed_spaced_median": float(np.median([r["massed_spaced_24"] for r in rows])),
        "ceil_min": min(r["spaced_total_3"] for r in rows),
        "once_3_over_immediate_median": float(np.median([r["once_3_over_immediate"] for r in rows])),
        "chosen_is_diagnostic_only": diagnostic,
        "recount": recount,
    }
    payload = {"summary": summary, "chosen": chosen, "rows": rows}
    (OUT / "ma_review_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    print(
        "chosen",
        chosen["bx_mode"],
        chosen["gain"],
        chosen["k_E"],
        chosen["k_M"],
        chosen["k_A"],
        chosen["tau_M"],
        chosen["tau_A"],
        chosen["spaced_total_3"],
        chosen["massed_spaced_24"],
        chosen["ratio_7d_over_immediate"],
        chosen["pass"],
    )


if __name__ == "__main__":
    main()

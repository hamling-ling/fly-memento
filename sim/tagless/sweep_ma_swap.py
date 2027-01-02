"""Sweep M and A around the Wu+B pass point."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brain.tagless.ode import massed_intervals, once_intervals, run_protocol, spaced_intervals
from sim.tagless.criteria_ma_swap import (
    PINNED_AVOID,
    SWEEP_DT,
    b_switch_ok,
    gate_checks,
    jobs,
    knockdown_ok,
)
from sim.tagless.sweep_mbon_creb import _overlap
from sim.tagless.sweep_wu_b import _params, simulate as wu_simulate

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def simulate(job):
    sim = wu_simulate(job)
    p = _params(job)
    sim["massed3h"] = run_protocol(massed_intervals(), params=p, hold_min=180, dt=SWEEP_DT, method="rk4")
    return sim


def _parts(result):
    return {
        "S": result["S"],
        "M": result["Mtm"],
        "A": result["A"],
        "E": result["E"],
        "sum": result["total"],
        "avoid": result["avoid"],
    }


def score(sim, job, overlap):
    from brain.tagless.ode import avoidance_from_total

    immediate = avoidance_from_total(sim["immediate"]["total"], "clip")
    spaced24 = sim["spaced24"]["avoid"]
    spaced4 = sim["spaced4"]["avoid"]
    spaced7 = sim["spaced7"]["avoid"]
    parts = sim["parts3h"]
    once = _parts(sim["once3h"])
    spaced = _parts(sim["spaced3h"])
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
        "spaced_total_3": sim["spaced3h"]["total"],
        "S_3": parts["S"],
        "M_3": parts["M"],
        "A_3": parts["A"],
        "E_3": parts["E"],
        "once_S_3": once["S"],
        "once_M_3": once["M"],
        "once_A_3": once["A"],
        "once_E_3": once["E"],
        "once_total_3": once["sum"],
        "once_avoid_3": once["avoid"],
        "once_3_over_immediate": once["avoid"] / max(immediate, 1e-12),
        "spaced_S_3": spaced["S"],
        "spaced_M_3": spaced["M"],
        "spaced_A_3": spaced["A"],
        "spaced_E_3": spaced["E"],
        "massed_total_3": sim["massed3h"]["total"],
        "massed_M_3": sim["massed3h"]["Mtm"],
        "massed_A_3": sim["massed3h"]["A"],
        "cxm_ratio_3_unclipped": sim["cxm3h"]["total"] / max(sim["spaced3h"]["total"], 1e-12),
        "pinned_24": spaced24 >= PINNED_AVOID,
        "once_over_spaced": sim["once"]["avoid"] / max(spaced24, 1e-12),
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
        "kd_din_4": sim["kd_din_4"] / max(spaced4, 1e-12),
        "kd_din_7": sim["kd_din_7"] / max(spaced7, 1e-12),
        "kd_b_4": sim["kd_b_4"] / max(spaced4, 1e-12),
        "kd_b_7": sim["kd_b_7"] / max(spaced7, 1e-12),
        "kd_b_pre_1": sim["kd_b_pre_1"] / max(sim["spaced1"]["avoid"], 1e-12),
    }
    row["gate_checks"] = gate_checks(row)
    row["b_switch"] = b_switch_ok(row)
    row["knockdown"] = knockdown_ok(row)
    row["retention_24"] = (not row["pinned_24"]) and 0.40 <= row["ratio_24_over_immediate"] <= 0.60
    row["retention_7d"] = 0.40 <= row["ratio_7d_over_immediate"] <= 0.60
    row["pass"] = (
        row["retention_24"]
        and row["retention_7d"]
        and row["spaced_total_3"] < 1.0
        and 0.40 <= row["massed_spaced_24"] <= 0.60
        and 0.40 <= row["cxm_spaced_24"] <= 0.60
        and row["once_over_spaced"] <= 0.30
        and row["b_switch"]
        and row["knockdown"]
        and row["gate_checks"]
    )
    return row


def _worker(args):
    job, overlap = args
    return score(simulate(job), job, overlap)


def recount_previous():
    rows = json.loads((OUT / "wu_b_sweep.json").read_text())["rows"]
    old = [r for r in rows if r["pass"]]
    return {
        "n_old_pass": len(old),
        "n_old_pass_and_24_window": int(sum(0.40 <= r["ratio_24_over_immediate"] <= 0.60 for r in old)),
        "old_pass_24_ratio_min": min(r["ratio_24_over_immediate"] for r in old),
        "old_pass_24_ratio_max": max(r["ratio_24_over_immediate"] for r in old),
        "old_pass_once_3": old[0]["once_3_over_immediate"],
    }


def pareto(rows):
    """Points not dominated on higher single 3 h ratio and lower spaced 3 h sum."""
    front = []
    for row in rows:
        dominated = False
        for other in rows:
            if other is row:
                continue
            better_or_equal = (
                other["once_3_over_immediate"] >= row["once_3_over_immediate"]
                and other["spaced_total_3"] <= row["spaced_total_3"]
            )
            strictly = (
                other["once_3_over_immediate"] > row["once_3_over_immediate"]
                or other["spaced_total_3"] < row["spaced_total_3"]
            )
            if better_or_equal and strictly:
                dominated = True
                break
        if not dominated:
            front.append({
                "k_M": row["k_M"],
                "tau_M": row["tau_M"],
                "k_A": row["k_A"],
                "tau_A": row["tau_A"],
                "once_3_over_immediate": row["once_3_over_immediate"],
                "spaced_total_3": row["spaced_total_3"],
                "massed_spaced_24": row["massed_spaced_24"],
                "pass": row["pass"],
            })
    front.sort(key=lambda r: r["once_3_over_immediate"])
    return front


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    overlap = _overlap()
    grid = jobs()
    print("jobs", len(grid), flush=True)
    rows = []
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, [(job, overlap) for job in grid], chunksize=1), start=1):
            rows.append(row)
            if i % 6 == 0 or i == len(grid):
                print(f"{i}/{len(grid)}", flush=True)
    passed = [r for r in rows if r["pass"]]
    if passed:
        chosen = sorted(passed, key=lambda r: (-r["once_3_over_immediate"], abs(r["ratio_7d_over_immediate"] - 0.5)))[0]
        diagnostic = False
    else:
        chosen = sorted(rows, key=lambda r: (-r["once_3_over_immediate"], r["spaced_total_3"]))[0]
        diagnostic = True
    # Compromise among points that keep the spaced 3 h sum < 1:
    # highest single-trial 3 h ratio, then closeness of 7 d ratio to 0.50.
    under = [r for r in rows if r["spaced_total_3"] < 1.0] or rows
    compromise = sorted(under, key=lambda r: (-r["once_3_over_immediate"], abs(r["ratio_7d_over_immediate"] - 0.5)))[0]
    summary = {
        "n_rows": len(rows),
        "n_pass": len(passed),
        "n_retention_24": int(sum(r["retention_24"] for r in rows)),
        "n_retention_7d": int(sum(r["retention_7d"] for r in rows)),
        "n_pinned": int(sum(r["pinned_24"] for r in rows)),
        "n_ceil": int(sum(r["spaced_total_3"] < 1.0 for r in rows)),
        "n_massed_window": int(sum(0.4 <= r["massed_spaced_24"] <= 0.6 for r in rows)),
        "n_cxm_window": int(sum(0.4 <= r["cxm_spaced_24"] <= 0.6 for r in rows)),
        "n_b_switch": int(sum(r["b_switch"] for r in rows)),
        "n_knockdown": int(sum(r["knockdown"] for r in rows)),
        "n_gate_checks": int(sum(r["gate_checks"] for r in rows)),
        "once_3_min": min(r["once_3_over_immediate"] for r in rows),
        "once_3_max": max(r["once_3_over_immediate"] for r in rows),
        "once_3_max_under_ceil": max(r["once_3_over_immediate"] for r in under),
        "ceil_min": min(r["spaced_total_3"] for r in rows),
        "chosen_is_diagnostic_only": diagnostic,
        "previous": recount_previous(),
    }
    late = {}
    p = _params(chosen)
    for days in (14, 30):
        r = run_protocol(spaced_intervals(), params=p, hold_min=days * 24 * 60, dt=SWEEP_DT, method="rk4")
        late[str(days)] = {"avoid": r["avoid"], "B": r["B"], "E": r["E"]}
    payload = {
        "summary": summary,
        "chosen": chosen,
        "compromise": compromise,
        "pareto": pareto(rows),
        "late": late,
        "rows": rows,
    }
    (OUT / "ma_swap_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    print("chosen", chosen["k_M"], chosen["tau_M"], chosen["k_A"], chosen["tau_A"], chosen["once_3_over_immediate"], chosen["pass"])
    print("compromise", compromise["k_M"], compromise["tau_M"], compromise["k_A"], compromise["once_3_over_immediate"], compromise["spaced_total_3"], compromise["pass"])


if __name__ == "__main__":
    main()

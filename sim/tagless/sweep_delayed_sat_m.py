"""Sweep delayed saturating M. M-only family first."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brain.tagless.ode import (
    SynapseState,
    massed_intervals,
    once_intervals,
    rest_intervals,
    run_protocol,
    spaced_intervals,
    step_synapse_rk4,
)
from sim.tagless.criteria_delayed_sat_m import (
    PINNED_AVOID,
    SWEEP_DT,
    b_switch_ok,
    gate_checks,
    jobs,
    knockdown_ok,
)
from sim.tagless.sweep_mbon_creb import _overlap
from sim.tagless.sweep_wu_b import _params as wu_params
from sim.tagless.sweep_wu_b import simulate as wu_simulate

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def _params(job):
    return wu_params(job).copy(
        use_delayed_m=True,
        tau_Pm=float(job["tau_P"]),
        k_Pm=float(job["k_P"]),
        M_max=float(job["M_max"]),
        use_sat_a=bool(job["use_sat_a"]),
        A_max=float(job["A_max"]),
        k_M=float(job["k_M"]),
        tau_M=float(job["tau_M"]),
    )


def _m_peak(params):
    state = SynapseState()
    intervals = once_intervals()
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + 180.0) / SWEEP_DT - 1e-12))
    peak = 0.0
    peak_t = 0.0
    for i in range(n):
        t_eval = i * SWEEP_DT
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        step_synapse_rk4(state, SWEEP_DT, cs, params, reward=False, block_d=False)
        if state.t >= t_end and state.Mtm >= peak:
            peak = state.Mtm
            peak_t = state.t - t_end
    return peak, peak_t


def simulate(job):
    import sim.tagless.sweep_wu_b as wu

    original = wu._params
    wu._params = _params
    try:
        sim = wu_simulate(job)
    finally:
        wu._params = original
    p = _params(job)
    sim["once_imm"] = run_protocol(once_intervals(), params=p, hold_min=0.0, dt=SWEEP_DT, method="rk4")
    sim["spaced_imm"] = run_protocol(spaced_intervals(), params=p, hold_min=0.0, dt=SWEEP_DT, method="rk4")
    sim["massed_imm"] = run_protocol(massed_intervals(), params=p, hold_min=0.0, dt=SWEEP_DT, method="rk4")
    sim["massed5_3h"] = run_protocol(rest_intervals(5, 0.0), params=p, hold_min=180.0, dt=SWEEP_DT, method="rk4")
    peak, peak_t = _m_peak(p)
    sim["m_peak"] = peak
    sim["m_peak_min"] = peak_t
    return sim


def score(sim, job, overlap):
    from brain.tagless.ode import avoidance_from_total

    immediate = avoidance_from_total(sim["immediate"]["total"], "clip")
    spaced24 = sim["spaced24"]["avoid"]
    spaced4 = sim["spaced4"]["avoid"]
    spaced7 = sim["spaced7"]["avoid"]
    parts = sim["parts3h"]
    once3 = sim["once3h"]
    row = {
        **job,
        "immediate_avoid": immediate,
        "spaced_avoid_24": spaced24,
        "spaced_avoid_7": spaced7,
        "ratio_24_over_immediate": spaced24 / max(immediate, 1e-12),
        "ratio_7d_over_immediate": spaced7 / max(immediate, 1e-12),
        "massed_spaced_24": sim["massed"]["avoid"] / max(spaced24, 1e-12),
        "cxm_spaced_24": sim["cxm"]["avoid"] / max(spaced24, 1e-12),
        "spaced_total_3": sim["spaced3h"]["total"],
        "S_3": parts["S"],
        "M_3": parts["M"],
        "A_3": parts["A"],
        "E_3": parts["E"],
        "once_3_over_immediate": once3["avoid"] / max(immediate, 1e-12),
        "once_imm_sum": sim["once_imm"]["total"],
        "once_imm_S": sim["once_imm"]["S"],
        "once_imm_M": sim["once_imm"]["Mtm"],
        "spaced_imm_sum": sim["spaced_imm"]["total"],
        "massed_imm_sum": sim["massed_imm"]["total"],
        "massed5_over_once_3": sim["massed5_3h"]["avoid"] / max(once3["avoid"], 1e-12),
        "m_peak": sim["m_peak"],
        "m_peak_min": sim["m_peak_min"],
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
        "kd_din_4": sim["kd_din_4"] / max(sim["spaced4"]["avoid"], 1e-12),
        "kd_din_7": sim["kd_din_7"] / max(spaced7, 1e-12),
        "kd_b_4": sim["kd_b_4"] / max(sim["spaced4"]["avoid"], 1e-12),
        "kd_b_7": sim["kd_b_7"] / max(spaced7, 1e-12),
        "kd_b_pre_1": sim["kd_b_pre_1"] / max(sim["spaced1"]["avoid"], 1e-12),
        "E_24": sim["spaced24"]["E"],
        "B_7": sim["spaced7"]["B"],
    }
    row["gate_checks"] = gate_checks(row)
    row["b_switch"] = b_switch_ok(row)
    row["knockdown"] = knockdown_ok(row)
    row["retention"] = (
        (not row["pinned_24"])
        and 0.40 <= row["ratio_24_over_immediate"] <= 0.60
        and 0.40 <= row["ratio_7d_over_immediate"] <= 0.60
    )
    row["new_targets"] = (
        0.35 <= row["once_3_over_immediate"] <= 0.50
        and row["once_imm_sum"] <= 1.0
        and 1.2 <= row["massed5_over_once_3"] <= 1.7
        and 30.0 <= row["m_peak_min"] <= 120.0
    )
    row["pass"] = (
        row["retention"]
        and row["spaced_total_3"] < 1.0
        and 0.40 <= row["massed_spaced_24"] <= 0.60
        and 0.40 <= row["cxm_spaced_24"] <= 0.60
        and row["once_over_spaced"] <= 0.30
        and row["b_switch"]
        and row["knockdown"]
        and row["gate_checks"]
        and row["new_targets"]
    )
    return row


def _worker(args):
    job, overlap = args
    return score(simulate(job), job, overlap)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    overlap = _overlap()
    grid = jobs()
    print("jobs", len(grid), flush=True)
    rows = []
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, [(job, overlap) for job in grid], chunksize=1), start=1):
            rows.append(row)
            if i % 8 == 0 or i == len(grid):
                print(f"{i}/{len(grid)}", flush=True)
    passed = [r for r in rows if r["pass"]]
    if passed:
        chosen = sorted(passed, key=lambda r: abs(r["once_3_over_immediate"] - 0.43))[0]
        diagnostic = False
    else:
        chosen = sorted(rows, key=lambda r: (abs(r["once_3_over_immediate"] - 0.43), r["spaced_total_3"]))[0]
        diagnostic = True
    summary = {
        "family": "M",
        "n_rows": len(rows),
        "n_pass": len(passed),
        "n_retention": int(sum(r["retention"] for r in rows)),
        "n_ceil": int(sum(r["spaced_total_3"] < 1.0 for r in rows)),
        "n_massed_window": int(sum(0.4 <= r["massed_spaced_24"] <= 0.6 for r in rows)),
        "n_cxm_window": int(sum(0.4 <= r["cxm_spaced_24"] <= 0.6 for r in rows)),
        "n_knockdown": int(sum(r["knockdown"] for r in rows)),
        "n_b_switch": int(sum(r["b_switch"] for r in rows)),
        "n_gate_checks": int(sum(r["gate_checks"] for r in rows)),
        "n_once_band": int(sum(0.35 <= r["once_3_over_immediate"] <= 0.50 for r in rows)),
        "n_imm_sum": int(sum(r["once_imm_sum"] <= 1.0 for r in rows)),
        "n_massed5": int(sum(1.2 <= r["massed5_over_once_3"] <= 1.7 for r in rows)),
        "n_peak": int(sum(30.0 <= r["m_peak_min"] <= 120.0 for r in rows)),
        "once_3_max": max(r["once_3_over_immediate"] for r in rows),
        "chosen_is_diagnostic_only": diagnostic,
    }
    payload = {"summary": summary, "chosen": chosen, "rows": rows}
    (OUT / "delayed_sat_m_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    print("chosen", chosen["tau_P"], chosen["M_max"], chosen["tau_M"], chosen["k_M"], chosen["once_3_over_immediate"], chosen["pass"])


if __name__ == "__main__":
    main()

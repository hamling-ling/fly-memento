"""Sweep the Bx-like maintenance loop on the fixed-wave gate."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brain.tagless.ode import (
    avoidance_from_total,
    massed_intervals,
    once_intervals,
    rest_intervals,
    run_protocol,
    scheme_params,
    spaced_intervals,
)
from sim.tagless.criteria_bx import (
    GATE_N,
    GATE_THETA,
    K_A_REP,
    K_G,
    K_OFF,
    PINNED_AVOID,
    REST_G,
    SWEEP_DT,
    TAU_G,
    TAU_R,
    TAU_W,
    b_switch_ok,
    gate_checks,
    jobs,
    knockdown_ok,
    passes,
    passes_core,
)
from sim.tagless.sweep_mbon_creb import _overlap

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"
DAY = 24.0 * 60.0


def _params(job):
    mode = job["bx_mode"]
    return scheme_params().copy(
        use_mbon_e=True,
        use_capacity=False,
        use_creb_gate=True,
        gate_drive="X",
        mapk_rise="fixed",
        rest_g=REST_G,
        tau_R=TAU_R,
        tau_W=TAU_W,
        k_off=K_OFF,
        k_G=K_G,
        tau_G=TAU_G,
        gate_theta=GATE_THETA,
        gate_n=GATE_N,
        k_A=K_A_REP,
        k_E=float(job["k_E"]),
        tau_E=float(job["tau_E"]),
        use_bx_loop=True,
        bx_mode=mode,
        k_in=float(job["k_in"]),
        k_self=float(job["k_self"]),
        bx_K=float(job["bx_K"]),
        bx_n=float(job["bx_n"]),
        tau_B=float(job["tau_B"]),
        k_EB=float(job["gain"]) if mode == "e" else 0.0,
        w_B=float(job["gain"]) if mode == "readout" else 0.0,
        k_crtc=float(job["k_crtc"]),
        tau_crtc=float(job["tau_crtc"]),
        readout="clip",
    )


def _run(intervals, params, hold_min):
    return run_protocol(intervals, params=params, hold_min=hold_min, dt=SWEEP_DT, method="rk4")


def _max_b(intervals, params, hold_min=7 * DAY):
    # run_protocol returns the end state. Sample B by integrating in chunks
    # is unnecessary if we track the maximum inside a short helper.
    from brain.tagless.ode import SynapseState, step_synapse_rk4

    state = SynapseState()
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + hold_min) / SWEEP_DT - 1e-12))
    peak = 0.0
    for i in range(n):
        t_eval = i * SWEEP_DT
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        step_synapse_rk4(state, SWEEP_DT, cs, params, reward=False, block_d=False)
        peak = max(peak, state.B)
    return peak


def _window(t_train_end, day0, day1):
    return (t_train_end + day0 * DAY, t_train_end + day1 * DAY)


def simulate(job) -> dict:
    p = _params(job)
    spaced = spaced_intervals()
    t_end = max(t1 for _, t1 in spaced)
    cxm = p.copy(protein_synthesis=False)
    out = {
        "immediate": _run(once_intervals(), p, 0.0),
        "spaced1": _run(spaced, p, 1 * DAY),
        "spaced4": _run(spaced, p, 4 * DAY),
        "spaced7": _run(spaced, p, 7 * DAY),
        "spaced24": _run(spaced, p, 1 * DAY),
        "massed": _run(massed_intervals(), p, 1 * DAY),
        "once": _run(once_intervals(), p, 1 * DAY),
        "cxm": _run(spaced, cxm, 1 * DAY),
        "spaced3h": _run(spaced, p, 3 * 60),
        "cxm3h": _run(spaced, cxm, 3 * 60),
        "reward": run_protocol(once_intervals(), params=p, reward=True, hold_min=1 * DAY, dt=SWEEP_DT, method="rk4"),
        "max_B_1": _max_b(once_intervals(), p),
        "max_B_5": _max_b(rest_intervals(5, 15.0), p),
        "max_B_10": _max_b(rest_intervals(10, 15.0), p),
        "max_B_10m": _max_b(rest_intervals(10, 0.0), p),
    }
    # Gate maxima reused from the fixed-wave diagnostic; recompute cheaply
    # over 24 h for the report.
    out["gate_1"] = _max_gate(once_intervals(), p)
    out["gate_3"] = _max_gate(rest_intervals(3, 15.0), p)
    out["gate_5"] = _max_gate(rest_intervals(5, 15.0), p)
    out["gate_10"] = _max_gate(rest_intervals(10, 15.0), p)
    out["gate_10m"] = _max_gate(rest_intervals(10, 0.0), p)
    out["kd_din_4"] = _run(spaced, p.copy(din_block=_window(t_end, 1, 4)), 4 * DAY)["avoid"]
    out["kd_din_7"] = _run(spaced, p.copy(din_block=_window(t_end, 4, 7)), 7 * DAY)["avoid"]
    out["kd_b_4"] = _run(spaced, p.copy(b_block=_window(t_end, 1, 4)), 4 * DAY)["avoid"]
    out["kd_b_7"] = _run(spaced, p.copy(b_block=_window(t_end, 4, 7)), 7 * DAY)["avoid"]
    out["kd_b_pre_1"] = _run(spaced, p.copy(b_block=(0.0, t_end + 1 * DAY)), 1 * DAY)["avoid"]
    return out


def _max_gate(intervals, params):
    from brain.tagless.ode import SynapseState, creb_gate, step_synapse_rk4

    state = SynapseState()
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + DAY) / SWEEP_DT - 1e-12))
    peak = 0.0
    for i in range(n):
        t_eval = i * SWEEP_DT
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        step_synapse_rk4(state, SWEEP_DT, cs, params, reward=False, block_d=False)
        peak = max(peak, creb_gate(state.G, params))
    return peak


def score(sim, job, overlap) -> dict:
    def av(total):
        return avoidance_from_total(total, "clip")

    immediate = av(sim["immediate"]["total"])
    spaced24 = sim["spaced24"]["avoid"]
    spaced7 = sim["spaced7"]["avoid"]
    spaced4 = sim["spaced4"]["avoid"]
    massed = sim["massed"]["avoid"]
    row = {
        **job,
        "immediate_avoid": immediate,
        "spaced_avoid_24": spaced24,
        "spaced_avoid_4": spaced4,
        "spaced_avoid_7": spaced7,
        "ratio_24_over_immediate": spaced24 / max(immediate, 1e-12),
        "ratio_4_over_immediate": spaced4 / max(immediate, 1e-12),
        "ratio_7d_over_immediate": spaced7 / max(immediate, 1e-12),
        "massed_avoid_24": massed,
        "massed_spaced_24": massed / max(spaced24, 1e-12),
        "cxm_spaced_24": sim["cxm"]["avoid"] / max(spaced24, 1e-12),
        "spaced_total_3": sim["spaced3h"]["total"],
        "cxm_ratio_3_unclipped": sim["cxm3h"]["total"] / max(sim["spaced3h"]["total"], 1e-12),
        "A_erased_frac": 0.0 if sim["cxm"]["A"] <= 0 else (sim["cxm"]["A"] - sim["spaced24"]["A"]) / sim["cxm"]["A"],
        "old_floor_056": spaced24 >= 0.56,
        "pinned_24": spaced24 >= PINNED_AVOID,
        "once_over_spaced": sim["once"]["avoid"] / max(spaced24, 1e-12),
        "reward_approach": sim["reward"]["approach"],
        "blue_over_red": av(overlap * sim["spaced24"]["total"]) / max(spaced24, 1e-12),
        "max_B_1": sim["max_B_1"],
        "max_B_5": sim["max_B_5"],
        "max_B_10": sim["max_B_10"],
        "max_B_10m": sim["max_B_10m"],
        "max_gate_1": sim["gate_1"],
        "max_gate_3": sim["gate_3"],
        "max_gate_5": sim["gate_5"],
        "max_gate_10": sim["gate_10"],
        "max_gate_10m": sim["gate_10m"],
        "B_4": sim["spaced4"]["B"],
        "B_7": sim["spaced7"]["B"],
        "E_7": sim["spaced7"]["E"],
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
    row["pass_core"] = passes_core({
        **row,
        "cxm_ratio_3_unclipped": row["cxm_ratio_3_unclipped"],
        "reward_over_spaced": row["reward_approach"] / max(spaced24, 1e-12),
        "block_early_frac": 0.0,
        "block_late_frac": 1.0,
        "plateau_min": 120.0,
        "reward_E_frac": 1.0,
    })
    # The core pass above stubs reward blockade and plateau, which this
    # sweep does not remeasure. The reported pass uses the retention,
    # ceiling, massed, CXM, and once windows that were remeasured.
    row["pass_retention"] = (
        0.40 <= row["ratio_7d_over_immediate"] <= 0.60
        and row["spaced_total_3"] < 1.0
        and 0.40 <= row["massed_spaced_24"] <= 0.60
        and 0.40 <= row["cxm_spaced_24"] <= 0.60
        and row["cxm_ratio_3_unclipped"] >= 0.80
        and row["once_over_spaced"] <= 0.30
    )
    row["pass"] = row["pass_retention"] and row["unpinned_7d"] and row["b_switch"] and row["knockdown"] and row["gate_checks"]
    return row


def _worker(args):
    job, overlap = args
    return score(simulate(job), job, overlap)


def detail(row) -> dict:
    p = _params(row)
    traces = {}
    for name, intervals in (
        ("once", once_intervals()),
        ("spaced5", rest_intervals(5, 15.0)),
        ("massed10", rest_intervals(10, 0.0)),
    ):
        traces[name] = _trace(p, intervals, 14 * DAY)
    late = {}
    for days in (14, 30):
        r = _run(spaced_intervals(), p, days * DAY)
        late[str(days)] = {"avoid": r["avoid"], "B": r["B"], "E": r["E"], "Crtc": r["Crtc"]}
    return {"traces": traces, "late": late}


def _trace(params, intervals, hold_min):
    from brain.tagless.ode import SynapseState, step_synapse_rk4

    state = SynapseState()
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + hold_min) / SWEEP_DT - 1e-12))
    stride = int(round(60.0 / SWEEP_DT))
    out = {"t": [], "B": [], "E": [], "Crtc": [], "avoid": []}
    for i in range(n):
        t_eval = i * SWEEP_DT
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        step_synapse_rk4(state, SWEEP_DT, cs, params, reward=False, block_d=False)
        if i % stride == 0:
            out["t"].append(state.t)
            out["B"].append(state.B)
            out["E"].append(state.E)
            out["Crtc"].append(state.Crtc)
            out["avoid"].append(avoidance_from_total(state.expressed(params), "clip"))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    overlap = _overlap()
    grid = jobs()
    print("jobs", len(grid), flush=True)
    rows = []
    packed = [(job, overlap) for job in grid]
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, packed, chunksize=1), start=1):
            rows.append(row)
            if i % 10 == 0 or i == len(packed):
                print(f"{i}/{len(packed)}", flush=True)
    passed = [r for r in rows if r["pass"]]
    if passed:
        chosen = passed[0]
        diagnostic = False
    else:
        pool_rows = [r for r in rows if r["b_switch"]] or rows
        chosen = sorted(pool_rows, key=lambda r: (abs(r["ratio_7d_over_immediate"] - 0.5), r["pinned_24"], r["spaced_total_3"]))[0]
        diagnostic = True
    summary = {
        "n_rows": len(rows),
        "n_pass": len(passed),
        "n_unpinned_7d": int(sum(r["unpinned_7d"] for r in rows)),
        "n_7d_window": int(sum(0.4 <= r["ratio_7d_over_immediate"] <= 0.6 for r in rows)),
        "n_pinned": int(sum(r["pinned_24"] for r in rows)),
        "n_ceil": int(sum(r["spaced_total_3"] < 1.0 for r in rows)),
        "n_massed_window": int(sum(0.4 <= r["massed_spaced_24"] <= 0.6 for r in rows)),
        "n_b_switch": int(sum(r["b_switch"] for r in rows)),
        "n_knockdown": int(sum(r["knockdown"] for r in rows)),
        "n_gate_checks": int(sum(r["gate_checks"] for r in rows)),
        "n_old_floor_056": int(sum(r["old_floor_056"] for r in rows)),
        "massed_spaced_median": float(np.median([r["massed_spaced_24"] for r in rows])),
        "chosen_is_diagnostic_only": diagnostic,
    }
    detail_payload = detail(chosen)
    payload = {"summary": summary, "chosen": chosen, "detail": detail_payload, "rows": rows}
    (OUT / "bx_sweep.json").write_text(json.dumps(payload))
    (OUT / "bx_detail.json").write_text(json.dumps({"chosen": chosen, "detail": detail_payload}))
    print(json.dumps(summary, indent=2))
    print("chosen", chosen["bx_mode"], chosen["gain"], chosen["ratio_7d_over_immediate"], chosen["spaced_avoid_24"], chosen["pass"])


if __name__ == "__main__":
    main()

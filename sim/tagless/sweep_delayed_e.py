"""Sweep the delayed-E variant on the slow-B knockdown neighborhood."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brain.tagless.ode import (
    SynapseState,
    avoidance_from_total,
    creb_gate,
    massed_intervals,
    once_intervals,
    rest_intervals,
    run_protocol,
    scheme_params,
    spaced_intervals,
    step_synapse_rk4,
)
from sim.tagless.criteria_delayed_e import (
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
    neighborhood,
)
from sim.tagless.sweep_mbon_creb import _overlap
from sim.tagless.sweep_slow_bx import _params as slow_params

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"
DAY = 24.0 * 60.0


def _params(job):
    return slow_params(job).copy(e_delay=True)


def _run(intervals, params, hold_min):
    return run_protocol(intervals, params=params, hold_min=hold_min, dt=SWEEP_DT, method="rk4")


def _track(intervals, params, hold_min):
    state = SynapseState()
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + hold_min) / SWEEP_DT - 1e-12))
    peak_b = 0.0
    peak_gate = 0.0
    day1 = None
    for i in range(n):
        t_eval = i * SWEEP_DT
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        step_synapse_rk4(state, SWEEP_DT, cs, params, reward=False, block_d=False)
        peak_b = max(peak_b, state.B)
        if state.t <= t_end + DAY:
            peak_gate = max(peak_gate, creb_gate(state.G, params))
        if day1 is None and state.t >= t_end + DAY:
            day1 = (state.B, state.Crtc)
    return peak_b, peak_gate, day1


def _window(t_end, day0, day1):
    return (t_end + day0 * DAY, t_end + day1 * DAY)


def _parts(result, params):
    extra = params.w_B * result["B"] if params.use_bx_loop and params.bx_mode == "readout" else 0.0
    return {
        "S": result["S"],
        "M": result["Mtm"],
        "A": result["A"],
        "E": result["E"],
        "wB": extra,
        "B": result["B"],
        "sum": result["S"] + result["Mtm"] + result["A"] + result["E"] + extra,
    }


def simulate(job):
    p = _params(job)
    spaced = spaced_intervals()
    t_end = max(t1 for _, t1 in spaced)
    cxm = p.copy(protein_synthesis=False)
    b1, g1, _ = _track(once_intervals(), p, 7 * DAY)
    b5, g5, day1_5 = _track(rest_intervals(5, 15.0), p, 7 * DAY)
    b10, g10, _ = _track(rest_intervals(10, 15.0), p, 7 * DAY)
    bm, gm, _ = _track(rest_intervals(10, 0.0), p, 7 * DAY)
    _, g3, _ = _track(rest_intervals(3, 15.0), p, DAY)
    spaced4 = _run(spaced, p, 4 * DAY)
    spaced7 = _run(spaced, p, 7 * DAY)
    spaced3 = _run(spaced, p, 3 * 60)
    return {
        "immediate": _run(once_intervals(), p, 0.0),
        "spaced1": _run(spaced, p, DAY),
        "spaced4": spaced4,
        "spaced7": spaced7,
        "spaced24": _run(spaced, p, DAY),
        "massed": _run(massed_intervals(), p, DAY),
        "once": _run(once_intervals(), p, DAY),
        "cxm": _run(spaced, cxm, DAY),
        "cxm7": _run(spaced, cxm, 7 * DAY),
        "spaced3h": spaced3,
        "parts3h": _parts(spaced3, p),
        "cxm3h": _run(spaced, cxm, 3 * 60),
        "max_B_1x": b1,
        "max_B_5": b5,
        "max_B_10": b10,
        "max_B_10m": bm,
        "B_day1_5": day1_5[0],
        "gate_1": g1,
        "gate_3": g3,
        "gate_5": g5,
        "gate_10": g10,
        "gate_10m": gm,
        "kd_din_4": _run(spaced, p.copy(din_block=_window(t_end, 1, 4)), 4 * DAY)["avoid"],
        "kd_din_7": _run(spaced, p.copy(din_block=_window(t_end, 4, 7)), 7 * DAY)["avoid"],
        "kd_b_4": _run(spaced, p.copy(b_block=_window(t_end, 1, 4)), 4 * DAY)["avoid"],
        "kd_b_7": _run(spaced, p.copy(b_block=_window(t_end, 4, 7)), 7 * DAY)["avoid"],
        "kd_b_pre_1": _run(spaced, p.copy(b_block=(0.0, t_end + DAY)), DAY)["avoid"],
        "crtc_1": _run(spaced, p, DAY)["Crtc"],
        "crtc_4": spaced4["Crtc"],
        "crtc_7": spaced7["Crtc"],
    }


def score(sim, job, overlap):
    immediate = avoidance_from_total(sim["immediate"]["total"], "clip")
    spaced24 = sim["spaced24"]["avoid"]
    spaced4 = sim["spaced4"]["avoid"]
    spaced7 = sim["spaced7"]["avoid"]
    parts = sim["parts3h"]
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
        "S_3": parts["S"],
        "M_3": parts["M"],
        "A_3": parts["A"],
        "E_3": parts["E"],
        "wB_3": parts["wB"],
        "B_3": parts["B"],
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


def _trace(params, intervals, hold_min, stride_min):
    state = SynapseState()
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + hold_min) / SWEEP_DT - 1e-12))
    stride = int(round(stride_min / SWEEP_DT))
    out = {"t": [], "B": [], "E": [], "Crtc": [], "gate": [], "avoid": []}
    for i in range(n):
        t_eval = i * SWEEP_DT
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        step_synapse_rk4(state, SWEEP_DT, cs, params, reward=False, block_d=False)
        if i % stride == 0:
            out["t"].append(state.t)
            out["B"].append(state.B)
            out["E"].append(state.E)
            out["Crtc"].append(state.Crtc)
            out["gate"].append(creb_gate(state.G, params))
            out["avoid"].append(avoidance_from_total(state.expressed(params), "clip"))
    return out


def _synth_window(params, intervals, hold_min, block):
    """Integrate with protein synthesis off only inside an absolute window."""
    state = SynapseState()
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + hold_min) / SWEEP_DT - 1e-12))
    off = params.copy(protein_synthesis=False)
    for i in range(n):
        t_eval = i * SWEEP_DT
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        use = off if block[0] <= t_eval < block[1] else params
        step_synapse_rk4(state, SWEEP_DT, cs, use, reward=False, block_d=False)
    return avoidance_from_total(state.expressed(params), "clip"), state.E


def detail(row):
    p = _params(row)
    spaced = spaced_intervals()
    t_end = max(t1 for _, t1 in spaced)
    traces = {
        "once": _trace(p, once_intervals(), 30 * DAY, 120.0),
        "spaced5": _trace(p, rest_intervals(5, 15.0), 30 * DAY, 120.0),
        "massed10": _trace(p, rest_intervals(10, 0.0), 30 * DAY, 120.0),
    }
    course = _trace(p, spaced, DAY, 30.0)
    # Keep the post-training day. Training start is t=0.
    e_course = {
        "t_h": [(t - t_end) / 60.0 for t in course["t"] if t >= t_end - 1e-9],
        "E": [e for t, e in zip(course["t"], course["E"]) if t >= t_end - 1e-9],
        "gate": [g for t, g in zip(course["t"], course["gate"]) if t >= t_end - 1e-9],
    }
    late = {}
    for days in (7, 14, 30):
        r = _run(spaced, p, days * DAY)
        late[str(days)] = {"avoid": r["avoid"], "B": r["B"], "E": r["E"], "Crtc": r["Crtc"]}
    open24 = _run(spaced, p, DAY)
    train_block = _synth_window(p, spaced, DAY, (0.0, t_end))
    post_block = _synth_window(p, spaced, DAY, (t_end, t_end + 16.0 * 60.0))
    whole = _run(spaced, p.copy(protein_synthesis=False), DAY)
    cxm_timing = {
        "open_24": open24["avoid"],
        "open_E_24": open24["E"],
        "train_only_24": train_block[0],
        "train_only_E_24": train_block[1],
        "post_0_16_24": post_block[0],
        "post_0_16_E_24": post_block[1],
        "whole_24": whole["avoid"],
        "whole_E_24": whole["E"],
    }
    return {"traces": traces, "e_course": e_course, "late": late, "cxm_timing": cxm_timing}


def diagnose_slow_bx():
    """Decompose the slow-B 3 h sum before the delayed sweep."""
    rows = neighborhood()
    payload = json.loads((OUT / "slow_bx_sweep.json").read_text())
    extra = [min(payload["rows"], key=lambda r: r["spaced_total_3"])]
    seen = set()
    out = []
    for row in extra + rows:
        key = (row["bx_mode"], row["gain"], row["tau_E"], row["k_E"], row["tau_crtc"], row["k_self"], row["bx_n"], row["tau_B"])
        if key in seen:
            continue
        seen.add(key)
        p = slow_params(row)
        result = _run(spaced_intervals(), p, 3 * 60)
        parts = _parts(result, p)
        out.append({
            "knockdown": bool(row.get("knockdown")),
            "unpinned_7d": bool(row.get("unpinned_7d")),
            "bx_mode": row["bx_mode"],
            "k_E": row["k_E"],
            **parts,
        })
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    diagnosis = diagnose_slow_bx()
    (OUT / "delayed_e_diagnosis.json").write_text(json.dumps(diagnosis, indent=2))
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
        chosen, diagnostic = passed[0], False
    else:
        pool_rows = [r for r in rows if r["b_switch"]] or rows
        chosen = sorted(
            pool_rows,
            key=lambda r: (abs(r["ratio_7d_over_immediate"] - 0.5), r["pinned_24"], r["spaced_total_3"]),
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
        "n_crtc_window": int(sum(r["crtc_window"] for r in rows)),
        "n_old_floor_056": int(sum(r["old_floor_056"] for r in rows)),
        "n_kd_din_4": int(sum(r["kd_din_4"] <= 0.80 for r in rows)),
        "n_kd_din_7": int(sum(r["kd_din_7"] >= 0.90 for r in rows)),
        "n_kd_b_4": int(sum(r["kd_b_4"] <= 0.80 for r in rows)),
        "n_kd_b_7": int(sum(r["kd_b_7"] <= 0.80 for r in rows)),
        "n_kd_b_pre": int(sum(abs(r["kd_b_pre_1"] - 1.0) <= 0.05 for r in rows)),
        "n_ceil_and_massed": int(sum(r["spaced_total_3"] < 1.0 and 0.4 <= r["massed_spaced_24"] <= 0.6 for r in rows)),
        "n_ceil_unpinned_7d": int(sum(r["spaced_total_3"] < 1.0 and r["unpinned_7d"] for r in rows)),
        "massed_spaced_median": float(np.median([r["massed_spaced_24"] for r in rows])),
        "ceil_min": min(r["spaced_total_3"] for r in rows),
        "E_3_max_when_ceil": max((r["E_3"] for r in rows if r["spaced_total_3"] < 1.0), default=None),
        "chosen_is_diagnostic_only": diagnostic,
    }
    detail_payload = detail(chosen)
    payload = {"summary": summary, "chosen": chosen, "detail": detail_payload, "diagnosis": diagnosis, "rows": rows}
    (OUT / "delayed_e_sweep.json").write_text(json.dumps(payload))
    (OUT / "delayed_e_detail.json").write_text(json.dumps({"chosen": chosen, "detail": detail_payload}))
    print(json.dumps(summary, indent=2))
    print("chosen", chosen["bx_mode"], chosen["gain"], chosen["k_E"], chosen["ratio_7d_over_immediate"], chosen["spaced_avoid_24"], chosen["spaced_total_3"], chosen["pass"])


if __name__ == "__main__":
    main()

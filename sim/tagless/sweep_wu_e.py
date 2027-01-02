"""Sweep the Wu-window E variant."""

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
    run_protocol,
    spaced_intervals,
    step_synapse_rk4,
)
from sim.tagless.criteria_wu_e import (
    PINNED_AVOID,
    SWEEP_DT,
    b_switch_ok,
    gate_checks,
    jobs,
    knockdown_ok,
)
from sim.tagless.sweep_delayed_e import _synth_window
from sim.tagless.sweep_delayed_e import simulate as delayed_simulate
from sim.tagless.sweep_ma_review import _params as ma_params
from sim.tagless.sweep_mbon_creb import _overlap

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"
DAY = 24.0 * 60.0


def _params(job):
    return ma_params(job).copy(e_wu=True, e_wu_drive=job["e_wu_drive"], e_delay=True)


def simulate(job):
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
        "S_3": parts["S"],
        "M_3": parts["M"],
        "A_3": parts["A"],
        "E_3": parts["E"],
        "wB_3": parts["wB"],
        "once_avoid_3": sim["once3h"]["avoid"],
        "once_3_over_immediate": sim["once3h"]["avoid"] / max(immediate, 1e-12),
        "cxm_ratio_3_unclipped": sim["cxm3h"]["total"] / max(sim["spaced3h"]["total"], 1e-12),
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
    row["pass_retention"] = (
        0.40 <= row["ratio_7d_over_immediate"] <= 0.60
        and row["spaced_total_3"] < 1.0
        and 0.40 <= row["massed_spaced_24"] <= 0.60
        and 0.40 <= row["cxm_spaced_24"] <= 0.60
        and row["once_over_spaced"] <= 0.30
        and row["old_floor_056"]
    )
    row["pass"] = (
        row["pass_retention"]
        and row["unpinned_7d"]
        and row["b_switch"]
        and row["knockdown"]
        and row["gate_checks"]
    )
    row["pass_with_old_cxm3"] = row["pass"] and row["cxm_ratio_3_unclipped"] >= 0.80
    return row


def _worker(args):
    job, overlap = args
    return score(simulate(job), job, overlap)


def _course(params):
    state = SynapseState()
    intervals = spaced_intervals()
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + DAY) / SWEEP_DT - 1e-12))
    stride = int(round(30.0 / SWEEP_DT))
    out = {"t_h": [], "E": [], "Crtc": [], "gate": []}
    for i in range(n):
        t_eval = i * SWEEP_DT
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        step_synapse_rk4(state, SWEEP_DT, cs, params, reward=False, block_d=False)
        if state.t >= t_end - 1e-9 and i % stride == 0:
            out["t_h"].append((state.t - t_end) / 60.0)
            out["E"].append(state.E)
            out["Crtc"].append(state.Crtc)
            out["gate"].append(creb_gate(state.G, params))
    marks = {}
    for hour in (0, 3, 6, 12, 16, 24):
        idx = min(range(len(out["t_h"])), key=lambda j: abs(out["t_h"][j] - hour))
        marks[str(hour)] = {"t_h": out["t_h"][idx], "E": out["E"][idx], "Crtc": out["Crtc"][idx]}
    return out, marks


def detail(row):
    p = _params(row)
    spaced = spaced_intervals()
    t_end = max(t1 for _, t1 in spaced)
    course, marks = _course(p)
    late = {}
    for days in (7, 14, 30):
        r = run_protocol(spaced, params=p, hold_min=days * DAY, dt=SWEEP_DT, method="rk4")
        late[str(days)] = {"avoid": r["avoid"], "B": r["B"], "E": r["E"], "Crtc": r["Crtc"]}
    open24 = run_protocol(spaced, params=p, hold_min=DAY, dt=SWEEP_DT, method="rk4")
    train_block = _synth_window(p, spaced, DAY, (0.0, t_end))
    post_block = _synth_window(p, spaced, DAY, (t_end, t_end + 16.0 * 60.0))
    whole = run_protocol(spaced, params=p.copy(protein_synthesis=False), hold_min=DAY, dt=SWEEP_DT, method="rk4")
    return {
        "course": course,
        "marks": marks,
        "late": late,
        "cxm_timing": {
            "open_24": open24["avoid"],
            "open_E_24": open24["E"],
            "train_only_24": train_block[0],
            "train_only_E_24": train_block[1],
            "post_0_16_24": post_block[0],
            "post_0_16_E_24": post_block[1],
            "whole_24": whole["avoid"],
            "whole_E_24": whole["E"],
        },
    }


def recount_ma():
    rows = json.loads((OUT / "ma_review_sweep.json").read_text())["rows"]

    def passed(row, cxm3):
        ok = (
            row["pass_retention"]
            and row["unpinned_7d"]
            and row["b_switch"]
            and row["knockdown"]
            and row["gate_checks"]
        )
        # MA pass_retention already required the 0.80 floor.
        if not cxm3:
            ok = (
                0.40 <= row["ratio_7d_over_immediate"] <= 0.60
                and row["spaced_total_3"] < 1.0
                and 0.40 <= row["massed_spaced_24"] <= 0.60
                and 0.40 <= row["cxm_spaced_24"] <= 0.60
                and row["once_over_spaced"] <= 0.30
                and row["unpinned_7d"]
                and row["b_switch"]
                and row["knockdown"]
                and row["gate_checks"]
            )
        return ok

    return {
        "n_pass_with_080": int(sum(passed(r, True) for r in rows)),
        "n_pass_without_080": int(sum(passed(r, False) for r in rows)),
    }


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
        chosen = sorted(passed, key=lambda r: (abs(r["ratio_7d_over_immediate"] - 0.5), r["E_3"]))[0]
        diagnostic = False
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
        "n_pass_with_old_cxm3": int(sum(r["pass_with_old_cxm3"] for r in rows)),
        "n_unpinned_7d": int(sum(r["unpinned_7d"] for r in rows)),
        "n_pinned": int(sum(r["pinned_24"] for r in rows)),
        "n_ceil": int(sum(r["spaced_total_3"] < 1.0 for r in rows)),
        "n_massed_window": int(sum(0.4 <= r["massed_spaced_24"] <= 0.6 for r in rows)),
        "n_cxm_window": int(sum(0.4 <= r["cxm_spaced_24"] <= 0.6 for r in rows)),
        "n_b_switch": int(sum(r["b_switch"] for r in rows)),
        "n_knockdown": int(sum(r["knockdown"] for r in rows)),
        "n_gate_checks": int(sum(r["gate_checks"] for r in rows)),
        "n_old_floor_056": int(sum(r["old_floor_056"] for r in rows)),
        "n_E3_below_005": int(sum(r["E_3"] < 0.05 for r in rows)),
        "n_cxm3_below_080": int(sum(r["cxm_ratio_3_unclipped"] < 0.80 for r in rows)),
        "ceil_min": min(r["spaced_total_3"] for r in rows),
        "E_3_min": min(r["E_3"] for r in rows),
        "chosen_is_diagnostic_only": diagnostic,
        "ma_recount": recount_ma(),
    }
    detail_payload = detail(chosen)
    payload = {"summary": summary, "chosen": chosen, "detail": detail_payload, "rows": rows}
    (OUT / "wu_e_sweep.json").write_text(json.dumps(payload))
    (OUT / "wu_e_detail.json").write_text(json.dumps({"chosen": chosen, "detail": detail_payload}))
    print(json.dumps(summary, indent=2))
    print("chosen", chosen["e_wu_drive"], chosen["k_E"], chosen["tau_E"], chosen["E_3"], chosen["spaced_total_3"], chosen["pass"])


if __name__ == "__main__":
    main()

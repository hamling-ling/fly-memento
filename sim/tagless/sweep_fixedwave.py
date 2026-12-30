"""Sweep the fixed-amplitude rest wave."""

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
    scheme_params,
    spaced_intervals,
    step_synapse_rk4,
)
from sim.tagless.criteria_fixedwave import (
    GATE_LOW,
    GATE_OPEN,
    K_A_REP,
    PINNED_AVOID,
    CANDIDATES,
    DECAY_FRAC,
    K_OFF,
    K_R,
    PEAK_HI,
    PEAK_LO,
    RESET_FRAC,
    jobs,
    SWEEP_DT,
    gate_checks,
    passes,
    passes_core,
)
from sim.tagless.sweep_mbon_creb import _overlap, _run

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def _params(job):
    return scheme_params().copy(
        use_mbon_e=True,
        use_capacity=False,
        use_creb_gate=True,
        creb_block=False,
        gate_drive="X",
        mapk_mode="stimulus",
        mapk_rise="fixed",
        rest_g=float(job["rest_g"]),
        k_off=float(job["k_off"]),
        tau_W=float(job["tau_W"]),
        tau_R=float(job["tau_R"]),
        k_R=float(job["k_R"]),
        k_A=K_A_REP,
        k_E=float(job["k_E"]),
        k_G=float(job["k_G"]),
        k_x_gate=0.0,
        tau_G=float(job["tau_G"]),
        gate_theta=float(job["gate_theta"]),
        gate_n=float(job["gate_n"]),
        tau_E=float(job["tau_E"]),
        readout="clip",
    )


def max_gate_and_peak(intervals, params, hold_min=24 * 60, dt=SWEEP_DT):
    state = SynapseState()
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + hold_min) / dt - 1e-12))
    max_gate = 0.0
    max_g = 0.0
    max_x = 0.0
    for i in range(n):
        t_eval = i * dt
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        step_synapse_rk4(state, dt, cs, params, reward=False, block_d=False)
        max_gate = max(max_gate, creb_gate(state.G, params))
        max_g = max(max_g, state.G)
        max_x = max(max_x, state.X)
    return max_gate, max_g, max_x


def simulate(job) -> dict:
    p = _params(job)
    cxm = p.copy(protein_synthesis=False)
    blocked = p.copy(creb_block=True)
    gates = {}
    for name, intervals in (
        ("1", once_intervals()),
        ("3", rest_intervals(3, 15.0)),
        ("5", rest_intervals(5, 15.0)),
        ("10", rest_intervals(10, 15.0)),
        ("10m", rest_intervals(10, 0.0)),
    ):
        mg, mG, mx = max_gate_and_peak(intervals, p)
        gates[name] = (mg, mG, mx)
    return {
        "immediate": _run(once_intervals(), p, 0.0),
        "spaced": _run(spaced_intervals(), p, 24 * 60),
        "spaced7": _run(spaced_intervals(), p, 7 * 24 * 60),
        "massed": _run(massed_intervals(), p, 24 * 60),
        "once": _run(once_intervals(), p, 24 * 60),
        "cxm": _run(spaced_intervals(), cxm, 24 * 60),
        "spaced3": _run(spaced_intervals(), p, 3 * 60),
        "massed3": _run(massed_intervals(), p, 3 * 60),
        "cxm3": _run(spaced_intervals(), cxm, 3 * 60),
        "reward": _run(once_intervals(), p, 24 * 60, reward=True),
        "block0": _run(once_intervals(), p, 24 * 60, reward=True, block=(1.0, 61.0)),
        "block22": _run(once_intervals(), p, 24 * 60, reward=True, block=(1.0 + 22 * 60.0, 1.0 + 24 * 60.0)),
        "block3": _run(spaced_intervals(), blocked, 3 * 60),
        "block7": _run(spaced_intervals(), blocked, 7 * 24 * 60),
        "gates": gates,
    }


def score(sim, job, overlap) -> dict:
    def av(total):
        return avoidance_from_total(total, "clip")

    def ap(total):
        return 1.25 * av(total)

    sp, ma, cx = sim["spaced"], sim["massed"], sim["cxm"]
    spaced_avoid = av(sp["total"])
    immediate = av(sim["immediate"]["total"])
    spaced7 = av(sim["spaced7"]["total"])
    reward_approach = ap(sim["reward"]["total"])
    erased = 0.0 if cx["A"] <= 0.0 else (cx["A"] - sp["A"]) / cx["A"]
    plateau = 0.0 if sim["reward"]["plateau_end"] is None else float(sim["reward"]["plateau_end"])
    creb_3h = av(sim["block3"]["total"]) / max(av(sim["spaced3"]["total"]), 1e-12)
    creb_7d = av(sim["block7"]["total"]) / max(spaced7, 1e-12)
    gates = sim["gates"]
    row = {
        **job,
        "immediate_avoid": immediate,
        "spaced_A": sp["A"],
        "spaced_E": sp["E"],
        "spaced_avoid_24": spaced_avoid,
        "spaced_avoid_7d": spaced7,
        "ratio_7d_over_immediate": spaced7 / max(immediate, 1e-12),
        "ratio_24_over_immediate": spaced_avoid / max(immediate, 1e-12),
        "massed_A": ma["A"],
        "massed_E": ma["E"],
        "massed_avoid_24": av(ma["total"]),
        "cxm_A": cx["A"],
        "cxm_avoid_24": av(cx["total"]),
        "massed_spaced_24": av(ma["total"]) / max(spaced_avoid, 1e-12),
        "cxm_spaced_24": av(cx["total"]) / max(spaced_avoid, 1e-12),
        "once_over_spaced": av(sim["once"]["total"]) / max(spaced_avoid, 1e-12),
        "reward_approach": reward_approach,
        "reward_over_spaced": reward_approach / max(spaced_avoid, 1e-12),
        "reward_E_frac": sim["reward"]["E"] / max(sp["E"], 1e-12),
        "block_early_frac": ap(sim["block0"]["total"]) / max(reward_approach, 1e-12),
        "block_late_frac": ap(sim["block22"]["total"]) / max(reward_approach, 1e-12),
        "plateau_min": plateau,
        "blue_over_red": av(overlap * sp["total"]) / max(spaced_avoid, 1e-12),
        "A_erased_frac": erased,
        "spaced_total_3": sim["spaced3"]["total"],
        "massed_total_3": sim["massed3"]["total"],
        "cxm_total_3": sim["cxm3"]["total"],
        "cxm_ratio_3_unclipped": sim["cxm3"]["total"] / max(sim["spaced3"]["total"], 1e-12),
        "creb_3h_frac": creb_3h,
        "creb_7d_frac": creb_7d,
        "old_floor_056": spaced_avoid >= 0.56,
        "pinned_24": spaced_avoid >= PINNED_AVOID,
        "max_gate_1": gates["1"][0],
        "max_gate_3": gates["3"][0],
        "max_gate_5": gates["5"][0],
        "max_gate_10": gates["10"][0],
        "max_gate_10m": gates["10m"][0],
        "max_G_1": gates["1"][1],
        "max_G_5": gates["5"][1],
        "max_G_10m": gates["10m"][1],
        "peak_X_1": gates["1"][2],
        "peak_X_5": gates["5"][2],
        "peak_X_10m": gates["10m"][2],
    }
    row["peak_ratio_massed_over_once"] = row["peak_X_10m"] / max(row["peak_X_1"], 1e-12)
    row["gate_checks"] = gate_checks(row)
    row["massed_below_spaced"] = row["massed_spaced_24"] < 1.0
    row["creb_test"] = creb_3h >= 0.80 and creb_7d <= 0.60
    row["pass_core"] = passes_core(row)
    row["pass"] = passes(row)
    row["pass_with_gates"] = row["pass"] and row["gate_checks"]
    return row


def _worker(args):
    job, overlap = args
    return score(simulate(job), job, overlap)


def trace(params, intervals, hold_min, dt=SWEEP_DT):
    state = SynapseState()
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + hold_min) / dt - 1e-12))
    times, xs, gs, gates = [], [], [], []
    stride = max(1, int(round(1.0 / dt)))
    for i in range(n):
        t_eval = i * dt
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        step_synapse_rk4(state, dt, cs, params, reward=False, block_d=False)
        if i % stride == 0:
            times.append(t_eval + dt)
            xs.append(state.X)
            gs.append(state.G)
            gates.append(creb_gate(state.G, params))
    return {"t": times, "X": xs, "G": gs, "gate": gates}


def wave_peaks(params, intervals, hold_min=60.0, dt=SWEEP_DT):
    state = SynapseState()
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + hold_min) / dt - 1e-12))
    peaks = []
    in_rest = False
    current = 0.0
    prev_on = False
    for i in range(n):
        t_eval = i * dt
        on = any(t0 <= t_eval < t1 for t0, t1 in intervals)
        step_synapse_rk4(state, dt, 1.0 if on else 0.0, params, reward=False, block_d=False)
        if prev_on and not on:
            if in_rest:
                peaks.append(current)
            in_rest = True
            current = state.X
        elif in_rest and not on:
            current = max(current, state.X)
        prev_on = on
    if in_rest:
        peaks.append(current)
    return peaks


def detail(row) -> dict:
    p = _params(row)
    retention = {}
    for hours in (1, 3, 6, 24, 72, 168):
        sp = _run(spaced_intervals(), p, hours * 60)
        ma = _run(massed_intervals(), p, hours * 60)
        cx = _run(spaced_intervals(), p.copy(protein_synthesis=False), hours * 60)
        retention[str(hours)] = {
            "spaced": sp["avoid"], "massed": ma["avoid"], "cxm": cx["avoid"],
            "spaced_total": sp["total"], "spaced_E": sp["E"],
        }
    return {
        "retention": retention,
        "traces": {
            "once": trace(p, once_intervals(), 90.0),
            "spaced5": trace(p, rest_intervals(5, 15.0), 90.0),
            "massed10": trace(p, rest_intervals(10, 0.0), 90.0),
        },
        "wave_peaks_5": wave_peaks(p, rest_intervals(5, 15.0)),
        "wave_peaks_1": wave_peaks(p, once_intervals()),
        "wave_peaks_10m": wave_peaks(p, rest_intervals(10, 0.0)),
        "single_wave_G": row["max_G_1"],
    }


def _choose(rows):
    passed = [r for r in rows if r["pass_with_gates"]]
    if passed:
        return passed[0], False
    gated = [r for r in rows if r["gate_checks"]]
    pool = gated or rows
    chosen = sorted(
        pool,
        key=lambda r: (
            0 if r["gate_checks"] else 1,
            abs(r["ratio_7d_over_immediate"] - 0.5),
            abs(r["massed_spaced_24"] - 0.54),
            r["spaced_total_3"],
        ),
    )[0]
    return chosen, True


def _dense(params, intervals, hold_min, dt=SWEEP_DT):
    state = SynapseState()
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + hold_min) / dt - 1e-12))
    out = []
    for i in range(n):
        t_eval = i * dt
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        step_synapse_rk4(state, dt, cs, params, reward=False, block_d=False)
        out.append((t_eval + dt, state.X))
    return out


def kinetics_ok(tau_r, tau_w, g):
    p = scheme_params().copy(
        mapk_rise="fixed", rest_g=g, tau_R=tau_r, tau_W=tau_w, k_off=K_OFF, k_R=K_R,
    )
    rows = _dense(p, once_intervals(), 40.0)
    after = [item for item in rows if item[0] >= 1.0]
    peak_t, peak = max(after, key=lambda item: item[1])
    x30 = min(rows, key=lambda item: abs(item[0] - 31.0))[1]
    reset_rows = _dense(p, [(0.0, 1.0), (15.5, 16.0)], 0.0)
    x_reset = reset_rows[-1][1]
    return {
        "tau_R": tau_r,
        "tau_W": tau_w,
        "rest_g": g,
        "peak": peak,
        "peak_after_end": peak_t - 1.0,
        "decay_frac": x30 / max(peak, 1e-12),
        "reset_X": x_reset,
        "pass": (
            PEAK_LO <= peak_t - 1.0 <= PEAK_HI
            and x30 <= DECAY_FRAC * peak
            and x_reset <= RESET_FRAC * peak
            and peak < 1.0
        ),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    overlap = _overlap()
    checked = [kinetics_ok(*item) for item in CANDIDATES]
    kinetics = [(item["tau_R"], item["tau_W"], item["rest_g"]) for item in checked if item["pass"]]
    print("kinetics", json.dumps(checked), flush=True)
    if not kinetics:
        raise SystemExit("no kinetic set passed the Pagani checks")
    grid = jobs(kinetics)
    print("jobs", len(grid), flush=True)
    rows = []
    packed = [(job, overlap) for job in grid]
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, packed, chunksize=2), start=1):
            rows.append(row)
            if i % 40 == 0 or i == len(packed):
                print(f"{i}/{len(packed)}", flush=True)
    chosen, diagnostic = _choose(rows)
    summary = {
        "n_rows": len(rows),
        "n_pass": int(sum(r["pass"] for r in rows)),
        "n_pass_core": int(sum(r["pass_core"] for r in rows)),
        "n_pass_with_gates": int(sum(r["pass_with_gates"] for r in rows)),
        "n_gate_checks": int(sum(r["gate_checks"] for r in rows)),
        "n_kinetics": len(kinetics),
        "peak_ratio_median": float(np.median([r["peak_ratio_massed_over_once"] for r in rows])),
        "n_1x_low": int(sum(r["max_gate_1"] < GATE_LOW for r in rows)),
        "n_massed_low": int(sum(r["max_gate_10m"] < GATE_LOW for r in rows)),
        "n_5x_open": int(sum(r["max_gate_5"] >= GATE_OPEN for r in rows)),
        "n_10x_open": int(sum(r["max_gate_10"] >= GATE_OPEN for r in rows)),
        "n_7d_window": int(sum(0.4 <= r["ratio_7d_over_immediate"] <= 0.6 for r in rows)),
        "n_24_window": int(sum(0.4 <= r["ratio_24_over_immediate"] <= 0.6 for r in rows)),
        "n_ceil": int(sum(r["spaced_total_3"] < 1.0 for r in rows)),
        "n_pinned": int(sum(r["pinned_24"] for r in rows)),
        "n_massed_below_spaced": int(sum(r["massed_below_spaced"] for r in rows)),
        "n_massed_window": int(sum(0.4 <= r["massed_spaced_24"] <= 0.6 for r in rows)),
        "n_old_floor_056": int(sum(r["old_floor_056"] for r in rows)),
        "n_cxm_window": int(sum(0.4 <= r["cxm_spaced_24"] <= 0.6 for r in rows)),
        "n_cxm3": int(sum(r["cxm_ratio_3_unclipped"] >= 0.8 for r in rows)),
        "massed_spaced_min": min(r["massed_spaced_24"] for r in rows),
        "massed_spaced_median": float(np.median([r["massed_spaced_24"] for r in rows])),
        "massed_spaced_max": max(r["massed_spaced_24"] for r in rows),
        "peak_X_1_max": max(r["peak_X_1"] for r in rows),
        "peak_X_10m_max": max(r["peak_X_10m"] for r in rows),
        "chosen_is_diagnostic_only": diagnostic,
    }
    detail_payload = detail(chosen)
    payload = {"summary": summary, "chosen": chosen, "detail": detail_payload, "rows": rows}
    (OUT / "fixedwave_sweep.json").write_text(json.dumps(payload))
    (OUT / "fixedwave_detail.json").write_text(json.dumps({"chosen": chosen, "detail": detail_payload}))
    print(json.dumps(summary, indent=2))
    print("chosen", chosen["rest_g"], chosen["tau_W"], chosen["k_off"], chosen["k_G"], chosen["tau_G"], chosen["gate_theta"], chosen["gate_n"], chosen["k_E"], chosen["ratio_7d_over_immediate"], chosen["massed_spaced_24"], chosen["gate_checks"])


if __name__ == "__main__":
    main()

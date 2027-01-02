"""Sweep the formation-only CREB gate driven by the MAPK state X."""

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
from sim.tagless.criteria_mapk_creb import (
    GATE_OPEN,
    K_A_REP,
    SESSION_PLATEAU_RATIO,
    SWEEP_DT,
    SWEEP_METHOD,
    jobs,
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
        k_A=K_A_REP,
        k_E=float(job["k_E"]),
        k_G=float(job["k_G"]),
        k_x_gate=float(job["k_x_gate"]),
        tau_G=float(job["tau_G"]),
        gate_theta=float(job["gate_theta"]),
        gate_n=float(job["gate_n"]),
        tau_E=float(job["tau_E"]),
        readout="clip",
    )


def _trial(intervals, params):
    result = _run(intervals, params, 0.0)
    return {
        "G": result["G"],
        "gate": creb_gate(result["G"], params),
        "E": result["E"],
        "X": result["X"],
    }


def simulate(job) -> dict:
    p = _params(job)
    cxm = p.copy(protein_synthesis=False)
    blocked = p.copy(creb_block=True)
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
        "end_spaced": _trial(spaced_intervals(), p),
        "end_massed": _trial(massed_intervals(), p),
        "trial_1": _trial(once_intervals(), p),
        "trial_3": _trial(rest_intervals(3, 15.0), p),
        "trial_5": _trial(rest_intervals(5, 15.0), p),
        "trial_10": _trial(rest_intervals(10, 15.0), p),
        "trial_10m": _trial(rest_intervals(10, 0.0), p),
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
    row = {
        **job,
        "immediate_avoid": immediate,
        "spaced_A": sp["A"],
        "spaced_E": sp["E"],
        "spaced_G": sp["G"],
        "spaced_avoid_24": spaced_avoid,
        "spaced_avoid_7d": spaced7,
        "ratio_7d_over_immediate": spaced7 / max(immediate, 1e-12),
        "ratio_24_over_immediate": spaced_avoid / max(immediate, 1e-12),
        "massed_A": ma["A"],
        "massed_E": ma["E"],
        "massed_avoid_24": av(ma["total"]),
        "cxm_A": cx["A"],
        "cxm_E": cx["E"],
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
        "A_share_spaced_24": sp["A"] / max(sp["total"], 1e-12),
        "spaced_total_3": sim["spaced3"]["total"],
        "massed_total_3": sim["massed3"]["total"],
        "cxm_total_3": sim["cxm3"]["total"],
        "cxm_ratio_3": av(sim["cxm3"]["total"]) / max(av(sim["spaced3"]["total"]), 1e-12),
        "cxm_ratio_3_unclipped": sim["cxm3"]["total"] / max(sim["spaced3"]["total"], 1e-12),
        "avoid_gap_3": av(sim["spaced3"]["total"]) - av(sim["massed3"]["total"]),
        "creb_3h_frac": creb_3h,
        "creb_7d_frac": creb_7d,
        "old_floor_056": spaced_avoid >= 0.56,
        "G_end_spaced": sim["end_spaced"]["G"],
        "G_end_massed": sim["end_massed"]["G"],
        "gate_end_spaced": sim["end_spaced"]["gate"],
        "gate_end_massed": sim["end_massed"]["gate"],
        "E_end_spaced": sim["end_spaced"]["E"],
        "E_end_massed": sim["end_massed"]["E"],
        "gate_1": sim["trial_1"]["gate"],
        "gate_3": sim["trial_3"]["gate"],
        "gate_5": sim["trial_5"]["gate"],
        "gate_10": sim["trial_10"]["gate"],
        "gate_10m": sim["trial_10m"]["gate"],
        "G_1": sim["trial_1"]["G"],
        "G_3": sim["trial_3"]["G"],
        "G_5": sim["trial_5"]["G"],
        "G_10": sim["trial_10"]["G"],
        "G_10m": sim["trial_10m"]["G"],
    }
    row["massed_below_spaced"] = row["massed_spaced_24"] < 1.0
    row["gate_spacing_check"] = row["gate_5"] >= GATE_OPEN and row["gate_10m"] < GATE_OPEN
    row["creb_test"] = creb_3h >= 0.80 and creb_7d <= 0.60
    row["pass_core"] = passes_core(row)
    row["pass"] = passes(row)
    return row


def _worker(args):
    job, overlap = args
    return score(simulate(job), job, overlap)


def trace(params, intervals, hold_min, dt=SWEEP_DT):
    """Sample G, X, and the gate. RK4, step index clock."""
    state = SynapseState()
    t_end = max(t1 for _, t1 in intervals)
    t_stop = t_end + float(hold_min)
    n = int(np.ceil(t_stop / dt - 1e-12))
    times, g_vals, x_vals, gates = [], [], [], []
    stride = max(1, int(round(1.0 / dt)))
    for i in range(n):
        t_eval = i * dt
        cs = 0.0
        for t0, t1 in intervals:
            if t0 <= t_eval < t1:
                cs = 1.0
                break
        step_synapse_rk4(state, dt, cs, params, reward=False, block_d=False)
        if i % stride == 0:
            times.append(t_eval + dt)
            g_vals.append(state.G)
            x_vals.append(state.X)
            gates.append(creb_gate(state.G, params))
    return {"t": times, "G": g_vals, "X": x_vals, "gate": gates}


def detail(row) -> dict:
    p = _params(row)
    retention = {}
    for hours in (1, 3, 6, 24, 72, 168):
        sp = _run(spaced_intervals(), p, hours * 60)
        ma = _run(massed_intervals(), p, hours * 60)
        cx = _run(spaced_intervals(), p.copy(protein_synthesis=False), hours * 60)
        retention[str(hours)] = {
            "spaced": sp["avoid"],
            "massed": ma["avoid"],
            "cxm": cx["avoid"],
            "spaced_total": sp["total"],
            "spaced_E": sp["E"],
            "spaced_G": sp["G"],
        }
    rest = []
    for gap in (0, 2, 5, 10, 15, 20, 30, 45, 60, 90):
        r = _run(rest_intervals(10, gap), p, 7 * 24 * 60)
        rest.append({"rest": gap, "E": r["E"], "avoid": r["avoid"]})
    sessions = []
    for count in (1, 3, 5, 10, 15, 20):
        iv = once_intervals() if count == 1 else rest_intervals(count, 15.0)
        end = _trial(iv, p)
        late = _run(iv, p, 7 * 24 * 60)
        sessions.append({
            "sessions": count,
            "G_end": end["G"],
            "gate_end": end["gate"],
            "E": late["E"],
            "avoid": late["avoid"],
        })
    massed10 = _trial(rest_intervals(10, 0.0), p)
    peak = max(rest, key=lambda item: item["E"])
    by_count = {item["sessions"]: item["E"] for item in sessions}
    return {
        "retention": retention,
        "traces": {
            "spaced": trace(p, spaced_intervals(), 60.0),
            "massed": trace(p, massed_intervals(), 60.0),
        },
        "yin": {
            "rest": rest,
            "sessions": sessions,
            "massed10_gate": massed10["gate"],
            "massed10_G": massed10["G"],
            "peak_rest": peak["rest"],
            "peak_E": peak["E"],
            "session_E20_over_E10": by_count[20] / max(by_count[10], 1e-12),
            "session_plateau": by_count[20] / max(by_count[10], 1e-12) < SESSION_PLATEAU_RATIO,
        },
    }


def _choose(rows):
    passed = [r for r in rows if r["pass"]]
    if passed:
        keys = ["k_G", "gate_theta", "gate_n", "tau_G", "k_E"]
        target = {key: float(np.median([r[key] for r in passed])) for key in keys}

        def dist(row):
            return sum((np.log(max(row[key], 1e-6)) - np.log(max(target[key], 1e-6))) ** 2 for key in keys)

        return min(passed, key=dist), False
    separated = [r for r in rows if r["massed_below_spaced"]]
    pool = separated or rows
    chosen = sorted(
        pool,
        key=lambda r: (
            abs(r["ratio_7d_over_immediate"] - 0.5),
            abs(r["massed_spaced_24"] - 0.54),
            r["spaced_total_3"],
        ),
    )[0]
    return chosen, True


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    overlap = _overlap()
    grid = jobs()
    print("jobs", len(grid), flush=True)
    # Option-4 wave mode changes C, not X. Confirm G is unchanged on one point.
    probe = _params(grid[0])
    g_stim = _run(spaced_intervals(), probe, 0.0)["G"]
    g_wave = _run(spaced_intervals(), probe.copy(mapk_mode="wave"), 0.0)["G"]
    rows = []
    packed = [(job, overlap) for job in grid]
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, packed, chunksize=2), start=1):
            rows.append(row)
            if i % 40 == 0 or i == len(packed):
                print(f"{i}/{len(packed)}", flush=True)
    passed = [r for r in rows if r["pass"]]
    chosen, diagnostic = _choose(rows)
    summary = {
        "n_rows": len(rows),
        "n_pass": len(passed),
        "n_pass_core": int(sum(r["pass_core"] for r in rows)),
        "n_creb_test": int(sum(r["creb_test"] for r in rows)),
        "n_7d_window": int(sum(0.4 <= r["ratio_7d_over_immediate"] <= 0.6 for r in rows)),
        "n_24_window": int(sum(0.4 <= r["ratio_24_over_immediate"] <= 0.6 for r in rows)),
        "n_ceil": int(sum(r["spaced_total_3"] < 1.0 for r in rows)),
        "n_massed_below_spaced": int(sum(r["massed_below_spaced"] for r in rows)),
        "n_massed_window": int(sum(0.4 <= r["massed_spaced_24"] <= 0.6 for r in rows)),
        "n_gate_spacing_check": int(sum(r["gate_spacing_check"] for r in rows)),
        "n_old_floor_056": int(sum(r["old_floor_056"] for r in rows)),
        "massed_spaced_min": min(r["massed_spaced_24"] for r in rows),
        "massed_spaced_max": max(r["massed_spaced_24"] for r in rows),
        "massed_spaced_median": float(np.median([r["massed_spaced_24"] for r in rows])),
        "wave_G_equals_stimulus_G": abs(g_stim - g_wave) < 1e-12,
        "chosen_is_diagnostic_only": diagnostic,
    }
    if passed:
        summary["region"] = {
            key: {"min": min(r[key] for r in passed), "max": max(r[key] for r in passed)}
            for key in ("k_G", "gate_theta", "gate_n", "tau_G", "k_E")
        }
    detail_payload = detail(chosen)
    payload = {"summary": summary, "chosen": chosen, "detail": detail_payload, "rows": rows}
    (OUT / "mapk_creb_sweep.json").write_text(json.dumps(payload))
    (OUT / "mapk_creb_detail.json").write_text(json.dumps({"chosen": chosen, "detail": detail_payload}))
    print(json.dumps(summary, indent=2))
    print(
        "chosen",
        chosen["k_G"], chosen["gate_theta"], chosen["gate_n"], chosen["tau_G"], chosen["k_E"],
        chosen["ratio_7d_over_immediate"], chosen["massed_spaced_24"], chosen["spaced_total_3"], chosen["pass"],
    )


if __name__ == "__main__":
    main()

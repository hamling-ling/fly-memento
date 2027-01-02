"""Sweep the MBON-E variant with the gate on formation only."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brain.tagless.ode import avoidance_from_total, scheme_params
from sim.tagless.criteria_mbon_formgate import (
    GATE_N,
    K_A_REP,
    SWEEP_DT,
    SWEEP_METHOD,
    jobs,
    passes,
    passes_core,
)
from sim.tagless.sweep_mbon_creb import _overlap, _run, detail as _detail_unused
from brain.tagless.ode import massed_intervals, once_intervals, rest_intervals, spaced_intervals
from sim.tagless.criteria_mbon_formgate import SESSION_PLATEAU_RATIO

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def _params(job):
    return scheme_params().copy(
        use_mbon_e=True,
        use_capacity=False,
        use_creb_gate=bool(job["gate_on"]),
        creb_block=False,
        k_A=K_A_REP * float(job["s_A"]),
        k_E=float(job["k_E"]),
        k_G=float(job["k_G"]),
        k_x_gate=float(job["k_x_gate"]),
        tau_G=float(job["tau_G"]),
        gate_theta=float(job["gate_theta"]),
        gate_n=GATE_N,
        tau_E=float(job["tau_E"]),
        readout="clip",
    )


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
        "spaced_A": sp["A"], "spaced_E": sp["E"], "spaced_G": sp["G"],
        "spaced_avoid_24": spaced_avoid,
        "spaced_avoid_7d": spaced7,
        "ratio_7d_over_immediate": spaced7 / max(immediate, 1e-12),
        "ratio_24_over_immediate": spaced_avoid / max(immediate, 1e-12),
        "massed_A": ma["A"], "massed_E": ma["E"], "massed_avoid_24": av(ma["total"]),
        "cxm_A": cx["A"], "cxm_E": cx["E"], "cxm_avoid_24": av(cx["total"]),
        "massed_spaced_24": av(ma["total"]) / max(spaced_avoid, 1e-12),
        "cxm_spaced_24": av(cx["total"]) / max(spaced_avoid, 1e-12),
        "once_over_spaced": av(sim["once"]["total"]) / max(spaced_avoid, 1e-12),
        "reward_approach": reward_approach,
        "reward_over_spaced": reward_approach / max(spaced_avoid, 1e-12),
        "reward_E_frac": sim["reward"]["E"] / max(sp["E"], 1e-12),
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
        "cxm_ratio_3": av(sim["cxm3"]["total"]) / max(av(sim["spaced3"]["total"]), 1e-12),
        "cxm_ratio_3_unclipped": sim["cxm3"]["total"] / max(sim["spaced3"]["total"], 1e-12),
        "avoid_gap_3": av(sim["spaced3"]["total"]) - av(sim["massed3"]["total"]),
        "cold_spaced_drop": av(sim["spaced3"]["total"]) - av(sim["spaced3"]["A"] + sim["spaced3"]["E"]),
        "cold_cxm_drop": av(sim["cxm3"]["total"]) - av(sim["cxm3"]["A"] + sim["cxm3"]["E"]),
        "creb_3h_frac": creb_3h,
        "creb_7d_frac": creb_7d,
        "old_floor_056": spaced_avoid >= 0.56,
    }
    row["cold_spaced_drop_frac"] = row["cold_spaced_drop"] / max(av(sim["spaced3"]["total"]), 1e-12)
    row["cold_cxm_drop_frac"] = row["cold_cxm_drop"] / max(av(sim["cxm3"]["total"]), 1e-12)
    row["creb_test"] = creb_3h >= 0.80 and creb_7d <= 0.60
    row["pass_core"] = passes_core(row)
    row["pass"] = passes(row)
    return row


def _worker(args):
    job, overlap = args
    return score(simulate(job), job, overlap)


def detail(row) -> dict:
    p = _params(row)
    retention = {}
    for hours in (1, 3, 6, 24, 72, 168):
        sp = _run(spaced_intervals(), p, hours * 60)
        ma = _run(massed_intervals(), p, hours * 60)
        cx = _run(spaced_intervals(), p.copy(protein_synthesis=False), hours * 60)
        retention[str(hours)] = {
            "spaced": sp["avoid"], "massed": ma["avoid"], "cxm": cx["avoid"],
            "spaced_total": sp["total"], "spaced_E": sp["E"], "spaced_G": sp["G"],
        }
    rest = []
    for gap in (0, 2, 5, 10, 15, 20, 30, 45, 60, 90):
        r = _run(rest_intervals(10, gap), p, 7 * 24 * 60)
        rest.append({"rest": gap, "E": r["E"], "avoid": r["avoid"]})
    sessions = []
    for count in (1, 5, 10, 15, 20):
        iv = once_intervals() if count == 1 else rest_intervals(count, 15.0)
        r = _run(iv, p, 7 * 24 * 60)
        sessions.append({"sessions": count, "E": r["E"], "avoid": r["avoid"], "G": r["G"]})
    peak = max(rest, key=lambda item: item["E"])
    by_count = {item["sessions"]: item["E"] for item in sessions}
    return {
        "retention": retention,
        "yin": {
            "rest": rest, "sessions": sessions,
            "peak_rest": peak["rest"], "peak_E": peak["E"],
            "session_E20_over_E10": by_count[20] / max(by_count[10], 1e-12),
            "session_plateau": by_count[20] / max(by_count[10], 1e-12) < SESSION_PLATEAU_RATIO,
        },
    }


def _central(rows):
    keys = ["s_A", "k_E", "tau_E", "k_x_gate"]
    if rows and rows[0]["gate_on"]:
        keys += ["k_G", "tau_G", "gate_theta"]
    target = {key: float(np.median([max(r[key], 1e-6) for r in rows])) for key in keys}

    def dist(row):
        return sum((np.log(max(row[key], 1e-6)) - np.log(target[key])) ** 2 for key in keys)

    return min(rows, key=dist)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    overlap = _overlap()
    grid = jobs()
    print("jobs", len(grid), flush=True)
    rows = []
    packed = [(job, overlap) for job in grid]
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, packed, chunksize=2), start=1):
            rows.append(row)
            if i % 50 == 0 or i == len(packed):
                print(f"{i}/{len(packed)}", flush=True)
    passed = [r for r in rows if r["pass"]]
    summary = {
        "n_rows": len(rows),
        "n_pass": len(passed),
        "n_pass_core": int(sum(r["pass_core"] for r in rows)),
        "n_pass_gate_on": int(sum(r["pass"] and r["gate_on"] for r in rows)),
        "n_pass_gate_off": int(sum(r["pass"] and not r["gate_on"] for r in rows)),
        "n_creb_test": int(sum(r["creb_test"] for r in rows)),
        "n_kx0_pass": int(sum(r["pass"] and r["k_x_gate"] == 0.0 for r in rows)),
        "n_7d_window": int(sum(0.4 <= r["ratio_7d_over_immediate"] <= 0.6 for r in rows)),
        "n_ceil": int(sum(r["spaced_total_3"] < 1.0 for r in rows)),
    }
    chosen = None
    detail_payload = None
    if passed:
        chosen = _central(passed)
        summary["region"] = {
            key: {"min": min(r[key] for r in passed), "max": max(r[key] for r in passed)}
            for key in ("s_A", "k_E", "tau_E", "k_G", "tau_G", "gate_theta", "k_x_gate")
        }
    else:
        core = [r for r in rows if r["pass_core"]]
        pool_rows = core or rows
        chosen = sorted(pool_rows, key=lambda r: (abs(r["ratio_7d_over_immediate"] - 0.5), r["spaced_total_3"]))[0]
        summary["chosen_is_diagnostic_only"] = True
    detail_payload = detail(chosen)
    payload = {"summary": summary, "chosen": chosen, "detail": detail_payload, "rows": rows}
    (OUT / "mbon_creb_formgate_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    print("chosen", chosen["gate_on"], chosen["ratio_7d_over_immediate"], chosen["spaced_total_3"], chosen["pass"])


if __name__ == "__main__":
    main()

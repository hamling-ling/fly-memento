"""Sweep the MBON-E variant with and without the CREB gate."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brain.tagless import constants as C
from brain.tagless.coding import KenyonCode
from brain.tagless.ode import (
    avoidance_from_total,
    massed_intervals,
    once_intervals,
    rest_intervals,
    run_protocol,
    scheme_params,
    spaced_intervals,
)
from sim.tagless.criteria_mbon_creb import (
    CREB_3H_MIN_FRAC,
    CREB_7D_MAX_FRAC,
    GATE_N,
    GATE_ON,
    GATE_THETA,
    K_A_REP,
    K_E,
    K_G,
    K_X_GATE,
    S_A,
    SESSION_PLATEAU_RATIO,
    SWEEP_DT,
    SWEEP_METHOD,
    TAU_E,
    TAU_G,
    passes,
    passes_core,
)

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def _overlap(n_seeds=20) -> float:
    vals = []
    for seed in range(n_seeds):
        code = KenyonCode(seed)
        red = code.kenyon(C.CS_PLUS_HUE) > 0
        blue = code.kenyon(C.CS_MINUS_HUE) > 0
        vals.append(float(np.logical_and(red, blue).sum()) / float(C.K_ACTIVE))
    return float(np.mean(vals))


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
        tau_G=TAU_G,
        gate_theta=GATE_THETA,
        gate_n=GATE_N,
        tau_E=TAU_E,
        readout="clip",
    )


def _run(intervals, params, hold_min, reward=False, block=None):
    return run_protocol(
        intervals, params=params, reward=reward, block=block, hold_min=hold_min,
        dt=SWEEP_DT, method=SWEEP_METHOD,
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
        "immediate_total": sim["immediate"]["total"],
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
        "block_early": ap(sim["block0"]["total"]),
        "block_late": ap(sim["block22"]["total"]),
        "plateau_min": plateau,
        "blue_over_red": av(overlap * sp["total"]) / max(spaced_avoid, 1e-12),
        "A_erased_frac": erased,
        "A_share_spaced_24": sp["A"] / max(sp["total"], 1e-12),
        "spaced_total_3": sim["spaced3"]["total"],
        "massed_total_3": sim["massed3"]["total"],
        "cxm_total_3": sim["cxm3"]["total"],
        "spaced_avoid_3": av(sim["spaced3"]["total"]),
        "massed_avoid_3": av(sim["massed3"]["total"]),
        "cxm_avoid_3": av(sim["cxm3"]["total"]),
        "cxm_ratio_3_unclipped": sim["cxm3"]["total"] / max(sim["spaced3"]["total"], 1e-12),
        "cxm_ratio_3": av(sim["cxm3"]["total"]) / max(av(sim["spaced3"]["total"]), 1e-12),
        "avoid_gap_3": av(sim["spaced3"]["total"]) - av(sim["massed3"]["total"]),
        "cold_spaced_drop": av(sim["spaced3"]["total"]) - av(sim["spaced3"]["A"] + creb_read(sim["spaced3"], job)),
        "cold_cxm_drop": av(sim["cxm3"]["total"]) - av(sim["cxm3"]["A"] + creb_read(sim["cxm3"], job)),
        "creb_3h_frac": creb_3h,
        "creb_7d_frac": creb_7d,
        "old_floor_056": spaced_avoid >= 0.56,
    }
    row["cold_spaced_drop_frac"] = row["cold_spaced_drop"] / max(row["spaced_avoid_3"], 1e-12)
    row["cold_cxm_drop_frac"] = row["cold_cxm_drop"] / max(row["cxm_avoid_3"], 1e-12)
    row["creb_test"] = creb_3h >= CREB_3H_MIN_FRAC and creb_7d <= CREB_7D_MAX_FRAC
    row["pass_core"] = passes_core(row)
    row["pass"] = passes(row)
    return row


def creb_read(result, job):
    from brain.tagless.ode import creb_gate
    p = _params(job)
    return creb_gate(result["G"], p) * result["E"]


def _worker(args):
    job, overlap = args
    return score(simulate(job), job, overlap)


def jobs():
    out = []
    for gate_on in GATE_ON:
        for s_a in S_A:
            for k_e in K_E:
                for k_g in K_G:
                    for k_x in K_X_GATE:
                        out.append({
                            "gate_on": gate_on, "s_A": s_a, "k_E": k_e,
                            "k_G": k_g, "k_x_gate": k_x,
                        })
    return out


def detail(row) -> dict:
    p = _params(row)
    retention = {}
    for hours in (1, 3, 6, 24, 72, 168):
        sp = _run(spaced_intervals(), p, hours * 60)
        ma = _run(massed_intervals(), p, hours * 60)
        cx = _run(spaced_intervals(), p.copy(protein_synthesis=False), hours * 60)
        retention[str(hours)] = {"spaced": sp["avoid"], "massed": ma["avoid"], "cxm": cx["avoid"], "spaced_total": sp["total"]}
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
    keys = ("s_A", "k_E", "k_G", "k_x_gate")
    usable = [r for r in rows if r["k_x_gate"] > 0.0] or rows
    target = {key: float(np.median([max(r[key], 1e-6) for r in usable])) for key in keys}

    def dist(row):
        return sum((np.log(max(row[key], 1e-6)) - np.log(target[key])) ** 2 for key in keys)

    return min(rows, key=dist)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    overlap = _overlap()
    grid = jobs()
    rows = []
    packed = [(job, overlap) for job in grid]
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, packed, chunksize=2), start=1):
            rows.append(row)
            if i % 50 == 0 or i == len(packed):
                print(f"{i}/{len(packed)}", flush=True)
    summary = {
        "n_rows": len(rows),
        "n_pass": int(sum(r["pass"] for r in rows)),
        "n_pass_core": int(sum(r["pass_core"] for r in rows)),
        "n_gate_on": int(sum(r["gate_on"] for r in rows)),
        "n_pass_gate_on": int(sum(r["pass"] and r["gate_on"] for r in rows)),
        "n_pass_gate_off": int(sum(r["pass"] and not r["gate_on"] for r in rows)),
        "n_pass_core_gate_on": int(sum(r["pass_core"] and r["gate_on"] for r in rows)),
        "n_pass_core_gate_off": int(sum(r["pass_core"] and not r["gate_on"] for r in rows)),
        "n_creb_test": int(sum(r["creb_test"] for r in rows)),
        "n_old_floor": int(sum(r["old_floor_056"] for r in rows)),
        "n_kx0_pass": int(sum(r["pass"] and r["k_x_gate"] == 0.0 for r in rows)),
    }
    passed = [r for r in rows if r["pass"]]
    pool_rows = passed or [r for r in rows if r["pass_core"]] or rows
    chosen = _central(pool_rows) if passed or any(r["pass_core"] for r in rows) else sorted(
        rows, key=lambda r: (abs(r["ratio_7d_over_immediate"] - 0.5), r["spaced_total_3"])
    )[0]
    if not passed:
        summary["chosen_is_diagnostic_only"] = True
    detail_payload = detail(chosen)
    payload = {"summary": summary, "chosen": chosen, "detail": detail_payload, "rows": rows}
    (OUT / "mbon_creb_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    print("chosen", chosen["gate_on"], chosen["s_A"], chosen["k_E"], chosen["k_G"], chosen["k_x_gate"], chosen["pass"], chosen["ratio_7d_over_immediate"])


if __name__ == "__main__":
    main()

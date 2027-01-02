"""Sweep Hill readout n, K, scale s, and k_x.

ODE trajectories depend on s and k_x only. The readout is applied after
integration. Criteria were fixed in criteria_hill.py before this run.
"""

from __future__ import annotations

import json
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
from sim.tagless.criteria_hill import (
    DISTINGUISH_DELTA,
    K_A_REP,
    K_L_REP,
    K_M_FIXED,
    K_RANGE,
    K_X_RANGE,
    N_K,
    N_K_X,
    N_S,
    N_VALUES,
    RETENTION_DROP_MIN,
    RETENTION_RISE_TOL,
    S_RANGE,
    SPACED_AVOID_LOOSE,
    SPACED_AVOID_MIN,
    SPACED_AVOID_RELAXED,
    passes_all,
    passes_output,
    passes_ratios,
)

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"
SWEEP_DT = 0.05


def _grid():
    return (
        np.geomspace(K_RANGE[0], K_RANGE[1], N_K),
        np.geomspace(S_RANGE[0], S_RANGE[1], N_S),
        np.geomspace(K_X_RANGE[0], K_X_RANGE[1], N_K_X),
    )


def _overlap(n_seeds=20) -> float:
    vals = []
    for seed in range(n_seeds):
        code = KenyonCode(seed)
        red = code.kenyon(C.CS_PLUS_HUE) > 0
        blue = code.kenyon(C.CS_MINUS_HUE) > 0
        vals.append(float(np.logical_and(red, blue).sum()) / float(C.K_ACTIVE))
    return float(np.mean(vals))


def _params(s, k_x):
    return scheme_params().copy(
        k_M=K_M_FIXED,
        k_A=K_A_REP * float(s),
        k_L=K_L_REP * float(s),
        k_x=float(k_x),
        readout="clip",
    )


def simulate_point(s, k_x, dt=SWEEP_DT) -> dict:
    p = _params(s, k_x)
    sp = run_protocol(spaced_intervals(), params=p, hold_min=24 * 60, dt=dt)
    ma = run_protocol(massed_intervals(), params=p, hold_min=24 * 60, dt=dt)
    one = run_protocol(once_intervals(), params=p, hold_min=24 * 60, dt=dt)
    cx = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=24 * 60, dt=dt)
    out = {
        "spaced": sp,
        "massed": ma,
        "once": one,
        "cxm": cx,
        "spaced3": run_protocol(spaced_intervals(), params=p, hold_min=3 * 60, dt=dt),
        "massed3": run_protocol(massed_intervals(), params=p, hold_min=3 * 60, dt=dt),
        "cxm3": run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=3 * 60, dt=dt),
        "spaced6": run_protocol(spaced_intervals(), params=p, hold_min=6 * 60, dt=dt),
        "massed6": run_protocol(massed_intervals(), params=p, hold_min=6 * 60, dt=dt),
        "cxm6": run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=6 * 60, dt=dt),
        "reward": run_protocol(once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=dt),
        "block0": run_protocol(once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=dt, block=(1.0, 61.0)),
        "block22": run_protocol(
            once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=dt,
            block=(1.0 + 22 * 60.0, 1.0 + 24 * 60.0),
        ),
        "retention_totals": [
            run_protocol(spaced_intervals(), params=p, hold_min=h * 60, dt=dt)["total"]
            for h in (1, 3, 6, 24, 72, 168)
        ],
    }
    return out


def score(sim, n, K, s, k_x, overlap) -> dict:
    def av(total):
        return avoidance_from_total(total, "hilln", K, n)

    def ap(total):
        return 1.25 * av(total)

    sp, ma, cx = sim["spaced"], sim["massed"], sim["cxm"]
    spaced_avoid = av(sp["total"])
    massed_avoid = av(ma["total"])
    cxm_avoid = av(cx["total"])
    reward_approach = ap(sim["reward"]["total"])
    curve = [av(total) for total in sim["retention_totals"]]
    rises = any(curve[i + 1] > curve[i] + RETENTION_RISE_TOL for i in range(len(curve) - 1))
    erased = 0.0 if cx["A"] <= 0.0 else (cx["A"] - sp["A"]) / cx["A"]
    plateau = 0.0 if sim["reward"]["plateau_end"] is None else float(sim["reward"]["plateau_end"])
    row = {
        "n": float(n),
        "K": float(K),
        "s": float(s),
        "k_x": float(k_x),
        "spaced_A": sp["A"],
        "spaced_L": sp["L"],
        "spaced_avoid_24": spaced_avoid,
        "massed_A": ma["A"],
        "massed_L": ma["L"],
        "massed_avoid_24": massed_avoid,
        "cxm_A": cx["A"],
        "cxm_avoid_24": cxm_avoid,
        "massed_spaced_24": massed_avoid / max(spaced_avoid, 1e-12),
        "cxm_spaced_24": cxm_avoid / max(spaced_avoid, 1e-12),
        "once_over_spaced": av(sim["once"]["total"]) / max(spaced_avoid, 1e-12),
        "reward_approach": reward_approach,
        "reward_over_spaced": reward_approach / max(spaced_avoid, 1e-12),
        "reward_L_frac": sim["reward"]["L"] / max(sp["L"], 1e-12),
        "block_early": ap(sim["block0"]["total"]),
        "block_late": ap(sim["block22"]["total"]),
        "block_early_frac": ap(sim["block0"]["total"]) / max(reward_approach, 1e-12),
        "block_late_frac": ap(sim["block22"]["total"]) / max(reward_approach, 1e-12),
        "plateau_min": plateau,
        "blue_over_red": av(overlap * sp["total"]) / max(spaced_avoid, 1e-12),
        "A_erased_frac": erased,
        "A_share_spaced_24": sp["A"] / max(sp["total"], 1e-12),
        "spaced_avoid_3": av(sim["spaced3"]["total"]),
        "massed_avoid_3": av(sim["massed3"]["total"]),
        "cxm_avoid_3": av(sim["cxm3"]["total"]),
        "cxm_ratio_3": av(sim["cxm3"]["total"]) / max(av(sim["spaced3"]["total"]), 1e-12),
        "spaced_avoid_6": av(sim["spaced6"]["total"]),
        "massed_avoid_6": av(sim["massed6"]["total"]),
        "cxm_avoid_6": av(sim["cxm6"]["total"]),
        "cxm_ratio_6": av(sim["cxm6"]["total"]) / max(av(sim["spaced6"]["total"]), 1e-12),
        "distinguish_3": (av(sim["spaced3"]["total"]) - av(sim["massed3"]["total"])) >= DISTINGUISH_DELTA,
        "distinguish_6": (av(sim["spaced6"]["total"]) - av(sim["massed6"]["total"])) >= DISTINGUISH_DELTA,
        "retention": curve,
        "retention_monotonic": not rises,
        "retention_nonflat": (curve[0] - curve[-1]) >= RETENTION_DROP_MIN,
    }
    row["pass_ratios"] = passes_ratios(row)
    row["pass_all"] = passes_all(row)
    row["pass_all_050"] = passes_all(row, spaced_floor=SPACED_AVOID_RELAXED)
    row["pass_all_030"] = passes_all(row, spaced_floor=SPACED_AVOID_LOOSE)
    row["pass_output"] = passes_output(row)
    return row


def detail(n, K, s, k_x) -> dict:
    p = _params(s, k_x).copy(readout="hilln", readout_K=float(K), readout_n=float(n))
    retention = {}
    for hours in (1, 3, 6, 24, 72, 168):
        sp = run_protocol(spaced_intervals(), params=p, hold_min=hours * 60)
        ma = run_protocol(massed_intervals(), params=p, hold_min=hours * 60)
        cx = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=hours * 60)
        retention[str(hours)] = {"spaced": sp["avoid"], "massed": ma["avoid"], "cxm": cx["avoid"]}
    sp3 = run_protocol(spaced_intervals(), params=p, hold_min=3 * 60)
    cx3 = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=3 * 60)
    cold = {
        "spaced_full": sp3["avoid"],
        "spaced_without_SM": avoidance_from_total(sp3["A"] + sp3["L"], "hilln", K, n),
        "cxm_full": cx3["avoid"],
        "cxm_without_SM": avoidance_from_total(cx3["A"] + cx3["L"], "hilln", K, n),
    }
    cold["spaced_drop"] = cold["spaced_full"] - cold["spaced_without_SM"]
    cold["cxm_drop"] = cold["cxm_full"] - cold["cxm_without_SM"]
    rest = []
    for gap in (0, 2, 5, 10, 15, 20, 30, 45, 60, 90):
        r = run_protocol(rest_intervals(10, gap), params=p, hold_min=7 * 24 * 60)
        rest.append({"rest": gap, "L": r["L"], "avoid": r["avoid"]})
    sessions = []
    for count in (1, 5, 10, 15, 20):
        iv = once_intervals() if count == 1 else rest_intervals(count, 15.0)
        r = run_protocol(iv, params=p, hold_min=7 * 24 * 60)
        sessions.append({"sessions": count, "L": r["L"], "avoid": r["avoid"]})
    peak = max(rest, key=lambda item: item["L"])
    return {
        "retention": retention,
        "cold": cold,
        "yin": {"rest": rest, "sessions": sessions, "peak_rest": peak["rest"], "peak_L": peak["L"]},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ks, ss, kxs = _grid()
    overlap = _overlap()
    rows = []
    for s in ss:
        for k_x in kxs:
            sim = simulate_point(s, k_x)
            for n in N_VALUES:
                for K in ks:
                    rows.append(score(sim, n, K, s, k_x, overlap))
    summary = {"n_rows": len(rows), "overlap_frac": overlap, "by_n": {}}
    for n in N_VALUES:
        sub = [r for r in rows if r["n"] == n]
        passed = [r for r in sub if r["pass_all"]]
        summary["by_n"][str(n)] = {
            "n_points": len(sub),
            "n_pass_all": len(passed),
            "n_pass_050": int(sum(r["pass_all_050"] for r in sub)),
            "n_pass_030": int(sum(r["pass_all_030"] for r in sub)),
            "n_pass_ratios": int(sum(r["pass_ratios"] for r in sub)),
            "pass_K": sorted({round(r["K"], 6) for r in passed}),
            "pass_s": sorted({round(r["s"], 6) for r in passed}),
            "pass_kx": sorted({round(r["k_x"], 6) for r in passed}),
        }
    passed_all = [r for r in rows if r["pass_all"]]
    best = None
    detail_payload = None
    if passed_all:
        best = sorted(passed_all, key=lambda r: (-r["A_erased_frac"], -r["spaced_avoid_24"]))[0]
        detail_payload = detail(best["n"], best["K"], best["s"], best["k_x"])
    payload = {"summary": summary, "best": best, "detail": detail_payload, "rows": rows}
    (OUT / "hill_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    if best:
        print("best", best["n"], best["K"], best["s"], best["k_x"], best["spaced_avoid_24"], best["A_erased_frac"])


if __name__ == "__main__":
    main()

"""Joint log grid over k_M, k_x and k_L for the 2026-12-26 scheme.

Criteria live in criteria_1226.py and were fixed before this run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from brain.tagless import constants as C
from brain.tagless.coding import KenyonCode
from brain.tagless.ode import (
    massed_intervals,
    once_intervals,
    rest_intervals,
    run_protocol,
    scheme_params,
    spaced_intervals,
)
from sim.tagless.criteria_1226 import (
    K_L_FACTORS,
    K_L_REP,
    K_M_FACTORS,
    K_M_REP,
    K_X_RANGE,
    N_K_L,
    N_K_M,
    N_K_X,
    SPACED_AVOID_MIN,
    SPACED_AVOID_RELAXED,
    passes_all,
    passes_output,
    passes_ratios,
)

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"
SWEEP_DT = 0.05


def _grid():
    k_m = np.geomspace(K_M_REP * K_M_FACTORS[0], K_M_REP * K_M_FACTORS[1], N_K_M)
    k_x = np.geomspace(K_X_RANGE[0], K_X_RANGE[1], N_K_X)
    k_l = np.geomspace(K_L_REP * K_L_FACTORS[0], K_L_REP * K_L_FACTORS[1], N_K_L)
    return k_m, k_x, k_l


def _overlaps(n_seeds=20):
    vals = []
    for seed in range(n_seeds):
        code = KenyonCode(seed)
        red = code.kenyon(C.CS_PLUS_HUE) > 0
        blue = code.kenyon(C.CS_MINUS_HUE) > 0
        vals.append(float(np.logical_and(red, blue).sum()) / float(C.K_ACTIVE))
    return float(np.mean(vals))


def _blue_ratio(spaced_total: float, overlap_frac: float) -> float:
    red = 0.8 * min(1.0, spaced_total)
    blue_total = overlap_frac * spaced_total
    blue = 0.8 * min(1.0, blue_total)
    if red <= 0.0:
        return 1.0
    return blue / red


def measure(k_m, k_x, k_l, overlap_frac, dt=SWEEP_DT) -> dict:
    p = scheme_params().copy(k_M=float(k_m), k_x=float(k_x), k_L=float(k_l))
    sp = run_protocol(spaced_intervals(), params=p, hold_min=24 * 60, dt=dt)
    ma = run_protocol(massed_intervals(), params=p, hold_min=24 * 60, dt=dt)
    one = run_protocol(once_intervals(), params=p, hold_min=24 * 60, dt=dt)
    cx = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=24 * 60, dt=dt)
    sp3 = run_protocol(spaced_intervals(), params=p, hold_min=3 * 60, dt=dt)
    cx3 = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=3 * 60, dt=dt)
    sp6 = run_protocol(spaced_intervals(), params=p, hold_min=6 * 60, dt=dt)
    cx6 = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=6 * 60, dt=dt)
    rw = run_protocol(once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=dt)
    b0 = run_protocol(once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=dt, block=(1.0, 61.0))
    b22 = run_protocol(
        once_intervals(),
        params=p,
        reward=True,
        hold_min=24 * 60,
        dt=dt,
        block=(1.0 + 22 * 60.0, 1.0 + 24 * 60.0),
    )
    plateau = 0.0 if rw["plateau_end"] is None else float(rw["plateau_end"])
    erased = 0.0 if cx["A"] <= 0.0 else (cx["A"] - sp["A"]) / cx["A"]
    row = {
        "k_M": float(k_m),
        "k_x": float(k_x),
        "k_L": float(k_l),
        "spaced_A": sp["A"],
        "spaced_L": sp["L"],
        "spaced_total_24": sp["total"],
        "spaced_avoid_24": sp["avoid"],
        "massed_avoid_24": ma["avoid"],
        "cxm_avoid_24": cx["avoid"],
        "cxm_A": cx["A"],
        "massed_spaced_24": ma["avoid"] / max(sp["avoid"], 1e-12),
        "cxm_spaced_24": cx["avoid"] / max(sp["avoid"], 1e-12),
        "once_over_spaced": one["avoid"] / max(sp["avoid"], 1e-12),
        "reward_approach": rw["approach"],
        "reward_over_spaced": rw["approach"] / max(sp["avoid"], 1e-12),
        "reward_L_frac": rw["L"] / max(sp["L"], 1e-12),
        "block_early_frac": b0["approach"] / max(rw["approach"], 1e-12),
        "block_late_frac": b22["approach"] / max(rw["approach"], 1e-12),
        "plateau_min": plateau,
        "blue_over_red": _blue_ratio(sp["total"], overlap_frac),
        "A_erased_frac": erased,
        "A_share_spaced_24": sp["A"] / max(sp["total"], 1e-12),
        "spaced_total_3": sp3["total"],
        "cxm_total_3": cx3["total"],
        "spaced_avoid_3": sp3["avoid"],
        "cxm_avoid_3": cx3["avoid"],
        "cxm_ratio_3_clipped": cx3["avoid"] / max(sp3["avoid"], 1e-12),
        "cxm_ratio_3_raw": cx3["total"] / max(sp3["total"], 1e-12),
        "spaced_total_6": sp6["total"],
        "cxm_total_6": cx6["total"],
        "spaced_avoid_6": sp6["avoid"],
        "cxm_avoid_6": cx6["avoid"],
        "cxm_ratio_6_clipped": cx6["avoid"] / max(sp6["avoid"], 1e-12),
        "cxm_ratio_6_raw": cx6["total"] / max(sp6["total"], 1e-12),
        "pinned_3h": sp3["total"] >= 1.0,
        "pinned_6h": sp6["total"] >= 1.0,
    }
    row["pass_ratios"] = passes_ratios(row)
    row["pass_output"] = passes_output(row)
    row["pass_all"] = passes_all(row)
    row["pass_all_relaxed_spaced"] = passes_all(row, spaced_floor=SPACED_AVOID_RELAXED)
    row["pass_output_relaxed_spaced"] = passes_output(row, spaced_floor=SPACED_AVOID_RELAXED)
    return row


def yin_curves(k_m, k_x, k_l) -> dict:
    p = scheme_params().copy(k_M=float(k_m), k_x=float(k_x), k_L=float(k_l))
    rest = []
    for gap in (0, 2, 5, 10, 15, 20, 30, 45, 60, 90):
        r = run_protocol(rest_intervals(10, gap), params=p, hold_min=7 * 24 * 60)
        rest.append({"rest": gap, "L": r["L"], "avoid": r["avoid"]})
    sessions = []
    for n in (1, 5, 10, 15, 20):
        iv = once_intervals() if n == 1 else rest_intervals(n, 15.0)
        r = run_protocol(iv, params=p, hold_min=7 * 24 * 60)
        sessions.append({"sessions": n, "L": r["L"], "avoid": r["avoid"]})
    peak = max(rest, key=lambda item: item["L"])
    return {"rest": rest, "sessions": sessions, "peak_rest": peak["rest"], "peak_L": peak["L"]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    k_m, k_x, k_l = _grid()
    overlap = _overlaps()
    rows = []
    for km in k_m:
        for kx in k_x:
            for kl in k_l:
                rows.append(measure(km, kx, kl, overlap))
    n = len(rows)
    summary = {
        "n": n,
        "overlap_frac": overlap,
        "dt": SWEEP_DT,
        "grid": {
            "k_M": [float(x) for x in k_m],
            "k_x": [float(x) for x in k_x],
            "k_L": [float(x) for x in k_l],
        },
        "n_pass_all": int(sum(r["pass_all"] for r in rows)),
        "n_pass_all_relaxed_spaced": int(sum(r["pass_all_relaxed_spaced"] for r in rows)),
        "n_pass_ratios": int(sum(r["pass_ratios"] for r in rows)),
        "n_unpinned_3h": int(sum(not r["pinned_3h"] for r in rows)),
        "n_pass_all_and_unpinned_3h": int(sum(r["pass_all"] and not r["pinned_3h"] for r in rows)),
        "n_cxm3_clipped": int(sum(r["cxm_ratio_3_clipped"] >= 0.8 for r in rows)),
        "n_cxm3_raw": int(sum(r["cxm_ratio_3_raw"] >= 0.8 for r in rows)),
    }
    passed = [r for r in rows if r["pass_all"]]
    # Predeclared ranking: among full passes, larger ARM erasure first.
    passed_sorted = sorted(passed, key=lambda r: (-r["A_erased_frac"], -r["spaced_avoid_24"]))
    best = passed_sorted[:5]
    if not best:
        # Nearest: fewest failed hard checks, then closer spaced avoidance to 0.56.
        def fail_count(r):
            flags = [
                r["pass_ratios"],
                r["cxm_ratio_3_clipped"] >= 0.8,
                r["spaced_avoid_24"] >= SPACED_AVOID_MIN,
                r["pass_output"],
                r["reward_L_frac"] >= 0.10,
                60.0 <= r["plateau_min"] <= 360.0,
            ]
            return sum(1 for ok in flags if not ok)
        best = sorted(rows, key=lambda r: (fail_count(r), abs(r["spaced_avoid_24"] - 0.56)))[:5]
    yin = []
    for r in best:
        yin.append({"k_M": r["k_M"], "k_x": r["k_x"], "k_L": r["k_L"], "yin": yin_curves(r["k_M"], r["k_x"], r["k_L"])})
    payload = {"summary": summary, "best": best, "yin_heldout": yin, "rows": rows}
    (OUT / "sweep1226.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    print("best", [{k: best[0][k] for k in ("k_M", "k_x", "k_L", "spaced_avoid_24", "A_erased_frac", "pass_all")} ] if best else None)


if __name__ == "__main__":
    main()

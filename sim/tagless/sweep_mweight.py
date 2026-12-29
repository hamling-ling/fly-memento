"""Sweep k_M and tau_M on the 54 wide-capacity passes.

M does not feed S, A, L, or the supply. Each base point and tau_M is
integrated once at k_M = 0.004. Other k_M values rescale that M.
Criteria were fixed in criteria_mweight.py before this run.
"""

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
from sim.tagless.criteria_mweight import (
    K_M_REF,
    K_M_VALUES,
    SESSION_PLATEAU_RATIO,
    SPACED_AVOID_LOOSE,
    SPACED_AVOID_RELAXED,
    SWEEP_DT,
    SWEEP_METHOD,
    TAU_M_VALUES,
    passes_3h,
    passes_all,
    passes_full,
    passes_output,
    passes_ratios,
)

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"
BASE_JSON = OUT / "capacity_wide_sweep.json"


def _overlap(n_seeds=20) -> float:
    vals = []
    for seed in range(n_seeds):
        code = KenyonCode(seed)
        red = code.kenyon(C.CS_PLUS_HUE) > 0
        blue = code.kenyon(C.CS_MINUS_HUE) > 0
        vals.append(float(np.logical_and(red, blue).sum()) / float(C.K_ACTIVE))
    return float(np.mean(vals))


def _params(base, tau_m):
    return scheme_params().copy(
        k_M=K_M_REF,
        tau_M=float(tau_m),
        use_capacity=True,
        A_max=float(base["A_max"]),
        L_max=float(base["L_max"]),
        k_A=float(base["k_A"]),
        k_L=float(base["k_L"]),
        k_x=float(base["k_x"]),
        readout="clip",
    )


def _run(intervals, params, hold_min, reward=False, block=None):
    return run_protocol(
        intervals, params=params, reward=reward, block=block,
        hold_min=hold_min, dt=SWEEP_DT, method=SWEEP_METHOD,
    )


def _components(result):
    return {
        "S": result["S"],
        "M": result["Mtm"],
        "A": result["A"],
        "L": result["L"],
        "plateau_end": result["plateau_end"],
    }


def simulate_base(base, tau_m) -> dict:
    p = _params(base, tau_m)
    cxm = p.copy(protein_synthesis=False)
    return {
        "spaced": _components(_run(spaced_intervals(), p, 24 * 60)),
        "massed": _components(_run(massed_intervals(), p, 24 * 60)),
        "once": _components(_run(once_intervals(), p, 24 * 60)),
        "cxm": _components(_run(spaced_intervals(), cxm, 24 * 60)),
        "spaced3": _components(_run(spaced_intervals(), p, 3 * 60)),
        "massed3": _components(_run(massed_intervals(), p, 3 * 60)),
        "cxm3": _components(_run(spaced_intervals(), cxm, 3 * 60)),
        "spaced6": _components(_run(spaced_intervals(), p, 6 * 60)),
        "massed6": _components(_run(massed_intervals(), p, 6 * 60)),
        "cxm6": _components(_run(spaced_intervals(), cxm, 6 * 60)),
        "reward": _components(_run(once_intervals(), p, 24 * 60, reward=True)),
        "block0": _components(_run(once_intervals(), p, 24 * 60, reward=True, block=(1.0, 61.0))),
        "block22": _components(_run(
            once_intervals(), p, 24 * 60, reward=True,
            block=(1.0 + 22 * 60.0, 1.0 + 24 * 60.0),
        )),
    }


def _total(comp, scale):
    return comp["S"] + scale * comp["M"] + comp["A"] + comp["L"]


def score(sim, base, tau_m, k_m, overlap) -> dict:
    scale = 0.0 if K_M_REF == 0.0 else float(k_m) / K_M_REF

    def av(total):
        return avoidance_from_total(total, "clip")

    def ap(total):
        return 1.25 * av(total)

    totals = {name: _total(sim[name], scale) for name in sim}
    spaced_avoid = av(totals["spaced"])
    massed_avoid = av(totals["massed"])
    cxm_avoid = av(totals["cxm"])
    reward_approach = ap(totals["reward"])
    erased = 0.0 if sim["cxm"]["A"] <= 0.0 else (sim["cxm"]["A"] - sim["spaced"]["A"]) / sim["cxm"]["A"]
    plateau = 0.0 if sim["reward"]["plateau_end"] is None else float(sim["reward"]["plateau_end"])
    spaced3_wo = sim["spaced3"]["A"] + sim["spaced3"]["L"]
    cxm3_wo = sim["cxm3"]["A"] + sim["cxm3"]["L"]
    cold_spaced = av(totals["spaced3"]) - av(spaced3_wo)
    cold_cxm = av(totals["cxm3"]) - av(cxm3_wo)
    row = {
        "A_max": base["A_max"],
        "L_max": base["L_max"],
        "rate_A": base["rate_A"],
        "rate_L": base["rate_L"],
        "k_A": base["k_A"],
        "k_L": base["k_L"],
        "k_x": base["k_x"],
        "k_M": float(k_m),
        "m_weight": float(k_m) / K_M_REF,
        "tau_M": float(tau_m),
        "spaced_A": sim["spaced"]["A"],
        "spaced_L": sim["spaced"]["L"],
        "spaced_M_3": scale * sim["spaced3"]["M"],
        "spaced_AL_3": spaced3_wo,
        "spaced_avoid_24": spaced_avoid,
        "massed_A": sim["massed"]["A"],
        "massed_L": sim["massed"]["L"],
        "massed_avoid_24": massed_avoid,
        "cxm_A": sim["cxm"]["A"],
        "cxm_avoid_24": cxm_avoid,
        "massed_spaced_24": massed_avoid / max(spaced_avoid, 1e-12),
        "cxm_spaced_24": cxm_avoid / max(spaced_avoid, 1e-12),
        "once_over_spaced": av(totals["once"]) / max(spaced_avoid, 1e-12),
        "reward_approach": reward_approach,
        "reward_over_spaced": reward_approach / max(spaced_avoid, 1e-12),
        "reward_L_frac": sim["reward"]["L"] / max(sim["spaced"]["L"], 1e-12),
        "block_early": ap(totals["block0"]),
        "block_late": ap(totals["block22"]),
        "block_early_frac": ap(totals["block0"]) / max(reward_approach, 1e-12),
        "block_late_frac": ap(totals["block22"]) / max(reward_approach, 1e-12),
        "plateau_min": plateau,
        "blue_over_red": av(overlap * totals["spaced"]) / max(spaced_avoid, 1e-12),
        "A_erased_frac": erased,
        "A_share_spaced_24": sim["spaced"]["A"] / max(totals["spaced"], 1e-12),
        "spaced_total_3": totals["spaced3"],
        "massed_total_3": totals["massed3"],
        "cxm_total_3": totals["cxm3"],
        "spaced_avoid_3": av(totals["spaced3"]),
        "massed_avoid_3": av(totals["massed3"]),
        "cxm_avoid_3": av(totals["cxm3"]),
        "cxm_ratio_3": av(totals["cxm3"]) / max(av(totals["spaced3"]), 1e-12),
        "cxm_ratio_3_unclipped": totals["cxm3"] / max(totals["spaced3"], 1e-12),
        "cxm_ratio_6": av(totals["cxm6"]) / max(av(totals["spaced6"]), 1e-12),
        "cxm_ratio_6_unclipped": totals["cxm6"] / max(totals["spaced6"], 1e-12),
        "cxm_ratio_24_unclipped": totals["cxm"] / max(totals["spaced"], 1e-12),
        "spaced_total_6": totals["spaced6"],
        "massed_total_6": totals["massed6"],
        "cxm_total_6": totals["cxm6"],
        "spaced_avoid_6": av(totals["spaced6"]),
        "massed_avoid_6": av(totals["massed6"]),
        "avoid_gap_3": av(totals["spaced3"]) - av(totals["massed3"]),
        "spaced_3_below_1": totals["spaced3"] < 1.0,
        "cold_spaced_drop": cold_spaced,
        "cold_cxm_drop": cold_cxm,
        "cold_cxm_drop_frac": cold_cxm / max(av(totals["cxm3"]), 1e-12),
        "cold_spaced_drop_frac": cold_spaced / max(av(totals["spaced3"]), 1e-12),
    }
    row["pass_ratios"] = passes_ratios(row)
    row["pass_all"] = passes_all(row)
    row["pass_all_050"] = passes_all(row, spaced_floor=SPACED_AVOID_RELAXED)
    row["pass_all_030"] = passes_all(row, spaced_floor=SPACED_AVOID_LOOSE)
    row["pass_output"] = passes_output(row)
    row["pass_3h"] = passes_3h(row)
    row["pass_full"] = passes_full(row)
    row["pass_full_050"] = passes_full(row, spaced_floor=SPACED_AVOID_RELAXED)
    row["pass_full_030"] = passes_full(row, spaced_floor=SPACED_AVOID_LOOSE)
    return row


def _worker(args):
    base, tau_m, overlap = args
    sim = simulate_base(base, tau_m)
    return [score(sim, base, tau_m, k_m, overlap) for k_m in K_M_VALUES]


def detail(row) -> dict:
    p = scheme_params().copy(
        k_M=row["k_M"], tau_M=row["tau_M"], use_capacity=True,
        A_max=row["A_max"], L_max=row["L_max"], k_A=row["k_A"], k_L=row["k_L"],
        k_x=row["k_x"], readout="clip",
    )
    retention = {}
    for hours in (1, 3, 6, 24, 72, 168):
        sp = _run(spaced_intervals(), p, hours * 60)
        ma = _run(massed_intervals(), p, hours * 60)
        cx = _run(spaced_intervals(), p.copy(protein_synthesis=False), hours * 60)
        retention[str(hours)] = {
            "spaced": sp["avoid"], "massed": ma["avoid"], "cxm": cx["avoid"],
            "spaced_total": sp["total"], "massed_total": ma["total"], "cxm_total": cx["total"],
        }
    rest = []
    for gap in (0, 2, 5, 10, 15, 20, 30, 45, 60, 90):
        r = _run(rest_intervals(10, gap), p, 7 * 24 * 60)
        rest.append({"rest": gap, "L": r["L"], "avoid": r["avoid"]})
    sessions = []
    for count in (1, 5, 10, 15, 20):
        iv = once_intervals() if count == 1 else rest_intervals(count, 15.0)
        r = _run(iv, p, 7 * 24 * 60)
        sessions.append({"sessions": count, "L": r["L"], "avoid": r["avoid"]})
    peak = max(rest, key=lambda item: item["L"])
    by_count = {item["sessions"]: item["L"] for item in sessions}
    session_ratio = by_count[20] / max(by_count[10], 1e-12)
    return {
        "retention": retention,
        "yin": {
            "rest": rest,
            "sessions": sessions,
            "peak_rest": peak["rest"],
            "peak_L": peak["L"],
            "session_L20_over_L10": session_ratio,
            "session_plateau": session_ratio < SESSION_PLATEAU_RATIO,
        },
    }


def _central(rows):
    keys = ("k_M", "tau_M", "A_max", "L_max", "k_x")
    usable = [r for r in rows if r["k_M"] > 0.0]
    target = {key: float(np.median([r[key] for r in usable])) for key in keys}

    def dist(row):
        return sum((np.log(max(row[key], 1e-12)) - np.log(target[key])) ** 2 for key in keys)

    return min(usable, key=dist), target


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    wide = json.loads(BASE_JSON.read_text())
    bases = [r for r in wide["rows"] if r["pass_all"]]
    overlap = _overlap()
    jobs = [(base, tau_m, overlap) for base in bases for tau_m in TAU_M_VALUES]
    rows = []
    with ProcessPoolExecutor() as pool:
        for i, chunk in enumerate(pool.map(_worker, jobs, chunksize=1), start=1):
            rows.extend(chunk)
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)
    full = [r for r in rows if r["pass_full"]]
    summary = {
        "n_bases": len(bases),
        "n_bases_L_max_le_1": int(sum(b["L_max"] <= 1.0 for b in bases)),
        "n_rows": len(rows),
        "n_pass_all": int(sum(r["pass_all"] for r in rows)),
        "n_pass_3h": int(sum(r["pass_3h"] for r in rows)),
        "n_pass_full": len(full),
        "n_pass_full_050": int(sum(r["pass_full_050"] for r in rows)),
        "n_pass_full_030": int(sum(r["pass_full_030"] for r in rows)),
        "n_bases_with_3h": len({(r["A_max"], r["L_max"], r["k_x"], r["rate_A"], r["rate_L"]) for r in rows if r["pass_3h"]}),
        "n_bases_with_full": len({(r["A_max"], r["L_max"], r["k_x"], r["rate_A"], r["rate_L"]) for r in full}),
        "n_bases_L_le_1_with_3h": len({
            (r["A_max"], r["L_max"], r["k_x"], r["rate_A"], r["rate_L"])
            for r in rows if r["pass_3h"] and r["L_max"] <= 1.0
        }),
        "n_spaced_3_below_1": int(sum(r["spaced_3_below_1"] for r in rows)),
        "min_spaced_AL_3": float(min(r["spaced_AL_3"] for r in rows)),
        "n_rows_AL_3_le_1": int(sum(r["spaced_AL_3"] <= 1.0 for r in rows)),
    }
    chosen = None
    detail_payload = None
    pool_rows = full or [r for r in rows if r["pass_all"]]
    if pool_rows:
        chosen, target = _central(pool_rows if full else pool_rows)
        if not full:
            # No full pass. Keep the previous-criteria point with the largest
            # 3 h avoidance gap, then the largest unclipped CXM ratio.
            chosen = sorted(
                pool_rows,
                key=lambda r: (r["pass_3h"], r["avoid_gap_3"], r["cxm_ratio_3_unclipped"], -r["spaced_AL_3"]),
            )[-1]
            summary["chosen_is_diagnostic_only"] = True
        else:
            summary["central_target"] = target
        detail_payload = detail(chosen)
    payload = {"summary": summary, "chosen": chosen, "detail": detail_payload, "rows": rows}
    (OUT / "mweight_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    if chosen:
        print("chosen", chosen["k_M"], chosen["tau_M"], chosen["A_max"], chosen["L_max"], chosen["k_x"], chosen["pass_full"], chosen["spaced_AL_3"])


if __name__ == "__main__":
    main()

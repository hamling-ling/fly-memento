"""Sweep the post-trial MAPK wave on the 54 capacity passes.

Grid and criteria were fixed in criteria_3h.py before this run.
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
from sim.tagless.criteria_3h import (
    CXM_3H_MIN,
    DISTINGUISH_DELTA,
    G_MAPK_VALUES,
    MAPK_MODE,
    SESSION_PLATEAU_RATIO,
    SPACED_AVOID_LOOSE,
    SPACED_AVOID_RELAXED,
    SWEEP_DT,
    SWEEP_METHOD,
    TAU_W_VALUES,
    WEAK_CS,
    WEAK_TRIALS,
    passes_all,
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


def _params(base, g_mapk, tau_w):
    return scheme_params().copy(
        use_capacity=True,
        mapk_mode=MAPK_MODE,
        A_max=float(base["A_max"]),
        L_max=float(base["L_max"]),
        k_A=float(base["k_A"]),
        k_L=float(base["k_L"]),
        k_x=float(base["k_x"]),
        g_mapk=float(g_mapk),
        tau_W=float(tau_w),
        readout="clip",
    )


def _run(intervals, params, hold_min, reward=False, block=None, cs_fn=None):
    return run_protocol(
        intervals, params=params, reward=reward, block=block, hold_min=hold_min,
        dt=SWEEP_DT, method=SWEEP_METHOD, cs_fn=cs_fn,
    )


def simulate(base, g_mapk, tau_w) -> dict:
    p = _params(base, g_mapk, tau_w)
    cxm = p.copy(protein_synthesis=False)
    spaced = spaced_intervals()
    return {
        "spaced": _run(spaced, p, 24 * 60),
        "massed": _run(massed_intervals(), p, 24 * 60),
        "once": _run(once_intervals(), p, 24 * 60),
        "cxm": _run(spaced, cxm, 24 * 60),
        "spaced0": _run(spaced, p, 0.0),
        "spaced3": _run(spaced, p, 3 * 60),
        "massed3": _run(massed_intervals(), p, 3 * 60),
        "cxm3": _run(spaced, cxm, 3 * 60),
        "spaced6": _run(spaced, p, 6 * 60),
        "cxm6": _run(spaced, cxm, 6 * 60),
        "reward": _run(once_intervals(), p, 24 * 60, reward=True),
        "block0": _run(once_intervals(), p, 24 * 60, reward=True, block=(1.0, 61.0)),
        "block22": _run(once_intervals(), p, 24 * 60, reward=True, block=(1.0 + 22 * 60.0, 1.0 + 24 * 60.0)),
    }


def score(sim, base, g_mapk, tau_w, overlap) -> dict:
    def av(total):
        return avoidance_from_total(total, "clip")

    def ap(total):
        return 1.25 * av(total)

    sp, ma, cx = sim["spaced"], sim["massed"], sim["cxm"]
    spaced_avoid = av(sp["total"])
    massed_avoid = av(ma["total"])
    cxm_avoid = av(cx["total"])
    reward_approach = ap(sim["reward"]["total"])
    erased = 0.0 if cx["A"] <= 0.0 else (cx["A"] - sp["A"]) / cx["A"]
    plateau = 0.0 if sim["reward"]["plateau_end"] is None else float(sim["reward"]["plateau_end"])
    l_end = sim["spaced0"]["L"]
    l_frac = 0.0 if sp["L"] <= 0.0 else l_end / sp["L"]
    # L decays during the 24 h hold, so the training fraction uses L at
    # the end of training over L at the end of training, not over 24 h L.
    # The reported fraction is L formed by the end of training relative
    # to the peak of L over the training window and the next 3 h, which
    # is the quantity the owner called ~75% formed during training.
    l_ref = max(l_end, sim["spaced3"]["L"], sp["L"])
    row = {
        "A_max": base["A_max"], "L_max": base["L_max"],
        "rate_A": base["rate_A"], "rate_L": base["rate_L"],
        "k_A": base["k_A"], "k_L": base["k_L"], "k_x": base["k_x"],
        "g_mapk": float(g_mapk), "tau_W": float(tau_w),
        "spaced_A": sp["A"], "spaced_L": sp["L"], "spaced_avoid_24": spaced_avoid,
        "massed_A": ma["A"], "massed_L": ma["L"], "massed_avoid_24": massed_avoid,
        "cxm_A": cx["A"], "cxm_avoid_24": cxm_avoid,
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
        "L_end_train": l_end,
        "L_train_frac": 0.0 if l_ref <= 0.0 else l_end / l_ref,
        "L_train_over_24": l_frac,
        "spaced_total_3": sim["spaced3"]["total"],
        "massed_total_3": sim["massed3"]["total"],
        "cxm_total_3": sim["cxm3"]["total"],
        "spaced_avoid_3": av(sim["spaced3"]["total"]),
        "massed_avoid_3": av(sim["massed3"]["total"]),
        "cxm_avoid_3": av(sim["cxm3"]["total"]),
        "cxm_ratio_3": av(sim["cxm3"]["total"]) / max(av(sim["spaced3"]["total"]), 1e-12),
        "cxm_ratio_3_unclipped": sim["cxm3"]["total"] / max(sim["spaced3"]["total"], 1e-12),
        "cxm_ratio_6": av(sim["cxm6"]["total"]) / max(av(sim["spaced6"]["total"]), 1e-12),
        "cxm_ratio_6_unclipped": sim["cxm6"]["total"] / max(sim["spaced6"]["total"], 1e-12),
        "avoid_gap_3": av(sim["spaced3"]["total"]) - av(sim["massed3"]["total"]),
        "spaced_3_below_1": sim["spaced3"]["total"] < 1.0,
        "spaced_AL_3": sim["spaced3"]["A"] + sim["spaced3"]["L"],
    }
    row["pass_all"] = passes_all(row)
    row["pass_all_050"] = passes_all(row, spaced_floor=SPACED_AVOID_RELAXED)
    row["pass_all_030"] = passes_all(row, spaced_floor=SPACED_AVOID_LOOSE)
    row["fixes_3h"] = (
        row["spaced_3_below_1"]
        and row["cxm_ratio_3_unclipped"] >= CXM_3H_MIN
        and row["cxm_ratio_3"] >= CXM_3H_MIN
        and row["avoid_gap_3"] >= DISTINGUISH_DELTA
    )
    row["pass_and_fixes"] = row["pass_all"] and row["fixes_3h"]
    return row


def _worker(args):
    base, g_mapk, tau_w, overlap = args
    return score(simulate(base, g_mapk, tau_w), base, g_mapk, tau_w, overlap)


def detail(row) -> dict:
    base = row
    p = _params(base, row["g_mapk"], row["tau_W"])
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
    return {
        "retention": retention,
        "yin": {
            "rest": rest, "sessions": sessions,
            "peak_rest": peak["rest"], "peak_L": peak["L"],
            "session_L20_over_L10": by_count[20] / max(by_count[10], 1e-12),
            "session_plateau": by_count[20] / max(by_count[10], 1e-12) < SESSION_PLATEAU_RATIO,
        },
    }


def weak_protocols(base, mapk_mode) -> list:
    rows = []
    for n_trials in WEAK_TRIALS:
        for cs_amp in WEAK_CS:
            if n_trials != 12 and cs_amp != 1.0:
                continue
            p = scheme_params().copy(
                use_capacity=True, mapk_mode=mapk_mode,
                A_max=base["A_max"], L_max=base["L_max"],
                k_A=base["k_A"], k_L=base["k_L"], k_x=base["k_x"],
                readout="clip",
            )
            intervals = spaced_intervals(n=n_trials)

            def cs_fn(t, amp=cs_amp, iv=intervals):
                for t0, t1 in iv:
                    if t0 <= t < t1:
                        return amp
                return 0.0

            sp = _run(intervals, p, 3 * 60, cs_fn=cs_fn)
            cx = _run(intervals, p.copy(protein_synthesis=False), 3 * 60, cs_fn=cs_fn)
            ma = _run(massed_intervals(), p, 3 * 60, cs_fn=cs_fn)
            rows.append({
                "mapk_mode": mapk_mode,
                "n_trials": n_trials,
                "cs": cs_amp,
                "spaced_total_3": sp["total"],
                "massed_total_3": ma["total"],
                "cxm_total_3": cx["total"],
                "spaced_avoid_3": sp["avoid"],
                "massed_avoid_3": ma["avoid"],
                "cxm_avoid_3": cx["avoid"],
                "cxm_ratio_3": cx["avoid"] / max(sp["avoid"], 1e-12),
                "cxm_ratio_3_unclipped": cx["total"] / max(sp["total"], 1e-12),
                "below_ceiling": sp["total"] < 1.0,
            })
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    wide = json.loads((OUT / "capacity_wide_sweep.json").read_text())
    bases = [r for r in wide["rows"] if r["pass_all"]]
    central = wide["central"]
    overlap = _overlap()
    jobs = [(base, g, tau, overlap) for base in bases for g in G_MAPK_VALUES for tau in TAU_W_VALUES]
    rows = []
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, jobs, chunksize=2), start=1):
            rows.append(row)
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)
    passed = [r for r in rows if r["pass_all"]]
    fixed = [r for r in rows if r["pass_and_fixes"]]
    summary = {
        "n_rows": len(rows),
        "n_pass_all": len(passed),
        "n_pass_050": int(sum(r["pass_all_050"] for r in rows)),
        "n_pass_030": int(sum(r["pass_all_030"] for r in rows)),
        "n_fixes_3h": int(sum(r["fixes_3h"] for r in rows)),
        "n_pass_and_fixes": len(fixed),
        "n_spaced_3_below_1": int(sum(r["spaced_3_below_1"] for r in rows)),
        "median_L_train_frac": float(np.median([r["L_train_frac"] for r in rows])),
        "min_L_train_frac": float(min(r["L_train_frac"] for r in rows)),
    }
    chosen = None
    detail_payload = None
    pool_rows = fixed or passed
    if pool_rows:
        chosen = sorted(pool_rows, key=lambda r: (-int(r["pass_and_fixes"]), -r["avoid_gap_3"], -r["spaced_avoid_24"]))[0]
        if not fixed:
            summary["chosen_is_diagnostic_only"] = True
        detail_payload = detail(chosen)
    weak = {
        "stimulus_central": weak_protocols(central, "stimulus"),
        "wave_central": weak_protocols({**central, "g_mapk": 0.6, "tau_W": 10.0}, "wave"),
    }
    # wave_central uses default g and tau, not the swept best. Also record
    # the chosen wave point under the standard protocol only; weak protocols
    # on the chosen point are added if a chosen point exists.
    if chosen:
        weak["wave_chosen"] = weak_protocols(chosen, "wave")
    payload = {"summary": summary, "chosen": chosen, "detail": detail_payload, "weak": weak, "rows": rows}
    (OUT / "3h_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    if chosen:
        print("chosen", chosen["g_mapk"], chosen["tau_W"], chosen["A_max"], chosen["L_max"], chosen["pass_and_fixes"], chosen["L_train_frac"], chosen["spaced_total_3"])


if __name__ == "__main__":
    main()

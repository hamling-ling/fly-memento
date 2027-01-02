"""Sweep smooth readout K, scale s, and k_x. Criteria were fixed first."""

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
from sim.tagless.criteria_readout import (
    DISTINGUISH_DELTA,
    FORMS,
    K_A_REP,
    K_L_REP,
    K_M_FIXED,
    K_RANGE,
    K_X_RANGE,
    N_K,
    N_K_X,
    N_S,
    RETENTION_DROP_MIN,
    RETENTION_RISE_TOL,
    S_RANGE,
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


def _params(form, K, s, k_x):
    return scheme_params().copy(
        k_M=K_M_FIXED,
        k_A=K_A_REP * float(s),
        k_L=K_L_REP * float(s),
        k_x=float(k_x),
        readout=form,
        readout_K=float(K),
    )


def _retention_flags(avoids):
    rises = any(avoids[i + 1] > avoids[i] + RETENTION_RISE_TOL for i in range(len(avoids) - 1))
    drop = avoids[0] - avoids[-1]
    return (not rises), drop >= RETENTION_DROP_MIN


def measure(form, K, s, k_x, overlap, dt=SWEEP_DT) -> dict:
    p = _params(form, K, s, k_x)
    sp = run_protocol(spaced_intervals(), params=p, hold_min=24 * 60, dt=dt)
    ma = run_protocol(massed_intervals(), params=p, hold_min=24 * 60, dt=dt)
    one = run_protocol(once_intervals(), params=p, hold_min=24 * 60, dt=dt)
    cx = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=24 * 60, dt=dt)
    sp3 = run_protocol(spaced_intervals(), params=p, hold_min=3 * 60, dt=dt)
    ma3 = run_protocol(massed_intervals(), params=p, hold_min=3 * 60, dt=dt)
    cx3 = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=3 * 60, dt=dt)
    sp6 = run_protocol(spaced_intervals(), params=p, hold_min=6 * 60, dt=dt)
    ma6 = run_protocol(massed_intervals(), params=p, hold_min=6 * 60, dt=dt)
    cx6 = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=6 * 60, dt=dt)
    rw = run_protocol(once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=dt)
    b0 = run_protocol(once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=dt, block=(1.0, 61.0))
    b22 = run_protocol(
        once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=dt,
        block=(1.0 + 22 * 60.0, 1.0 + 24 * 60.0),
    )
    curve = []
    for hours in (1, 3, 6, 24, 72, 168):
        curve.append(run_protocol(spaced_intervals(), params=p, hold_min=hours * 60, dt=dt)["avoid"])
    mono, dropped = _retention_flags(curve)
    red = avoidance_from_total(sp["total"], form, K)
    blue = avoidance_from_total(overlap * sp["total"], form, K)
    erased = 0.0 if cx["A"] <= 0.0 else (cx["A"] - sp["A"]) / cx["A"]
    plateau = 0.0 if rw["plateau_end"] is None else float(rw["plateau_end"])
    row = {
        "form": form,
        "K": float(K),
        "s": float(s),
        "k_x": float(k_x),
        "k_A": K_A_REP * float(s),
        "k_L": K_L_REP * float(s),
        "spaced_A": sp["A"],
        "spaced_L": sp["L"],
        "spaced_avoid_24": sp["avoid"],
        "massed_A": ma["A"],
        "massed_L": ma["L"],
        "massed_avoid_24": ma["avoid"],
        "cxm_A": cx["A"],
        "cxm_avoid_24": cx["avoid"],
        "massed_spaced_24": ma["avoid"] / max(sp["avoid"], 1e-12),
        "cxm_spaced_24": cx["avoid"] / max(sp["avoid"], 1e-12),
        "once_over_spaced": one["avoid"] / max(sp["avoid"], 1e-12),
        "reward_approach": rw["approach"],
        "reward_over_spaced": rw["approach"] / max(sp["avoid"], 1e-12),
        "reward_L_frac": rw["L"] / max(sp["L"], 1e-12),
        "block_early_frac": b0["approach"] / max(rw["approach"], 1e-12),
        "block_late_frac": b22["approach"] / max(rw["approach"], 1e-12),
        "block_early": b0["approach"],
        "block_late": b22["approach"],
        "plateau_min": plateau,
        "blue_over_red": blue / max(red, 1e-12),
        "A_erased_frac": erased,
        "A_share_spaced_24": sp["A"] / max(sp["total"], 1e-12),
        "spaced_avoid_3": sp3["avoid"],
        "massed_avoid_3": ma3["avoid"],
        "cxm_avoid_3": cx3["avoid"],
        "cxm_ratio_3": cx3["avoid"] / max(sp3["avoid"], 1e-12),
        "spaced_avoid_6": sp6["avoid"],
        "massed_avoid_6": ma6["avoid"],
        "cxm_avoid_6": cx6["avoid"],
        "cxm_ratio_6": cx6["avoid"] / max(sp6["avoid"], 1e-12),
        "distinguish_3": (sp3["avoid"] - ma3["avoid"]) >= DISTINGUISH_DELTA,
        "distinguish_6": (sp6["avoid"] - ma6["avoid"]) >= DISTINGUISH_DELTA,
        "retention_monotonic": mono,
        "retention_nonflat": dropped,
        "retention": curve,
    }
    row["pass_ratios"] = passes_ratios(row)
    row["pass_output"] = passes_output(row)
    row["pass_all"] = passes_all(row)
    row["pass_all_relaxed"] = passes_all(row, spaced_floor=SPACED_AVOID_RELAXED)
    return row


def detail(form, K, s, k_x) -> dict:
    p = _params(form, K, s, k_x)
    out = {"retention": {}}
    for hours in (1, 3, 6, 24, 72, 168):
        sp = run_protocol(spaced_intervals(), params=p, hold_min=hours * 60)
        ma = run_protocol(massed_intervals(), params=p, hold_min=hours * 60)
        cx = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=hours * 60)
        out["retention"][str(hours)] = {
            "spaced": sp["avoid"],
            "massed": ma["avoid"],
            "cxm": cx["avoid"],
            "spaced_total": sp["total"],
            "cxm_total": cx["total"],
        }
    sp3 = run_protocol(spaced_intervals(), params=p, hold_min=3 * 60)
    cx3 = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=3 * 60)
    # Cold-shock reading: remove S+M from the 3 h component sum.
    out["cold"] = {
        "spaced_full": sp3["avoid"],
        "spaced_without_SM": avoidance_from_total(sp3["A"] + sp3["L"], form, K),
        "cxm_full": cx3["avoid"],
        "cxm_without_SM": avoidance_from_total(cx3["A"] + cx3["L"], form, K),
    }
    out["cold"]["spaced_drop"] = out["cold"]["spaced_full"] - out["cold"]["spaced_without_SM"]
    out["cold"]["cxm_drop"] = out["cold"]["cxm_full"] - out["cold"]["cxm_without_SM"]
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
    out["yin"] = {"rest": rest, "sessions": sessions, "peak_rest": peak["rest"], "peak_L": peak["L"]}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ks, ss, kxs = _grid()
    overlap = _overlap()
    rows = []
    for form in FORMS:
        for K in ks:
            for s in ss:
                for k_x in kxs:
                    rows.append(measure(form, K, s, k_x, overlap))
    summary = {"overlap_frac": overlap, "n": len(rows), "forms": {}}
    best = {}
    for form in FORMS:
        sub = [r for r in rows if r["form"] == form]
        passed = [r for r in sub if r["pass_all"]]
        summary["forms"][form] = {
            "n": len(sub),
            "n_pass_all": len(passed),
            "n_pass_relaxed": int(sum(r["pass_all_relaxed"] for r in sub)),
            "n_pass_ratios": int(sum(r["pass_ratios"] for r in sub)),
            "n_distinguish_3": int(sum(r["distinguish_3"] for r in sub)),
            "n_pass_and_distinguish_3": int(sum(r["pass_all"] and r["distinguish_3"] for r in sub)),
            "n_pass_and_erase_half": int(sum(r["pass_all"] and r["A_erased_frac"] >= 0.5 for r in sub)),
        }
        pool = passed if passed else sub
        if passed:
            chosen = sorted(passed, key=lambda r: (-r["A_erased_frac"], -r["spaced_avoid_24"]))[0]
        else:
            def fails(r):
                return sum(
                    [
                        not r["pass_ratios"],
                        r["cxm_ratio_3"] < 0.8,
                        r["spaced_avoid_24"] < SPACED_AVOID_MIN,
                        not r["pass_output"],
                    ]
                )
            chosen = sorted(pool, key=lambda r: (fails(r), -r["A_erased_frac"]))[0]
        best[form] = {"row": chosen, "detail": detail(form, chosen["K"], chosen["s"], chosen["k_x"])}
    payload = {"summary": summary, "best": best, "rows": rows}
    (OUT / "readout_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    for form, item in best.items():
        row = item["row"]
        print(form, row["K"], row["s"], row["k_x"], row["pass_all"], row["spaced_avoid_24"], row["A_erased_frac"])


if __name__ == "__main__":
    main()

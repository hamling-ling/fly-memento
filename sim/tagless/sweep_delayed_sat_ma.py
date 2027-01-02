"""Second family: delayed saturating M plus saturating A.

A_max is swept on the M-only points that passed. The M-only family
already covers A_max none.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sim.tagless.sweep_delayed_sat_m import _worker
from sim.tagless.sweep_mbon_creb import _overlap

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"
A_MAX = (0.3, 0.5)


def jobs():
    rows = json.loads((OUT / "delayed_sat_m_sweep.json").read_text())["rows"]
    passed = [row for row in rows if row["pass"]]
    out = []
    for row in passed:
        base = {key: row[key] for key in (
            "bx_mode", "gain", "tau_crtc", "k_crtc", "k_in", "k_self", "bx_n", "tau_B",
            "bx_K", "bx_leak", "e_wu_drive", "tau_E", "k_E", "k_A", "tau_A",
            "tau_P", "M_max", "tau_M", "k_M", "k_P",
        )}
        for a_max in A_MAX:
            out.append({**base, "use_sat_a": True, "A_max": a_max})
    return out


def main():
    overlap = _overlap()
    grid = jobs()
    print("jobs", len(grid), flush=True)
    rows = []
    with ProcessPoolExecutor() as pool:
        for i, row in enumerate(pool.map(_worker, [(job, overlap) for job in grid], chunksize=1), start=1):
            rows.append(row)
            if i % 6 == 0 or i == len(grid):
                print(f"{i}/{len(grid)}", flush=True)
    passed = [r for r in rows if r["pass"]]
    summary = {
        "family": "M+A",
        "n_rows": len(rows),
        "n_pass": len(passed),
        "n_retention": int(sum(r["retention"] for r in rows)),
        "n_ceil": int(sum(r["spaced_total_3"] < 1.0 for r in rows)),
        "n_massed_window": int(sum(0.4 <= r["massed_spaced_24"] <= 0.6 for r in rows)),
        "n_cxm_window": int(sum(0.4 <= r["cxm_spaced_24"] <= 0.6 for r in rows)),
        "n_knockdown": int(sum(r["knockdown"] for r in rows)),
        "n_once_band": int(sum(0.35 <= r["once_3_over_immediate"] <= 0.50 for r in rows)),
        "n_imm_sum": int(sum(r["once_imm_sum"] <= 1.0 for r in rows)),
        "n_massed5": int(sum(1.2 <= r["massed5_over_once_3"] <= 1.7 for r in rows)),
        "n_peak": int(sum(30.0 <= r["m_peak_min"] <= 120.0 for r in rows)),
        "once_3_max": max((r["once_3_over_immediate"] for r in rows), default=None),
    }
    chosen = None
    if passed:
        chosen = sorted(passed, key=lambda r: abs(r["once_3_over_immediate"] - 0.43))[0]
    payload = {"summary": summary, "chosen": chosen, "rows": rows}
    (OUT / "delayed_sat_ma_sweep.json").write_text(json.dumps(payload))
    print(json.dumps(summary, indent=2))
    if chosen:
        print("chosen", chosen["A_max"], chosen["k_M"], chosen["once_3_over_immediate"], chosen["pass"])


if __name__ == "__main__":
    main()

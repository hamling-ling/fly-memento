"""Figures for delayed saturating M."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from brain.tagless.ode import SynapseState, once_intervals, step_synapse_rk4
from sim.tagless.sweep_delayed_sat_m import _params

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def main():
    payload = json.loads((OUT / "delayed_sat_m_sweep.json").read_text())
    rows = payload["rows"]
    chosen = payload["chosen"]
    p = _params(chosen)
    state = SynapseState()
    intervals = once_intervals()
    dt = 0.1
    t_end = max(t1 for _, t1 in intervals)
    n = int(np.ceil((t_end + 180.0) / dt - 1e-12))
    ts, ms, ps = [], [], []
    for i in range(n):
        t_eval = i * dt
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        step_synapse_rk4(state, dt, cs, p, reward=False, block_d=False)
        if i % 10 == 0 and state.t >= t_end:
            ts.append(state.t - t_end)
            ms.append(state.Mtm)
            ps.append(state.Pm)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(ts, ms, label="M")
    ax.plot(ts, ps, label="P_M")
    ax.axvspan(30, 120, color="0.92")
    ax.set_xlabel("minutes after one trial")
    ax.set_ylabel("state")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "delayed_sat_m_peak.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axhspan(0.35, 0.50, color="0.92")
    ax.axvline(1.0, color="0.3", lw=0.8)
    ax.scatter([r["spaced_total_3"] for r in rows], [r["once_3_over_immediate"] for r in rows], s=16, alpha=0.75)
    ax.set_xlabel("spaced 3 h component sum")
    ax.set_ylabel("single-trial 3 h / immediate")
    fig.tight_layout()
    fig.savefig(OUT / "delayed_sat_m_tradeoff.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

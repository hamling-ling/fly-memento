"""Figures for saturating short-term memory S."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from brain.tagless.ode import (
    SynapseState,
    massed_intervals,
    once_intervals,
    spaced_intervals,
    step_synapse_rk4,
)
from sim.tagless.sweep_delayed_sat_m import _params as delayed_params
from sim.tagless.sweep_sat_s import _params

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def _trace(params, intervals, horizon):
    state = SynapseState()
    dt = 0.1
    n = int(np.ceil(horizon / dt - 1e-12))
    ts, ss = [], []
    for i in range(n):
        t_eval = i * dt
        cs = 1.0 if any(t0 <= t_eval < t1 for t0, t1 in intervals) else 0.0
        step_synapse_rk4(state, dt, cs, params, reward=False, block_d=False)
        if i % 5 == 0:
            ts.append(state.t)
            ss.append(state.S)
    return ts, ss


def main():
    payload = json.loads((OUT / "sat_s_sweep.json").read_text())
    chosen = payload["chosen"]
    cheap = payload["cheap"]
    base_job = {
        **{k: chosen[k] for k in chosen if k in (
            "bx_mode", "gain", "tau_crtc", "k_crtc", "k_in", "k_self", "bx_n",
            "tau_B", "bx_K", "bx_leak", "e_wu_drive", "tau_E", "k_E", "k_M",
            "tau_M", "k_A", "tau_A", "tau_P", "M_max", "k_P", "use_sat_a", "A_max",
        )},
    }
    plain = delayed_params({
        **base_job,
        "k_M": 0.03,
        "k_P": 1.0,
        "k_A": 0.0015,
        "k_E": 0.007,
        "tau_P": 30.0,
        "M_max": 0.45,
        "tau_M": 120.0,
        "tau_A": 36.0 * 60.0,
        "use_sat_a": False,
        "A_max": 1.0,
    })
    sat = _params(chosen)

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=False)
    specs = (
        ("1 trial", once_intervals(), 8.0),
        ("5 spaced", spaced_intervals(), 70.0),
        ("10 massed", massed_intervals(), 16.0),
    )
    for ax, (title, intervals, horizon) in zip(axes, specs):
        t0, s0 = _trace(plain, intervals, horizon)
        t1, s1 = _trace(sat, intervals, horizon)
        ax.plot(t0, s0, label="before", color="0.55")
        ax.plot(t1, s1, label="saturating S", color="0.1")
        ax.set_title(title)
        ax.set_xlabel("min")
    axes[0].set_ylabel("S")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "sat_s_traces.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axhline(1.0, color="0.3", lw=0.8)
    ax.scatter(
        [row["S_max"] for row in cheap],
        [row["spaced_imm_sum"] for row in cheap],
        s=14,
        alpha=0.7,
        label="5 spaced",
    )
    ax.scatter(
        [row["S_max"] for row in cheap],
        [row["massed_imm_sum"] for row in cheap],
        s=14,
        alpha=0.7,
        label="10 massed",
    )
    ax.set_xlabel("S_max")
    ax.set_ylabel("immediate unclipped sum")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "sat_s_immediate.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

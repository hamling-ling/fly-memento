"""4000-point sweep. Ranges are fixed in this file before the run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from brain.tagless.ode import (
    Params,
    baseline_params,
    improved_params,
    massed_intervals,
    once_intervals,
    run_protocol,
    spaced_intervals,
)
from sim.tagless.criteria import passes_improved, passes_minimal, passes_ratios

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"

# Log-uniform ranges around the representative point. Fixed before the sweep.
# Each range is about a factor of three to either side, except lifetimes
# that the owner treated as ordered assumptions.
RANGES = {
    "tau_S": (15.0, 60.0),
    "tau_Q": (30.0, 180.0),
    "tau_P": (30.0, 180.0),
    "k_pka": (0.05, 0.80),
    "k_C": (0.025, 0.40),
    "k_A": (0.0005, 0.0045),
    "k_L": (0.006, 0.054),
    "k_x": (0.003, 0.030),
}
N_SWEEP = 4000
SWEEP_SEED = 20261225
SWEEP_DT = 0.10


def _sample(rng: np.random.Generator) -> dict:
    out = {}
    for name, (lo, hi) in RANGES.items():
        out[name] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return out


def _measure(params: Params, dt: float) -> dict:
    sp = run_protocol(spaced_intervals(), params=params, hold_min=24 * 60, dt=dt)
    ma = run_protocol(massed_intervals(), params=params, hold_min=24 * 60, dt=dt)
    one = run_protocol(once_intervals(), params=params, hold_min=24 * 60, dt=dt)
    cx = run_protocol(
        spaced_intervals(),
        params=params.copy(protein_synthesis=False),
        hold_min=24 * 60,
        dt=dt,
    )
    sp3 = run_protocol(spaced_intervals(), params=params, hold_min=3 * 60, dt=dt)
    cx3 = run_protocol(
        spaced_intervals(),
        params=params.copy(protein_synthesis=False),
        hold_min=3 * 60,
        dt=dt,
    )
    rw = run_protocol(once_intervals(), params=params, reward=True, hold_min=24 * 60, dt=dt)
    b0 = run_protocol(
        once_intervals(),
        params=params,
        reward=True,
        hold_min=24 * 60,
        dt=dt,
        block=(1.0, 61.0),
    )
    b22 = run_protocol(
        once_intervals(),
        params=params,
        reward=True,
        hold_min=24 * 60,
        dt=dt,
        block=(1.0 + 22 * 60, 1.0 + 24 * 60),
    )
    plateau = 0.0 if rw["plateau_end"] is None else float(rw["plateau_end"])
    return {
        "L_ratio": sp["L"] / max(ma["L"], 1e-12),
        "one_L_frac": one["L"] / max(sp["L"], 1e-12),
        "reward_L_frac": rw["L"] / max(sp["L"], 1e-12),
        "block_early_frac": b0["approach"] / max(rw["approach"], 1e-12),
        "block_late_frac": b22["approach"] / max(rw["approach"], 1e-12),
        "plateau_min": plateau,
        "massed_spaced_24": ma["avoid"] / max(sp["avoid"], 1e-12),
        "cxm_spaced_24": cx["avoid"] / max(sp["avoid"], 1e-12),
        "cxm_spaced_3": cx3["avoid"] / max(sp3["avoid"], 1e-12),
    }


def run_sweep(improved: bool, n: int = N_SWEEP) -> dict:
    rng = np.random.default_rng(SWEEP_SEED)
    base = improved_params() if improved else baseline_params()
    n_min = n_ratio = n_full = 0
    for _ in range(n):
        draw = _sample(rng)
        params = base.copy(**draw)
        row = _measure(params, SWEEP_DT)
        if passes_minimal(row):
            n_min += 1
        if passes_minimal(row) and passes_ratios(row):
            n_ratio += 1
        if improved:
            if passes_improved(row):
                n_full += 1
        elif passes_minimal(row) and passes_ratios(row):
            n_full += 1
    return {
        "improved": improved,
        "n": n,
        "seed": SWEEP_SEED,
        "dt": SWEEP_DT,
        "ranges": RANGES,
        "minimal_frac": n_min / n,
        "minimal_and_ratios_frac": n_ratio / n,
        "full_frac": n_full / n,
        "n_minimal": n_min,
        "n_minimal_and_ratios": n_ratio,
        "n_full": n_full,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = run_sweep(False)
    improved = run_sweep(True)
    payload = {"baseline": baseline, "improved": improved}
    (OUT / "sweep.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

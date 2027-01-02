"""Heat maps for the 2026-12-26 k_M, k_x, k_L grid."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def _slice(rows, k_m):
    chosen = [r for r in rows if abs(r["k_M"] - k_m) < 1e-12]
    xs = sorted({r["k_x"] for r in chosen})
    ls = sorted({r["k_L"] for r in chosen})
    return chosen, xs, ls


def _matrix(chosen, xs, ls, key):
    grid = np.full((len(ls), len(xs)), np.nan)
    for r in chosen:
        i = ls.index(r["k_L"])
        j = xs.index(r["k_x"])
        grid[i, j] = float(r[key])
    return grid


def _heat(grid, xs, ls, title, path, vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    image = ax.imshow(grid, origin="lower", aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([f"{x:.3g}" for x in xs], rotation=45, ha="right")
    ax.set_yticks(range(len(ls)))
    ax.set_yticklabels([f"{y:.3g}" for y in ls])
    ax.set_xlabel("k_x")
    ax.set_ylabel("k_L")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    payload = json.loads((OUT / "sweep1226.json").read_text())
    rows = payload["rows"]
    k_m_vals = payload["summary"]["grid"]["k_M"]
    # Representative k_M is the middle owner value 0.004; use nearest grid node.
    k_m = min(k_m_vals, key=lambda v: abs(v - 0.004))
    chosen, xs, ls = _slice(rows, k_m)
    _heat(_matrix(chosen, xs, ls, "pass_all"), xs, ls, f"pass all, k_M={k_m:.4g}", OUT / "sweep1226_pass.png", 0, 1)
    _heat(_matrix(chosen, xs, ls, "spaced_avoid_24"), xs, ls, f"spaced avoidance 24 h, k_M={k_m:.4g}", OUT / "sweep1226_spaced.png")
    _heat(_matrix(chosen, xs, ls, "A_erased_frac"), xs, ls, f"ARM erased fraction, k_M={k_m:.4g}", OUT / "sweep1226_erase.png", 0, 1)
    _heat(_matrix(chosen, xs, ls, "cxm_ratio_3_raw"), xs, ls, f"3 h CXM ratio, unclipped, k_M={k_m:.4g}", OUT / "sweep1226_cxm3_raw.png")
    _heat(_matrix(chosen, xs, ls, "spaced_total_3"), xs, ls, f"3 h spaced component sum, k_M={k_m:.4g}", OUT / "sweep1226_sum3.png")
    _heat(
        _matrix(chosen, xs, ls, "pass_all_relaxed_spaced"),
        xs,
        ls,
        f"pass if spaced floor 0.50, k_M={k_m:.4g}",
        OUT / "sweep1226_pass_relaxed.png",
        0,
        1,
    )


if __name__ == "__main__":
    main()

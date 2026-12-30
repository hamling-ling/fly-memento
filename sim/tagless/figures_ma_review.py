"""Figures for the M and A review."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def main():
    payload = json.loads((OUT / "ma_review_sweep.json").read_text())
    rows = payload["rows"]
    joint = [
        r for r in rows
        if r["knockdown"] and r["spaced_total_3"] < 1.0 and r["unpinned_7d"]
        and 0.40 <= r["massed_spaced_24"] <= 0.60
        and 0.40 <= r["cxm_spaced_24"] <= 0.60
        and r["b_switch"] and r["gate_checks"]
    ]
    chosen = sorted(joint, key=lambda r: abs(r["ratio_7d_over_immediate"] - 0.5))[0] if joint else payload["chosen"]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter([r["M_3"] for r in rows], [r["A_3"] for r in rows], c=[r["spaced_total_3"] for r in rows], s=12, cmap="viridis")
    ax.set_xlabel("spaced M at 3 h")
    ax.set_ylabel("spaced A at 3 h")
    fig.tight_layout()
    fig.savefig(OUT / "ma_review_components.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter([r["ratio_7d_over_immediate"] for r in rows], [r["spaced_avoid_24"] for r in rows], s=10, alpha=0.4)
    ax.axvspan(0.4, 0.6, color="0.9")
    ax.axhline(0.8, color="0.3", lw=0.8)
    ax.scatter([chosen["ratio_7d_over_immediate"]], [chosen["spaced_avoid_24"]], s=36, color="0.1")
    ax.set_xlabel("7 d spaced / immediate")
    ax.set_ylabel("spaced avoidance at 24 h")
    fig.tight_layout()
    fig.savefig(OUT / "ma_review_window.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter([r["massed_avoid_24"] for r in rows], [r["spaced_avoid_24"] for r in rows], s=10, alpha=0.4)
    ax.plot([0, 0.85], [0, 0.85], color="0.4", lw=0.8)
    ax.set_xlabel("massed avoidance at 24 h")
    ax.set_ylabel("spaced avoidance at 24 h")
    fig.tight_layout()
    fig.savefig(OUT / "ma_review_separation.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter([r["spaced_total_3"] for r in rows], [r["massed_spaced_24"] for r in rows], s=10, alpha=0.4)
    ax.axvline(1.0, color="0.3", lw=0.8)
    ax.axhspan(0.4, 0.6, color="0.9")
    ax.set_xlabel("spaced 3 h component sum")
    ax.set_ylabel("massed / spaced at 24 h")
    fig.tight_layout()
    fig.savefig(OUT / "ma_review_tradeoff.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

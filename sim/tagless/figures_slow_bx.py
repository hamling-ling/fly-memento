"""Figures for the slow-B variant."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def main():
    payload = json.loads((OUT / "slow_bx_sweep.json").read_text())
    detail = json.loads((OUT / "slow_bx_detail.json").read_text())["detail"]
    rows = payload["rows"]

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.0), sharex=True)
    for ax, (key, title) in zip(axes, (("once", "1x"), ("spaced5", "5x spaced"), ("massed10", "10x massed"))):
        tr = detail["traces"][key]
        days = [t / (24 * 60) for t in tr["t"]]
        ax.plot(days, tr["B"], label="B")
        ax.plot(days, tr["E"], label="E")
        ax.plot(days, tr["Crtc"], label="CRTC drive")
        ax.set_ylabel(title)
        ax.legend(frameon=False, fontsize=8)
    axes[-1].set_xlabel("days from training start")
    fig.tight_layout()
    fig.savefig(OUT / "slow_bx_traces.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter([r["ratio_7d_over_immediate"] for r in rows], [r["spaced_avoid_24"] for r in rows], s=10, alpha=0.4)
    ax.axvspan(0.4, 0.6, color="0.9")
    ax.axhline(0.8, color="0.3", lw=0.8)
    ax.set_xlabel("7 d spaced / immediate")
    ax.set_ylabel("spaced avoidance at 24 h")
    fig.tight_layout()
    fig.savefig(OUT / "slow_bx_window.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter([r["massed_avoid_24"] for r in rows], [r["spaced_avoid_24"] for r in rows], s=10, alpha=0.4)
    ax.plot([0, 0.85], [0, 0.85], color="0.4", lw=0.8)
    ax.set_xlabel("massed avoidance at 24 h")
    ax.set_ylabel("spaced avoidance at 24 h")
    fig.tight_layout()
    fig.savefig(OUT / "slow_bx_separation.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

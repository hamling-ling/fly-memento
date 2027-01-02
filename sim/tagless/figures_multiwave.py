"""Figures for the multiwave CREB gate."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def main():
    payload = json.loads((OUT / "multiwave_sweep.json").read_text())
    detail = json.loads((OUT / "multiwave_detail.json").read_text())["detail"]
    rows = payload["rows"]
    chosen = payload["chosen"]

    fig, axes = plt.subplots(3, 2, figsize=(8.4, 7.2), sharex=False)
    for row, (key, title) in enumerate((
        ("once", "1x"),
        ("spaced5", "5x spaced"),
        ("massed10", "10x massed"),
    )):
        tr = detail["traces"][key]
        axes[row, 0].plot(tr["t"], tr["X"])
        axes[row, 0].set_ylabel("X")
        axes[row, 0].set_title(title)
        axes[row, 1].plot(tr["t"], tr["G"], label="G")
        axes[row, 1].plot(tr["t"], tr["gate"], label="gate")
        axes[row, 1].set_ylabel("G and gate")
        axes[row, 1].legend(frameon=False, fontsize=8)
    axes[2, 0].set_xlabel("min from training start")
    axes[2, 1].set_xlabel("min from training start")
    fig.tight_layout()
    fig.savefig(OUT / "multiwave_traces.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = ["1x", "3x", "5x", "10x", "10x massed"]
    vals = [chosen["max_gate_1"], chosen["max_gate_3"], chosen["max_gate_5"], chosen["max_gate_10"], chosen["max_gate_10m"]]
    ax.bar(labels, vals)
    ax.axhline(0.1, color="0.3", lw=0.8)
    ax.axhline(0.5, color="0.3", lw=0.8)
    ax.set_ylabel("max gate over 24 h")
    fig.tight_layout()
    fig.savefig(OUT / "multiwave_gates.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter(
        [r["ratio_7d_over_immediate"] for r in rows],
        [r["spaced_total_3"] for r in rows],
        s=8, alpha=0.3,
    )
    ax.axvspan(0.4, 0.6, color="0.9")
    ax.axhline(1.0, color="0.3", lw=0.8)
    ax.set_xlabel("7 d spaced / immediate")
    ax.set_ylabel("spaced 3 h sum")
    fig.tight_layout()
    fig.savefig(OUT / "multiwave_window.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter(
        [r["massed_avoid_24"] for r in rows],
        [r["spaced_avoid_24"] for r in rows],
        s=8, alpha=0.3,
    )
    ax.plot([0, 0.85], [0, 0.85], color="0.4", lw=0.8)
    ax.set_xlabel("massed avoidance at 24 h")
    ax.set_ylabel("spaced avoidance at 24 h")
    fig.tight_layout()
    fig.savefig(OUT / "multiwave_separation.png", dpi=140)
    plt.close(fig)

    hours = [1, 3, 6, 24, 72, 168]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ret = detail["retention"]
    ax.plot(hours, [ret[str(h)]["spaced"] for h in hours], marker="o", label="spaced")
    ax.plot(hours, [ret[str(h)]["massed"] for h in hours], marker="o", label="massed")
    ax.plot(hours, [ret[str(h)]["cxm"] for h in hours], marker="o", label="spaced + CXM")
    ax.set_xscale("log")
    ax.set_xlabel("hours after training")
    ax.set_ylabel("avoidance")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "multiwave_retention.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

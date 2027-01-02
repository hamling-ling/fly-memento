"""Figures for the MAPK-driven CREB gate."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def main():
    payload = json.loads((OUT / "mapk_creb_sweep.json").read_text())
    detail = json.loads((OUT / "mapk_creb_detail.json").read_text())["detail"]
    rows = payload["rows"]

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True)
    for name, style in (("spaced", "-"), ("massed", "--")):
        tr = detail["traces"][name]
        axes[0].plot(tr["t"], tr["X"], style, label=name)
        axes[1].plot(tr["t"], tr["G"], style, label=name + " G")
        axes[1].plot(tr["t"], tr["gate"], style, alpha=0.7, label=name + " gate")
    axes[0].set_ylabel("X")
    axes[1].set_ylabel("G and gate")
    axes[1].set_xlabel("min from training start")
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "mapk_creb_g_traces.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter(
        [r["ratio_7d_over_immediate"] for r in rows],
        [r["spaced_total_3"] for r in rows],
        s=8, alpha=0.35,
    )
    ax.axvspan(0.4, 0.6, color="0.9")
    ax.axhline(1.0, color="0.3", lw=0.8)
    ax.set_xlabel("7 d spaced / immediate")
    ax.set_ylabel("spaced 3 h sum")
    fig.tight_layout()
    fig.savefig(OUT / "mapk_creb_window.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter(
        [r["massed_avoid_24"] for r in rows],
        [r["spaced_avoid_24"] for r in rows],
        c=[r["massed_spaced_24"] for r in rows],
        s=10, alpha=0.5, cmap="viridis",
    )
    lim = max(max(r["spaced_avoid_24"] for r in rows), max(r["massed_avoid_24"] for r in rows), 0.1)
    ax.plot([0, lim], [0, lim], color="0.4", lw=0.8)
    ax.set_xlabel("massed avoidance at 24 h")
    ax.set_ylabel("spaced avoidance at 24 h")
    fig.tight_layout()
    fig.savefig(OUT / "mapk_creb_separation.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter([r["gate_5"] for r in rows], [r["gate_10m"] for r in rows], s=8, alpha=0.35)
    ax.axvline(0.5, color="0.3", lw=0.8)
    ax.axhline(0.5, color="0.3", lw=0.8)
    ax.set_xlabel("gate after 5x spaced")
    ax.set_ylabel("gate after 10x massed")
    fig.tight_layout()
    fig.savefig(OUT / "mapk_creb_trials.png", dpi=140)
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
    fig.savefig(OUT / "mapk_creb_retention.png", dpi=140)
    plt.close(fig)

    yin = detail["yin"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    axes[0].plot([item["rest"] for item in yin["rest"]], [item["E"] for item in yin["rest"]], marker="o")
    axes[0].set_xlabel("rest interval (min)")
    axes[0].set_ylabel("E at 7 d")
    axes[1].plot([item["sessions"] for item in yin["sessions"]], [item["gate_end"] for item in yin["sessions"]], marker="o")
    axes[1].axhline(0.5, color="0.3", lw=0.8)
    axes[1].set_xlabel("spaced sessions")
    axes[1].set_ylabel("gate at end of training")
    fig.tight_layout()
    fig.savefig(OUT / "mapk_creb_yin.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

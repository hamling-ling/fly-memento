"""Figures for the 3 h follow-up."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def main():
    payload = json.loads((OUT / "3h_sweep.json").read_text())
    rows = payload["rows"]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    labels = ["pass 0.56", "3 h fixed", "both"]
    ax.bar(labels, [sum(r["pass_all"] for r in rows), sum(r["fixes_3h"] for r in rows), sum(r["pass_and_fixes"] for r in rows)])
    ax.set_ylabel("points")
    fig.tight_layout()
    fig.savefig(OUT / "3h_counts.png", dpi=140)
    plt.close(fig)

    gs = sorted({r["g_mapk"] for r in rows})
    taus = sorted({r["tau_W"] for r in rows})
    grid = np.zeros((len(taus), len(gs)))
    for r in rows:
        if r["pass_all"]:
            grid[taus.index(r["tau_W"]), gs.index(r["g_mapk"])] += 1
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(gs)))
    ax.set_xticklabels([f"{v:g}" for v in gs])
    ax.set_yticks(range(len(taus)))
    ax.set_yticklabels([f"{v:g}" for v in taus])
    ax.set_xlabel("g_MAPK")
    ax.set_ylabel("tau_W (min)")
    fig.colorbar(im, ax=ax, label="points passing floor 0.56")
    fig.tight_layout()
    fig.savefig(OUT / "3h_pass.png", dpi=140)
    plt.close(fig)

    detail = payload.get("detail")
    if detail:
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
        fig.savefig(OUT / "3h_retention.png", dpi=140)
        plt.close(fig)

        yin = detail["yin"]
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
        axes[0].plot([item["rest"] for item in yin["rest"]], [item["L"] for item in yin["rest"]], marker="o")
        axes[0].set_xlabel("rest interval (min)")
        axes[0].set_ylabel("L at 7 d")
        axes[1].plot([item["sessions"] for item in yin["sessions"]], [item["L"] for item in yin["sessions"]], marker="o")
        axes[1].set_xlabel("sessions")
        axes[1].set_ylabel("L at 7 d")
        fig.tight_layout()
        fig.savefig(OUT / "3h_yin.png", dpi=140)
        plt.close(fig)

    weak = payload["weak"]["stimulus_central"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = [f"{r['n_trials']}x cs={r['cs']:g}" for r in weak]
    ax.plot(labels, [r["spaced_total_3"] for r in weak], marker="o", label="spaced 3 h sum")
    ax.plot(labels, [r["cxm_ratio_3_unclipped"] for r in weak], marker="o", label="unclipped CXM ratio")
    ax.axhline(1.0, color="0.4", lw=0.8)
    ax.tick_params(axis="x", rotation=30)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "3h_weak.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

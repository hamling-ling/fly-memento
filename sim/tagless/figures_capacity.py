"""Figures for the independent A/L capacity sweep."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def plot_pass(payload):
    rows = payload["rows"]
    a_vals = sorted({round(r["A_max"], 6) for r in rows})
    l_vals = sorted({round(r["L_max"], 6) for r in rows})
    grid = np.zeros((len(l_vals), len(a_vals)))
    for r in rows:
        if r["pass_all_050"]:
            i = l_vals.index(round(r["L_max"], 6))
            j = a_vals.index(round(r["A_max"], 6))
            grid[i, j] += 1
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(a_vals)))
    ax.set_xticklabels([f"{v:.2f}" for v in a_vals])
    ax.set_yticks(range(len(l_vals)))
    ax.set_yticklabels([f"{v:.2f}" for v in l_vals])
    ax.set_xlabel("A_max")
    ax.set_ylabel("L_max")
    fig.colorbar(im, ax=ax, label="points passing floor 0.50")
    fig.tight_layout()
    fig.savefig(OUT / "capacity_pass.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    labels = ["0.56", "0.50", "0.30"]
    counts = [
        sum(r["pass_all"] for r in rows),
        sum(r["pass_all_050"] for r in rows),
        sum(r["pass_all_030"] for r in rows),
    ]
    ax.bar(labels, counts)
    ax.set_xlabel("spaced-avoidance floor")
    ax.set_ylabel("passing points")
    fig.tight_layout()
    fig.savefig(OUT / "capacity_counts.png", dpi=140)
    plt.close(fig)


def plot_retention(payload):
    detail = payload.get("detail")
    if not detail:
        return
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
    fig.savefig(OUT / "capacity_retention.png", dpi=140)
    plt.close(fig)


def plot_yin(payload):
    detail = payload.get("detail")
    if not detail:
        return
    yin = detail["yin"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    axes[0].plot([item["rest"] for item in yin["rest"]], [item["L"] for item in yin["rest"]], marker="o")
    axes[0].set_xlabel("rest interval (min)")
    axes[0].set_ylabel("L at 7 d")
    axes[1].plot([item["sessions"] for item in yin["sessions"]], [item["L"] for item in yin["sessions"]], marker="o")
    axes[1].set_xlabel("sessions")
    axes[1].set_ylabel("L at 7 d")
    fig.tight_layout()
    fig.savefig(OUT / "capacity_yin.png", dpi=140)
    plt.close(fig)


def main():
    payload = json.loads((OUT / "capacity_sweep.json").read_text())
    plot_pass(payload)
    plot_retention(payload)
    plot_yin(payload)


if __name__ == "__main__":
    main()

"""Figures for the widened capacity sweep."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def _heat(rows, xkey, ykey, path, xlabel, ylabel):
    xs = sorted({round(r[xkey], 6) for r in rows})
    ys = sorted({round(r[ykey], 6) for r in rows})
    grid = np.zeros((len(ys), len(xs)))
    for r in rows:
        if r["pass_all"]:
            grid[ys.index(round(r[ykey], 6)), xs.index(round(r[xkey], 6))] += 1
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([f"{v:g}" for v in xs], rotation=45, ha="right")
    ax.set_yticks(range(len(ys)))
    ax.set_yticklabels([f"{v:g}" for v in ys])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=ax, label="points passing floor 0.56")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_maps(payload):
    rows = payload["rows"]
    _heat(rows, "A_max", "L_max", OUT / "capacity_wide_A_L.png", "A_max", "L_max")
    _heat(rows, "rate_A", "rate_L", OUT / "capacity_wide_rates.png", "rate_A", "rate_L")
    _heat(rows, "k_x", "L_max", OUT / "capacity_wide_kx_L.png", "k_x", "L_max")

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
    fig.savefig(OUT / "capacity_wide_counts.png", dpi=140)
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
    fig.savefig(OUT / "capacity_wide_retention.png", dpi=140)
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
    fig.savefig(OUT / "capacity_wide_yin.png", dpi=140)
    plt.close(fig)


def main():
    payload = json.loads((OUT / "capacity_wide_sweep.json").read_text())
    plot_maps(payload)
    plot_retention(payload)
    plot_yin(payload)


if __name__ == "__main__":
    main()

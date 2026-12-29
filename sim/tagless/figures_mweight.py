"""Figures for the M-weight sweep."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def plot_counts(payload):
    rows = payload["rows"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    labels = ["previous 0.56", "3 h set", "both 0.56", "both 0.50", "both 0.30"]
    counts = [
        sum(r["pass_all"] for r in rows),
        sum(r["pass_3h"] for r in rows),
        sum(r["pass_full"] for r in rows),
        sum(r["pass_full_050"] for r in rows),
        sum(r["pass_full_030"] for r in rows),
    ]
    ax.bar(labels, counts)
    ax.set_ylabel("points")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(OUT / "mweight_counts.png", dpi=140)
    plt.close(fig)


def plot_map(payload):
    rows = payload["rows"]
    ks = sorted({round(r["k_M"], 8) for r in rows})
    taus = sorted({r["tau_M"] for r in rows})
    grid = np.zeros((len(taus), len(ks)))
    for r in rows:
        if r["pass_3h"]:
            grid[taus.index(r["tau_M"]), ks.index(round(r["k_M"], 8))] += 1
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=max(1.0, float(grid.max())))
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"{v:g}" for v in ks], rotation=45, ha="right")
    ax.set_yticks(range(len(taus)))
    ax.set_yticklabels([f"{v:g}" for v in taus])
    ax.set_xlabel("k_M")
    ax.set_ylabel("tau_M (min)")
    fig.colorbar(im, ax=ax, label="points passing the 3 h set")
    fig.tight_layout()
    fig.savefig(OUT / "mweight_pass.png", dpi=140)
    plt.close(fig)


def plot_ceiling(payload):
    rows = payload["rows"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.scatter([r["spaced_AL_3"] for r in rows], [r["spaced_M_3"] for r in rows], s=8, alpha=0.35)
    ax.axvline(1.0, color="0.3", lw=0.8)
    ax.set_xlabel("A+L at 3 h, spaced")
    ax.set_ylabel("M at 3 h, spaced")
    fig.tight_layout()
    fig.savefig(OUT / "mweight_ceiling.png", dpi=140)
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
    fig.savefig(OUT / "mweight_retention.png", dpi=140)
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
    fig.savefig(OUT / "mweight_yin.png", dpi=140)
    plt.close(fig)


def main():
    payload = json.loads((OUT / "mweight_sweep.json").read_text())
    plot_counts(payload)
    plot_map(payload)
    plot_ceiling(payload)
    plot_retention(payload)
    plot_yin(payload)


if __name__ == "__main__":
    main()

"""Figures for the smooth-readout sweep."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from brain.tagless.ode import depression_fraction

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def plot_forms():
    xs = np.linspace(0.0, 4.0, 200)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(xs, [0.8 * depression_fraction(x, "clip") for x in xs], label="min(1, x)")
    for K, style in ((0.5, "-"), (1.0, "--"), (2.0, ":")):
        ax.plot(xs, [0.8 * depression_fraction(x, "hill", K) for x in xs], style, label=f"hill K={K:g}")
    ax.plot(xs, [0.8 * depression_fraction(x, "exp", 1.0) for x in xs], label="exp K=1")
    ax.axhline(0.8, color="0.5", lw=0.8)
    ax.set_xlabel("S+M+A+L")
    ax.set_ylabel("avoidance")
    ax.set_ylim(0.0, 0.85)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "readout_forms.png", dpi=140)
    plt.close(fig)


def plot_pass(payload):
    rows = payload["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for ax, form in zip(axes, ("hill", "exp")):
        sub = [r for r in rows if r["form"] == form]
        # Collapse K by showing the best pass flag at each s, k_x.
        ss = sorted({r["s"] for r in sub})
        xs = sorted({r["k_x"] for r in sub})
        grid = np.zeros((len(ss), len(xs)))
        for r in sub:
            if r["pass_all"]:
                grid[ss.index(r["s"]), xs.index(r["k_x"])] = 1.0
        ax.imshow(grid, origin="lower", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([f"{x:.3g}" for x in xs], rotation=45, ha="right")
        ax.set_yticks(range(len(ss)))
        ax.set_yticklabels([f"{y:.3g}" for y in ss])
        ax.set_xlabel("k_x")
        ax.set_title(form)
    axes[0].set_ylabel("scale s")
    fig.tight_layout()
    fig.savefig(OUT / "readout_pass.png", dpi=140)
    plt.close(fig)


def _nearest(rows, form):
    sub = [r for r in rows if r["form"] == form]
    ratios = [
        r for r in sub
        if 0.4 <= r["massed_spaced_24"] <= 0.6 and 0.4 <= r["cxm_spaced_24"] <= 0.6
    ]
    return max(ratios, key=lambda r: r["spaced_avoid_24"])


def plot_retention(payload):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    hours = [1, 3, 6, 24, 72, 168]
    for form in ("hill", "exp"):
        row = _nearest(payload["rows"], form)
        ax.plot(hours, row["retention"], marker="o", label=f"{form} spaced, ratio window")
    ax.set_xscale("log")
    ax.set_xlabel("hours after training")
    ax.set_ylabel("avoidance")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "readout_retention.png", dpi=140)
    plt.close(fig)


def main():
    payload = json.loads((OUT / "readout_sweep.json").read_text())
    plot_forms()
    plot_pass(payload)
    plot_retention(payload)


if __name__ == "__main__":
    main()

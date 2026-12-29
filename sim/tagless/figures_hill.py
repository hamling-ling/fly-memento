"""Figures for the Hill-coefficient readout sweep."""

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
    xs = np.linspace(0.0, 3.0, 240)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for n in (1.0, 2.0, 4.0, 6.0):
        ax.plot(xs, [0.8 * depression_fraction(x, "hilln", 1.0, n) for x in xs], label=f"n={n:g}, K=1")
    ax.axhline(0.8, color="0.5", lw=0.8)
    ax.set_xlabel("S+M+A+L")
    ax.set_ylabel("avoidance")
    ax.set_ylim(0.0, 0.85)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "hill_forms.png", dpi=140)
    plt.close(fig)


def plot_pass(payload):
    rows = payload["rows"]
    ns = sorted({r["n"] for r in rows})
    labels = [str(n) for n in ns]
    x = np.arange(len(ns))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(x - 0.25, [sum(1 for r in rows if r["n"] == n and r["pass_all"]) for n in ns], width=0.25, label="floor 0.56")
    ax.bar(x, [sum(1 for r in rows if r["n"] == n and r["pass_all_050"]) for n in ns], width=0.25, label="floor 0.50")
    ax.bar(x + 0.25, [sum(1 for r in rows if r["n"] == n and r["pass_all_030"]) for n in ns], width=0.25, label="floor 0.30")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Hill coefficient n")
    ax.set_ylabel("passing points")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "hill_pass.png", dpi=140)
    plt.close(fig)


def plot_retention(payload):
    detail = payload.get("detail")
    if not detail:
        # No full pass. Plot the single point that passes only after the
        # spaced floor is relaxed to 0.50, if that point was stored.
        detail = payload.get("relaxed_detail")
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
    fig.savefig(OUT / "hill_retention.png", dpi=140)
    plt.close(fig)


def main():
    payload = json.loads((OUT / "hill_sweep.json").read_text())
    plot_forms()
    plot_pass(payload)
    plot_retention(payload)


if __name__ == "__main__":
    main()

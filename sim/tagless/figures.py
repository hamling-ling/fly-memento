"""Figures for the tagless model."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def _load(name):
    return json.loads((OUT / name).read_text())


def plot_retention(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for ax, key, title in (
        (axes[0], "baseline_retention", "Baseline"),
        (axes[1], "improved_retention", "Improved"),
    ):
        rows = metrics[key]
        hours = [r["hours"] for r in rows]
        ax.plot(hours, [r["spaced"] for r in rows], marker="o", label="spaced")
        ax.plot(hours, [r["massed"] for r in rows], marker="o", label="massed")
        ax.plot(hours, [r["cxm"] for r in rows], marker="o", label="spaced + CXM")
        ax.set_xscale("log")
        ax.set_xlabel("hours after training")
        ax.set_title(title)
        ax.set_ylim(0.0, 0.85)
    axes[0].set_ylabel("avoidance")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "retention.png", dpi=140)
    plt.close(fig)


def plot_yin(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for key, style in (("yin_baseline", "-"), ("yin_improved", "--")):
        rest = metrics[key]["rest"]
        sess = metrics[key]["sessions"]
        label = "baseline" if "baseline" in key else "improved"
        axes[0].plot([r["rest"] for r in rest], [r["avoid"] for r in rest], style, marker="o", label=label)
        axes[1].plot([r["sessions"] for r in sess], [r["avoid"] for r in sess], style, marker="o", label=label)
    axes[0].set_xlabel("rest between 10 sessions (min)")
    axes[0].set_ylabel("avoidance at 7 days")
    axes[0].set_title("Rest interval")
    axes[1].set_xlabel("sessions, rest 15 min")
    axes[1].set_title("Session number")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "yin_heldout.png", dpi=140)
    plt.close(fig)


def plot_candidates(metrics):
    cand = metrics["candidates"]
    names = list(cand)
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    ax.bar([i - 0.2 for i in x], [cand[n]["cxm_ratio_3"] for n in names], width=0.4, label="3 h CXM/control")
    ax.bar([i + 0.2 for i in x], [cand[n]["cxm_ratio_24"] for n in names], width=0.4, label="24 h CXM/control")
    ax.axhline(0.85, color="0.4", lw=0.8, ls=":")
    ax.axhline(0.40, color="0.6", lw=0.8, ls=":")
    ax.axhline(0.60, color="0.6", lw=0.8, ls=":")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("ratio")
    ax.set_ylim(0.0, 1.15)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "cxm_candidates.png", dpi=140)
    plt.close(fig)


def plot_robot(robot):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    labels = ["elig. 1 min", "elig. 20 min", "mapped 1 min"]
    base = robot["baseline"]
    spaced = [
        base["eligibility_1min"]["spaced_L"],
        base["eligibility_20min_pulses"]["spaced_L"],
        base["mapped_1min_cs"]["spaced_L"],
    ]
    massed = [
        base["eligibility_1min"]["massed_L"],
        base["eligibility_20min_pulses"]["massed_L"],
        base["mapped_1min_cs"]["massed_L"],
    ]
    x = range(len(labels))
    ax.bar([i - 0.18 for i in x], spaced, width=0.36, label="spaced")
    ax.bar([i + 0.18 for i in x], massed, width=0.36, label="massed")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("L at 24 h")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "robot_protocol.png", dpi=140)
    plt.close(fig)


def main():
    metrics = _load("metrics.json")
    plot_retention(metrics)
    plot_yin(metrics)
    plot_candidates(metrics)
    robot_path = OUT / "robot_protocol.json"
    if robot_path.exists():
        plot_robot(json.loads(robot_path.read_text()))


if __name__ == "__main__":
    main()

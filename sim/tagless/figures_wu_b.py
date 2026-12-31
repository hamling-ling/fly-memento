"""Figures for Wu E with B replenishment."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def main():
    payload = json.loads((OUT / "wu_b_sweep.json").read_text())
    detail = json.loads((OUT / "wu_b_detail.json").read_text())["detail"]
    rows = payload["rows"]
    course = detail["course"]

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(course["t_h"], course["E"], color="0.15", label="E")
    ax.plot(course["t_h"], course["Crtc"], color="0.45", label="CRTC drive")
    ax.axvspan(0, 12, color="#d9e8f5", alpha=0.55, label="MBON-α3 0–12 h")
    ax.axvspan(4, 16, color="#dce8d4", alpha=0.40, label="MBON-β′2mp 4–16 h")
    ax.axvline(3, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel("hours after training end")
    ax.set_ylabel("state")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "wu_b_timecourse.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axvspan(0.4, 0.6, color="0.9")
    ax.axhline(0.56, color="0.3", lw=0.8)
    ax.scatter([r["ratio_7d_over_immediate"] for r in rows], [r["spaced_avoid_24"] for r in rows], s=16, alpha=0.75)
    ax.set_xlabel("7 d spaced / immediate")
    ax.set_ylabel("spaced avoidance at 24 h")
    fig.tight_layout()
    fig.savefig(OUT / "wu_b_window.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axhline(0.80, color="0.3", lw=0.8)
    ax.axhline(0.90, color="0.5", lw=0.8, ls="--")
    ax.scatter([r["kd_b_4"] for r in rows], [r["kd_b_7"] for r in rows], s=16, alpha=0.75)
    ax.set_xlabel("B block days 1-4, 4 d avoidance ratio")
    ax.set_ylabel("B block days 4-7, 7 d avoidance ratio")
    fig.tight_layout()
    fig.savefig(OUT / "wu_b_knockdown.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

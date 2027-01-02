"""Figures for the Wu-window E variant."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def main():
    payload = json.loads((OUT / "wu_e_sweep.json").read_text())
    detail = json.loads((OUT / "wu_e_detail.json").read_text())["detail"]
    rows = payload["rows"]
    course = detail["course"]

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(course["t_h"], course["E"], color="0.15", label="E")
    ax.axvspan(0, 12, color="#d9e8f5", alpha=0.7, label="MBON-α3 0–12 h")
    ax.axvspan(2, 14, color="#f3e0c8", alpha=0.45, label="MBON-γ3 2–14 h")
    ax.axvspan(4, 16, color="#dce8d4", alpha=0.45, label="MBON-β′2mp 4–16 h")
    ax.axvline(3, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel("hours after training end")
    ax.set_ylabel("E")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "wu_e_timecourse.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axvspan(0.4, 0.6, color="0.9")
    ax.axhline(0.56, color="0.3", lw=0.8)
    ax.scatter([r["ratio_7d_over_immediate"] for r in rows], [r["spaced_avoid_24"] for r in rows], s=18, alpha=0.8)
    ax.set_xlim(0.35, 1.05)
    ax.set_ylim(0.35, 0.85)
    ax.set_xlabel("7 d spaced / immediate")
    ax.set_ylabel("spaced avoidance at 24 h")
    fig.tight_layout()
    fig.savefig(OUT / "wu_e_window.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter([r["E_3"] for r in rows], [r["E_24"] for r in rows], s=12, alpha=0.45)
    ax.axvline(0.05, color="0.3", lw=0.8)
    ax.set_xlabel("E at 3 h")
    ax.set_ylabel("E at 24 h")
    fig.tight_layout()
    fig.savefig(OUT / "wu_e_amount.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

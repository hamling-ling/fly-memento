"""Figures for the M/A swap sweep."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def main():
    payload = json.loads((OUT / "ma_swap_sweep.json").read_text())
    rows = payload["rows"]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axvline(1.0, color="0.3", lw=0.8)
    ax.axhline(0.43, color="0.4", lw=0.8, ls="--")
    ax.scatter([r["spaced_total_3"] for r in rows], [r["once_3_over_immediate"] for r in rows], s=18, alpha=0.75)
    ax.set_xlabel("spaced 3 h component sum")
    ax.set_ylabel("single-trial 3 h / immediate")
    fig.tight_layout()
    fig.savefig(OUT / "ma_swap_pareto_sum.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axvspan(0.4, 0.6, color="0.9")
    ax.axhline(0.43, color="0.4", lw=0.8, ls="--")
    ax.scatter([r["massed_spaced_24"] for r in rows], [r["once_3_over_immediate"] for r in rows], s=18, alpha=0.75)
    ax.set_xlabel("massed / spaced at 24 h")
    ax.set_ylabel("single-trial 3 h / immediate")
    fig.tight_layout()
    fig.savefig(OUT / "ma_swap_pareto_massed.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axvspan(0.4, 0.6, color="0.9")
    ax.scatter([r["ratio_24_over_immediate"] for r in rows], [r["ratio_7d_over_immediate"] for r in rows], s=18, alpha=0.75)
    ax.set_xlabel("24 h spaced / immediate")
    ax.set_ylabel("7 d spaced / immediate")
    fig.tight_layout()
    fig.savefig(OUT / "ma_swap_retention.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

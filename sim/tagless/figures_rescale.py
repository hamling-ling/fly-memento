"""Figures for the rescaled-criteria sweeps."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def main():
    payload = json.loads((OUT / "rescale_sweep.json").read_text())
    detail = json.loads((OUT / "rescale_detail.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    for ax, name in zip(axes, ("A", "B")):
        rows = payload[name]["rows"]
        ax.scatter([r["ratio_24_over_immediate"] for r in rows], [r["spaced_total_3"] for r in rows], s=6, alpha=0.25)
        ax.axvspan(0.4, 0.6, color="0.85")
        ax.axhline(1.0, color="0.3", lw=0.8)
        ax.set_xlabel("24 h spaced / immediate")
        ax.set_title(name)
    axes[0].set_ylabel("spaced 3 h sum")
    fig.tight_layout()
    fig.savefig(OUT / "rescale_window.png", dpi=140)
    plt.close(fig)

    for name in ("A", "B"):
        d = detail[name]["detail"]
        hours = [1, 3, 6, 24, 72, 168]
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ret = d["retention"]
        ax.plot(hours, [ret[str(h)]["spaced"] for h in hours], marker="o", label="spaced")
        ax.plot(hours, [ret[str(h)]["massed"] for h in hours], marker="o", label="massed")
        ax.plot(hours, [ret[str(h)]["cxm"] for h in hours], marker="o", label="spaced + CXM")
        ax.set_xscale("log")
        ax.set_xlabel("hours after training")
        ax.set_ylabel("avoidance")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"rescale_{name.lower()}_retention.png", dpi=140)
        plt.close(fig)

        yin = d["yin"]
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
        axes[0].plot([item["rest"] for item in yin["rest"]], [item["L"] for item in yin["rest"]], marker="o")
        axes[0].set_xlabel("rest interval (min)")
        axes[0].set_ylabel("L at 7 d")
        axes[1].plot([item["sessions"] for item in yin["sessions"]], [item["L"] for item in yin["sessions"]], marker="o")
        axes[1].set_xlabel("sessions")
        axes[1].set_ylabel("L at 7 d")
        fig.tight_layout()
        fig.savefig(OUT / f"rescale_{name.lower()}_yin.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    main()

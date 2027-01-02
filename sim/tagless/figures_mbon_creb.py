"""Figures for the MBON-E / CREB-gate sweep."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs" / "results" / "tagless"


def main():
    payload = json.loads((OUT / "mbon_creb_sweep.json").read_text())
    detail = json.loads((OUT / "mbon_creb_detail.json").read_text())
    rows = payload["rows"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for gate, label in ((True, "gate on"), (False, "gate off")):
        sub = [r for r in rows if r["gate_on"] == gate]
        ax.scatter([r["ratio_7d_over_immediate"] for r in sub], [r["spaced_total_3"] for r in sub], s=8, alpha=0.35, label=label)
    ax.axvspan(0.4, 0.6, color="0.9")
    ax.axhline(1.0, color="0.3", lw=0.8)
    ax.set_xlabel("7 d spaced / immediate")
    ax.set_ylabel("spaced 3 h sum")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "mbon_creb_window.png", dpi=140)
    plt.close(fig)

    for name in ("on", "off"):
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
        fig.savefig(OUT / f"mbon_creb_{name}_retention.png", dpi=140)
        plt.close(fig)

        yin = d["yin"]
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
        axes[0].plot([item["rest"] for item in yin["rest"]], [item["E"] for item in yin["rest"]], marker="o")
        axes[0].set_xlabel("rest interval (min)")
        axes[0].set_ylabel("E at 7 d")
        axes[1].plot([item["sessions"] for item in yin["sessions"]], [item["E"] for item in yin["sessions"]], marker="o")
        axes[1].set_xlabel("sessions")
        axes[1].set_ylabel("E at 7 d")
        fig.tight_layout()
        fig.savefig(OUT / f"mbon_creb_{name}_yin.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    main()

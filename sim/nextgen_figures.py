"""Figures for the membrane-tag model. Reads metrics.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

for _font in ("WenQuanYi Micro Hei", "Noto Sans CJK JP", "IPAexGothic"):
    if any(_font == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _font
        break

ROOT = Path(__file__).resolve().parents[1] / "docs" / "results" / "membrane_tag"


def main():
    metrics = json.loads((ROOT / "metrics.json").read_text())
    main_rows = metrics["main"]

    def mean_of(protocol, key):
        vals = [row[key] for row in main_rows if row["protocol"] == protocol]
        return float(np.mean(vals))

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    labels = ["青・罰直後", "青・24時間", "赤・罰直後"]
    spaced = [mean_of("spaced", "avoid_blue"), mean_of("spaced", "avoid_blue_late"), mean_of("spaced", "avoid_red")]
    massed = [mean_of("massed", "avoid_blue"), mean_of("massed", "avoid_blue_late"), mean_of("massed", "avoid_red")]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.18, spaced, 0.36, label="分散", color="#1f4e79")
    axes[0].bar(x + 0.18, massed, 0.36, label="集中", color="#c47b2b")
    axes[0].axhline(0.0, color="black", lw=0.6)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("回避指数")
    axes[0].set_title("罰による回避")
    axes[0].legend(frameon=False)

    reward = metrics["reward"]
    axes[1].bar(
        ["赤・報酬直後", "赤・24時間", "青・報酬直後"],
        [reward["approach_red"], reward["approach_red_late"], reward["approach_blue"]],
        color="#2e7d4f",
    )
    axes[1].axhline(0.0, color="black", lw=0.6)
    axes[1].set_ylabel("接近指数")
    axes[1].set_title("報酬による接近")
    fig.tight_layout()
    fig.savefig(ROOT / "approach_avoidance.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    names = ["実配線", "PN→KC\nシャッフル", "KC→APL\nシャッフル", "KC→MBON\nシャッフル", "APL停止"]
    keys = ["None", "pn_kc", "kc_apl", "kc_mbon"]
    avoid = [metrics["shuffle"][k]["avoid_blue"] for k in keys] + [metrics["apl_off"]["avoid_blue"]]
    ax.bar(names, avoid, color=["#1f4e79", "#7a8b99", "#7a8b99", "#7a8b99", "#a33b32"])
    ax.set_ylabel("青の回避指数（訓練直後）")
    ax.set_title("配線シャッフルと APL 停止")
    fig.tight_layout()
    fig.savefig(ROOT / "wiring_controls.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    seeds = sorted({row["seed"] for row in main_rows})
    x = np.arange(len(seeds))
    def pick(protocol, seed):
        for row in main_rows:
            if row["protocol"] == protocol and row["seed"] == seed:
                return row["LTM_late"]
        return 0.0
    ax.plot(x, [pick("spaced", s) for s in seeds], marker="o", label="分散", color="#1f4e79")
    ax.plot(x, [pick("massed", s) for s in seeds], marker="o", label="集中", color="#c47b2b")
    ax.axhline(0.25, color="gray", ls=":", lw=0.8)
    ax.set_xticks(x, [f"種{s}" for s in seeds])
    ax.set_ylabel("24時間の長期成分")
    ax.set_title("分散と集中の長期成分")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "spaced_massed_candidate.png", dpi=140)
    plt.close(fig)

    sweep = metrics.get("tau_sweep", {})
    if sweep:
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        taus = sorted(int(k) for k in sweep)
        ax.plot(taus, [sweep[str(t)]["spaced"] for t in taus], marker="o", label="分散", color="#1f4e79")
        ax.plot(taus, [sweep[str(t)]["massed"] for t in taus], marker="o", label="集中", color="#c47b2b")
        ax.set_xlabel("タグの時定数（分）")
        ax.set_ylabel("24時間の長期成分")
        ax.set_title("タグ時定数と分離")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(ROOT / "tau_tag_sweep.png", dpi=140)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for key, label, color in (
        ("curve_spaced", "分散", "#1f4e79"),
        ("curve_massed", "集中", "#c47b2b"),
        ("curve_cxm", "分散・合成阻害", "#6b4c7a"),
    ):
        rows = metrics[key]
        axes[0].plot([r["hour"] for r in rows], [r["LTM"] for r in rows], marker="o", label=label, color=color)
        axes[1].plot([r["hour"] for r in rows], [r["ARM"] for r in rows], marker="o", label=label + " ARM", color=color)
        axes[1].plot([r["hour"] for r in rows], [r["S"] for r in rows], marker="x", ls="--", label=label + " S", color=color)
    axes[0].axhline(0.25, color="gray", ls=":", lw=0.8)
    axes[0].set_xlabel("訓練後の時間")
    axes[0].set_ylabel("長期成分")
    axes[0].set_title("長期成分の保持")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_xlabel("訓練後の時間")
    axes[1].set_ylabel("成分")
    axes[1].set_title("短期成分と ARM")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "gene_expression_ltm.png", dpi=140)
    plt.close(fig)
    print("figures written", ROOT)


if __name__ == "__main__":
    main()

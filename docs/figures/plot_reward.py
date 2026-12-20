"""Plot the 20-seed single-reward retention curve.

Reads docs/figures/reward_stats.json written by sim/reward_stats.py.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

font_manager.fontManager.addfont("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")
plt.rcParams["font.family"] = "WenQuanYi Micro Hei"
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).parent
DATA = json.loads((HERE / "reward_stats.json").read_text())

# R_L decays with a 7-day time constant after the reward window.
TAU_RL_H = 7.0 * 24.0


def _series(key):
    minutes = np.array(DATA["curve_minutes"], dtype=float)
    block = DATA["curves"]
    mean = np.array([block[str(float(m))][key]["mean"] for m in minutes])
    sd = np.array([block[str(float(m))][key]["sd"] for m in minutes])
    return minutes / 60.0, mean, sd


def main():
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True)
    ax = axes[0]
    styles = (
        ("R_S", "#5dade2", r"$R_S$"),
        ("R_tag", "#7f8c8d", r"$R_{\mathrm{tag}}$"),
        ("R_L", "#1f4e79", r"$R_L$"),
    )
    for key, color, label in styles:
        hours, mean, sd = _series(key)
        ax.plot(hours, mean, color=color, label=label)
        ax.fill_between(hours, np.maximum(0.0, mean - sd), mean + sd, color=color, alpha=0.18, linewidth=0)
    rl24 = DATA["key_minutes"]["1440.0"]["R_L"]["mean"]
    t = np.linspace(24.0, 30.0 * 24.0, 400)
    ax.plot(t, rl24 * np.exp(-(t - 24.0) / TAU_RL_H), "--", color="#1f4e79", label=r"$R_L$ 純減衰")
    ax.set_ylabel("報酬の痕跡")
    ax.set_ylim(-0.02, 1.15)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("単試行の報酬記憶")

    ax = axes[1]
    for key, color, label in (
        ("beta", "#1f4e79", "報酬した色"),
        ("beta_other", "#b85c38", "もう一方の色"),
    ):
        hours, mean, sd = _series(key)
        ax.plot(hours, mean, color=color, label=label)
        ax.fill_between(hours, np.maximum(0.0, mean - sd), np.minimum(1.0, mean + sd), color=color, alpha=0.18, linewidth=0)
    ax.set_ylabel("接近出力 β")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="upper right", fontsize=8)

    # Hours, with a linear stretch through the 10 min reward window so time 0
    # and the writing of R_L stay visible on the way out to 30 days.
    ticks = [0.0, 10.0 / 60.0, 1.0, 6.0, 24.0, 72.0, 168.0, 720.0]
    labels = ["0", "10分", "1", "6", "24", "72", "168", "720"]
    for ax in axes:
        ax.set_xscale("symlog", linthresh=10.0 / 60.0)
        ax.set_xlim(0.0, 30.0 * 24.0)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
    axes[1].set_xlabel("報酬の瞬間からの時間（時間）")
    fig.tight_layout()
    fig.savefig(HERE / "reward-retention.png", dpi=150)
    plt.close(fig)
    print("wrote reward-retention.png")


if __name__ == "__main__":
    main()

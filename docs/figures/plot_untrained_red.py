"""Plot untrained-red avoidance after punishment training on blue.

Reads docs/figures/untrained_red_stats.json written by sim/untrained_red_stats.py.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import font_manager

font_manager.fontManager.addfont("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")
plt.rcParams["font.family"] = "WenQuanYi Micro Hei"
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).parent
DATA = json.loads((HERE / "untrained_red_stats.json").read_text())

COLORS = {"spaced": "#1f4e79", "massed": "#b85c38"}
LABELS = {"spaced": "分散", "massed": "集中"}
MARKERS = {"spaced": "o", "massed": "s"}
# Protocol offsets, plus a small spread within one shared-KC count, so
# seeds that land on the same alpha remain visible.
OFFSETS = {"spaced": -0.10, "massed": 0.10}


def _series(protocol, key):
    hours = np.array(DATA["curve_hours"], dtype=float)
    block = DATA["protocols"][protocol]["curves"]
    mean = np.array([block[str(float(h))][key]["mean"] for h in hours])
    sd = np.array([block[str(float(h))][key]["sd"] for h in hours])
    return hours / 24.0, mean, sd


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    ax = axes[0]
    for name in ("spaced", "massed"):
        shared = np.array(DATA["protocols"][name]["n_shared"], dtype=float)
        alpha = np.array(DATA["protocols"][name]["alpha_red_t0"], dtype=float)
        x = shared + OFFSETS[name]
        for count in np.unique(shared):
            idx = np.flatnonzero(shared == count)
            if idx.size > 1:
                x[idx] += np.linspace(-0.045, 0.045, idx.size)
        ax.scatter(
            x,
            alpha,
            marker=MARKERS[name],
            color=COLORS[name],
            s=28,
            label=LABELS[name],
            zorder=3,
        )
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(-0.02, 0.45)
    ax.set_xlabel("赤と青の両方に応答する KC の数")
    ax.set_ylabel("赤の回避出力 α")
    ax.legend(fontsize=8)
    ax.set_title("共有KC数の未訓練色への応答の影響")

    ax = axes[1]
    # Line colour follows the colour that was shown; line style separates
    # spaced and massed training. The standard-deviation band belongs to
    # the untrained colour.
    stimulus_colors = {"alpha_blue": "#1f5fbf", "alpha_red": "#d62728"}
    protocol_styles = {"spaced": "-", "massed": "--"}
    for name in ("spaced", "massed"):
        days, blue, _sd = _series(name, "alpha_blue")
        ax.plot(days, blue, color=stimulus_colors["alpha_blue"], lw=1.3, ls=protocol_styles[name], label=f"{LABELS[name]}・青")
        days, mean, sd = _series(name, "alpha_red")
        ax.plot(days, mean, color=stimulus_colors["alpha_red"], ls=protocol_styles[name], label=f"{LABELS[name]}・赤")
        ax.fill_between(days, np.maximum(0.0, mean - sd), mean + sd, color=stimulus_colors["alpha_red"], alpha=0.15, linewidth=0)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlim(0, 30)
    ax.set_xticks([0, 1, 2, 5, 10, 20, 30])
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("最終試行の終了からの時間（日）")
    ax.set_ylabel("回避出力 α")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("訓練色と未訓練色への応答の時間変化")

    fig.tight_layout()
    fig.savefig(HERE / "untrained-red-alpha.png", dpi=150)
    plt.close(fig)
    print("wrote untrained-red-alpha.png")


if __name__ == "__main__":
    main()

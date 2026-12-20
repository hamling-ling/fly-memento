"""Plot the multi-seed retention, ablation, and rest-interval results.

Reads docs/figures/retention_stats.json written by sim/retention_stats.py.
Style follows docs/figures/make_figures.py: Agg backend, tight layout, dpi 150.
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
DATA = json.loads((HERE / "retention_stats.json").read_text())

# Pure-decay constants from the model, in hours.
K_AD = 1.0 / 48.0
K_LD = 1.0 / 168.0
DELTA = 0.8


def _series(block, key):
    hours = np.array(DATA["curve_hours"], dtype=float)
    mean = np.array([block[str(h)][key]["mean"] for h in hours])
    sd = np.array([block[str(h)][key]["sd"] for h in hours])
    return hours, mean, sd


def plot_retention():
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True)
    colors = {"spaced": "#1f4e79", "massed": "#b85c38"}
    labels = {"spaced": "分散", "massed": "集中"}
    ax = axes[0]
    for name in ("spaced", "massed"):
        hours, mean, sd = _series(DATA["baseline_curves"][name], "alpha")
        days = hours / 24.0
        ax.plot(days, mean, color=colors[name], label=labels[name])
        ax.fill_between(days, mean - sd, mean + sd, color=colors[name], alpha=0.18, linewidth=0)
    # Pure decay is drawn from the measured 24 h means, after S has gone.
    # Readout: salience is 1 for this probe, and alpha stays at delta=0.8
    # while the punished-colour trace remains above 1.
    a24 = DATA["baseline_key_hours"]["massed"]["24.0"]["ARM"]["mean"]
    l24 = DATA["baseline_key_hours"]["spaced"]["24.0"]["LTM"]["mean"]
    t = np.linspace(24.0, 30.0 * 24.0, 400)
    days_decay = t / 24.0
    ax.plot(days_decay, np.minimum(DELTA, DELTA * a24 * np.exp(-(t - 24.0) / 48.0)), "--",
            color=colors["massed"], label="集中・純減衰")
    ax.plot(days_decay, np.minimum(DELTA, DELTA * l24 * np.exp(-(t - 24.0) / 168.0)), "--",
            color=colors["spaced"], label="分散・純減衰")
    ax.set_ylabel("回避出力 α")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("回避出力の保持")

    ax = axes[1]
    for name, key, style in (
        ("massed", "ARM", "-"),
        ("spaced", "LTM", "-"),
    ):
        hours, mean, sd = _series(DATA["baseline_curves"][name], key)
        days = hours / 24.0
        label = "集中 ARM" if name == "massed" else "分散 LTM"
        ax.plot(days, mean, style, color=colors[name], label=label)
        ax.fill_between(days, np.maximum(0, mean - sd), mean + sd, color=colors[name], alpha=0.18, linewidth=0)
    ax.plot(days_decay, a24 * np.exp(-(t - 24.0) / 48.0), "--", color=colors["massed"], label="ARM 純減衰")
    ax.plot(days_decay, l24 * np.exp(-(t - 24.0) / 168.0), "--", color=colors["spaced"], label="LTM 純減衰")
    ax.axhline(1.0, color="#888888", lw=0.8)
    # Same symlog as figure 2, with the axis in days so 30 days stays readable.
    # linthresh = 1 day keeps time 0 on the axis and leaves the first day linear.
    for ax in axes:
        ax.set_xscale("symlog", linthresh=1.0)
        ax.set_xlim(0, 30)
        ax.set_xticks([0, 1, 2, 5, 10, 20, 30])
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.set_xlabel("最終試行の終了からの時間（日）")
    ax.set_ylabel("痕跡")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "retention-alpha.png", dpi=150)
    plt.close(fig)


def plot_ablation():
    groups = ["baseline", "eps0", "phi0"]
    labels = ["基準", "ε = 0", "φ = 0"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=True)
    x = np.arange(len(groups))
    width = 0.36
    for ax, hour, title in ((axes[0], "24", "24 h"), (axes[1], "72", "72 h")):
        for offset, protocol, color in ((-width / 2, "spaced", "#1f4e79"), (width / 2, "massed", "#b85c38")):
            means = [DATA["ablation"][g][protocol][hour]["alpha"]["mean"] for g in groups]
            sds = [DATA["ablation"][g][protocol][hour]["alpha"]["sd"] for g in groups]
            label = "分散" if protocol == "spaced" else "集中"
            ax.bar(x + offset, means, width, yerr=sds, color=color, label=label, capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.set_ylim(0, 1.15)
    axes[0].set_ylabel("回避出力 α")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "ablation-alpha.png", dpi=150)
    plt.close(fig)


def plot_iti():
    rests = sorted(DATA["iti"], key=float)
    x = np.array([float(r) for r in rests])
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.2), sharex=True)
    for ax, key, ylabel in ((axes[0], "LTM", "LTM"), (axes[1], "alpha", "avoidance α")):
        for hour, color in (("24", "#1f4e79"), ("72", "#b85c38")):
            mean = np.array([DATA["iti"][r][hour][key]["mean"] for r in rests])
            sd = np.array([DATA["iti"][r][hour][key]["sd"] for r in rests])
            ax.errorbar(x, mean, yerr=sd, marker="o", color=color, label=f"{hour} 時間", capsize=3)
        ax.axvline(10.0, color="#444444", ls="--", lw=1)
        ax.set_ylabel("LTM" if key == "LTM" else "回避出力 α")
        ax.legend(fontsize=8)
    axes[1].set_xlabel("試行間の休息（分）")
    fig.tight_layout()
    fig.savefig(HERE / "iti-sweep.png", dpi=150)
    plt.close(fig)


def main():
    plot_retention()
    plot_ablation()
    plot_iti()
    print("wrote retention-alpha.png, ablation-alpha.png, iti-sweep.png")


if __name__ == "__main__":
    main()

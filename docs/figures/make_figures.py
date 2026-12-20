"""Reproduce docs/figures/traces.png and output-linear.png (MODEL.md fig. 2-3).

Spaced (15 min rest) vs massed (2 min rest), 5 trials of red 20 min
(punishment every PROTOCOL["punish_every"] after in_view) + blue 20 min,
compression 5, seed 1 -- the conditions MODEL.md states for the results
chapter and appendix A. Traces are brain.traces(None) means (all KCs);
avoidance is probed with brain.sense() on red, which does not advance time.

Time handling: brain.step() takes robot seconds; one biological minute is
1/compression robot seconds. Rests and retention go through brain.idle(),
which advances in blocks of 0.4 biological minutes and rounds the block
count -- idle(0.02) therefore advances nothing, so rests must be passed
as one idle(rest / compression) call, never stepped in 0.02 s pieces.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from brain.brain import make_brain
from brain.coding import pn_code
from brain.constants import PROTOCOL

plt.rcParams["font.family"] = "Noto Sans CJK JP"

RED = pn_code([0.5], [0.0])
BLUE = pn_code([0.5], [240.0])
DT = 0.02  # robot seconds per step (50 Hz)
COMPRESSION = 5.0
SEED = 1


def run(rest):
    """Train, then idle to 72 h from the start, recording traces.

    Returns (brain_at_training_end, times_h, traces, avoid_days, avoid).
    Avoidance is probed on a copy-free schedule: sense() does not advance
    time, so the same brain can be probed while it idles to 14 days.
    """
    brain = make_brain(SEED, compression=COMPRESSION)
    times, traces = [], []

    def record():
        tr = brain.traces(None)
        times.append(brain.bio_min / 60.0)
        traces.append((tr["S"], tr["ARM"], tr["LTM"]))

    def phase(pn, bio_minutes, punish=False):
        steps = int(round((bio_minutes / COMPRESSION) / DT))
        every = int(round((PROTOCOL["punish_every"] / COMPRESSION) / DT))
        start = int(round((PROTOCOL["in_view"] / COMPRESSION) / DT))
        for i in range(steps):
            if punish and i >= start and (i - start) % every == 0:
                brain.request_shock()
            brain.step(pn, pn, DT, in_train=True)
            record()

    record()
    for trial in range(5):
        brain.begin_cycle()
        phase(RED, PROTOCOL["red"], punish=True)
        phase(BLUE, PROTOCOL["blue"])
        brain.end_cycle()
        if trial < 4:
            # One call: idle() rounds to 0.4-bio-minute blocks.
            brain.idle(rest / COMPRESSION)
            record()

    end_bio = brain.bio_min
    end_traces = brain.traces(None)

    # Retention: traces to 72 h from the start, avoidance to 14 days
    # after training. Idle in growing chunks, recording as we pass.
    avoid_days, avoid = [], []

    def probe():
        avoid_left, avoid_right, _wl, _wr = brain.sense(RED, RED)
        avoid_days.append((brain.bio_min - end_bio) / (24 * 60.0))
        avoid.append(max(avoid_left, avoid_right))

    probe()
    targets_h = np.concatenate(
        [np.linspace(0, 72, 145), np.geomspace(72, 14 * 24, 80)[1:]]
    )
    for target_h in targets_h:
        target_bio = end_bio + target_h * 60.0
        if target_bio <= brain.bio_min:
            continue
        brain.idle((target_bio - brain.bio_min) / COMPRESSION)
        if brain.bio_min <= 72 * 60.0:
            record()
        probe()

    return end_traces, np.array(times), np.array(traces), np.array(avoid_days), np.array(avoid)


def input_strip(ax, rest, title):
    """Red/blue/rest blocks for the 5 trials, on a training-minutes axis."""
    t = 0.0
    for trial in range(5):
        ax.axvspan(t, t + PROTOCOL["red"], color="#d64541")
        for k in range(16):
            x = t + PROTOCOL["in_view"] + k * PROTOCOL["punish_every"]
            ax.plot([x, x], [0.72, 1.0], color="white", lw=0.8)
        ax.text(t + 20, 1.08, f"試行{trial + 1}", ha="center", fontsize=9)
        t += PROTOCOL["red"]
        ax.axvspan(t, t + PROTOCOL["blue"], color="#4a6fd4")
        t += PROTOCOL["blue"]
        if trial < 4:
            ax.axvspan(t, t + rest, color="#cccccc")
            if trial == 0:
                ax.text(t + rest / 2, -0.32, f"休息 {rest:.0f}分",
                        ha="center", fontsize=9)
            t += rest
    ax.set_xlim(0, 275)
    ax.set_ylim(0, 1.35)
    ax.set_yticks([])
    ax.set_title(title, pad=18)
    ax.set_xlabel("訓練の時間（分）")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def main():
    out = Path(__file__).parent
    data = {}
    for name, rest in [("spaced", PROTOCOL["rest_spaced"]),
                       ("massed", PROTOCOL["rest_massed"])]:
        data[name] = run(rest)
        end = data[name][0]
        print(name, "end", {k: round(end[k], 4)
                             for k in ("S", "ARM", "LTM", "phi")})

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7.2), sharey="row",
        gridspec_kw={"height_ratios": [1, 2.6], "hspace": 0.55, "wspace": 0.12},
    )
    fig.suptitle(
        "赤＝罰にする色（白い縦線＝罰16回）　青＝もう一方の色　灰＝休息"
        "　赤・青はどちらも20分×5回、違うのは休息だけ（ゲートは10分）",
        fontsize=11,
    )
    for col, (name, rest, title) in enumerate(
        [("spaced", PROTOCOL["rest_spaced"], "分散学習"),
         ("massed", PROTOCOL["rest_massed"], "集中学習")]
    ):
        _end, times, traces, _days, _avoid = data[name]
        input_strip(axes[0, col], rest, title)
        ax = axes[1, col]
        for j, label in enumerate(["S", "ARM", "LTM"]):
            ax.plot(times, traces[:, j], label=label)
        ax.set_xscale("symlog", linthresh=1.0)
        ax.set_xlim(0, 72)
        ax.set_xticks([0, 1, 10, 100])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("時間（時間）")
        ax.legend()
        if col == 0:
            ax.set_ylabel("痕跡の平均")
    fig.savefig(out / "traces.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, label in [("spaced", "分散学習"), ("massed", "集中学習")]:
        _end, _times, _traces, days, avoid = data[name]
        ax.plot(days, avoid, label=label)
    ax.set_xlabel("時間（日）")
    ax.set_ylabel("赤への回避信号")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "output-linear.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Reproduce docs/figures/traces.png and output-linear.png.

Spaced (15 min rest) vs massed (2 min rest), 5 trials of red 20 min
(punishment every PROTOCOL["punish_every"] after in_view) + blue 20 min,
compression 1, seed 0. Traces are brain.traces(None) means; avoidance is
probed by deep-copying the brain and stepping with red PN.
"""
import copy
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

RED = pn_code([0.5], [0.0])
BLUE = pn_code([0.5], [240.0])
DT = 0.02


def run(rest):
    brain = make_brain(0, compression=1.0)
    times, traces, inputs = [], [], []
    t = 0.0

    def record(kind):
        tr = brain.traces(None)
        times.append(t)
        traces.append((tr["S"], tr["ARM"], tr["LTM"]))
        inputs.append(kind)

    def phase(pn, minutes, kind, punish=False):
        nonlocal t
        steps = int(round(minutes / DT))
        every = int(round(PROTOCOL["punish_every"] / DT))
        start = int(round(PROTOCOL["in_view"] / DT))
        for i in range(steps):
            if punish and i >= start and (i - start) % every == 0:
                brain.request_shock()
            brain.step(pn, pn, DT, in_train=True)
            t += DT
            if i % 50 == 0:
                record(kind)

    for trial in range(5):
        brain.begin_cycle()
        phase(RED, PROTOCOL["red"], "red", punish=True)
        phase(BLUE, PROTOCOL["blue"], "blue")
        brain.end_cycle()
        # rest
        steps = int(round(rest / DT))
        for i in range(steps):
            brain.idle(DT)
            t += DT
            if i % 50 == 0:
                record("rest")
    return brain, np.array(times), np.array(traces), inputs


def main():
    out = Path(__file__).parent
    data = {}
    for name, rest in [("spaced", PROTOCOL["rest_spaced"]),
                       ("massed", PROTOCOL["rest_massed"])]:
        brain, times, traces, inputs = run(rest)
        data[name] = (brain, times, traces, inputs)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for ax, (name, (brain, times, traces, inputs)) in zip(axes, data.items()):
        for j, label in enumerate(["S", "ARM", "LTM"]):
            ax.plot(times, traces[:, j], label=label)
        ax.set_title(name)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "traces.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, (brain, *_rest) in data.items():
        days, avoid = [], []
        probe = copy.deepcopy(brain)
        for day in np.linspace(0, 14, 200):
            p = copy.deepcopy(probe)
            step = p.step(RED, RED, DT)
            days.append(day)
            avoid.append(max(step.avoid_left, step.avoid_right))
            probe.idle(14 * 24 * 60 / 200)
        ax.plot(days, avoid, label=name)
    ax.set_xlabel("days")
    ax.set_ylabel("avoidance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "output-linear.png", dpi=150)


if __name__ == "__main__":
    main()

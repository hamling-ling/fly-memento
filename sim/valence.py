"""PAM appetitive retention and MBON-valence arena paths.

    python -m sim.valence
    python -m sim.valence --out sim/out

PPL1 spaced training still writes LTM that is present at 24 h. PPL1 massed
training writes ARM and fatigue, and neither is a 24 h LTM. One PAM reward
writes R_S immediately and R_L inside a single 10 min window, with no
spacing gate and no fatigue. Arena paths use that valence: naive cruise is
straight, a rewarded colour is approached, a spaced-punished colour is
avoided, and the two together select the rewarded colour.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from brain.brain import make_brain
from brain.coding import pn_code
from brain.constants import CS_MINUS_HUE, CS_PLUS_HUE, DEFAULT_COMPRESSION, PROTOCOL
from sim.arena import LX, LY, START, Agent, World
from sim.experiment import PROTOCOLS

HORIZONS_MIN = (0.0, 10.0, 30.0, 60.0, 180.0, 720.0, 1440.0, 2880.0, 4320.0)
ARENA_BIO_MIN = 40.0


def _pace(brain) -> float:
    comp = float(brain.compression)
    return comp if comp > 0.0 else 1.0


def _hold(brain, hue, bio_min, punish):
    comp = _pace(brain)
    view = pn_code([0.5], [hue])
    dt = 0.02
    steps = int(round((bio_min / comp) / dt))
    interval = PROTOCOL["punish_every"] / comp
    first = PROTOCOL["in_view"] / comp
    next_at = first
    for i in range(steps):
        if punish and i * dt + 1e-8 >= next_at:
            brain.request_shock()
            next_at += interval
        brain.step(view, view, dt, in_train=True)


def train_spaced(brain, punished, safe):
    """Five spaced cycles. Shocks land only on ``punished``."""
    n_cycles, gap = PROTOCOLS["spaced"]
    comp = _pace(brain)
    for cycle in range(n_cycles):
        brain.begin_cycle()
        _hold(brain, punished, PROTOCOL["red"], True)
        _hold(brain, safe, PROTOCOL["blue"], False)
        brain.end_cycle()
        if cycle < n_cycles - 1 and gap > 0.0:
            brain.idle(gap / comp)
    return brain


def train_reward(brain, hue, view_bio=4.0):
    """One pairing. View long enough for the eligibility trace, then reward.

    The call returns at the pulse. Consolidation of R_L happens afterwards,
    during ``PAM["win"]``, without a cycle and without fatigue.
    """
    comp = _pace(brain)
    view = pn_code([0.5], [hue])
    dt = 0.02
    steps = int(round((view_bio / comp) / dt))
    for _ in range(steps):
        brain.step(view, view, dt, in_train=False)
    brain.request_reward()
    brain.step(view, view, dt, in_train=False)
    return brain


def _idle_until(brain, bio_min):
    comp = _pace(brain)
    left = float(bio_min) - float(brain.bio_min)
    if left > 1e-9:
        brain.idle(left / comp)


def _on_mask(brain, hue):
    kenyon, _salience = brain.mb.kenyon(pn_code([0.5], [hue]))
    return kenyon


def _sample_ppl1(brain, hue, horizon):
    on = brain.traces(_on_mask(brain, hue))
    return {
        "horizon": horizon,
        "LTM": on["LTM"],
        "ARM": on["ARM"],
        "S": on["S"],
        "phi": on["phi"],
        "shocks": on["shocks"],
    }


def _sample_pam(brain, hue, horizon):
    on = brain.traces(_on_mask(brain, hue))
    return {
        "horizon": horizon,
        "R_S": on["R_S"],
        "R_L": on["R_L"],
        "phi": on["phi"],
        "LTM": on["LTM"],
        "rewards": on["rewards"],
        "shocks": on["shocks"],
    }


def _curve_after(brain, hue, horizons, sampler, origin):
    rows = []
    for horizon in horizons:
        _idle_until(brain, origin + horizon)
        rows.append(sampler(brain, hue, horizon))
    return rows


def retention_curves(seed=1, compression=DEFAULT_COMPRESSION, horizons=HORIZONS_MIN):
    """On-KC traces against hours after the last US.

    Spaced and massed use the operator schedule (colour held still). PAM is
    one reward on red. Horizon 0 is the last shock, or the reward pulse.
    """
    comp = float(compression)
    spaced = make_brain(seed, compression=comp)
    train_spaced(spaced, CS_PLUS_HUE, CS_MINUS_HUE)
    spaced_rows = _curve_after(spaced, CS_PLUS_HUE, horizons, _sample_ppl1, spaced.bio_min)

    massed = make_brain(seed, compression=comp)
    n_cycles, gap = PROTOCOLS["massed"]
    for cycle in range(n_cycles):
        massed.begin_cycle()
        _hold(massed, CS_PLUS_HUE, PROTOCOL["red"], True)
        _hold(massed, CS_MINUS_HUE, PROTOCOL["blue"], False)
        massed.end_cycle()
        if cycle < n_cycles - 1 and gap > 0.0:
            massed.idle(gap / _pace(massed))
    massed_rows = _curve_after(massed, CS_PLUS_HUE, horizons, _sample_ppl1, massed.bio_min)

    pam = make_brain(seed, compression=comp)
    train_reward(pam, CS_PLUS_HUE)
    pam_rows = _curve_after(pam, CS_PLUS_HUE, horizons, _sample_pam, pam.bio_min)
    return {"spaced": spaced_rows, "massed": massed_rows, "pam": pam_rows}


def _world(both=True):
    lights = [(LX, LY, CS_PLUS_HUE), (-LX, LY, CS_MINUS_HUE)]
    if not both:
        lights = [(LX, LY, CS_PLUS_HUE)]
    return World(lights)


def _run_path(brain, seconds_bio, both=True):
    agent = Agent(brain)
    agent.reset_pose()
    pace = _pace(brain)
    result = agent.drive(
        _world(both),
        seconds_bio / pace,
        record=True,
        noise=False,
        stop_on_wall=True,
    )
    traj = result["traj"]
    if len(traj) == 0:
        x, y = START
    else:
        x, y = float(traj[-1, 1]), float(traj[-1, 2])
    return {
        "traj": traj,
        "x": x,
        "y": y,
        "d_red": float(np.hypot(LX - x, LY - y)),
        "d_blue": float(np.hypot(-LX - x, LY - y)),
    }


def _after(brain, bio_min):
    clone = copy.deepcopy(brain)
    _idle_until(clone, brain.bio_min + bio_min)
    return clone


def arena_paths(seed=1, compression=DEFAULT_COMPRESSION, seconds_bio=ARENA_BIO_MIN):
    """Four valence conditions, plus a 24 h path where memory should remain.

    Lamps sit at the usual arena sites (red on the right, blue on the left).
    Noise is off so the cruise and the turns are the valence, not the OU term.
    """
    comp = float(compression)
    naive = make_brain(seed, compression=comp)

    reward = make_brain(seed, compression=comp)
    train_reward(reward, CS_PLUS_HUE)
    _idle_until(reward, reward.mb.reward_win_until)

    punish = make_brain(seed, compression=comp)
    train_spaced(punish, CS_PLUS_HUE, CS_MINUS_HUE)
    if punish.mb.win_until > punish.bio_min:
        _idle_until(punish, punish.mb.win_until)

    both = make_brain(seed, compression=comp)
    train_spaced(both, CS_MINUS_HUE, CS_PLUS_HUE)
    if both.mb.win_until > both.bio_min:
        _idle_until(both, both.mb.win_until)
    train_reward(both, CS_PLUS_HUE)
    _idle_until(both, both.mb.reward_win_until)

    paths = {
        "naive": _run_path(naive, seconds_bio),
        "reward": _run_path(reward, seconds_bio),
        "punish": _run_path(punish, seconds_bio),
        "both": _run_path(both, seconds_bio),
    }
    paths["reward_24h"] = _run_path(_after(reward, PROTOCOL["next_day"]), seconds_bio)
    paths["punish_24h"] = _run_path(_after(punish, PROTOCOL["next_day"]), seconds_bio)
    paths["both_24h"] = _run_path(_after(both, PROTOCOL["next_day"]), seconds_bio)
    return paths


def run_valence(seed=1, compression=DEFAULT_COMPRESSION, horizons=HORIZONS_MIN, seconds_bio=ARENA_BIO_MIN):
    return {
        "curves": retention_curves(seed, compression, horizons),
        "paths": arena_paths(seed, compression, seconds_bio),
        "compression": float(compression),
        "seed": int(seed),
    }


def _hours(rows):
    return np.array([row["horizon"] for row in rows], dtype=float) / 60.0


def write_retention(curves, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spaced, massed, pam = curves["spaced"], curves["massed"], curves["pam"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), constrained_layout=True)

    def series(rows, key):
        return _hours(rows), [row[key] for row in rows]

    specs = (
        (spaced, "LTM", "#1b7f4e", 2.2, "-", "PPL1 spaced LTM"),
        (massed, "ARM", "#d35400", 2.2, "-", "PPL1 massed ARM"),
        (massed, "LTM", "#d35400", 1.4, ":", "PPL1 massed LTM"),
        (massed, "phi", "#7f8c8d", 1.3, "--", "massed fatigue"),
        (pam, "R_L", "#1f4e79", 2.2, "-", "PAM R_L (alpha1)"),
        (pam, "R_S", "#5dade2", 1.6, "--", "PAM R_S (gamma5/beta'2)"),
    )
    peak = 1.0
    for rows, key, *_rest in specs:
        peak = max(peak, max(row[key] for row in rows))
    for rows, key, color, width, style, label in specs:
        axes[0].plot(*series(rows, key), color=color, lw=width, ls=style, label=label)
    axes[0].set_xlim(0, 72)
    axes[0].set_ylim(-0.05, peak * 1.08)
    axes[0].set_title("Retention to 72 h")
    # The zoom is the PAM window. Massed ARM sits near 2 and would hide it.
    for rows, key, color, width, style, label in specs:
        if key == "ARM":
            continue
        axes[1].plot(*series(rows, key), color=color, lw=width, ls=style, label=label)
    axes[1].set_xlim(0, 3)
    axes[1].set_ylim(-0.05, 1.35)
    axes[1].set_title("First 3 h, PAM consolidates in 10 min")
    for ax in axes:
        ax.set_xlabel("Hours after the last US")
        ax.set_ylabel("Trace on the trained Kenyon cells")
        ax.axhline(0, color="k", lw=0.4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _draw_arena(ax, path, title, overlay=None):
    ax.set_aspect("equal")
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(-0.55, 0.55)
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 1.0, 1.0, fill=False, lw=1.0, color="#222"))
    ax.plot(LX, LY, "o", color="#c0392b", ms=12, mec="k", mew=0.6, zorder=3)
    ax.plot(-LX, LY, "o", color="#2471a3", ms=12, mec="k", mew=0.6, zorder=3)
    ax.annotate("red", (LX, LY), textcoords="offset points", xytext=(7, 4), fontsize=8, color="#c0392b")
    ax.annotate("blue", (-LX, LY), textcoords="offset points", xytext=(-26, 4), fontsize=8, color="#2471a3")
    ax.plot(START[0], START[1], marker="^", color="#222", ms=8, zorder=3)
    traj = path["traj"]
    if len(traj):
        ax.plot(traj[:, 1], traj[:, 2], color="#1a1a1a", lw=2.0, label="after training", zorder=2)
        ax.plot(traj[-1, 1], traj[-1, 2], "o", color="#1a1a1a", ms=4.5, zorder=4)
    if overlay is not None and len(overlay["traj"]):
        other = overlay["traj"]
        ax.plot(other[:, 1], other[:, 2], color="#1f4e79", lw=1.5, ls="--", label="24 h", zorder=2)
        ax.plot(other[-1, 1], other[-1, 2], "o", color="#1f4e79", ms=4.5, zorder=4)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    note = f"end x={path['x']:+.2f}  red {path['d_red']:.2f} m  blue {path['d_blue']:.2f} m"
    ax.text(0.0, -0.52, note, ha="center", va="top", fontsize=7.5, color="#333")


def write_arena(paths, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 8.8), constrained_layout=True)
    panels = (
        (axes[0, 0], "naive", None, "a  Naive: straight cruise"),
        (axes[0, 1], "reward", "reward_24h", "b  PAM single trial: approach red"),
        (axes[1, 0], "punish", "punish_24h", "c  PPL1 spaced: avoid red"),
        (axes[1, 1], "both", "both_24h", "d  Blue punished, red rewarded"),
    )
    for ax, key, overlay_key, title in panels:
        _draw_arena(ax, paths[key], title, None if overlay_key is None else paths[overlay_key])
    axes[0, 1].legend(fontsize=8, loc="center left", frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def write_figures(data, directory: Path):
    directory = Path(directory)
    retention = write_retention(data["curves"], directory / "valence_retention.png")
    arena = write_arena(data["paths"], directory / "valence_arena.png")
    return retention, arena


def _print_summary(data):
    curves = data["curves"]

    def at(rows, horizon, key):
        for row in rows:
            if row["horizon"] == horizon:
                return row[key]
        raise KeyError(horizon)

    print("on-KC traces")
    print(
        f"  spaced  LTM 0h {at(curves['spaced'], 0.0, 'LTM'):.3f}  "
        f"24h {at(curves['spaced'], 1440.0, 'LTM'):.3f}  "
        f"phi 24h {at(curves['spaced'], 1440.0, 'phi'):.3f}"
    )
    print(
        f"  massed  ARM 0h {at(curves['massed'], 0.0, 'ARM'):.3f}  "
        f"24h {at(curves['massed'], 1440.0, 'ARM'):.3f}  "
        f"LTM 24h {at(curves['massed'], 1440.0, 'LTM'):.3f}  "
        f"phi 0h {at(curves['massed'], 0.0, 'phi'):.3f}  "
        f"24h {at(curves['massed'], 1440.0, 'phi'):.3f}"
    )
    print(
        f"  PAM     R_S 0h {at(curves['pam'], 0.0, 'R_S'):.3f}  "
        f"10min {at(curves['pam'], 10.0, 'R_S'):.3f}  "
        f"24h {at(curves['pam'], 1440.0, 'R_S'):.3f}"
    )
    print(
        f"          R_L 0h {at(curves['pam'], 0.0, 'R_L'):.3f}  "
        f"10min {at(curves['pam'], 10.0, 'R_L'):.3f}  "
        f"24h {at(curves['pam'], 1440.0, 'R_L'):.3f}  "
        f"phi {at(curves['pam'], 1440.0, 'phi'):.3f}  "
        f"rewards {at(curves['pam'], 0.0, 'rewards')}"
    )
    print("arena end points (noise off)")
    for name in ("naive", "reward", "reward_24h", "punish", "punish_24h", "both", "both_24h"):
        path = data["paths"][name]
        print(
            f"  {name:12} x {path['x']:+.3f}  y {path['y']:+.3f}  "
            f"d_red {path['d_red']:.3f}  d_blue {path['d_blue']:.3f}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="PAM retention and valence arena paths")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--compression", type=float, default=DEFAULT_COMPRESSION)
    parser.add_argument("--out", type=Path, default=Path("sim/out"))
    args = parser.parse_args(argv)
    data = run_valence(seed=args.seed, compression=args.compression)
    retention, arena = write_figures(data, args.out)
    _print_summary(data)
    print(f"retention  {retention}")
    print(f"arena      {arena}")
    return data


if __name__ == "__main__":
    main()

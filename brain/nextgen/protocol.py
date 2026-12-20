"""Training schedules. Labels stay in the experimenter, not in the brain."""

from __future__ import annotations

from brain.nextgen import constants as C
from brain.nextgen.brain import NextBrain


def _present(brain: NextBrain, hue: float, minutes: float, shocks: int, reward: bool = False) -> None:
    brain.sense(hue, 0.5)
    if minutes <= 0.0:
        return
    if shocks > 0:
        # 12 shocks inside the minute, first one after 4 s so a previous
        # colour's eligibility has fallen. The brain is not told about this.
        lead = 6.0 / 60.0
        interval = (minutes - lead) / float(shocks)
        elapsed = 0.0
        next_shock = lead
        delivered = 0
        while elapsed < minutes - 1e-12:
            if delivered < shocks and elapsed + 1e-12 >= next_shock:
                brain.punish()
                delivered += 1
                next_shock += interval
            step = min(0.01, minutes - elapsed)
            brain.advance(step, dt=0.01)
            elapsed += step
    elif reward:
        brain.reward()
        brain.advance(minutes, dt=0.01)
    else:
        brain.advance(minutes, dt=0.01)
    brain.sense(None, 0.0)


def train_punish(
    brain: NextBrain,
    rest_min: float,
    cycles: int = C.N_CYCLES,
    cs_min: float = C.CS_MIN,
    shocks: int = C.SHOCKS_PER_CS,
    punished: float = C.CS_BLUE_HUE,
    safe: float = C.CS_RED_HUE,
) -> None:
    """Punished colour first, then the other colour. Rest is darkness only."""
    for cycle in range(cycles):
        _present(brain, punished, cs_min, shocks)
        _present(brain, safe, cs_min, 0)
        if cycle < cycles - 1 and rest_min > 0.0:
            brain.sense(None, 0.0)
            brain.advance(rest_min, dt=0.01)


def train_reward(brain: NextBrain, hue: float = C.CS_RED_HUE, cs_min: float = C.CS_MIN) -> None:
    _present(brain, hue, cs_min, 0, reward=True)
    brain.sense(None, 0.0)


def train_long(brain: NextBrain, rest_min: float, cycles: int = 5) -> None:
    """First-model comparison: 20 min presentations, same time constants."""
    shocks = int(round((C.LONG_CS_MIN - C.LONG_IN_VIEW_MIN) / C.LONG_SHOCK_EVERY_MIN)) + 1
    for cycle in range(cycles):
        brain.sense(C.CS_BLUE_HUE, 0.5)
        brain.advance(C.LONG_IN_VIEW_MIN, dt=0.01)
        elapsed = C.LONG_IN_VIEW_MIN
        next_shock = C.LONG_IN_VIEW_MIN
        while elapsed < C.LONG_CS_MIN - 1e-12:
            if elapsed + 1e-12 >= next_shock:
                brain.punish()
                next_shock += C.LONG_SHOCK_EVERY_MIN
            step = min(0.01, C.LONG_CS_MIN - elapsed)
            brain.advance(step, dt=0.01)
            elapsed += step
        _present(brain, C.CS_RED_HUE, C.LONG_CS_MIN, 0)
        if cycle < cycles - 1 and rest_min > 0.0:
            brain.sense(None, 0.0)
            brain.advance(rest_min, dt=0.01)

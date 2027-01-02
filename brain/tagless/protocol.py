"""Training schedules. The brain is not told spaced versus massed."""

from __future__ import annotations

from brain.tagless import constants as C
from brain.tagless.model import TaglessBrain


def train_punish(brain: TaglessBrain, hue: float, n: int, rest: float, cs: float = C.CS_MIN, eligibility: bool = False) -> None:
    for i in range(n):
        brain.sense(hue, 0.5)
        brain.advance(cs, punish=True, eligibility=eligibility)
        brain.sense(None, 0.0)
        if i < n - 1 and rest > 0.0:
            brain.advance(rest, punish=False, eligibility=eligibility)
        elif i < n - 1 and rest <= 0.0:
            pass


def train_massed_continuous(brain: TaglessBrain, hue: float, duration: float = C.MASSED_CONTINUOUS_MIN, eligibility: bool = False) -> None:
    brain.sense(hue, 0.5)
    brain.advance(duration, punish=True, eligibility=eligibility)
    brain.sense(None, 0.0)


def train_reward(brain: TaglessBrain, hue: float, cs: float = C.CS_MIN) -> None:
    brain.sense(hue, 0.5)
    brain.advance(cs, reward=True)
    brain.sense(None, 0.0)


def train_robot_cycles(
    brain: TaglessBrain,
    hue: float,
    n: int,
    rest: float,
    colour_min: float = C.ROBOT_COLOUR_MIN,
    shock_every: float = C.ROBOT_SHOCK_EVERY_MIN,
    eligibility: bool = True,
    map_to_fly_cs: bool = False,
) -> None:
    """Robot colour presentation with periodic shocks.

    ``map_to_fly_cs`` replaces the 20 min robot presentation with the 1 min
    coincidence pulse of the fly ruler, and keeps the scheduled rest.
    """
    for i in range(n):
        if map_to_fly_cs:
            brain.sense(hue, 0.5)
            brain.advance(C.CS_MIN, punish=True, eligibility=False)
            brain.sense(None, 0.0)
        else:
            t = 0.0
            next_shock = 0.0
            brain.sense(hue, 0.5)
            while t < colour_min - 1e-12:
                # Shock pulses are brief. DAN is on for a short pulse; the
                # colour stays on. Coincidence uses eligibility when asked.
                shock = t + 1e-9 >= next_shock
                step = min(0.05, colour_min - t)
                brain.advance(step, punish=shock, eligibility=eligibility)
                t += step
                if shock:
                    next_shock += shock_every
        if i < n - 1 and rest > 0.0:
            brain.sense(None, 0.0)
            brain.advance(rest, eligibility=eligibility)

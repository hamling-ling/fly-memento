"""Reduced mushroom-body brain shared by the arena sim and the UNO Q app.

Time compression is ``bio_min_per_robot_s``: how many biological minutes pass
during one second of robot (or simulator) time. The research runs used 1
(one robot-second stands for one biological minute, so 24 h is 24 min).
The default is 5, so the same day passes in 4.8 min. The oscillator,
eligibility and shock pulse scale with it, and a 50 Hz tick is subdivided
so each Euler piece stays the compression-1 step.
"""

import os

from brain.brain import Brain
from brain.brain import make_brain as make_v1_brain
from brain.budget import flop_budget, mcu_state_bytes
from brain.coding import pn_code
from brain.wheels import wheel_speeds


def make_brain(seed=0, backend=None, **kwargs):
    """Return the v1 ``Brain`` or the nextgen robot adapter.

    ``backend`` is ``\"v1\"`` or ``\"nextgen\"``. When omitted, ``BRAIN_BACKEND``
    is read, and the fallback is v1 so existing simulations stay on the first
    model. The UNO Q app passes the robot default, which is nextgen.
    """
    chosen = backend if backend is not None else os.environ.get("BRAIN_BACKEND", "v1")
    chosen = str(chosen).strip().lower() or "v1"
    if chosen in {"nextgen", "next", "membrane"}:
        from brain.nextgen.robot_adapter import NextBrainAdapter

        return NextBrainAdapter(seed, **kwargs)
    if chosen not in {"v1", "classic", "first"}:
        raise ValueError(f"unknown brain backend: {chosen}")
    return make_v1_brain(seed, **kwargs)


__all__ = [
    "Brain",
    "flop_budget",
    "make_brain",
    "make_v1_brain",
    "mcu_state_bytes",
    "pn_code",
    "wheel_speeds",
]

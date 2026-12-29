"""Option-4 grid and criteria, fixed before the run.

The MAPK wave form is fixed as:
    C' = -C/tau_C + (0.2 k_C PKA + g_MAPK X) (1 - C)
X still rises with the stimulus and decays with tau_W, so the drive to C
continues after the trial while the wave is up. A new trial while X is
high adds little, because X rises with u (1 - X). No new state variable.

Pass windows are the previous capacity criteria. The 3 h problem is
reported separately: spaced 3 h sum < 1, unclipped 3 h CXM ratio >= 0.8,
and spaced-massed avoidance gap >= 0.02.
"""

from __future__ import annotations

from sim.tagless.criteria_capacity import (  # noqa: F401
    SPACED_AVOID_LOOSE,
    SPACED_AVOID_MIN,
    SPACED_AVOID_RELAXED,
    passes_all,
)

G_MAPK_VALUES = (0.2, 0.35, 0.6, 1.0, 1.8)
TAU_W_VALUES = (5.0, 10.0, 15.0, 20.0, 30.0)
SWEEP_DT = 0.1
SWEEP_METHOD = "rk4"
MAPK_MODE = "wave"

CXM_3H_MIN = 0.80
DISTINGUISH_DELTA = 0.02
SESSION_PLATEAU_RATIO = 1.10

# Weaker protocols for the ceiling check, fixed before computing.
WEAK_TRIALS = (12, 6, 3, 1)
WEAK_CS = (1.0, 0.5, 0.25)

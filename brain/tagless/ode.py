"""Tagless S x P dynamics for the owner's 2026-12-26 scheme.

S is both the short-term contribution and the address of the protein
supply P. There is no separate tag. M is a middle-term contribution
formed from S. The supply chain includes a MAPK occupancy state X.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from brain.tagless import constants as C


@dataclass
class Params:
    tau_S: float = C.TAU_S
    tau_A: float = C.TAU_A
    tau_L: float = C.TAU_L
    tau_M: float = C.TAU_M
    k_M: float = C.K_M
    tau_PKA: float = C.TAU_PKA
    k_pka: float = C.K_PKA
    tau_C: float = C.TAU_C
    k_C: float = C.K_C
    tau_Q: float = C.TAU_Q
    tau_P: float = C.TAU_P
    tau_W: float = C.TAU_W
    g_mapk: float = C.G_MAPK
    pka_share: float = C.PKA_SHARE
    k_A: float = C.K_A
    k_L: float = C.K_L
    k_x: float = C.K_X
    kappa_m: float = C.KAPPA_M
    g: float = C.G_LOOP
    theta: float = C.THETA_LOOP
    a_h: float = C.A_H
    tau_h: float = C.TAU_H
    h_decay: float = C.H_DECAY
    s_half: float = C.S_HALF
    protein_synthesis: bool = True
    use_mtm: bool = True
    use_mapk: bool = True
    # Readout. "clip" is the owner's min(1, x). "hill" and "exp" are the
    # smooth candidates. K is unused by the clip.
    readout: str = "clip"
    readout_K: float = 1.0
    readout_n: float = 1.0
    # Independent caps on A and L. Off by default, so the 2026-12-26
    # equations stay the default. When on, k_A and k_L multiply the
    # remaining capacity rather than acting as unbounded rates.
    use_capacity: bool = False
    A_max: float = 1.0
    L_max: float = 1.0

    def copy(self, **kwargs) -> "Params":
        return replace(self, **kwargs)


def scheme_params() -> Params:
    return Params()


def baseline_params() -> Params:
    """2026-12-25 form, kept only so older checks can still be named."""
    return Params(use_mtm=False, use_mapk=False, pka_share=1.0, k_M=0.0)


def improved_params() -> Params:
    return scheme_params()


class SynapseState:
    """One synapse, or a broadcast stand-in when every active KC is identical."""

    def __init__(self):
        self.S = 0.0
        self.Mtm = 0.0
        self.A = 0.0
        self.L = 0.0
        self.PKA = 0.0
        self.X = 0.0
        self.C = 0.0
        self.Q = 0.0
        self.P = 0.0
        self.D = 0.0
        self.U = 0.0
        self.h = 0.0

    def expressed(self, params: Params) -> float:
        mid = self.Mtm if params.use_mtm else 0.0
        return self.S + mid + self.A + self.L


def _clip01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def step_synapse(state: SynapseState, dt: float, cs: float, params: Params, reward: bool, block_d: bool) -> None:
    """Advance one synapse by ``dt`` minutes. ``cs`` is the coincidence drive."""
    if dt <= 0.0:
        return
    p = params
    if reward:
        if block_d:
            state.D = 0.0
        else:
            hill = (state.U * state.U) / (state.U * state.U + p.theta * p.theta)
            dD = (-state.D + 5.0 * cs + p.g * hill * (1.0 - state.D) - p.a_h * state.h) / 5.0
            state.D = max(0.0, state.D + dt * dD)
        state.U = max(0.0, state.U + dt * ((-state.U + state.D) / 10.0))
        state.h = max(0.0, state.h + dt * (state.D / p.tau_h - state.h / p.h_decay))
        maint = p.kappa_m * state.D * (state.S / (state.S + p.s_half))
    else:
        maint = 0.0

    state.S = max(0.0, state.S + dt * (-state.S / p.tau_S + cs + maint))
    if p.use_mtm:
        state.Mtm = max(0.0, state.Mtm + dt * (-state.Mtm / p.tau_M + p.k_M * state.S))

    # Literal reading of the 2026-12-26 scheme: u = cs + D.
    # Punishment has D = 0, so u = cs. During a reward plateau D can
    # drive MAPK after the colour pulse has ended.
    u = cs + (state.D if reward else 0.0)

    state.PKA = _clip01(state.PKA + dt * (-state.PKA / p.tau_PKA + p.k_pka * state.S * (1.0 - state.PKA)))
    if p.use_mapk:
        state.X = _clip01(state.X + dt * (-state.X / p.tau_W + u * (1.0 - state.X)))
        drive_c = p.pka_share * p.k_C * state.PKA + p.g_mapk * u * (1.0 - state.X)
    else:
        drive_c = p.k_C * state.PKA
    state.C = _clip01(state.C + dt * (-state.C / p.tau_C + drive_c * (1.0 - state.C)))
    state.Q = max(0.0, state.Q + dt * ((state.C - state.Q) / p.tau_Q))
    if p.protein_synthesis:
        state.P = max(0.0, state.P + dt * (-state.P / p.tau_P + state.Q / p.tau_P))
    else:
        state.P = 0.0

    if p.use_capacity:
        a_room = max(0.0, p.A_max - state.A)
        l_room = max(0.0, p.L_max - state.L)
        state.A = state.A + dt * (-state.A / p.tau_A + p.k_A * state.S * a_room - p.k_x * state.P * state.A)
        state.L = state.L + dt * (-state.L / p.tau_L + p.k_L * state.S * state.P * l_room)
        state.A = min(p.A_max, max(0.0, state.A))
        state.L = min(p.L_max, max(0.0, state.L))
    else:
        state.A = max(0.0, state.A + dt * (-state.A / p.tau_A + p.k_A * state.S - p.k_x * state.P * state.A))
        state.L = max(0.0, state.L + dt * (-state.L / p.tau_L + p.k_L * state.S * state.P))


def depression_fraction(total: float, form: str = "clip", K: float = 1.0, n: float = 1.0) -> float:
    """Map the component sum onto a depression fraction in [0, 1).

    ``clip`` is the previous hard ceiling. ``hill`` is x/(x+K). ``exp`` is
    1-exp(-x/K). ``hilln`` is x^n/(x^n+K^n). Smooth forms approach 1 only
    as x grows without bound. ``n`` is used only by ``hilln``.
    """
    x = max(0.0, float(total))
    if form == "clip":
        return min(1.0, x)
    if K <= 0.0:
        raise ValueError("readout K must be positive")
    if form == "hill":
        return x / (x + K)
    if form == "exp":
        return 1.0 - float(np.exp(-x / K))
    if form == "hilln":
        if n <= 0.0:
            raise ValueError("Hill coefficient must be positive")
        if x == 0.0:
            return 0.0
        ratio = (x / K) ** n
        return float(ratio / (ratio + 1.0))
    raise ValueError(form)


def avoidance_from_total(total: float, form: str = "clip", K: float = 1.0, n: float = 1.0) -> float:
    return C.DELTA * depression_fraction(total, form, K, n)


def approach_from_total(total: float, form: str = "clip", K: float = 1.0, n: float = 1.0) -> float:
    return C.APPROACH_GAIN * C.DELTA * depression_fraction(total, form, K, n)


def run_protocol(
    intervals,
    params: Params | None = None,
    reward: bool = False,
    block: tuple[float, float] | None = None,
    hold_min: float = 24.0 * 60.0,
    dt: float = C.DT_MIN,
    cs_fn=None,
) -> dict:
    """Integrate one synapse.

    ``intervals`` is a list of ``(t0, t1)`` during which coincidence is 1,
    unless ``cs_fn(t)`` is given. Times are minutes from protocol start.
    ``block`` is an absolute-time window where reward D is held at 0.
    Retention is measured from the end of the last interval.
    """
    params = scheme_params() if params is None else params
    state = SynapseState()
    t_end = 0.0
    for t0, t1 in intervals:
        if t1 > t_end:
            t_end = float(t1)
    t_stop = t_end + float(hold_min)
    t = 0.0
    plateau_end = None
    n = int(np.ceil(t_stop / dt - 1e-12))
    for _ in range(n):
        if cs_fn is not None:
            cs = float(cs_fn(t))
        else:
            cs = 0.0
            for t0, t1 in intervals:
                if t0 <= t < t1:
                    cs = 1.0
                    break
        block_d = bool(block is not None and block[0] <= t < block[1])
        step_synapse(state, dt, cs, params, reward=reward, block_d=block_d)
        t += dt
        if reward and state.D > 0.1:
            plateau_end = t
    total = state.expressed(params)
    return {
        "S": state.S,
        "Mtm": state.Mtm,
        "A": state.A,
        "L": state.L,
        "P": state.P,
        "X": state.X,
        "D": state.D,
        "h": state.h,
        "total": total,
        "avoid": avoidance_from_total(total, params.readout, params.readout_K, params.readout_n),
        "approach": approach_from_total(total, params.readout, params.readout_K, params.readout_n),
        "plateau_end": plateau_end,
        "t_train_end": t_end,
        "t": t,
    }


def spaced_intervals(n=C.N_TRIALS, cs=C.CS_MIN, rest=C.REST_SPACED):
    out = []
    t = 0.0
    for i in range(n):
        out.append((t, t + cs))
        t += cs
        if i < n - 1:
            t += rest
    return out


def massed_intervals(duration=C.MASSED_CONTINUOUS_MIN):
    return [(0.0, float(duration))]


def once_intervals(cs=C.CS_MIN):
    return [(0.0, float(cs))]


def rest_intervals(n, rest, cs=C.CS_MIN):
    if rest <= 0.0:
        return massed_intervals(n * cs)
    return spaced_intervals(n=n, cs=cs, rest=rest)
